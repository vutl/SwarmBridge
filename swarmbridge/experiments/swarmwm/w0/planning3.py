"""ISWM planner v3: lifetime-aware receiver and objective (after the review of 56ee19de). Train scenes only.

Built on planning2 (v2 kept unchanged for reproducibility). New components, each switchable so their contributions
can be separated (ablation A0-A4 of the review):

Receiver (used identically by the simulator and by the planner's internal receiver model, and applied to every arm,
including own-view O-OBJT and the q3u / q3uc baselines):
  R0          v2 receiver: received estimates dead-reckoned (CV) for MEM_S, score = -log(var sum).
  g<a>        output gate: received estimates older than a seconds, and own coasting / memory estimates whose last
              detection is older than a seconds, are not reported or fused.
  u<x>        validity gate: received estimates with validity u < x are dropped.
  c<k>        confidence-scored output: every reported estimate carries a validity u (own detected: model with the
              receiver's own existence r; received: packet-observable model, or + transmitted r with 'm'); output score
              = logit(u) + k * (-log var sum). Fused own + received: u = noisy-or.
  m           3-bit existence metadata r added to each packet (charged: +3 bits per packet); validity model rx_meta.
  Codes combine with '_', e.g. Rg2.5_c0.1.
Validity u(age, speed, std0[, r]) = P(estimate within 2 m of its object): logistic models fitted by lifetime_analyse.py
on FIT scenes (disjoint from the evaluation scenes); json from PLAN_VALID.

Objective (O codes):
  Ov2         v2 expected GOSPA set risk.
  Ow          validity-weighted set risk: each estimate e has validity u_e and report weight w_e = u_e. Missed target
              r c/2; unmatched estimate w c/2; matched (t, e): r [u d + (1 - u) c/2] + (1 - r) w c/2 + r (1 - u) w c/2.
              Ow with u = w = 1 equals Ov2.
  t<g>        terminal value: after the planning window, NT_TAIL further frames with no new sends, estimate positions
              frozen at the window end and validity ages advanced, discounted by g per frame (g = probability that the
              state is not refreshed). Only beyond the window, so rollout costs are not counted twice.
Search: greedy-H<h> (one decision then SKIP over the same H window as roll), roll-H<h> (base continuation),
  ex-H<h> (exhaustive over fixed per-step shortlists; regret of greedy / roll recorded with PLAN_COMPARE).
  Base policy B: 'thr' (v2 fixed threshold) or 'lam' (send the top candidate if its one-step model improvement exceeds
  lambda * bits). Shortlist priority aggregated over delivery scenarios (v2 used scenario 0 only).
Arms: O-OBJT-R<rx> | q3u-T<t>-R<rx> | q3uc-T<t>-R<rx> | <mode>-<kind>-H<h>-L<lam>-R<rx>-O<obj>[-B<base>]
  | a5-<rule>-T<thr>-R<rx> (A5 scoring rule, a5policy.py; negative thresholds written with n, e.g. Tn0.5)
  | rand-P<p>-R<rx> (A5 behaviour policy, 15/12: send w.p. p a uniformly random sendable message; stream
  (seed, frame, receiver, 777))
GT is read only in scene_job (evaluation).
"""
import collections
import itertools
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))
import coverage2 as C2  # noqa: E402
import planning as P1  # noqa: E402
import planning2 as P2  # noqa: E402

C = C2.C
NF = C.NF
GOSPA_C = 4.0
TAIL = P2.TAIL
NT_TAIL = int(os.environ.get("PLAN_NT_TAIL", "6"))
META_BITS = 3
_VALID_PATH = os.environ.get("PLAN_VALID", str(Path(__file__).resolve().parents[4] / "runs/swarmwm/planning3/validity.json"))
VALID = json.load(open(_VALID_PATH)) if os.path.exists(_VALID_PATH) else None
_STATS = collections.Counter()


# ----------------------------------------------------------------------------- configs
def parse_rx(code):
    cfg = dict(gate_age=None, gate_u=None, conf=None, meta=False)
    code = code or "0"
    for tok in code.split("_"):
        if tok in ("0", ""):
            continue
        if tok == "m":
            cfg["meta"] = True
        elif tok[0] == "g":
            cfg["gate_age"] = float(tok[1:])
        elif tok[0] == "u":
            cfg["gate_u"] = float(tok[1:])
        elif tok[0] == "c":
            cfg["conf"] = float(tok[1:])
        else:
            raise ValueError(code)
    return cfg


def parse_obj(code):
    """v2 | tokens joined by '_': w (validity in the match cost), s<x> (report weight = sigmoid((score - x) / SCORE_TAU)
    with the receiver's output score; 'n' = minus, e.g. sn7 -> x = -7), t<g> (terminal value). Legacy: w, wt<g>."""
    cfg = dict(weighted=False, tail=None, s0=None)
    code = code or "v2"
    if code == "v2":
        return cfg
    toks = code.split("_") if "_" in code else ([code[0], code[1:]] if code.startswith("wt") else [code])
    for tok in toks:
        if not tok:
            continue
        if tok == "w":
            cfg["weighted"] = True
        elif tok[0] == "t":
            cfg["tail"] = float(tok[1:])
        elif tok[0] == "s":
            cfg["s0"] = -float(tok[2:]) if tok[1] == "n" else float(tok[1:])
        else:
            raise ValueError(code)
    return cfg


SCORE_TAU = float(os.environ.get("PLAN_SCORE_TAU", "1.0"))


def report_weight(e, rx, s0):
    z = (score(e, rx) - s0) / SCORE_TAU
    return 1.0 / (1.0 + math.exp(-max(min(z, 50), -50)))


def parse(arm):
    p = arm.split("-")
    cfg = dict(mode=p[0], kind="objt", h=1, lam=0.0, w=2, thr=9.21, rx=parse_rx("0"), obj=parse_obj("v2"),
               base="thr", rx_code="0", obj_code="v2")
    rest = p[1:]
    if p[0] == "O":
        rest = p[2:]
    if p[0] == "a5":
        cfg["rule"] = p[1]
        rest = p[2:]
    for x in rest:
        if x in ("cv", "objt", "future_obs", "future_both"):
            cfg["kind"] = x
        elif x[0] == "H":
            cfg["h"] = int(x[1:])
        elif x[0] == "L":
            cfg["lam"] = float(x[1:])
        elif x[0] == "W":
            cfg["w"] = int(x[1:])
        elif x[0] == "T":
            cfg["thr"] = float(x[1:].replace("n", "-"))
        elif x[0] == "R":
            cfg["rx"], cfg["rx_code"] = parse_rx(x[1:]), x[1:]
        elif x[0] == "O":
            cfg["obj"], cfg["obj_code"] = parse_obj(x[1:]), x[1:]
        elif x[0] == "B":
            cfg["base"] = x[1:]
        elif x.startswith("PO") and x[2:3] in ("s", "h", "v", "w") and x[3:].isdigit():   # pose view (chan_ctl.py)
            cfg["pose"] = x[2:]
        elif x[0] == "P":
            cfg["p"] = float(x[1:])
        elif x[0] == "Q":
            cfg["ptie"] = float(x[1:])
        elif x.startswith("CH"):                     # channel regime (chan.py; simulated by chan_sim.run)
            cfg["ch"] = x[2:]
        elif x[0] == "V" and x[1:] in ("ack", "opt"):  # sender view under a channel regime (default opt)
            cfg["view"] = x[1:]
        elif x in ("SL0", "SLG", "SLG110"):          # sender-local own-set view (chan_ctl.py; 23/12 controls)
            cfg["ownv"] = x
        else:
            raise ValueError(arm)
    if ("ownv" in cfg or "pose" in cfg) and "ch" not in cfg:
        raise ValueError(f"-SL0/-SLG/-PO<..> need a channel token -CH<id>: {arm}")
    return cfg


# ----------------------------------------------------------------------------- validity
def validity(model, age, speed, std0, r=None):
    if VALID is None:
        return 1.0
    m = VALID[model]
    rr = min(max(r if r is not None else 0.9, 1e-4), 1 - 1e-4)
    full = [age, age * age, speed, speed * age, math.log(std0 + 1e-3), math.log(rr / (1 - rr))]
    x = np.array([full[i] for i in m["cols"]])
    z = float(((x - np.array(m["mu"])) / np.array(m["sd"])) @ np.array(m["coef"]) + m["intercept"])
    return 1.0 / (1.0 + math.exp(-z))


def quant_r(r):
    return (min(int(r * 8), 7) + 0.5) / 8.0


# ----------------------------------------------------------------------------- receiver
def arrive(table, pending, frame):
    """pending entries (due, packet[, rq]); newest timestamp wins (v2 rule). Table entry (p, v, var, ts, rq)."""
    table = dict(table)
    remaining = []
    for item in pending:
        due, packet = item[0], item[1]
        if due <= frame:
            sender, tid, p, v, var, ts = packet[:6]
            rq = packet[6] if len(packet) > 6 else None
            key = sender, tid
            if key not in table or table[key][3] <= ts:
                table[key] = (p, v, var, ts, rq)
        else:
            remaining.append(item)
    return table, remaining


def received(table, t, rx, age_shift=0.0, t_pos=None):
    """received estimates (pos, var, u, sender) at time t under receiver config rx. age_shift advances the validity
    age only (terminal value); t_pos freezes positions at that time."""
    out = []
    for (sender, tid), e in table.items():
        p, v, var, ts = e[:4]
        rq = e[4] if len(e) > 4 else None
        dt = t - ts
        if not (0 <= dt <= C2.MEM_S):
            continue
        age = dt + age_shift
        if rx["gate_age"] is not None and age > rx["gate_age"]:
            continue
        dp = (t_pos - ts) if t_pos is not None else dt
        vv = var + 1.5 ** 2 * dp ** 4 / 4 + (0.5 * dp) ** 2      # planning.fuse growth
        u = 1.0
        if rx["gate_u"] is not None or rx["conf"] is not None or rx.get("need_u"):
            model = "rx_meta" if (rx["meta"] and rq is not None) else "rx"
            u = validity(model, age, float(np.linalg.norm(v)), float(np.sqrt(np.sum(var))), rq)
        if rx["gate_u"] is not None and u < rx["gate_u"]:
            continue
        out.append((p + v * dp, vv, u, sender))
    return out


def own_set(S, i, f, rx):
    """receiver i's own estimates (pos, var, u): OBJ-T memory own set (coverage.Scene.own_estimates, learned, mem)
    with the output gate on the time since the last detection, and validity from the receiver's own knowledge."""
    out = []
    live = S.live(i, f)
    livepos = []
    for tid, sn in live.items():
        det = sn["tr"].hist[sn["nh"] - 1][3] == 1
        key = S.lastdet[i][f].get(tid)
        age = 0.0 if det else (float(S.T[f] - S.T[key[2]]) if key is not None else 9.9)
        if det:
            P = sn["P"]
            p, var = sn["m"][:2].copy(), np.array([P[0, 0], P[1, 1]])
        else:
            e = S.est_track(i, tid, f, "learned")
            if e is None:
                continue
            p, var = e
        if rx["gate_age"] is not None and age > rx["gate_age"]:
            livepos.append(p)                # still suppresses memory duplicates, as in coverage
            continue
        u = 1.0
        if rx["conf"] is not None or rx["gate_u"] is not None or rx.get("need_u"):
            r = P2.exist_prob(sn, np.array([sn["P"][0, 0], sn["P"][1, 1]]))
            u = validity("rx_meta", age, float(np.linalg.norm(sn["m"][2:4])), float(np.sqrt(np.sum(var))), r)
        out.append((p, var, u))
        livepos.append(p)
    livepos = np.array(livepos).reshape(-1, 2)
    for tid, key in S.lastdet[i][f].items():
        if tid in live or S.kfstate[key][2] < 2:
            continue
        e = S.est_track(i, tid, f, "learned")
        if e is None:
            continue
        if len(livepos) and np.min(np.linalg.norm(livepos - e[0], axis=1)) < C.FUSE_M:
            continue
        age = float(S.T[f] - S.T[key[2]])
        if rx["gate_age"] is not None and age > rx["gate_age"]:
            continue
        u = 1.0
        if rx["conf"] is not None or rx["gate_u"] is not None or rx.get("need_u"):
            m = S.kfstate[key][0]
            u = validity("rx", age, float(np.linalg.norm(m[2:4])), float(np.sqrt(np.sum(e[1]))))
        out.append((e[0], e[1], u))
    return out


def fuse(own, recv):
    """coverage2.fuse_sets 'assoc' logic carrying validity u (noisy-or on CI fusion). own (pos, var, u);
    recv (pos, var, u, sender). Returns [(pos, var, u)]."""
    est = list(own)
    if not recv:
        return est
    groups = collections.defaultdict(list)
    for n, r in enumerate(recv):
        groups[r[3]].append((r[0], r[1], r[2]))
    for g in groups.values():
        if not est:
            est = list(g)
            continue
        A = np.array([e[0] for e in est])
        Av = np.array([e[1] for e in est])
        R = np.array([r[0] for r in g])
        Rv = np.array([r[1] for r in g])
        d2 = ((A[:, None] - R[None]) ** 2 / (Av[:, None] + Rv[None] + 2 * C2.REG_VAR)).sum(-1)
        eu = np.linalg.norm(A[:, None] - R[None], axis=2)
        cost = np.where((d2 < C2.CHI2_99) & (eu <= 4.0), d2, 1e6)
        ri, ci = linear_sum_assignment(cost)
        used = set()
        for a, b in zip(ri, ci):
            if cost[a, b] < 1e6:
                p, v = C.ci_fuse(est[a][0], est[a][1], g[b][0], g[b][1])
                est[a] = (p, v, 1 - (1 - est[a][2]) * (1 - g[b][2]))
                used.add(b)
        est += [g[b] for b in range(len(g)) if b not in used]
    return est


def score(e, rx):
    s_var = -math.log(max(e[1][0] + e[1][1], 1e-6))
    if rx["conf"] is None:
        return s_var
    u = min(max(e[2], 1e-4), 1 - 1e-4)
    return math.log(u / (1 - u)) + rx["conf"] * s_var


def greedy_eval(est, xy, rx):
    """coverage2.greedy_eval with the receiver's output score."""
    if not est:
        return []
    E = np.array([e[0] for e in est])
    sc = np.array([score(e, rx) for e in est])
    order = np.argsort(-sc, kind="stable")
    free = np.ones(len(xy), bool)
    res = []
    D = np.linalg.norm(E[:, None] - xy[None], axis=2) if len(xy) else np.zeros((len(E), 0))
    for k in order:
        if len(xy):
            d = np.where(free, D[k], np.inf)
            g = int(np.argmin(d))
            if d[g] <= 2.0:
                free[g] = False
                res.append((sc[k], g, d[g]))
                continue
        res.append((sc[k], -1, np.nan))
    return res


# ----------------------------------------------------------------------------- risk
def risk(estimates, targets, weighted, wfun=None):
    """expected set risk per target (normalised by c/2 * n). estimates (pos, var, u); targets (pos, var, r).
    u = validity if weighted else 1; report weight w = wfun(e) if given, else u."""
    n = len(targets)
    if n == 0:
        return 0.0
    half = GOSPA_C / 2
    tr = np.array([r for _, _, r in targets])
    m = len(estimates)
    u = np.array([e[2] if weighted else 1.0 for e in estimates]) if m else np.zeros(0)
    w = np.array([wfun(e) for e in estimates]) if (m and wfun is not None) else u
    total = tr.sum() * half + w.sum() * half
    if m:
        tp = np.array([p for p, _, _ in targets])
        ep = np.array([e[0] for e in estimates])
        es = np.sqrt(np.array([e[1] for e in estimates]).sum(1))
        d = np.minimum(np.linalg.norm(tp[:, None] - ep[None], axis=-1) + 0.25 * es[None], GOSPA_C)
        R = tr[:, None]
        A = R * (u[None] * d + (1 - u[None]) * half) + (1 - R) * w[None] * half + R * (1 - u[None]) * w[None] * half
        gain = np.maximum(R * half + w[None] * half - A, 0.0)
        ri, ci = linear_sum_assignment(-gain)
        total -= gain[ri, ci].sum()
    return float(total / (half * n))


# ----------------------------------------------------------------------------- forecast
class Forecast(P2.Forecast):
    """v2 forecast; own sets carry validity and follow the receiver's gate."""

    def __init__(self, scene, frame, horizon, kind, receiver, rx):
        self.rxcfg = rx
        self._ou = []
        super().__init__(scene, frame, horizon, kind, receiver)
        self.own = self._ou

    def track_set(self, i, src, t, k):
        s = self.scene
        rx = self.rxcfg
        live = {tid: sn for tid, sn in s.live(i, src).items() if sn["hits"] >= 2}
        lp = np.array([sn["m"][:2] for sn in live.values()]).reshape(-1, 2)
        lr = np.array([self.r(i, tid, src) for tid in live])
        rbar = float(lr.mean()) if len(lr) else 0.8
        out, ou = [], []
        if self.kind.startswith("future") or k == 0:
            for p, var, u in own_set(s, i, src, rx):
                if len(lp):
                    dd = np.linalg.norm(lp - p, axis=1)
                    r = float(lr[np.argmin(dd)]) if dd.min() <= 2.0 else rbar
                else:
                    r = rbar
                out.append((p, var, r))
                ou.append((p, var, u))
        else:
            for tid, key in s.lastdet[i][src].items():
                if s.kfstate[key][2] < 2:
                    continue
                age = float(t - s.T[key[2]])
                if rx["gate_age"] is not None and age > rx["gate_age"]:
                    continue
                msg = P1.Forecast.predict_track(self, i, tid, src, t, "cv" if self.kind == "cv" else "objt")
                if msg is None:
                    continue
                r = self.r(i, tid, src) if tid in live else rbar
                u = 1.0
                if rx["conf"] is not None or rx["gate_u"] is not None or rx.get("need_u"):
                    u = validity("rx_meta", age, float(np.linalg.norm(msg[1])), float(np.sqrt(np.sum(msg[2]))), r)
                out.append((msg[0], msg[2], r))
                ou.append((msg[0], msg[2], u))
        self._ou.append(ou)
        return out


# ----------------------------------------------------------------------------- planner
class Planner(P2.Planner):
    def __init__(self, fc, table, inflight, seed, lam, rx, obj, base="thr", base_thr=9.21):
        self.rx, self.obj, self.base = rx, obj, base
        s0 = obj.get("s0")
        self.wfun = (lambda e: report_weight(e, rx, s0)) if s0 is not None else None
        super().__init__(fc, table, inflight, seed, lam, base_thr)

    def packet(self, msg):
        pkt = msg[0]
        return pkt + (quant_r(msg[2]),) if self.rx["meta"] else pkt

    def bits(self, msg):
        return msg[1] + (META_BITS if self.rx["meta"] else 0)

    def fused(self, k, tab, t, age_shift=0.0, t_pos=None):
        return fuse(self.fc.own[k], received(tab, t, self.rx, age_shift, t_pos))

    def priority(self, k, states, msg):
        if os.environ.get("PLAN_PRIO_S0"):         # v2 behaviour (scenario 0 only), for reproduction checks
            states = states[:1]
        return self._priority(k, states, msg)

    def _priority(self, k, states, msg):
        """v2 priority (existence x log Mahalanobis discrepancy to the projected receiver set), averaged over
        delivery scenarios instead of scenario 0 only."""
        vals = []
        for tab, q in states:
            projected, _ = arrive(tab, list(q), self.fc.frame + k + TAIL)
            base = self.fused(k, projected, self.fc.times[k])
            p, var = msg[0][2], msg[0][4]
            if not base:
                vals.append(1e3 * msg[2])
                continue
            d2 = min(float(((p - x[0]) ** 2 / (var + x[1] + 1e-6)).sum()) for x in base)
            vals.append(msg[2] * math.log1p(min(d2, 1e4)))
        return float(np.mean(vals))

    def step(self, k, states, action):
        f = self.fc.frame + k
        t = self.fc.times[k]
        new, costs = [], []
        for s, (tab, q) in enumerate(states):
            q = list(q)
            if action is not None:
                q.append((f + self.delay(f, action[0][0], s), self.packet(action)))
            tab, q = arrive(tab, q, f)
            new.append((tab, q))
            costs.append(risk(self.fused(k, tab, t), self.fc.targets[k], self.obj["weighted"], self.wfun))
            self.evals += 1
        dt = (self.fc.times[k + 1] - t) if k + 1 < self.fc.steps else (
            self.fc.times[1] - self.fc.times[0] if self.fc.steps > 1 else 0.5)
        bits = self.bits(action) if action is not None else 0
        return new, float(np.mean(costs)) * dt + self.lam * bits

    def tail(self, states):
        """terminal value beyond the window: no new sends, positions frozen at the window end, validity ages advance,
        discount g per frame. Pending packets still arrive (by their sampled due frame)."""
        g = self.obj["tail"]
        if g is None:
            return 0.0
        k = self.fc.steps - 1
        t_end = self.fc.times[k]
        dt = self.fc.times[1] - self.fc.times[0] if self.fc.steps > 1 else 0.5
        tot = 0.0
        for tau in range(1, NT_TAIL + 1):
            cs = []
            for tab, q in states:
                tab2, _ = arrive(tab, list(q), self.fc.frame + k + tau)
                cs.append(risk(self.fused(k, tab2, t_end, age_shift=tau * dt, t_pos=t_end), self.fc.targets[k],
                               self.obj["weighted"], self.wfun))
                self.evals += 1
            tot += (g ** tau) * float(np.mean(cs)) * dt
        return tot

    def base_action(self, k, states):
        sl = self.shortlist(k, states)
        if not sl:
            return None
        if self.base == "thr":
            if sl[0][0] > sl[0][1][2] * math.log1p(self.base_thr):
                return sl[0][1]
            return None
        # lambda-aware: send the top candidate if its one-step model improvement exceeds lambda * bits
        _, c_send = self.step(k, states, sl[0][1])
        _, c_skip = self.step(k, states, None)
        return sl[0][1] if c_send < c_skip - 1e-12 else None

    def rollout_cost(self, states, first, k0=0):
        states, cost = self.step(k0, states, first)
        for k in range(k0 + 1, self.fc.steps):
            a = self.base_action(k, states) if k < self.fc.decisions else None
            states, c = self.step(k, states, a)
            cost += c
        return cost + self.tail(states)

    def skip_cost(self, states, first):
        """one decision, then SKIP over the whole window (+ tail): greedy evaluated on the same window as roll."""
        states, cost = self.step(0, states, first)
        for k in range(1, self.fc.steps):
            states, c = self.step(k, states, None)
            cost += c
        return cost + self.tail(states)

    def seq_cost(self, seq):
        st, cost = self.root, 0.0
        for k in range(self.fc.steps):
            st, c = self.step(k, st, seq[k] if k < len(seq) else None)
            cost += c
        return cost + self.tail(st)

    def choose(self, mode, width=2):
        root = self.root
        opts = [(p, m) for p, m in self.shortlist(0, root)] + [(-1.0, None)]
        if mode == "greedy":
            res = [(self.skip_cost(root, m), -p, i, m) for i, (p, m) in enumerate(opts)]
        elif mode == "roll":
            res = [(self.rollout_cost(root, m), -p, i, m) for i, (p, m) in enumerate(opts)]
        elif mode == "ex":
            lists = [opts] + [[(p, m) for p, m in self.shortlist(k, root)] + [(-1.0, None)]
                              for k in range(1, self.fc.decisions)]
            best, best_seq = {}, {}
            for seq in itertools.product(*[range(len(L)) for L in lists]):
                cost = self.seq_cost([lists[k][seq[k]][1] for k in range(len(lists))])
                if seq[0] not in best or cost < best[seq[0]]:
                    best[seq[0]] = cost
            res = [(best[i], -opts[i][0], i, opts[i][1]) for i in best]
            if os.environ.get("PLAN_COMPARE"):
                # same candidate space: greedy and roll restricted to the exhaustive per-step lists; regret under the
                # model = exhaustive value of their first action minus the exhaustive optimum
                key = lambda a: None if a is None else (a[0][0], a[0][1])
                opt = min(r[0] for r in res)
                ex_a = sorted(res, key=lambda x: (x[0], x[1], x[2]))[0][3]
                byk = {key(r[3]): r[0] for r in res}
                for other in ("roll", "greedy"):
                    a = self.choose(other)
                    _STATS[f"agree_{other}"] += int(key(a) == key(ex_a))
                    _STATS[f"regret_{other}"] += byk.get(key(a), opt) - opt
                    _STATS["decisions"] -= 1
                _STATS["compared"] += 1
        else:
            raise ValueError(mode)
        res.sort(key=lambda x: (x[0], x[1], x[2]))
        if len(res) > 1 and abs(res[0][0] - res[1][0]) < 1e-12:
            _STATS["ties"] += 1
        _STATS["decisions"] += 1
        return res[0][3]


def q3u(fc, table, inflight, thr, use_c, rx):
    """same-uplink baseline under receiver rx: largest Mahalanobis discrepancy to the projected receiver set."""
    q = [(sent + 2, pkt) for sent, pkt in inflight]
    projected, _ = arrive(table, q, fc.frame + TAIL)
    base = fuse(fc.own[0], received(projected, fc.times[0], rx))
    best, bd = None, thr
    for m in fc.cands[0]:
        if use_c and m[2] < 0.5:
            continue
        p, var = m[0][2], m[0][4]
        d2 = min((float(((p - x[0]) ** 2 / (var + x[1] + 1e-6)).sum()) for x in base), default=1e6)
        if d2 > bd:
            best, bd = m, d2
    return best


def rand_action(fc, seed, f, r_, p):
    """rate-constrained random behaviour policy (A5 data): w.p. p a uniformly random sendable message."""
    g = np.random.default_rng((int(seed), int(f), int(r_), 777))
    u, pick = g.random(), g.random()
    cands = fc.cands[0]
    if u >= p or not cands:
        return None
    return cands[min(int(pick * len(cands)), len(cands) - 1)]


# ----------------------------------------------------------------------------- simulator
def run(scene, arm, seed):
    cfg = parse(arm)
    if "ch" in cfg:                                   # channel regimes (channel-regimes-design.md); legacy path below
        import chan_sim
        return chan_sim.run(scene, arm, seed, cfg)
    rx = cfg["rx"]
    frames, diag = [], dict(bits=0, actions=[], planner_s=[], evals=0, rhat=[])
    for r_ in range(5):
        table, pending, sent_log = {}, [], []
        for f in range(NF):
            t0 = time.perf_counter()
            inflight = [(sent, pkt) for due, sent, pkt in pending]
            a = None
            if cfg["mode"] != "O":
                fc = Forecast(scene, f, cfg["h"] if cfg["mode"] in ("roll", "ex", "greedy") else 1,
                              cfg["kind"] if cfg["mode"] not in ("q3u", "q3uc") else "objt", r_, rx)
                if cfg["mode"] in ("q3u", "q3uc"):
                    a = q3u(fc, table, inflight, cfg["thr"], cfg["mode"] == "q3uc", rx)
                elif cfg["mode"] == "rand":
                    a = rand_action(fc, seed, f, r_, cfg["p"])
                elif cfg["mode"] == "a5" and cfg["rule"].startswith("rxb_"):     # receiver-belief rules (21/12)
                    import rxb_policy
                    a = rxb_policy.action(scene, fc, table, inflight, sent_log, r_, f, cfg["rule"][4:], cfg["thr"],
                                          rx, seed)
                elif cfg["mode"] == "a5":
                    import a5policy
                    a = a5policy.action(scene, fc, table, inflight, sent_log, r_, f, cfg["rule"], cfg["thr"], rx,
                                        ptie=cfg.get("ptie"))
                else:
                    pl = Planner(fc, table, inflight, seed, cfg["lam"], rx, cfg["obj"], cfg["base"])
                    a = pl.choose(cfg["mode"], cfg["w"])
                    diag["evals"] += pl.evals
            if a is not None:
                sender, tid = a[0][0], a[0][1]
                p, v, var = scene.objt_msg(sender, tid, f)
                pkt, bits = P1.decoded_packet(sender, tid, p, v, var, scene.T[f])
                if rx["meta"]:
                    pkt = pkt + (quant_r(a[2]),)
                    bits += META_BITS
                pending.append((f + P2.delay_actual(seed, f, sender, r_), f, pkt))
                sent_log.append((f, int(sender), int(tid), f + P2.delay_actual(seed, f, sender, r_), pkt[5]))
                diag["bits"] += bits
                diag["actions"].append([r_, f, int(sender), int(tid)])
            q = [(due, pkt) for due, sent, pkt in pending]
            table, q = arrive(table, q, f)
            pending = [(due, sent, pkt) for due, sent, pkt in pending if due > f]
            own_ = own_set(scene, r_, f, rx)
            fused = fuse(own_, received(table, scene.T[f], rx))
            if cfg["mode"] == "a5" and cfg["rule"].startswith("rxb_"):         # charged feedback digest (FB rules)
                import rxb_policy
                fb = rxb_policy.observe(scene, cfg["rule"][4:], r_, f, fused, len(own_))
                diag["bits"] += fb
                diag["fb_bits"] = diag.get("fb_bits", 0) + fb
            frames.append((r_, f, fused))
            diag["planner_s"].append(time.perf_counter() - t0)
    return frames, diag


def scene_job(args):
    name, T, dets, gt, bad, arms, model, norm, si = args
    import torch
    torch.set_num_threads(1)
    net = C.W.make("objt", len(norm[0]))
    net.load_state_dict(torch.load(model, map_location="cpu"))
    net.eval()
    scene = C.Scene(name, T, dets, gt, net, norm, 1.5, 0.8)
    groups, first = C.scene_groups(scene, gt, bad)
    results = {}
    for arm in arms:
        _STATS.clear()
        cfg = parse(arm)
        frames, diag = run(scene, arm, si)
        recs, counts, parts = [], collections.Counter(), []
        for r_, f, est in frames:
            ids, xy = gt[f]
            keep = np.array([int(g) not in bad for g in ids], bool)
            grp = groups[(r_, f)]
            counts.update(map(int, grp))
            parts.append(P2.gospa_parts([(e[0], e[1]) for e in est], xy[keep][np.asarray(grp) <= 4], xy[keep]))
            for sc, k, err in greedy_eval(est, xy[keep], cfg["rx"]):
                recs.append((sc, int(k >= 0), int(grp[k]) if k >= 0 else 0, err))
        results[arm] = dict(recs=np.asarray(recs).reshape(-1, 4), n_gt=dict(counts), bits=diag["bits"],
                            rx_time=5 * (T[-1] - T[0]), frames=5 * NF, n_pkts=len(diag["actions"]),
                            id_collisions=0, disc=np.empty((0, 2)), reacq=np.empty((0, 2)))
        if "ch" in cfg:                               # ACK bits on the reverse link (reported separately)
            results[arm]["ack_bits"] = diag["ack_bits"]
        for k_ in ("pose_bits", "coord"):             # 23/12 controls (chan_ctl): only arms with -SL*/-PO* tokens
            if k_ in diag:
                results[arm][k_] = diag[k_]
        diag["gospa_reach"] = parts
        diag.update(ties=_STATS["ties"], decisions=_STATS["decisions"], compared=_STATS["compared"],
                    agree_roll=_STATS["agree_roll"], agree_greedy=_STATS["agree_greedy"],
                    regret_roll=_STATS["regret_roll"], regret_greedy=_STATS["regret_greedy"],
                    planner_ms_mean=1000 * float(np.mean(diag["planner_s"])),
                    planner_ms_p95=1000 * float(np.quantile(diag["planner_s"], .95)))
        out = Path(os.environ.get("PLAN_OUT", "."))
        out.mkdir(parents=True, exist_ok=True)
        diag.pop("planner_s")
        (out / f"{name}_{arm}.json").write_text(json.dumps(dict(scene=name, arm=arm, **diag), indent=1))
        print(f"FINISHED {name} {arm} bits={diag['bits']} ms={diag['planner_ms_mean']:.0f} ties={diag['ties']}",
              flush=True)
    return si, results


if __name__ == "__main__":
    C2.scene_job = scene_job
    C2.main()
