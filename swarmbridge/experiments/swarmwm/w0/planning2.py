"""ISWM planner v2: information-state planning for receiver-aware message selection (after review of 290c75e8).

Changes against planning.py (v1, kept for reproducibility):
 1. Causal in-flight belief. The simulator keeps the realised arrival frame of every sent packet; the planner only
    sees (sent frame, packet) and samples the remaining delay per scenario conditional on non-arrival so far.
 2. Expected set risk. GOSPA-style (p=1, c=4 m, alpha=2) one-to-one matching between the receiver's fused estimates
    and causal target clusters, each with an existence probability r (track-intrinsic LR, exist_lr.json, fit on
    out-of-fold train logs). Missed objects cost r*c/2, unmatched or duplicate estimates c/2, an estimate matched to
    a target costs r*min(d + 0.25 sigma, c) + (1 - r)*c/2, so delivering likely-false tracks is penalised.
 3. Aligned components. The step-0 message content is the exact execution content (OBJ-T update) for every
    planner; the physical model (cv / objt / privileged future) changes only the predicted targets, the receiver's
    own predicted set and the content of later messages. The receiver memory model is the same CV extrapolation
    and CI fusion as the simulator.
 4. Search without premature pruning. Modes: greedy (one decision + 2-frame delivery tail), roll (each first action
    followed by a base policy for the remaining decisions, then the tail; cost-improvement over the base policy
    under the model), ex (exhaustive over per-step shortlists, small instances), beam (width W, neutral ties).
    Ties are broken by candidate priority; SKIP has the lowest priority.
 5. Rate knob. Cost = integral of risk + lambda * bits, so lambda traces actual-rate curves. Baselines under the
    same uplink: q3u (largest Mahalanobis discrepancy to the receiver's projected set, threshold T), q3uc (same with
    existence r >= 0.5).
 6. Every UAV is a receiver in turn (independent uplink budget of one update per frame per receiver).

Arms: O-OBJT | greedy-<kind>-L<lam> | roll-<kind>-H<h>-L<lam> | ex-<kind>-H<h>-L<lam> | beam-<kind>-H<h>-W<w>-L<lam>
      | q3u-T<thr> | q3uc-T<thr>.   kind in cv, objt, future_obs, future_both.
GT is read only by scene_job for evaluation.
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

C = C2.C
GOSPA_C = 4.0
SHORT = int(os.environ.get("PLAN_SHORT", "4"))      # shortlist size per decision step
K_SCEN = int(os.environ.get("PLAN_SCEN", "6"))      # delivery scenarios (common random numbers across actions)
TAIL = 2
EXIST = json.load(open(os.environ.get("PLAN_EXIST", str(Path(__file__).resolve().parents[4] /
                                                         "runs/swarmwm/planning/exist_lr.json"))))
_STATS = collections.Counter()


# ----------------------------------------------------------------------------- delivery model
def delay_actual(seed, frame, sender, receiver):
    return int(np.random.default_rng((seed, frame, sender, receiver, 913)).integers(0, 3))


def delay_scen(seed, frame, sender, receiver, s, at_least=0):
    """planner sample of a packet's delay; for in-flight packets conditional on delay >= at_least."""
    lo = min(max(at_least, 0), 2)
    return int(np.random.default_rng((seed, frame, sender, receiver, 5000 + s)).integers(lo, 3))


def arrive(table, pending, frame):
    """pending entries (due, packet); same OOSM rule as v1 (newest timestamp wins)."""
    return P1.arrive(table, pending, frame)


# ----------------------------------------------------------------------------- existence
def exist_prob(sn, var):
    h = sn["tr"].hist[:sn["nh"]]
    det = [k for k, e in enumerate(h) if e[3] == 1]
    lastdet = [e for e in h if e[3] == 1]
    P = sn["P"]
    x = np.array([math.log1p(sn["hits"]), math.log1p(sn["nh"]), sn["nh"] - 1 - (max(det) if det else 0),
                  lastdet[-1][4] if lastdet else 0.0, math.log(float(np.mean(var)) + 1e-6),
                  math.log(P[0, 0] + P[1, 1] + 1e-6), float(np.linalg.norm(sn["m"][2:4]))])
    z = float(((x - np.array(EXIST["mu"])) / np.array(EXIST["sd"])) @ np.array(EXIST["coef"]) + EXIST["intercept"])
    return 1.0 / (1.0 + math.exp(-z))


# ----------------------------------------------------------------------------- risk
def cluster(items):
    """greedy association clusters of (pos, var, r): returns list of (pos, var, r_cluster)."""
    order = sorted(range(len(items)), key=lambda k: float(np.sum(items[k][1])))
    cl = []                                            # [pos, var, prod(1 - r)]
    for k in order:
        p, v, r = items[k]
        best, bd = None, None
        for c_ in cl:
            d2 = float(((p - c_[0]) ** 2 / (v + c_[1] + 2 * C2.REG_VAR)).sum())
            if d2 < C2.CHI2_99 and np.linalg.norm(p - c_[0]) <= 4.0 and (bd is None or d2 < bd):
                best, bd = c_, d2
        if best is None:
            cl.append([p, v, 1.0 - r])
        else:
            best[2] *= (1.0 - r)
    return [(c_[0], c_[1], 1.0 - c_[2]) for c_ in cl]


def gospa_parts(estimates, xy, xy_all=None):
    """standard GOSPA (p=1, c, alpha=2) of point estimates vs GT points xy:
    (n_gt, missed, false, loc_sum, false_near). false_near = unmatched estimates within c of any GT in xy_all
    (duplicates / displaced estimates of real objects); the rest are far from every object. Diagnostic only."""
    m, n = len(estimates), len(xy)
    xy_all = np.asarray(xy if xy_all is None else xy_all).reshape(-1, 2)
    ep = np.array([p for p, _ in estimates]).reshape(-1, 2)
    matched = np.zeros(m, bool)
    loc = 0.0
    if m and n:
        d = np.minimum(np.linalg.norm(np.asarray(xy)[:, None] - ep[None], axis=-1), GOSPA_C)
        ri, ci = linear_sum_assignment(d)
        ok = d[ri, ci] < GOSPA_C
        matched[ci[ok]] = True
        loc = float(d[ri, ci][ok].sum())
    k = int(matched.sum())
    near = 0
    if m - k and len(xy_all):
        dn = np.linalg.norm(ep[~matched][:, None] - xy_all[None], axis=-1).min(1)
        near = int((dn < GOSPA_C).sum())
    return n, n - k, m - k, loc, near


def risk(estimates, targets):
    """expected GOSPA-style set risk per target (normalised by c/2 * n_targets)."""
    n = len(targets)
    if n == 0:
        return 0.0
    m = len(estimates)
    tr = np.array([r for _, _, r in targets])
    u = tr * GOSPA_C / 2                               # missed target
    total = u.sum() + m * GOSPA_C / 2                  # all estimates unmatched
    if m:
        tp = np.array([p for p, _, _ in targets])
        ep = np.array([p for p, _ in estimates])
        es = np.sqrt(np.array([v for _, v in estimates]).sum(1))
        d = np.minimum(np.linalg.norm(tp[:, None] - ep[None], axis=-1) + 0.25 * es[None], GOSPA_C)
        A = tr[:, None] * d + (1 - tr[:, None]) * GOSPA_C / 2
        gain = np.maximum(u[:, None] + GOSPA_C / 2 - A, 0.0)
        ri, ci = linear_sum_assignment(-gain)
        total -= gain[ri, ci].sum()
    return float(total / (GOSPA_C / 2 * n))


# ----------------------------------------------------------------------------- forecast
class Forecast:
    def __init__(self, scene, frame, horizon, kind, receiver):
        self.scene, self.frame, self.kind, self.rx = scene, frame, kind, receiver
        self.decisions = max(1, min(horizon, C.NF - frame))
        self.steps = min(self.decisions + TAIL, C.NF - frame)
        fut = kind.startswith("future")
        interval = float(np.median(np.diff(scene.T[:frame + 1]))) if frame else 0.5
        self.times = (np.asarray(scene.T[frame:frame + self.steps], float).copy() if fut
                      else scene.T[frame] + interval * np.arange(self.steps))
        self.exist = {}
        self.own, self.targets, self.cands = [], [], []
        for k in range(self.steps):
            src = frame + k if fut else frame
            t = self.times[k]
            own = self.track_set(receiver, src, t, k)
            msgs = []
            if k < self.decisions:
                for j in range(5):
                    if j == receiver:
                        continue
                    for tid, sn in scene.live(j, src).items():
                        if sn["hits"] < 2:
                            continue
                        c = self.content(j, tid, src, t, k)
                        if c is None:
                            continue
                        p, v, var = c
                        pkt, bits = P1.decoded_packet(j, tid, p, v, var, t)
                        msgs.append((pkt, bits, self.r(j, tid, src)))
            # targets: everything the fleet causally tracks (receiver own + senders' tracks), with existence
            items = [(p, var, r) for p, var, r in own]
            for j in range(5):
                if j == receiver:
                    continue
                for tid, sn in scene.live(j, src).items():
                    if sn["hits"] < 2:
                        continue
                    c = self.content(j, tid, src, t, k, for_target=True)
                    if c is not None:
                        items.append((c[0], c[2], self.r(j, tid, src)))
            self.own.append([(p, var) for p, var, _ in own])
            self.targets.append(cluster(items))
            self.cands.append(msgs)

    def r(self, j, tid, src):
        key = (j, tid, src)
        if key not in self.exist:
            sn = self.scene.live(j, src)[tid]
            msg = self.scene.objt_msg(j, tid, src)
            var = msg[2] if msg is not None else np.array([sn["P"][0, 0], sn["P"][1, 1]])
            self.exist[key] = exist_prob(sn, var)
        return self.exist[key]

    def content(self, j, tid, src, t, k, for_target=False):
        """message / target content of track (j, tid) at decision step k, predicted to time t.
        Step 0 and privileged-future kinds use the exact OBJ-T content at the source frame (= execution content);
        later steps of causal kinds use the physical model's prediction from the current state."""
        s = self.scene
        if k == 0 or self.kind.startswith("future"):
            msg = s.objt_msg(j, tid, src)
            if msg is None:
                return None
            p, v, var = msg
            dt = float(t - s.T[src])
            return (p + v * dt, v, var + (0.5 * dt) ** 2) if dt > 1e-9 else msg
        return P1.Forecast.predict_track(self, j, tid, src, t, "cv" if self.kind == "cv" else "objt")

    def track_set(self, i, src, t, k):
        """receiver i's own estimates at step k with existence r (nearest live snapshot within 2 m, else mean r)."""
        s = self.scene
        live = {tid: sn for tid, sn in s.live(i, src).items() if sn["hits"] >= 2}
        lp = np.array([sn["m"][:2] for sn in live.values()]).reshape(-1, 2)
        lr = np.array([self.r(i, tid, src) for tid in live])
        rbar = float(lr.mean()) if len(lr) else 0.8
        if self.kind.startswith("future") or k == 0:
            out = []
            for p, var in C2.own_set(s, i, src, "OBJT"):
                if len(lp):
                    dd = np.linalg.norm(lp - p, axis=1)
                    r = float(lr[np.argmin(dd)]) if dd.min() <= 2.0 else rbar
                else:
                    r = rbar
                out.append((p, var, r))
            return out
        out = []
        for tid, key in s.lastdet[i][src].items():
            if s.kfstate[key][2] < 2:
                continue
            msg = P1.Forecast.predict_track(self, i, tid, src, t, "cv" if self.kind == "cv" else "objt")
            if msg is not None:
                out.append((msg[0], msg[2], self.r(i, tid, src) if tid in live else rbar))
        return out


# ----------------------------------------------------------------------------- planning
class Planner:
    def __init__(self, fc, table, inflight, seed, lam, base_thr=9.21):
        """inflight: list of (sent_frame, packet) known to the scheduler (realised arrival NOT included)."""
        self.fc, self.seed, self.lam, self.base_thr = fc, seed, lam, base_thr
        # future_both (privileged diagnostic only): the planner is given the realised delivery delays
        self.priv_delay = fc.kind == "future_both"
        f = fc.frame
        self.root = []
        for s in range(K_SCEN):
            q = []
            for sent, pkt in inflight:
                d = self.delay(sent, pkt[0], s, at_least=f - sent)
                q.append((sent + d, pkt))
            self.root.append((dict(table), q))
        self.evals = 0

    def delay(self, frame, sender, s, at_least=0):
        if self.priv_delay:
            return delay_actual(self.seed, frame, sender, self.fc.rx)
        return delay_scen(self.seed, frame, sender, self.fc.rx, s, at_least)

    def priority(self, k, states, msg):
        tab, q = states[0]
        projected, _ = arrive(tab, q + [], self.fc.frame + k + TAIL)       # include everything in flight
        base = P1.fuse(self.fc.own[k], projected, self.fc.times[k])
        p, var = msg[0][2], msg[0][4]
        if not base:
            return 1e3 * msg[2]
        d2 = min(float(((p - x) ** 2 / (var + xv + 1e-6)).sum()) for x, xv in base)
        return msg[2] * math.log1p(min(d2, 1e4))

    def shortlist(self, k, states):
        if k >= self.fc.decisions or not self.fc.cands[k]:
            return []
        sc = [(self.priority(k, states, m), m) for m in self.fc.cands[k]]
        sc.sort(key=lambda x: (-x[0], x[1][0][0], x[1][0][1]))
        return sc[:SHORT]

    def step(self, k, states, action):
        """apply action at decision step k in every scenario; return new states and expected risk * dt."""
        f = self.fc.frame + k
        t = self.fc.times[k]
        new, costs = [], []
        for s, (tab, q) in enumerate(states):
            q = list(q)
            if action is not None:
                pkt = action[0]
                q.append((f + self.delay(f, pkt[0], s), pkt))
            tab, q = arrive(tab, q, f)
            new.append((tab, q))
            costs.append(risk(P1.fuse(self.fc.own[k], tab, t), self.fc.targets[k]))
            self.evals += 1
        dt = (self.fc.times[k + 1] - t) if k + 1 < self.fc.steps else (
            self.fc.times[1] - self.fc.times[0] if self.fc.steps > 1 else 0.5)
        bits = action[1] if action is not None else 0
        return new, float(np.mean(costs)) * dt + self.lam * bits

    def base_action(self, k, states):
        sl = self.shortlist(k, states)
        if sl and sl[0][0] > sl[0][1][2] * math.log1p(self.base_thr):
            return sl[0][1]
        return None

    def rollout_cost(self, states, first, k0=0):
        states, cost = self.step(k0, states, first)
        for k in range(k0 + 1, self.fc.steps):
            a = self.base_action(k, states) if k < self.fc.decisions else None
            states, c = self.step(k, states, a)
            cost += c
        return cost

    def choose(self, mode, width=2):
        root = self.root
        opts = [(p, m) for p, m in self.shortlist(0, root)] + [(-1.0, None)]      # SKIP has the lowest priority
        if mode == "greedy":
            fc_dec = self.fc.decisions
            self.fc.decisions = 1
            res = [(self.rollout_cost(root, m), -p, i, m) for i, (p, m) in enumerate(opts)]
            self.fc.decisions = fc_dec
        elif mode == "roll":
            res = [(self.rollout_cost(root, m), -p, i, m) for i, (p, m) in enumerate(opts)]
        elif mode == "ex":
            # exhaustive over per-step shortlists computed from the root state (fixed candidate sets)
            lists = [opts] + [[(p, m) for p, m in self.shortlist(k, root)] + [(-1.0, None)]
                              for k in range(1, self.fc.decisions)]
            best = {}
            for seq in itertools.product(*[range(len(L)) for L in lists]):
                st, cost = root, 0.0
                for k in range(self.fc.steps):
                    a = lists[k][seq[k]][1] if k < len(lists) else None
                    st, c = self.step(k, st, a)
                    cost += c
                i0 = seq[0]
                if i0 not in best or cost < best[i0]:
                    best[i0] = cost
            res = [(best[i], -opts[i][0], i, opts[i][1]) for i in best]
            if os.environ.get("PLAN_COMPARE"):         # agreement of rollout and greedy with exhaustive, same state
                key = lambda a: None if a is None else (a[0][0], a[0][1])
                ex_a = sorted(res, key=lambda x: (x[0], x[1], x[2]))[0][3]
                for other in ("roll", "greedy"):
                    _STATS[f"agree_{other}"] += int(key(self.choose(other)) == key(ex_a))
                    _STATS["decisions"] -= 1
                _STATS["compared"] += 1
        elif mode == "beam":
            beam = [(0.0, root, None, 0.0)]
            for k in range(self.fc.steps):
                nodes = []
                for acc, st, first, fp in beam:
                    cand = [(p, m) for p, m in self.shortlist(k, st)] + [(-1.0, None)] if k < self.fc.decisions else [(-1.0, None)]
                    for p, m in cand:
                        st2, c = self.step(k, st, m)
                        nodes.append((acc + c, st2, m if k == 0 else first, p if k == 0 else fp))
                nodes.sort(key=lambda x: (x[0], -x[3]))
                beam = nodes[:width]
            res = [(beam[0][0], 0, 0, beam[0][2])]
        else:
            raise ValueError(mode)
        res.sort(key=lambda x: (x[0], x[1], x[2]))
        if len(res) > 1 and abs(res[0][0] - res[1][0]) < 1e-12:
            _STATS["ties"] += 1
        _STATS["decisions"] += 1
        return res[0][3]


def q3u(fc, table, inflight, thr, use_c):
    """same-uplink causal baseline: largest Mahalanobis discrepancy to the receiver's projected set."""
    q = [(sent + 2, pkt) for sent, pkt in inflight]                       # projected: everything sent arrives
    projected, _ = arrive(table, q, fc.frame + TAIL)
    base = P1.fuse(fc.own[0], projected, fc.times[0])
    best, bd = None, thr
    for m in fc.cands[0]:
        if use_c and m[2] < 0.5:
            continue
        p, var = m[0][2], m[0][4]
        d2 = min((float(((p - x) ** 2 / (var + xv + 1e-6)).sum()) for x, xv in base), default=1e6)
        if d2 > bd:
            best, bd = m, d2
    return best


def parse(arm):
    p = arm.split("-")
    cfg = dict(mode=p[0], kind="objt", h=1, lam=0.0, w=2, thr=9.21)
    for x in p[1:]:
        if x in ("cv", "objt", "future_obs", "future_both"):
            cfg["kind"] = x
        elif x.startswith("H"):
            cfg["h"] = int(x[1:])
        elif x.startswith("L"):
            cfg["lam"] = float(x[1:])
        elif x.startswith("W"):
            cfg["w"] = int(x[1:])
        elif x.startswith("T"):
            cfg["thr"] = float(x[1:])
    return cfg


def run(scene, arm, seed):
    cfg = parse(arm)
    frames, diag = [], dict(bits=0, actions=[], planner_s=[], evals=0)
    for rx in range(5):
        table, pending = {}, []                              # pending: (due, sent, packet), due is simulator-only
        for f in range(C.NF):
            t0 = time.perf_counter()
            inflight = [(sent, pkt) for due, sent, pkt in pending]
            fc = Forecast(scene, f, cfg["h"] if cfg["mode"] in ("roll", "ex", "beam") else 1,
                          cfg["kind"] if cfg["mode"] not in ("q3u", "q3uc") else "objt", rx)
            if cfg["mode"] in ("q3u", "q3uc"):
                a = q3u(fc, table, inflight, cfg["thr"], cfg["mode"] == "q3uc")
            else:
                pl = Planner(fc, table, inflight, seed, cfg["lam"])
                a = pl.choose(cfg["mode"], cfg["w"])
                diag["evals"] += pl.evals
            if a is not None:
                sender, tid = a[0][0], a[0][1]
                msg = scene.objt_msg(sender, tid, f)
                p, v, var = msg
                pkt, bits = P1.decoded_packet(sender, tid, p, v, var, scene.T[f])
                pending.append((f + delay_actual(seed, f, sender, rx), f, pkt))
                diag["bits"] += bits
                diag["actions"].append([rx, f, int(sender), int(tid)])
            q = [(due, pkt) for due, sent, pkt in pending]
            table, q = arrive(table, q, f)
            pending = [(due, sent, pkt) for due, sent, pkt in pending if due > f]
            own = C2.own_set(scene, rx, f, "OBJT")
            fused = P1.fuse(own, table, scene.T[f])
            frames.append((rx, f, fused))
            diag["planner_s"].append(time.perf_counter() - t0)
            # alignment diagnostic (not used by any policy): the planner's causal risk of the executed state
            diag.setdefault("rhat", []).append(risk(fused, fc.targets[0]))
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
        if arm == "O-OBJT":
            frames = [(rx, f, C2.own_set(scene, rx, f, "OBJT")) for rx in range(5) for f in range(C.NF)]
            diag = dict(bits=0, actions=[], planner_s=[0.0], evals=0,
                        rhat=[risk(est, Forecast(scene, f, 1, "objt", rx).targets[0]) for rx, f, est in frames])
        else:
            frames, diag = run(scene, arm, si)
        recs, counts = [], collections.Counter()
        rgt, parts = [], []
        for rx, f, est in frames:
            ids, xy = gt[f]
            keep = np.array([int(g) not in bad for g in ids], bool)
            # GT-scored GOSPA of the executed receiver set (diagnostic only; same formula, GT targets with r = 1)
            rgt.append(risk(est, [(x, None, 1.0) for x in xy[keep]]))
            grp = groups[(rx, f)]
            reach = np.asarray(grp) <= 4                    # GT the fleet has causally seen (G1-G4)
            parts.append(gospa_parts(est, xy[keep][reach], xy[keep]))
            counts.update(map(int, grp))
            for score, k, err in C2.greedy_eval(est, xy[keep]):
                recs.append((score, int(k >= 0), int(grp[k]) if k >= 0 else 0, err))
        results[arm] = dict(recs=np.asarray(recs).reshape(-1, 4), n_gt=dict(counts), bits=diag["bits"],
                            rx_time=5 * (T[-1] - T[0]), frames=5 * C.NF, n_pkts=len(diag["actions"]),
                            id_collisions=0, disc=np.empty((0, 2)), reacq=np.empty((0, 2)))
        diag["rgt"] = rgt
        diag["gospa_reach"] = parts                         # per frame: n_gt(G1-4), missed, false, loc_sum, false_near
        diag["frames_rx_f"] = [[int(rx), int(f)] for rx, f, _ in frames]
        diag.update(ties=_STATS["ties"], decisions=_STATS["decisions"], compared=_STATS["compared"],
                    agree_roll=_STATS["agree_roll"], agree_greedy=_STATS["agree_greedy"],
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
