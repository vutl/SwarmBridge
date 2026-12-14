"""A5 data (PAIR5): decision-grouped SEND/SKIP counterfactuals with causal features, train scenes only.

Pre-registration: reports/phases/2026-12-15_cisdm/a5-prereg.md (sections 2-3). GT is read only for evaluation rows and
message labels (never for features).

For every decision (receiver r, frame f) of a logged trajectory of a source arm (planning3 actions json):
  candidates = SKIP, the executed message, the planner-v3 shortlist (A2: greedy, objective sn7, receiver A5_RX; top
  SHORT = 4), and NRAND = 2 further uniformly random sendable messages (stream (seed, f, r, 4242)).
Each candidate replaces only the action at f; all other logged actions, delays and memory rules are unchanged, and the
receiver (planning3 receiver A5_RX, default Rc0.1) is simulated to the scene end, exactly as planning3.run does.
Stored per candidate: per frame f2 >= f an array of the receiver's output estimates (score, matched GT index, group,
error, distance to the nearest GT) [GT: evaluation only], the message's lifetime trace (in table and not superseded,
age, error to its labelled object, nearest-GT distance), bits, and decision-time features in three access classes:
  S  sender-local causal (track state, sender ledger from its own sends and ACKs, frames remaining),
  C  centralized per-receiver scheduler level (receiver table and fused set, in-flight packets) = q3u / planner level,
  G  planner-derived (A2 greedy delta cost; used only in the declared S+C+G variant).
Outputs (pickle.gz per scene) go to A5_OUT (outside git).
"""
import collections
import gzip
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import coverage2 as C2  # noqa: E402
import planning as P1  # noqa: E402
import planning2 as P2  # noqa: E402
import planning3 as P3  # noqa: E402

C = C2.C
NF = C.NF
OUT = Path(os.environ.get("A5_OUT", "/home/uservutl/work/swarmwm/a5/pair5"))
SRC = os.environ.get("A5_SRC", "")
ARM = os.environ.get("A5_ARM", "greedy-objt-L0-Rc0.1-Osn7")
RX_CODE = os.environ.get("A5_RX", "c0.1")
NRAND = int(os.environ.get("A5_NRAND", "2"))
RX = P3.parse_rx(RX_CODE)
OBJ = P3.parse_obj("sn7")
NO_ACK = 6.0                       # ack age when nothing was acknowledged (> MEM_S)
NEVER = 99.0                       # frames since last send when never sent

FEAT_S = ["r_exist", "bits", "hits", "nh", "det_now", "since_det", "speed", "std0", "since_sent", "last_acked",
          "ack_age", "n_sent4_sender", "n_sent4_key", "frames_rem"]
FEAT_C = ["held", "held_age", "held_std", "held_u", "log_d2min", "eumin", "near_u", "near_score", "near_own", "n2",
          "n4", "infl_key", "infl_near", "u0", "s_rx"]
FEAT_G = ["g_dcost"]
FEATS = FEAT_S + FEAT_C + FEAT_G
SRC_FLAGS = ("skip", "exec", "short", "rand")


def growth(dt):
    return 1.5 ** 2 * dt ** 4 / 4 + (0.5 * dt) ** 2


# ----------------------------------------------------------------------------- simulator (= planning3.run, one rx)
class Sim:
    """receiver r of one scene: caches the action-independent own sets and GT rows."""

    def __init__(self, scene, gt, bad, groups, r, seed):
        self.s, self.r, self.seed = scene, r, seed
        self.own = [P3.own_set(scene, r, f, RX) for f in range(NF)]
        self.xy, self.grp = [], []
        for f in range(NF):
            ids, xy = gt[f]
            keep = np.array([int(g) not in bad for g in ids], bool)
            self.xy.append(np.asarray(xy, float)[keep].reshape(-1, 2))
            self.grp.append(np.asarray(groups[(r, f)], int))

    def step(self, f, table, pending, action):
        """one frame; action = (sender, tid) or None. Same order as planning3.run."""
        s = self.s
        if action is not None:
            sender, tid = action
            p, v, var = s.objt_msg(sender, tid, f)
            pkt, bits = P1.decoded_packet(sender, tid, p, v, var, s.T[f])
            pending = pending + [(f + P2.delay_actual(self.seed, f, sender, self.r), f, pkt)]
        q = [(due, pkt) for due, sent, pkt in pending]
        table, _ = P3.arrive(table, q, f)
        pending = [x for x in pending if x[0] > f]
        fused = P3.fuse(self.own[f], P3.received(table, s.T[f], RX))
        return table, pending, fused

    def evaluate(self, est, f):
        """(n, 5) float32: score, matched GT index (-1), group (0 if unmatched), error (nan), nearest-GT distance.
        Matching = planning3.greedy_eval (score order, stable, 2 m)."""
        n = len(est)
        out = np.zeros((n, 5), np.float32)
        if n == 0:
            return out
        xy = self.xy[f]
        E = np.array([e[0] for e in est])
        sc = np.array([P3.score(e, RX) for e in est])
        D = np.linalg.norm(E[:, None] - xy[None], axis=2) if len(xy) else np.zeros((n, 0))
        out[:, 0] = sc
        out[:, 1] = -1
        out[:, 3] = np.nan
        out[:, 4] = D.min(1) if len(xy) else 99.0
        free = np.ones(len(xy), bool)
        for k in np.argsort(-sc, kind="stable"):
            if len(xy):
                d = np.where(free, D[k], np.inf)
                g = int(np.argmin(d))
                if d[g] <= 2.0:
                    free[g] = False
                    out[k, 1], out[k, 2], out[k, 3] = g, self.grp[f][g], d[g]
        return out

    def trace(self, table, key, ts, f, gxy):
        e = table.get(key)
        if e is None or abs(e[3] - ts) > 1e-9:
            return (0.0, np.nan, np.nan, np.nan)
        p, v = e[0], e[1]
        dt = float(self.s.T[f] - e[3])
        if dt > C2.MEM_S:
            return (0.0, dt, np.nan, np.nan)
        xp = p + v * dt
        err = float(np.linalg.norm(xp - gxy)) if gxy is not None else np.inf
        xy = self.xy[f]
        near = float(np.linalg.norm(xy - xp, axis=1).min()) if len(xy) else np.inf
        return (1.0, dt, err, near)


# ----------------------------------------------------------------------------- features (causal at decision time)
def ledger_feats(s, f, sent_log, key):
    """sender ledger of (sender -> r): sent_log = [(sent_f, sender, tid, due, ts)] of executed sends before f.
    ACK of a packet known at due + 1 (receiver acknowledges at arrival, sender learns one frame later)."""
    sender = key[0]
    mine = [x for x in sent_log if (x[1], x[2]) == key]
    since = float(f - max(x[0] for x in mine)) if mine else NEVER
    last_acked = float(mine[-1][3] + 1 <= f) if mine else 0.0
    acked = [x[4] for x in mine if x[3] + 1 <= f]
    ack_age = float(s.T[f] - max(acked)) if acked else NO_ACK
    n_s = float(sum(1 for x in sent_log if x[1] == sender and x[0] >= f - 4))
    n_k = float(sum(1 for x in mine if x[0] >= f - 4))
    return since, last_acked, min(ack_age, NO_ACK), n_s, n_k


def features(sim, f, table, inflight, cands, sent_log, gd):
    """feature matrix (len(cands), len(FEATS)); cands = list of planner messages m = (pkt, bits, r)."""
    s, r = sim.s, sim.r
    q = [(sent + 2, pkt) for sent, pkt in inflight]
    projected, _ = P3.arrive(table, q, f + P3.TAIL)
    own = sim.own[f]
    base = P3.fuse(own, P3.received(projected, s.T[f], RX))
    B = np.array([e[0] for e in base]).reshape(-1, 2)
    Bv = np.array([e[1] for e in base]).reshape(-1, 2)
    Bu = np.array([e[2] for e in base])
    Bs = np.array([P3.score(e, RX) for e in base])
    n_own = len(own)
    rows = []
    for m in cands:
        pkt, bits, rex = m
        sender, tid, p, v, var = pkt[0], pkt[1], pkt[2], pkt[3], pkt[4]
        key = (sender, tid)
        sn = s.live(sender, f)[tid]
        det_now = float(sn["tr"].hist[sn["nh"] - 1][3] == 1)
        lk = s.lastdet[sender][f].get(tid)
        since_det = float(s.T[f] - s.T[lk[2]]) if lk is not None else 9.9
        speed = float(np.linalg.norm(v))
        std0 = float(np.sqrt(np.sum(var)))
        since, last_acked, ack_age, n_s, n_k = ledger_feats(s, f, sent_log, key)
        e = table.get(key)
        if e is not None and 0 <= s.T[f] - e[3] <= C2.MEM_S:
            age = float(s.T[f] - e[3])
            held, h_std = 1.0, float(np.sqrt(np.sum(e[2] + growth(age))))
            h_u = P3.validity("rx", age, float(np.linalg.norm(e[1])), float(np.sqrt(np.sum(e[2]))))
        else:
            held, age, h_std, h_u = 0.0, NO_ACK, 0.0, 0.0
        if len(B):
            d2 = ((p - B) ** 2 / (var + Bv + 1e-6)).sum(1)
            eu = np.linalg.norm(B - p, axis=1)
            k = int(np.argmin(d2))
            d2min, eumin, nu, nsc, nown = float(d2[k]), float(eu.min()), float(Bu[k]), float(Bs[k]), float(k < n_own)
            n2, n4 = float((eu <= 2).sum()), float((eu <= 4).sum())
        else:
            d2min, eumin, nu, nsc, nown, n2, n4 = 1e6, 99.0, 0.0, 0.0, 0.0, 0.0, 0.0
        infl_key = float(sum(1 for _, pk in inflight if (pk[0], pk[1]) == key))
        infl_near = float(sum(1 for _, pk in inflight if np.linalg.norm(pk[2] - p) < 2))
        u0 = P3.validity("rx", 0.0, speed, std0)
        s_rx = P3.score((p, var, u0), RX)
        rows.append([rex, bits, sn["hits"], sn["nh"], det_now, since_det, speed, std0, since, last_acked, ack_age, n_s,
                     n_k, NF - 1 - f,
                     held, age, h_std, h_u, np.log1p(min(d2min, 1e6)), min(eumin, 99.0), nu, nsc, nown, n2, n4,
                     infl_key, infl_near, u0, s_rx, gd.get(key, np.nan)])
    return np.asarray(rows, np.float32).reshape(-1, len(FEATS))


# ----------------------------------------------------------------------------- PAIR5
def pair5_scene(scene, gt, bad, groups, seed, actions):
    """actions: list [r, f, sender, tid] of the source arm."""
    gpos = {}
    for f in range(NF):
        ids, xy = gt[f]
        for g, x in zip(ids, xy):
            if int(g) not in bad:
                gpos[(f, int(g))] = np.asarray(x, float)
    act = collections.defaultdict(dict)
    for r, f, snd, tid in actions:
        act[int(r)][int(f)] = (int(snd), int(tid))
    base, decisions, n_gt, base_gospa = {}, [], {}, []
    for r in range(5):
        sim = Sim(scene, gt, bad, groups, r, seed)
        table, pending, snaps, sent_log = {}, [], [], []
        for f in range(NF):
            snaps.append((dict(table), list(pending), list(sent_log)))
            a = act[r].get(f)
            if a is not None:
                p_, v_, var_ = scene.objt_msg(a[0], a[1], f)
                pk, _ = P1.decoded_packet(a[0], a[1], p_, v_, var_, scene.T[f])
                sent_log.append((f, a[0], a[1], f + P2.delay_actual(seed, f, a[0], r), pk[5]))
            table, pending, fused = sim.step(f, table, pending, a)
            base[(r, f)] = sim.evaluate(fused, f)
            xy_, g_ = sim.xy[f], sim.grp[f]
            base_gospa.append(P2.gospa_parts([(e[0], e[1]) for e in fused], xy_[g_ <= 4], xy_))
            n_gt[(r, f)] = np.bincount(sim.grp[f], minlength=6)[1:6].astype(np.int32)
        for f in range(NF):
            t0 = time.perf_counter()
            table0, pending0, log0 = snaps[f]
            inflight = [(sent, pkt) for due, sent, pkt in pending0]
            fc = P3.Forecast(scene, f, 1, "objt", r, RX)
            byid = {(m[0][0], m[0][1]): m for m in fc.cands[0]}
            pl = P3.Planner(fc, table0, inflight, seed, 0.0, RX, OBJ, "thr")
            short = [(m[0][0], m[0][1]) for _, m in pl.shortlist(0, pl.root)]
            executed = act[r].get(f)
            keys, flags = [None], [{"skip"}]
            for k_, fl in [(executed, "exec")] + [(k, "short") for k in short]:
                if k_ is None:
                    continue
                if k_ in keys:
                    flags[keys.index(k_)].add(fl)
                else:
                    keys.append(k_)
                    flags.append({fl})
            rest = sorted(k for k in byid if k not in keys)
            g = np.random.default_rng((int(seed), int(f), int(r), 4242))
            for i in g.permutation(len(rest))[:NRAND]:
                keys.append(rest[int(i)])
                flags.append({"rand"})
            msgs = [byid.get(k) for k in keys[1:]]
            c0 = pl.skip_cost(pl.root, None)
            gd = {k: pl.skip_cost(pl.root, m) - c0 for k, m in zip(keys[1:], msgs) if m is not None}
            ok = [m is not None for m in msgs]
            X = np.full((len(keys), len(FEATS)), np.nan, np.float32)
            if any(ok):
                X[1:][np.array(ok)] = features(sim, f, table0, inflight, [m for m in msgs if m is not None], log0, gd)
            evals, traces, gids, bits = [], [], [], []
            for c, m in zip(keys, [None] + msgs):
                table, pending = dict(table0), list(pending0)
                ev, tr = [], []
                gid, ts, gxy = -1, None, None
                if c is not None:
                    sn = scene.live(c[0], f).get(c[1])
                    gl = sn.get("gt", -1) if sn is not None else -1
                    gid = int(gl) if gl is not None and int(gl) >= 0 and int(gl) not in bad else -1
                    p_, v_, var_ = scene.objt_msg(c[0], c[1], f)
                    pk, nb = P1.decoded_packet(c[0], c[1], p_, v_, var_, scene.T[f])
                    ts = pk[5]
                    bits.append(nb)
                else:
                    bits.append(0)
                for f2 in range(f, NF):
                    a = c if f2 == f else act[r].get(f2)
                    table, pending, fused = sim.step(f2, table, pending, a)
                    ev.append(sim.evaluate(fused, f2))
                    if c is not None:
                        tr.append(sim.trace(table, c, ts, f2, gpos.get((f2, gid)) if gid >= 0 else None))
                evals.append(ev)
                traces.append(np.asarray(tr, np.float32).reshape(-1, 4))
                gids.append(gid)
            decisions.append(dict(r=r, f=f, executed=executed, keys=keys, flags=[sorted(x) for x in flags],
                                  bits=np.asarray(bits, np.int32), X=X, evals=evals, traces=traces, gids=gids,
                                  wall=time.perf_counter() - t0))
    return base, decisions, n_gt, base_gospa


def check_scene(scene, gt, bad, groups, seed, actions, out, src_json):
    """A5_CHECK: (1) the replayed logged trajectory reproduces planning3.run (its gospa_reach), (2) the executed
    candidate reproduces the logged trajectory from f on, (3) a SKIP candidate at a decision without a send reproduces
    it too, (4) causality: features at f <= 9 are unchanged when every action after frame 9 is removed."""
    base, decisions, _, bg = out
    ref = src_json["gospa_reach"]
    assert len(ref) == len(bg), (len(ref), len(bg))
    for a, b in zip(ref, bg):
        assert np.allclose(np.asarray(a, float), np.asarray(b, float)), (a, b)
    n_exec = n_skip = 0
    for d in decisions:
        for c, ev in zip(d["keys"], d["evals"]):
            if c == d["executed"]:
                for k, e in enumerate(ev):
                    assert np.array_equal(np.nan_to_num(e), np.nan_to_num(base[(d["r"], d["f"] + k)]))
                if c is None:
                    n_skip += 1
                else:
                    n_exec += 1
    cut = [a for a in actions if int(a[1]) <= 9]
    _, dec2, _, _ = pair5_scene(scene, gt, bad, groups, seed, cut)
    by = {(d["r"], d["f"]): d for d in dec2}
    n_x = 0
    for d in decisions:
        if d["f"] <= 9:
            d2 = by[(d["r"], d["f"])]
            assert d["keys"] == d2["keys"]
            assert np.array_equal(np.nan_to_num(d["X"]), np.nan_to_num(d2["X"]))
            n_x += 1
    print(f"CHECK OK gospa={len(bg)} exec={n_exec} skip-as-logged={n_skip} causal-decisions={n_x}", flush=True)


# ----------------------------------------------------------------------------- job
def scene_job(args):
    name, T, dets, gt, bad, arms, model, norm, si = args
    import json
    import torch
    torch.set_num_threads(1)
    net = C.W.make("objt", len(norm[0]))
    net.load_state_dict(torch.load(model, map_location="cpu"))
    net.eval()
    scene = C.Scene(name, T, dets, gt, net, norm, 1.5, 0.8)
    groups, _ = C.scene_groups(scene, gt, bad)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    actions = json.load(open(Path(SRC) / f"{name}_{ARM}.json"))["actions"]
    src = json.load(open(Path(SRC) / f"{name}_{ARM}.json"))
    out = pair5_scene(scene, gt, bad, groups, si, actions)
    if os.environ.get("A5_CHECK"):
        check_scene(scene, gt, bad, groups, si, actions, out, src)
    base, decisions, n_gt, base_gospa = out
    pickle.dump(dict(scene=name, si=si, off=int(os.environ.get("COV2_SCENE_OFFSET", "-1")), arm=ARM, rx=RX_CODE, feats=FEATS, n_s=len(FEAT_S), n_c=len(FEAT_C),
                     base=base, decisions=decisions, n_gt=n_gt, base_gospa=base_gospa), gzip.open(OUT / f"pair5_{ARM}_{name}.pkl.gz", "wb"))
    print(f"FINISHED {name} PAIR5 {ARM} cands={sum(len(d['keys']) for d in decisions)} {time.time() - t0:.0f}s",
          flush=True)
    recs, counts = [], collections.Counter()      # own-view results so coverage2.main can summarise
    for r in range(5):
        for f in range(NF):
            ids, xy = gt[f]
            keep = np.array([int(g) not in bad for g in ids], bool)
            grp = groups[(r, f)]
            counts.update(map(int, grp))
            for score, k, err in C2.greedy_eval(C2.own_set(scene, r, f, "OBJT"), xy[keep]):
                recs.append((score, int(k >= 0), int(grp[k]) if k >= 0 else 0, err))
    results = {arms[0]: dict(recs=np.asarray(recs).reshape(-1, 4), n_gt=dict(counts), bits=0,
                             rx_time=5 * (T[-1] - T[0]), frames=5 * NF, n_pkts=0, id_collisions=0,
                             disc=np.empty((0, 2)), reacq=np.empty((0, 2)))}
    return si, results


if __name__ == "__main__":
    C2.scene_job = scene_job
    C2.main()
