"""ISWM planner v3 groundwork: message lifetime data (train scenes only; GT used for labels / scoring only).

Two modes (env LIFE_MODE):
 DRIFT  For every sendable message (sender track with hits >= 2 and an OBJ-T message) at every frame, the decoded
        content is dead-reckoned exactly as the receiver does (planning.fuse: p + v dt, var + growth(dt)) for every
        later frame within MEM_S, and compared with the GT position of the object the sender track is labelled with
        (track label from detection association, coverage.Scene). Rows -> npz. Used to fit validity / drift models on
        a scene set disjoint from the evaluation scenes.
 PAIR   Paired SEND / SKIP counterfactuals on logged trajectories of a source arm (planning2 actions json). For each
        receiver decision (rx, f): candidates = SKIP, the executed message, and the planner-v2 shortlist; each
        candidate replaces only the action at f (all other logged actions, delays and memory rules unchanged), and the
        receiver is simulated to the end of the scene. Stored per candidate: per-frame evaluation rows (score, tp,
        group, err) and GOSPA parts for frames >= f, the message's own lifetime trace, and the decision-time
        predictions of several planner objectives (cost(send) - cost(SKIP), computed causally before the action).
Outputs go to LIFE_OUT (outside git); scene_job also returns own-view results so coverage2.main can summarise.
"""
import collections
import gzip
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import coverage2 as C2  # noqa: E402
import planning as P1  # noqa: E402
import planning2 as P  # noqa: E402

C = C2.C
NF = C.NF
MODE = os.environ.get("LIFE_MODE", "DRIFT")
OUT = Path(os.environ.get("LIFE_OUT", "/home/uservutl/work/swarmwm/w0/lifetime"))
SRC = os.environ.get("LIFE_SRC", "")             # actions dir of the source arm
SRC_ARM = os.environ.get("LIFE_ARM", "greedy-objt-L0")
NCAND = int(os.environ.get("LIFE_NCAND", "4"))
LIFE_RX = os.environ.get("LIFE_RX", "")           # '' = v2 receiver (planning2); else a planning3 receiver code, e.g. c0.1
_RX3 = []


def rx3():
    """(planning3 module, receiver config) for LIFE_RX, loaded once."""
    if not _RX3:
        import planning3 as P3
        _RX3.extend([P3, dict(P3.parse_rx(LIFE_RX or "0"), need_u=True)])
    return _RX3


def growth(dt):
    return 1.5 ** 2 * dt ** 4 / 4 + (0.5 * dt) ** 2


def label(sn):
    g = sn.get("gt", -1) if sn is not None else -1
    return int(g) if g is not None and int(g) >= 0 else -1


def gt_lookup(gt, bad):
    """(frame, gid) -> xy for kept GT objects."""
    pos = {}
    for f in range(NF):
        ids, xy = gt[f]
        for g, x in zip(ids, xy):
            if int(g) not in bad:
                pos[(f, int(g))] = np.asarray(x, float)
    return pos


def kept_xy(gt, bad, f):
    ids, xy = gt[f]
    keep = np.array([int(g) not in bad for g in ids], bool)
    return xy[keep]


# ----------------------------------------------------------------------------- DRIFT
DRIFT_COLS = ["f", "f2", "sender", "tid", "gid", "age", "speed", "std0", "std_pred", "r", "hits", "nh", "det_now",
              "since_det", "err", "near_any", "sender_alive", "ex", "ey", "vx_pred", "vy_pred"]


def drift_rows(scene, gt, bad):
    T = scene.T
    pos = gt_lookup(gt, bad)
    allxy = [kept_xy(gt, bad, f) for f in range(NF)]
    rows = []
    for j in range(5):
        for f in range(NF):
            for tid, sn in scene.live(j, f).items():
                if sn["hits"] < 2:
                    continue
                msg = scene.objt_msg(j, tid, f)
                if msg is None:
                    continue
                p, v, var = msg
                pkt, bits = P1.decoded_packet(j, tid, p, v, var, T[f])
                _, _, pq, vq, varq, ts = pkt
                r = P.exist_prob(sn, var)
                gid = label(sn)
                if gid in bad:
                    continue
                det_now = int(sn["tr"].hist[sn["nh"] - 1][3] == 1)
                key = scene.lastdet[j][f].get(tid)
                since_det = float(T[f] - T[key[2]]) if key is not None else 9.9
                speed = float(np.linalg.norm(vq))
                for f2 in range(f, NF):
                    dt = float(T[f2] - ts)
                    if dt > C2.MEM_S:
                        break
                    xp = pq + vq * dt
                    vp = varq + growth(dt)
                    g2 = pos.get((f2, gid)) if gid >= 0 else None
                    err = float(np.linalg.norm(xp - g2)) if g2 is not None else np.inf
                    near = float(np.linalg.norm(allxy[f2] - xp, axis=1).min()) if len(allxy[f2]) else np.inf
                    alive = int(tid in scene.live(j, f2))       # diagnostic only; not receiver-observable
                    rows.append([f, f2, j, tid, gid, dt, speed, float(np.sqrt(varq.sum())), float(np.sqrt(vp.sum())),
                                 r, sn["hits"], sn["nh"], det_now, since_det, err, near, alive,
                                 float(xp[0] - g2[0]) if g2 is not None else np.nan,
                                 float(xp[1] - g2[1]) if g2 is not None else np.nan, vp[0], vp[1]])
    return np.asarray(rows, float).reshape(-1, len(DRIFT_COLS))


# ----------------------------------------------------------------------------- PAIR
def step_rx(scene, rx, seed, f, table, pending, action):
    """one frame of planning2.run's simulator for receiver rx; action = (sender, tid) or None."""
    if action is not None:
        sender, tid = action
        p, v, var = scene.objt_msg(sender, tid, f)
        pkt, bits = P1.decoded_packet(sender, tid, p, v, var, scene.T[f])
        pending = pending + [(f + P.delay_actual(seed, f, sender, rx), f, pkt)]
    q = [(due, pkt) for due, sent, pkt in pending]
    pending = [(due, sent, pkt) for due, sent, pkt in pending if due > f]
    if LIFE_RX:                                    # planning3 receiver (validity-scored output etc.)
        P3, cfg = rx3()
        table, q = P3.arrive(table, q, f)
        fused = P3.fuse(P3.own_set(scene, rx, f, cfg), P3.received(table, scene.T[f], cfg))
        return table, pending, fused
    table, q = P.arrive(table, q, f)
    own = C2.own_set(scene, rx, f, "OBJT")
    fused = P1.fuse(own, table, scene.T[f])
    return table, pending, fused


def eval_frame(est, gt, bad, groups, rx, f):
    ids, xy = gt[f]
    keep = np.array([int(g) not in bad for g in ids], bool)
    grp = np.asarray(groups[(rx, f)])
    if LIFE_RX:
        P3, cfg = rx3()
        ge = P3.greedy_eval(est, xy[keep], cfg)
        est = [(e[0], e[1]) for e in est]
    else:
        ge = C2.greedy_eval(est, xy[keep])
    rows = [(sc, int(k >= 0), int(grp[k]) if k >= 0 else 0, err) for sc, k, err in ge]
    parts = P.gospa_parts(est, xy[keep][grp <= 4], xy[keep])
    return np.asarray(rows, float).reshape(-1, 4), parts


def msg_trace(scene, table, key, ts, f, gpos, gid, allxy):
    """lifetime trace of one message (sender, tid) with timestamp ts: (alive and not superseded, age, distance to its
    labelled GT object, distance to the nearest GT)."""
    e = table.get(key)
    if e is None or abs(e[3] - ts) > 1e-9:
        return (0, np.nan, np.nan, np.nan)
    p, v, var, t0 = e[:4]
    dt = scene.T[f] - t0
    if dt > C2.MEM_S:
        return (0, dt, np.nan, np.nan)
    xp = p + v * dt
    g = gpos.get((f, gid)) if gid >= 0 else None
    err = float(np.linalg.norm(xp - g)) if g is not None else np.inf
    near = float(np.linalg.norm(allxy - xp, axis=1).min()) if len(allxy) else np.inf
    return (1, dt, err, near)


def predictions(scene, rx, f, table, inflight, seed, executed):
    """decision-time objective predictions, cost(cand) - cost(SKIP), all causal (planner-v2 objects).
    Candidates: SKIP, the executed message, the planner-v2 shortlist (up to NCAND more).
    keys: g3 (greedy: 1 decision + 2 tail frames), g5 (one decision, SKIP continuation over the H3 window),
    r3 (roll H3: base-policy continuation), q3 (q3u Mahalanobis discrepancy; larger = more useful)."""
    table = {k: e[:4] for k, e in table.items()}     # planning2 objects use 4-tuple table entries
    fc1 = P.Forecast(scene, f, 1, "objt", rx)
    fc3 = P.Forecast(scene, f, 3, "objt", rx)
    pl1 = P.Planner(fc1, table, inflight, seed, 0.0)
    pl3 = P.Planner(fc3, table, inflight, seed, 0.0)
    shortlist = [(m[0][0], m[0][1]) for _, m in pl1.shortlist(0, pl1.root)]
    cands = [None] + ([executed] if executed is not None else [])
    for c in shortlist:
        if c not in cands and len(cands) < NCAND + 2:
            cands.append(c)
    byid = {(m[0][0], m[0][1]): m for m in fc1.cands[0]}
    byid3 = {(m[0][0], m[0][1]): m for m in fc3.cands[0]}
    base_g3 = pl1.rollout_cost(pl1.root, None)
    base_r3 = pl3.rollout_cost(pl3.root, None)
    dec = fc3.decisions
    fc3.decisions = 1
    base_g5 = pl3.rollout_cost(pl3.root, None)
    fc3.decisions = dec
    q = [(sent + 2, pkt) for sent, pkt in inflight]
    projected, _ = P.arrive(table, q, f + P.TAIL)
    base = P1.fuse(fc1.own[0], projected, fc1.times[0])
    out = {}
    for c in cands[1:]:
        m1, m3 = byid.get(c), byid3.get(c)
        if m1 is None or m3 is None:
            continue
        d = {"g3": pl1.rollout_cost(pl1.root, m1) - base_g3, "r3": pl3.rollout_cost(pl3.root, m3) - base_r3}
        fc3.decisions = 1
        d["g5"] = pl3.rollout_cost(pl3.root, m3) - base_g5
        fc3.decisions = dec
        p, var = m1[0][2], m1[0][4]
        d["q3"] = min((float(((p - x) ** 2 / (var + xv + 1e-6)).sum()) for x, xv in base), default=1e6)
        d["r"] = m1[2]
        d["bits"] = m1[1]
        d["prio"] = pl1.priority(0, pl1.root, m1)
        out[c] = d
    return cands, out, shortlist


def pair_scene(scene, gt, bad, groups, seed, actions):
    """actions: list [rx, f, sender, tid] of the source arm."""
    gpos = gt_lookup(gt, bad)
    allxy = [kept_xy(gt, bad, f) for f in range(NF)]
    act = collections.defaultdict(dict)
    for rx, f, s, tid in actions:
        act[int(rx)][int(f)] = (int(s), int(tid))
    base_rows, decisions = {}, []
    for rx in range(5):
        table, pending, snaps = {}, [], []
        for f in range(NF):                        # logged trajectory, state snapshot before each decision
            snaps.append((dict(table), list(pending)))
            table, pending, fused = step_rx(scene, rx, seed, f, table, pending, act[rx].get(f))
            base_rows[(rx, f)] = eval_frame(fused, gt, bad, groups, rx, f)
        for f in range(NF):
            t0 = time.perf_counter()
            table0, pending0 = snaps[f]
            inflight = [(sent, pkt) for due, sent, pkt in pending0]
            executed = act[rx].get(f)
            cands, preds, shortlist = predictions(scene, rx, f, table0, inflight, seed, executed)
            res = {}
            for c in cands:
                table, pending = dict(table0), list(pending0)
                rows, parts, trace = [], [], []
                gid, ts = -1, None
                if c is not None:
                    gid = label(scene.live(c[0], f).get(c[1]))
                    p_, v_, var_ = scene.objt_msg(c[0], c[1], f)
                    ts = P1.decoded_packet(c[0], c[1], p_, v_, var_, scene.T[f])[0][5]
                for f2 in range(f, NF):
                    a = c if f2 == f else act[rx].get(f2)
                    table, pending, fused = step_rx(scene, rx, seed, f2, table, pending, a)
                    r_, p2_ = eval_frame(fused, gt, bad, groups, rx, f2)
                    rows.append(r_)
                    parts.append(p2_)
                    if c is not None:
                        trace.append(msg_trace(scene, table, c, ts, f2, gpos, gid, allxy[f2]))
                res[c] = dict(rows=rows, parts=parts, trace=trace, gid=gid, pred=preds.get(c))
            decisions.append(dict(rx=rx, f=f, executed=executed, shortlist=shortlist, cands=res,
                                  wall=time.perf_counter() - t0))
    return base_rows, decisions


# ----------------------------------------------------------------------------- PAIR3 (v3 objective predictions)
V3_OBJS = os.environ.get("LIFE_V3", "v2,w,wt0.7,sn7,w_sn6,w_sn7,w_sn8,w_sn7_t0.7").split(",")


def pair3_scene(scene, seed, actions, cand_sets):
    """v3 objective predictions (receiver R0 with validity computed, so the realised PAIR effects apply):
    greedy over the H3 window (+ tail) for each candidate in cand_sets[(rx, f)], cost(cand) - cost(SKIP)."""
    import planning3 as P3
    rx = rx3()[1]                                  # same receiver as the realised PAIR effects
    act = collections.defaultdict(dict)
    for r_, f, s, tid in actions:
        act[int(r_)][int(f)] = (int(s), int(tid))
    out = {}
    for r_ in range(5):
        table, pending = {}, []
        for f in range(NF):
            cands = cand_sets.get((r_, f), [])
            if cands:
                inflight = [(sent, pkt) for due, sent, pkt in pending]
                fc = P3.Forecast(scene, f, 3, "objt", r_, rx)
                byid = {(m[0][0], m[0][1]): m for m in fc.cands[0]}
                for oc in V3_OBJS:
                    pl = P3.Planner(fc, table, inflight, seed, 0.0, rx, P3.parse_obj(oc), base="lam")
                    c0 = pl.skip_cost(pl.root, None)
                    for c in cands:
                        if c is not None and c in byid:
                            out[(r_, f, c, oc)] = pl.skip_cost(pl.root, byid[c]) - c0
            table, pending, _ = step_rx(scene, r_, seed, f, table, pending, act[r_].get(f))
    return out


# ----------------------------------------------------------------------------- job
def scene_job(args):
    name, T, dets, gt, bad, arms, model, norm, si = args
    import torch
    torch.set_num_threads(1)
    net = C.W.make("objt", len(norm[0]))
    net.load_state_dict(torch.load(model, map_location="cpu"))
    net.eval()
    scene = C.Scene(name, T, dets, gt, net, norm, 1.5, 0.8)
    groups, first = C.scene_groups(scene, gt, bad)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if MODE == "DRIFT":
        rows = drift_rows(scene, gt, bad)
        np.savez_compressed(OUT / f"drift_{name}.npz", rows=rows, cols=np.array(DRIFT_COLS))
        n_out = len(rows)
    elif MODE == "PAIR3":
        actions = json.load(open(Path(SRC) / f"{name}_{SRC_ARM}.json"))["actions"]
        d = pickle.load(gzip.open(OUT / f"pair_{SRC_ARM}_{name}.pkl.gz", "rb"))
        cand_sets = {(x["rx"], x["f"]): list(x["cands"]) for x in d["decisions"]}
        preds = pair3_scene(scene, si, actions, cand_sets)
        pickle.dump(preds, gzip.open(OUT / f"pair3_{SRC_ARM}_{name}.pkl.gz", "wb"))
        n_out = len(preds)
    else:
        actions = json.load(open(Path(SRC) / f"{name}_{SRC_ARM}.json"))["actions"]
        base_rows, decisions = pair_scene(scene, gt, bad, groups, si, actions)
        n_gt = {(rx, f): int(len(groups[(rx, f)])) for rx in range(5) for f in range(NF)}
        pickle.dump(dict(scene=name, si=si, arm=SRC_ARM, base_rows=base_rows, decisions=decisions, n_gt=n_gt),
                    gzip.open(OUT / f"pair_{SRC_ARM}_{name}.pkl.gz", "wb"))
        n_out = sum(len(d["cands"]) for d in decisions)
    print(f"FINISHED {name} {MODE} rows={n_out} {time.time() - t0:.0f}s", flush=True)
    recs, counts = [], collections.Counter()      # own-view results so coverage2.main can summarise
    for rx in range(5):
        for f in range(NF):
            ids, xy = gt[f]
            keep = np.array([int(g) not in bad for g in ids], bool)
            grp = groups[(rx, f)]
            counts.update(map(int, grp))
            for score, k, err in C2.greedy_eval(C2.own_set(scene, rx, f, "OBJT"), xy[keep]):
                recs.append((score, int(k >= 0), int(grp[k]) if k >= 0 else 0, err))
    results = {arms[0]: dict(recs=np.asarray(recs).reshape(-1, 4), n_gt=dict(counts), bits=0, rx_time=5 * (T[-1] - T[0]),
                             frames=5 * NF, n_pkts=0, id_collisions=0, disc=np.empty((0, 2)), reacq=np.empty((0, 2)))}
    return si, results


if __name__ == "__main__":
    C2.scene_job = scene_job
    C2.main()
