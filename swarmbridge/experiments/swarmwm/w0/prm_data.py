"""Predictive receiver information model (PRM) data (reports/phases/2026-12-15_cisdm/predictive-receiver-model.md).

SUPERSEDED TARGETS (26/12, design s9): held / cov / gain below come from the factual replay, which contains the action
executed at the decision frame, so they are NOT coverage under SKIP. prm_cf.py (version 2) builds the SKIP and SEND(c)
branches. The input functions here (input_row, extrap_pose, forecast, p_arrive) are unaffected and still used; the
`feats` mode only runs with PRM_ALLOW_V1=1 (reproduction of the version-1 diagnostics).

For every non-SKIP candidate of the PAIR5 decisions of the logged source-arm trajectories (rows and row keys exactly as
rxbelief.scene_job: source arm index ai in rxbelief.ARMS, decision di, candidate ci, receiver r, frame f), compute
  inputs  (sender-causal only): OBJ-T forecast of the candidate's object at t + k from the sender's last detected
          snapshot, geometry to r's pose at t + k under the pose variants (pred: constant-velocity extrapolation of
          the two latest broadcast poses; now: pose at t held; stale1: poses up to t - 1 extrapolated; plan: r's true
          pose at t + k, shared-flight-plan diagnostic), distance to the sender and the nearest other UAV, forecast
          displacement and std, P(arrive by k) of the regime;
  targets (GT and r's own set / table: training targets only): obs_k (r detects the object at t + k), own_k (r's own
          set covers it within 2 m), held_k (a valid received copy in r's replayed table within 2 m), cov_k = own or
          held, send_k (the copy sent at t has arrived by t + k, is within memory and within 2 m), gain_k = send_k and
          not cov_k; arr = arrival delay of a packet sent at t (-1 if lost); is_real = sender track has a GT id.
Targets of false tracks (no GT id) or objects absent / excluded at t + k are NaN.
Horizons K = (0, 1, 2, 3, 4, 6) frames. Channel: env PRM_CH (default R0 = planning2.delay_actual, the replayed
trajectory's own channel); other regimes change only the realisation of the counterfactual SEND (chan.packet) and
P(arrive by k) (the logged trajectory itself stays the R0 replay; declared, design s3).
usage: python -I prm_data.py feats <coverage2 args>   (rows -> PRM_OUT/prm_<scene>[_<ch>].npz, outside git)
"""
import gzip
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

K = (0, 1, 2, 3, 4, 6)
VARIANTS = ("pred", "now", "stale1", "plan")
IN_K = ["d_r", "z_r", "d_s", "d_o", "disp", "fstd", "p_arr"]          # per horizon and pose variant
TARGETS = ["obs", "own", "held", "cov", "send", "gain"]
MATCH_M = 2.0
OUT = Path(os.environ.get("PRM_OUT", "/home/uservutl/work/swarmwm/prm/feats"))
CH = os.environ.get("PRM_CH", "R0")


# ----------------------------------------------------------------------------- pure helpers (tested)
def extrap_pose(poses, f, i, k, variant):
    """pose (x, y, z) of UAV i at frame f + k as known at f. poses[f][i] = [x, y, z] or None."""
    def at(g):
        if g < 0 or g >= len(poses):
            return None
        p = poses[g][i]
        return None if p is None else np.asarray(p, float)
    if variant == "plan":
        p = at(min(f + k, len(poses) - 1))
        return p if p is not None else at(f)
    base = f - 1 if variant == "stale1" else f
    p0 = at(base)
    if p0 is None:
        return None
    if variant == "now" or k + (f - base) == 0:
        return p0
    p1 = at(base - 1)
    vel = (p0 - p1) if p1 is not None else np.zeros(3)
    return p0 + vel * (k + (f - base))


def covers(est_pos, gpos, m=MATCH_M):
    """any estimate position within m of the object."""
    if gpos is None or not len(est_pos):
        return False
    E = np.asarray(est_pos, float).reshape(-1, 2)
    return bool(np.min(np.linalg.norm(E - gpos, axis=1)) <= m)


def send_covers(pkt, due, fk, T, gpos, mem_s, m=MATCH_M):
    """the copy pkt = (p, v, ts) sent with arrival frame due (None = lost) covers the object at frame fk."""
    if due is None or due > fk or gpos is None:
        return False
    p, v, ts = pkt
    age = float(T[fk]) - float(ts)
    if not (0.0 <= age <= mem_s):
        return False
    return bool(np.linalg.norm(np.asarray(p, float) + np.asarray(v, float) * age - gpos) <= m)


def p_arrive(k, ch):
    import chan as CHM
    reg = CHM.regime(ch)
    return (1.0 - reg.loss) * CHM.p_d_le(k, reg.dmax)


def forecast(scene, s, tid, f, dtk):
    """(position, std) of sender s's track tid at time T[f] + dtk from its last detected snapshot (OBJ-T grid), or
    None. Uses only the sender's own model state at f."""
    import coverage as COV
    key = scene.lastdet[s][f].get(tid)
    if key is None:
        return None
    m, _, _ = scene.kfstate[key]
    dt0 = float(scene.T[f] - scene.T[key[2]])
    i = scene.key_idx[key]
    dt = min(dt0 + dtk, float(COV.GRID[-1]))
    p = m[:2] + COV.interp(scene.off[i], dt)
    std = float(np.sqrt(np.sum(2 * COV.interp(scene.sc[i], dt) ** 2)))
    return p, std


def input_row(scene, poses, s, tid, r, f, ch, interval):
    """(len(VARIANTS), len(K), len(IN_K)) inputs; NaN where unavailable."""
    out = np.full((len(VARIANTS), len(K), len(IN_K)), np.nan, np.float32)
    fc0 = forecast(scene, s, tid, f, 0.0)
    for j, k in enumerate(K):
        fc = forecast(scene, s, tid, f, k * interval)
        if fc is None:
            continue
        p, std = fc
        for vi, var in enumerate(VARIANTS):
            pr = extrap_pose(poses, f, r, k, var)
            ps = extrap_pose(poses, f, s, k, "plan" if var == "plan" else "pred")
            others = [extrap_pose(poses, f, o, k, "plan" if var == "plan" else "pred") for o in range(5) if o not in (r, s)]
            others = [o for o in others if o is not None]
            out[vi, j] = [math.hypot(p[0] - pr[0], p[1] - pr[1]) if pr is not None else np.nan,
                          pr[2] if pr is not None else np.nan,
                          math.hypot(p[0] - ps[0], p[1] - ps[1]) if ps is not None else np.nan,
                          min((math.hypot(p[0] - o[0], p[1] - o[1]) for o in others), default=np.nan),
                          float(np.linalg.norm(p - fc0[0])) if fc0 is not None else np.nan,
                          std, p_arrive(k, ch)]
    return out


# ----------------------------------------------------------------------------- scene job
def scene_job(args):
    name, T, dets, gt, bad, arms, model, norm, si = args
    import torch
    import chan as CHM
    import coverage2 as C2
    import a5data as AD
    import planning as P1
    import planning3 as P3
    import rxbelief as RB
    torch.set_num_threads(1)
    C = C2.C
    tag = "" if CH == "R0" else f"_{CH}"
    outp = OUT / f"prm_{name}{tag}.npz"
    t0 = time.time()
    rows_in, rows_t, meta = [], [], []
    if not outp.exists():
        net = C.W.make("objt", len(norm[0]))
        net.load_state_dict(torch.load(model, map_location="cpu"))
        net.eval()
        scene = C.Scene(name, T, dets, gt, net, norm, 1.5, 0.8)
        groups, _ = C.scene_groups(scene, gt, bad)
        poses = json.load(open(RB.POSES))[name]
        reg = CHM.regime(CH)
        seed = si
        sims = {}
        gpos = []                                         # frame -> {gid: xy} (bad ids excluded)
        for f in range(AD.NF):
            ids, xy = gt[f]
            gpos.append({int(g): np.asarray(xy[n], float) for n, g in enumerate(ids) if int(g) not in bad})
        for ai, arm in enumerate(RB.ARMS):
            pf = Path(RB.PAIR) / f"pair5_{arm}_{name}.pkl.gz"
            sf = Path(RB.SRC) / f"{name}_{arm}.json"
            if not pf.exists() or not sf.exists():
                continue
            dec = pickle.load(gzip.open(pf, "rb"))["decisions"]
            act = {}
            for r_, f_, snd, tid in json.load(open(sf))["actions"]:
                act.setdefault(int(r_), {})[int(f_)] = (int(snd), int(tid))
            recv = {}
            for r in range(5):                            # replay r's logged trajectory: received sets per frame
                if r not in sims:
                    sims[r] = AD.Sim(scene, gt, bad, groups, r, seed)
                table, pending, rs = {}, [], []
                for f in range(AD.NF):
                    table, pending, _ = sims[r].step(f, table, pending, act.get(r, {}).get(f))
                    rs.append([e[0] for e in P3.received(table, scene.T[f], AD.RX)])
                recv[r] = rs
            for di, d in enumerate(dec):
                r, f = d["r"], d["f"]
                interval = float(np.median(np.diff(scene.T[:f + 1]))) if f else 0.5
                own_pos = {}
                for ci, key in enumerate(d["keys"]):
                    if key is None:
                        continue
                    s, tid = int(key[0]), int(key[1])
                    sn = scene.live(s, f).get(tid)
                    gid = int(sn["gt"]) if sn is not None and sn.get("gt") is not None else -1
                    rows_in.append(input_row(scene, poses, s, tid, r, f, CH, interval))
                    msg = scene.objt_msg(s, tid, f)
                    if msg is not None:
                        pk, _ = P1.decoded_packet(s, tid, msg[0], msg[1], msg[2], scene.T[f])
                        copy = (np.asarray(pk[2], float), np.asarray(pk[3], float), pk[5])
                    else:
                        copy = None
                    if reg.legacy:
                        lo, due = False, f + AD.P2.delay_actual(seed, f, s, r)
                    else:
                        lo, due, _ = CHM.packet(reg, seed, f, s, r)
                    tg = np.full((len(K), len(TARGETS)), np.nan, np.float32)
                    for j, k in enumerate(K):
                        fk = f + k
                        if gid < 0 or fk >= AD.NF or gid not in gpos[fk]:
                            continue
                        g = gpos[fk][gid]
                        if fk not in own_pos:
                            own_pos[fk] = [e[0] for e in sims[r].own[fk]]
                        obs = float(gid in set(int(x) for x in scene.labels[r][fk] if x >= 0))
                        own = float(covers(own_pos[fk], g))
                        held = float(covers(recv[r][fk], g))
                        cov = float(own or held)
                        snd_ = float(copy is not None and send_covers(copy, None if lo else due, fk, scene.T, g,
                                                                     C2.MEM_S))
                        tg[j] = [obs, own, held, cov, snd_, float(snd_ and not cov)]
                    rows_t.append(tg)
                    meta.append([ai, di, ci, r, f, gid, -1 if lo else due - f])
        OUT.mkdir(parents=True, exist_ok=True)
        tmp = outp.with_name(outp.name + f".tmp{os.getpid()}.npz")
        np.savez_compressed(tmp, X=np.asarray(rows_in, np.float32).reshape(-1, len(VARIANTS), len(K), len(IN_K)),
                            Y=np.asarray(rows_t, np.float32).reshape(-1, len(K), len(TARGETS)),
                            meta=np.asarray(meta, np.int32).reshape(-1, 7), K=np.array(K), variants=np.array(VARIANTS),
                            in_k=np.array(IN_K), targets=np.array(TARGETS), scene=int(name.split("_")[1]), ch=CH)
        os.replace(tmp, outp)
    print(f"FINISHED {name} PRM rows={len(meta)} done_before={not rows_in and outp.exists()} "
          f"{time.time() - t0:.0f}s", flush=True)
    import collections
    recs, counts = [(1.0, 1, 1, 0.5)], collections.Counter([1])      # placeholder summary so coverage2.main finishes
    results = {arms[0]: dict(recs=np.asarray(recs).reshape(-1, 4), n_gt=dict(counts), bits=0,
                             rx_time=5 * (T[-1] - T[0]), frames=5 * AD.NF, n_pkts=0, id_collisions=0,
                             disc=np.empty((0, 2)), reacq=np.empty((0, 2)))}
    return si, results


if __name__ == "__main__":
    if sys.argv[1] == "feats":
        if os.environ.get("PRM_ALLOW_V1") != "1":
            raise SystemExit("version-1 PRM targets are contaminated (predictive-receiver-model.md s9): use prm_cf.py")
        sys.argv.pop(1)
        import coverage2 as C2
        C2.scene_job = scene_job
        C2.main()
