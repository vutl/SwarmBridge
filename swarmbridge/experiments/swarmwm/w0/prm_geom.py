"""Geometry ablation inputs of the PRM rules (review of Report 2, item 4; predictive-receiver-model.md s10.4).

The block G of ABPRMg mixes four things: where the object will be (OBJ-T forecast), where the UAVs will be (constant-velocity
extrapolation of broadcast poses), the forecast uncertainty and P(arrival) (never used by the trees, prm_parr_audit.py).
The belief block AB already holds the current geometry (geo_dr, geo_dz, geo_dsr). Nested blocks added to [S, AB]:
  static  object at its last detected position (no motion), current poses, one instant: d_r z_r d_s d_o            (4)
  cv      object moved with the Kalman velocity of its last detection, poses extrapolated, six horizons            (30)
  objt    object moved with the OBJ-T forecast, same poses and horizons = G without fstd and p_arr                 (30)
  full    G as deployed (objt + forecast std + p_arr)                                                              (42)
  std     forecast standard deviation at the six horizons only (ABGu)                                              (6)
cvnow (cv with current poses held) is stored as well, to separate the UAV motion from the object motion.
Columns per horizon: distance to the receiver, receiver altitude, distance to the sender, distance to the nearest other UAV,
displacement of the object (prm_data.input_row, first five columns). Sender-causal inputs only; no target is read.

Stage `extract` (coverage2 arguments, one npz per scene in PRMG_OUT, all rows of the a5 scale label cache): CV blocks; for the
47 closed-loop scenes also X (prm_data.input_row, all pose variants) and AB (prm_cf.belief_rows), which the pool scenes
already have. PRMG_CHECK=1: compute X / AB for every scene and compare with the stored pool files (exact equality).
usage: python -I prm_geom.py <coverage2 args>
"""
import collections
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prm_data as PD  # noqa: E402

W = Path("/home/uservutl/work/swarmwm")
OUT = Path(os.environ.get("PRMG_OUT", str(W / "prm/objective/geom")))
LABELS = Path(os.environ.get("PRMS_LABELS", str(W / "a5/scale/cache")))
K = PD.K
NC = 5
CV5 = PD.IN_K[:NC]                                                  # d_r z_r d_s d_o disp


def obj_state(scene, s, tid, f):
    """(position, velocity, time since the last detection) of the sender's last detected snapshot, or None."""
    key = scene.lastdet[s][f].get(tid)
    if key is None:
        return None
    m = scene.kfstate[key][0]
    return np.asarray(m[:2], float), np.asarray(m[2:4], float), float(scene.T[f] - scene.T[key[2]])


def cv_row(scene, poses, s, tid, r, f, interval):
    """dict(static (4,), cv (6, 5), cvnow (6, 5)); NaN where unavailable."""
    out = dict(static=np.full(4, np.nan, np.float32), cv=np.full((len(K), NC), np.nan, np.float32),
               cvnow=np.full((len(K), NC), np.nan, np.float32))
    st = obj_state(scene, s, tid, f)
    if st is None:
        return out
    m, v, dt0 = st

    def dist(p, q):
        return float(np.hypot(p[0] - q[0], p[1] - q[1])) if q is not None else np.nan

    def geo(p, k, var):
        pr, ps = PD.extrap_pose(poses, f, r, k, var), PD.extrap_pose(poses, f, s, k, var)
        oth = [PD.extrap_pose(poses, f, o, k, var) for o in range(5) if o not in (r, s)]
        return [dist(p, pr), pr[2] if pr is not None else np.nan, dist(p, ps), min((dist(p, o) for o in oth if o is not None), default=np.nan)]
    out["static"][:] = geo(m, 0, "now")
    p0 = m + v * dt0
    for j, k in enumerate(K):
        p = p0 + v * k * interval
        for name, var in (("cv", "pred"), ("cvnow", "now")):
            out[name][j] = geo(p, k, var) + [float(np.linalg.norm(p - p0))]
    return out


def frame_interval(T, f):
    return float(np.median(np.diff(T[:f + 1]))) if f else 0.5


def block(rule, static=None, cv=None, G=None):
    """training and serving layout (n, columns) of the geometry block of a rule; G = the 42 columns of ABPRMg."""
    if rule == "ABGs":
        out = static
    elif rule == "ABGcv":
        out = cv.reshape(len(cv), -1)
    elif rule == "ABGo":
        out = np.asarray(G).reshape(len(G), len(K), len(PD.IN_K))[:, :, :NC].reshape(len(G), -1)
    elif rule == "ABGu":
        out = np.asarray(G).reshape(len(G), len(K), len(PD.IN_K))[:, :, PD.IN_K.index("fstd")]
    else:
        raise ValueError(rule)
    return np.nan_to_num(np.asarray(out, np.float32), nan=-1.0)


def serve(scene, poses, s, tid, r, f, interval, rule, variant="pred"):
    """(1, columns) block of one candidate at decision time."""
    if rule in ("ABGo", "ABGu"):
        return block(rule, G=PD.input_row(scene, poses, s, tid, r, f, "R0", interval)[PD.VARIANTS.index(variant)][None])
    c = cv_row(scene, poses, s, tid, r, f, interval)
    return block(rule, static=c["static"][None], cv=c["cv"][None])


def scene_job(args):
    name, T, dets, gt, bad, arms, model, norm, si = args
    import torch
    import a5data as AD
    import prm_cf as PC
    import prm_scale as PS
    import rxbelief as RB
    torch.set_num_threads(1)
    t0 = time.time()
    outp = OUT / f"geom_{name}.npz"
    sn = int(name.split("_")[1])
    if not outp.exists():
        net = AD.C.W.make("objt", len(norm[0]))
        net.load_state_dict(torch.load(model, map_location="cpu"))
        net.eval()
        scene = AD.C.Scene(name, T, dets, gt, net, norm, 1.5, 0.8)
        poses = json.load(open(RB.POSES))[name]
        rows = np.nonzero(np.load(LABELS / "scene.npy", mmap_mode="r") == sn)[0]
        M = np.asarray(np.load(LABELS / "M.npy", mmap_mode="r")[rows])
        arm = np.asarray(np.load(LABELS / "arm.npy", mmap_mode="r")[rows])
        res = dict(static=[], cv=[], cvnow=[])
        for di, r, f, ci, _, _, _, _, s, tid in M:
            c = cv_row(scene, poses, int(s), int(tid), int(r), int(f), frame_interval(scene.T, int(f)))
            for k in res:
                res[k].append(c[k])
        res = {k: np.asarray(v, np.float32) for k, v in res.items()}
        chk = os.environ.get("PRMG_CHECK") == "1"
        if chk or sn in PS.closed_loop_scenes():                    # OBJ-T inputs and belief of the evaluation scenes
            groups, _ = AD.C.scene_groups(scene, gt, bad)
            src, ch = PC.load_sources(name)
            key = {(int(a), int(m[0]), int(m[3])): i for i, (a, m) in enumerate(zip(arm, M))}
            X = np.full((len(rows), len(PD.VARIANTS), len(K), len(PD.IN_K)), np.nan, np.float32)
            AB = np.full((len(rows), len(RB.F_BELIEF)), np.nan, np.float32)
            import chan as CHM
            reg, rxs = CHM.regime(ch), {}
            for ai, seed, act, dec in src:
                for d in dec:
                    if not d["keys"]:
                        continue
                    r, f = d["r"], d["f"]
                    if (r, seed) not in rxs:
                        rxs[(r, seed)] = PC.Rx(scene, gt, bad, groups, r, seed, reg)
                    ix = [key[(ai, d["di"], c)] for c in d["cis"]]
                    assert [tuple(M[i, 8:10]) for i in ix] == [(int(a), int(b)) for a, b in d["keys"]]
                    for i, (s, tid) in zip(ix, d["keys"]):
                        X[i] = PD.input_row(scene, poses, int(s), int(tid), r, f, ch, frame_interval(scene.T, f))
                    AB[ix] = PC.belief_rows(scene, rxs[(r, seed)].sim, act[r], r, f, d["keys"], seed, reg)
            assert not np.isnan(AB).any()
            res.update(X=X, AB=AB)
        OUT.mkdir(parents=True, exist_ok=True)
        tmp = outp.with_name(outp.name + f".tmp{os.getpid()}.npz")
        np.savez_compressed(tmp, rows=rows, **res)
        os.replace(tmp, outp)
        if chk:
            check(name, sn, rows, res)
    print(f"FINISHED {name} geom {time.time() - t0:.0f}s", flush=True)
    recs, counts = [(1.0, 1, 1, 0.5)], collections.Counter([1])      # placeholder summary so coverage2.main finishes
    return si, {arms[0]: dict(recs=np.asarray(recs).reshape(-1, 4), n_gt=dict(counts), bits=0, rx_time=5 * (T[-1] - T[0]),
                              frames=5 * AD.NF, n_pkts=0, id_collisions=0, disc=np.empty((0, 2)), reacq=np.empty((0, 2)))}


def check(name, sn, rows, res):
    """X and AB recomputed here against the pool cache of prm_scale (same label rows)."""
    C = W / "prm/scale/cache"
    cr = np.load(C / "rows.npy")
    pos = np.nonzero(np.load(C / "scene.npy") == sn)[0]
    if not len(pos):
        print(f"CHECK {name}: not in the pool cache", flush=True)
        return
    o = np.searchsorted(rows, cr[pos])
    G = np.nan_to_num(res["X"][o][:, PD.VARIANTS.index("pred")].reshape(len(pos), -1), nan=-1.0)
    dG = np.abs(G - np.asarray(np.load(C / "G.npy", mmap_mode="r")[pos])).max()
    dA = np.abs(np.nan_to_num(res["AB"][o], nan=-1.0, posinf=1e6, neginf=-1e6) - np.asarray(np.load(C / "AB.npy", mmap_mode="r")[pos])).max()
    print(f"CHECK {name}: rows {len(pos)}/{len(rows)} max |dG| {dG:.3g} max |dAB| {dA:.3g} {'OK' if dG == 0 and dA == 0 else 'MISMATCH'}", flush=True)


if __name__ == "__main__":
    import coverage2 as C2
    C2.scene_job = scene_job
    C2.main()
