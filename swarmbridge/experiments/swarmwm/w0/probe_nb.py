"""Probe of the OBJ-T neighbour gain (val only, trained model, no retraining).

Question: does OBJ-T gain from real context (other vehicles' positions/velocities) or from a shortcut such as a
duplicate track of the same vehicle sitting next to the ego track (an independent velocity estimate of the same car)?
Conditions at inference (same model, same val pairs):
  full        : as evaluated;
  drop<3m     : neighbour tokens closer than 3 m masked;
  dup-masked  : neighbour tokens that are a track of the SAME GT object masked (uses GT ids, diagnostic only);
  shuffled    : neighbour sets taken from a random other anchor (breaks the relation to the ego track).
Also: share of anchors with a duplicate track, and the full-model gain vs KF split by nearest-neighbour distance.
Usage: python -I probe_nb.py <train npz> <val npz> <objt .pt> <out json>
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_w0 as W  # noqa: E402


def main(train_npz, val_npz, pt, out_json):
    Ftr, _, _, _ = W.load(train_npz)
    F, NB, T, M = W.load(val_npz)
    mF, sF = Ftr.mean(0), Ftr.std(0) + 1e-3
    sN = np.array([20.0, 20.0, 5.0, 5.0, 1.0], np.float32)
    norm = (mF, sF, None, sN)
    net = W.make("objt", F.shape[1])
    net.load_state_dict(torch.load(pt))
    net.eval()
    torch.set_num_threads(6)
    av, kv = W.pairs(T)
    dt = T[av, kv, 0]
    y = T[av, kv, 1:]
    scene = M[av, 0]
    # duplicate tracks: another anchor at the same (scene, uav, frame) with the same GT id
    key = {}
    for i, (s, j, tid, f, g) in enumerate(M):
        key.setdefault((s, j, f, g), []).append(i)
    # positions of anchors in the frame are not stored; match neighbours to duplicates by offset: a duplicate's
    # neighbour token is the one whose offset equals (dup KF pos - ego KF pos). KF pos = hist dx reference, so use
    # the stored neighbour offsets and the duplicate's own offsets are unknown -> mask the nearest token when a
    # duplicate exists and the nearest token is within 3 m (conservative proxy).
    has_dup = np.array([len(key[(s, j, f, g)]) > 1 for (s, j, tid, f, g) in M])
    dnn = np.where(NB[:, 0, 4] > 0, np.linalg.norm(NB[:, 0, :2], axis=1), np.inf)
    res = {"share_anchors_with_duplicate_track": float(has_dup.mean()),
           "share_nn_lt_1m": float((dnn < 1).mean()), "share_nn_lt_3m": float((dnn < 3).mean()),
           "nn_dist_quantiles_m": [float(np.quantile(dnn[np.isfinite(dnn)], q)) for q in (.1, .25, .5, .75, .9)]}
    rng = np.random.default_rng(0)
    conds = {}
    conds["full"] = NB
    nb = NB.copy()
    near = np.linalg.norm(nb[:, :, :2], axis=2) < 3.0
    nb[near] = 0.0
    conds["drop<3m"] = nb
    nb = NB.copy()
    nb[has_dup & (dnn < 3), 0] = 0.0
    conds["dup-masked"] = nb
    conds["shuffled"] = NB[rng.permutation(len(NB))]
    kf = F[av, W.L * W.NH:W.L * W.NH + 2] * dt[:, None]
    e_kf = np.linalg.norm(kf - y, axis=1)
    res["conditions"] = {}
    errs = {}
    for c, nbc in conds.items():
        mu, _ = W.predict_net(net, F, nbc, T, av, kv, norm)
        e = np.linalg.norm(mu - y, axis=1)
        errs[c] = e
        res["conditions"][c] = {}
        for b in W.BINS:
            bm = np.abs(dt - b) <= 0.25 * b
            res["conditions"][c][str(b)] = {"mean": float(e[bm].mean()), "diff_vs_kf": W.boot_diff(e, e_kf, scene, bm)}
        print(c, " ".join(f"{b}s {res['conditions'][c][str(b)]['mean']:.2f} ({res['conditions'][c][str(b)]['diff_vs_kf'][0]:+.2f})" for b in W.BINS), flush=True)
    # gain vs KF by nearest-neighbour distance (full model), 2-3.75 s pairs
    d_a = dnn[av]
    hm = (dt >= 1.5) & (dt <= 3.75)
    res["gain_by_nn_dist_2to3s"] = {}
    for lo, hi in ((0, 3), (3, 10), (10, 30), (30, np.inf)):
        sel = hm & (d_a >= lo) & (d_a < hi)
        res["gain_by_nn_dist_2to3s"][f"{lo}-{hi}"] = {"n": int(sel.sum()), "kf": float(e_kf[sel].mean()),
                                                      "objt": float(errs["full"][sel].mean())}
    sel = hm & ~np.isfinite(d_a)
    res["gain_by_nn_dist_2to3s"]["no neighbour"] = {"n": int(sel.sum()), "kf": float(e_kf[sel].mean()) if sel.any() else None,
                                                    "objt": float(errs["full"][sel].mean()) if sel.any() else None}
    print(json.dumps({k: v for k, v in res.items() if k != "conditions"}, indent=1))
    json.dump(res, open(out_json, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:5])
