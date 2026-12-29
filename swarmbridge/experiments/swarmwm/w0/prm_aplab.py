"""AP-aligned counterfactual utility (declared in predictive-receiver-model.md s10.3 before any evaluation).

AP of a pooled estimate list is (1/N) sum over true positives j of P(s_j), P(s) = TP(s) / n(s) (precision among the
estimates with score >= s; the monotone envelope of the reported AP is ignored here, difference 1e-4 on the reference). Its
first-order change (times N, i.e. in true-positive units) when one estimate of score s is added is
  true positive   h1(s) = P(s) + sum_{TP j: s_j < s} (n_j - TP_j) / n_j^2
  false positive  h0(s) =      - sum_{TP j: s_j < s} TP_j / n_j^2
so the utility of a message is additive over frames and estimates, like dU = dTP - dFP:
  U_ap(c) = sum_{f2 >= f} [ sum_{SEND(c)} h(y, s) - sum_{SKIP} h(y, s) ].
It needs no operating score, it counts a false positive by its rank, and it counts score changes of estimates that both
branches report. Everything comes from the stored PAIR5 evaluations; nothing is simulated again.
Reference curve: the logged trajectories (four source arms) of the training scenes of the model; closed-loop scenes are never used.

Stages: python -I prm_aplab.py ref | labels [--src dec|v2] [--procs 4]
  ref     -> OUT/ref_<src>.npz (score grid, h1, h0, precision)
  labels  -> OUT/Uap_<src>.npy, one value per row of the a5 scale label cache (same row order); dU, dTP, dFP are recomputed from the
             same arrays and must equal the cache (exit 3 otherwise)
  splits  -> OUT/Uap_splits_<src>.npy (split, row) + .json: the same label with the reference curve of the TRAINING scenes of each
             offline split only (review of 30/12: a reference pooled over all scenes puts the score distribution of held-out towns
             and rows into the training label). src v2: splits of prm_v2off.py; src dec: the 5 folds of prm_align.py offline.
             Row 0 ('all') repeats the pooled reference and must reproduce Uap_<src>.npy. The operating score of dU is recomputed
             per split as well (same rule, training scenes only) and reported with the label it gives.
"""
import argparse
import glob
import gzip
import json
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
W = Path("/home/uservutl/work/swarmwm")
LABELS = Path(os.environ.get("PRMS_LABELS", str(W / "a5/scale/cache")))
OUT = Path(os.environ.get("PRMO_WORK", str(W / "prm/objective")))
GRID = 8192


# ----------------------------------------------------------------------------- influence function
def influence(score, tp):
    """(s, h1, h0, precision) at every estimate in descending score order; exact finite sums."""
    o = np.argsort(-score, kind="stable")
    s, t = score[o].astype(float), tp[o].astype(float)
    n = np.arange(1, len(t) + 1, dtype=float)
    c = np.cumsum(t)
    p = c / n
    below = lambda v: np.r_[np.cumsum(v[::-1])[::-1][1:], 0.0]  # noqa: E731   sum over strictly later (lower) entries
    return s, p + below(t * (n - c) / n ** 2), -below(t * c / n ** 2), p


def table(score, tp, grid=GRID):
    """the influence functions on a grid of score quantiles, ascending score (for np.interp)."""
    s, h1, h0, p = influence(score, tp)
    k = np.unique(np.linspace(0, len(s) - 1, min(grid, len(s))).round().astype(int))[::-1]
    g = s[k]
    keep = np.r_[True, np.diff(g) > 0]
    k = k[keep]
    return dict(s=s[k], h1=h1[k], h0=h0[k], p=p[k], n=len(s))


def value(ev, ref):
    """sum of h over the estimates of one frame; ev columns: score, matched GT index (-1 = false positive)."""
    if not len(ev):
        return 0.0
    s = ev[:, 0]
    m = ev[:, 1] >= 0
    return float(np.interp(s[m], ref["s"], ref["h1"]).sum() + np.interp(s[~m], ref["s"], ref["h0"]).sum())


# ----------------------------------------------------------------------------- files
def files(src):
    """dec: the December files (93 training scenes, right OBJ-T statistics); v2: December + the regenerated full pool."""
    f = sorted(glob.glob(str(W / "a5/pair5/pair5_*.pkl.gz")))
    if src == "v2":
        f += sorted(glob.glob(str(W / "a5/pair5_full_v2/pair5_*.pkl.gz")))
    return f


def base_job(f):
    d = pickle.load(gzip.open(f, "rb"))
    a = np.concatenate([v for v in d["base"].values() if len(v)])
    return int(d["scene"].split("_")[1]), a[:, 0].astype(np.float32), a[:, 1] >= 0


def label_job(a):
    f, s_op, ref = a
    d = pickle.load(gzip.open(f, "rb"))
    out = []
    for di, dec in enumerate(d["decisions"]):
        v = np.array([[value(e, ref) for e in ev] for ev in dec["evals"]]).reshape(len(dec["evals"]), -1).sum(1)
        c = np.array([[(((e[:, 0] >= s_op) & (e[:, 1] >= 0)).sum(), ((e[:, 0] >= s_op) & (e[:, 1] < 0)).sum()) if len(e) else (0, 0)
                       for e in ev] for ev in dec["evals"]]).reshape(len(dec["evals"]), -1, 2).sum(1)
        for ci, key in enumerate(dec["keys"]):
            if key is not None:
                out.append((di, ci, v[ci] - v[0], c[ci, 0] - c[0, 0], c[ci, 1] - c[0, 1]))
    return int(d["scene"].split("_")[1]), d["arm"], np.asarray(out, float).reshape(-1, 5)


def scenes_of(src):
    """training scenes of the reference curve (never a closed-loop scene)."""
    import prm_deploy as DP
    return set(DP.scene_set("n93c" if src == "dec" else "full"))


def run_ref(procs, src):
    keep = scenes_of(src)
    fs = [f for f in files(src) if int(f.split("_scene_")[1].split(".")[0]) in keep]
    S, T, sc = [], [], set()
    with Pool(procs) as pool:
        for s, a, b in pool.imap_unordered(base_job, fs, chunksize=8):
            sc.add(s)
            S.append(a), T.append(b)
    assert sc == keep, (len(sc), len(keep))
    S, T = np.concatenate(S), np.concatenate(T)
    r = table(S, T)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"ref_{src}.npz", **r, n_scenes=len(sc), n_files=len(fs))
    print(f"reference: {len(sc)} scenes, {len(fs)} files, {len(S)} estimates, TP share {T.mean():.4f}")
    for x in (4, 2, 1, 0, -1, -2, -4.7):
        print(f"score {x:5.1f}: h1 {np.interp(x, r['s'], r['h1']):.3f}  h0 {np.interp(x, r['s'], r['h0']):.4f}")


def run_labels(procs, src):
    import a5_analyse as A
    meta = json.load(open(LABELS / "meta.json"))
    L = np.load(LABELS / "L.npy", mmap_mode="r")
    M = np.load(LABELS / "M.npy", mmap_mode="r")
    scene, arm = np.load(LABELS / "scene.npy"), np.load(LABELS / "arm.npy")
    ref = {k: np.load(OUT / f"ref_{src}.npz")[k] for k in ("s", "h1", "h0")}
    b = np.r_[0, np.nonzero((np.diff(scene) != 0) | (np.diff(arm) != 0))[0] + 1, len(scene)]
    where = {(int(scene[x]), int(arm[x])): (x, y) for x, y in zip(b[:-1], b[1:])}
    assert len(where) == len(b) - 1, "a (scene, arm) block is split in the label cache"
    keep = scenes_of(src)
    want = np.isin(scene, list(keep))
    U = np.full(len(scene), np.nan, np.float32)
    cols = [meta["labs"].index(c) for c in ("dTP", "dFP")]
    bad = 0
    with Pool(procs) as pool:
        for s, a, r in pool.imap_unordered(label_job, [(f, meta["s_op"], ref) for f in files(src) if int(f.split("_scene_")[1].split(".")[0]) in keep], chunksize=4):
            if not len(r):
                continue
            x, y = where[(s, A.ARMS.index(a) if a in A.ARMS else len(A.ARMS))]
            ok = y - x == len(r) and np.array_equal(np.asarray(M[x:y][:, [0, 3]]), r[:, :2].astype(int)) \
                and np.array_equal(np.asarray(L[x:y][:, cols]), r[:, 3:5].astype(np.float32))
            bad += not ok
            if ok:
                U[x:y] = r[:, 2]
    np.save(OUT / f"Uap_{src}.npy", U)
    U, dU = U[want], np.asarray(L[:, meta["labs"].index("dU")])[want]
    rep = dict(rows=int(len(U)), scenes=len(keep), missing=int(np.isnan(U).sum()), blocks_with_mismatch=int(bad), corr_with_dU=float(np.corrcoef(U, dU)[0, 1]),
               share_sign_differs=float((np.sign(U) != np.sign(dU)).mean()), mean_Uap=float(U.mean()), mean_dU=float(dU.mean()),
               share_pos_Uap=float((U > 0).mean()), share_pos_dU=float((dU > 0).mean()))
    print(json.dumps(rep, indent=1))
    json.dump(rep, open(OUT / f"labels_{src}.json", "w"), indent=1)
    sys.exit(0 if bad == 0 and rep["missing"] == 0 else 3)


# ----------------------------------------------------------------------------- one reference per split
def split_sets(src):
    """{name: training scenes}; 'all' first."""
    out = {"all": sorted(scenes_of(src))}
    if src == "v2":
        import prm_v2off as V
        out.update({n: sorted(tr) for n, (tr, _) in V.splits()[0].items()})
    else:
        import prm_align as PL
        u, f = np.array(out["all"]), PL.folds(len(out["all"]))
        out.update({f"cv{k}": u[f != k].tolist() for k in range(5)})
    assert all(set(v) <= set(out["all"]) for v in out.values())
    return out


def merge(refs):
    """knots of all reference curves and their values there: linear interpolation on the union reproduces np.interp of each."""
    s = np.unique(np.concatenate([r["s"] for r in refs]))
    return s, np.stack([np.interp(s, r["s"], r["h1"]) for r in refs], 1), np.stack([np.interp(s, r["s"], r["h0"]) for r in refs], 1)


def values(score, tp, group, n, knots, H1, H0):
    """(n, references) sums of h over the estimates of every group."""
    from scipy.sparse import csr_matrix
    x = np.clip(score, knots[0], knots[-1])
    j = np.clip(np.searchsorted(knots, x, side="right") - 1, 0, len(knots) - 2)
    w = (x - knots[j]) / (knots[j + 1] - knots[j])
    V = np.zeros((n, H1.shape[1]))
    for m, H in ((tp, H1), (~tp, H0)):
        k = int(m.sum())
        A = csr_matrix((np.r_[1 - w[m], w[m]], (np.r_[group[m], group[m]], np.r_[j[m], j[m] + 1])), shape=(n, len(knots))) if k else None
        V += A @ H if k else 0.0
    return V


_S = {}


def splits_job(f):
    d = pickle.load(gzip.open(f, "rb"))
    s, y, g, rows, n = [], [], [], [], 0
    for di, dec in enumerate(d["decisions"]):
        for ci, ev in enumerate(dec["evals"]):
            for e in ev:
                if len(e):
                    s.append(e[:, 0]), y.append(e[:, 1] >= 0), g.append(np.full(len(e), n + ci))
            if dec["keys"][ci] is not None:
                rows.append((di, ci, n + ci, n))
        n += len(dec["evals"])
    rows = np.asarray(rows, int).reshape(-1, 4)
    s, y, g = (np.concatenate(v) if v else np.zeros(0, t) for v, t in ((s, float), (y, bool), (g, int)))
    V = values(s.astype(float), y, g, n, *_S["curves"])
    cnt = np.stack([np.bincount(g[(s >= so) & (y == t)], minlength=n) for so in _S["s_op"] for t in (True, False)], 1).reshape(n, -1, 2)
    a, b = rows[:, 2], rows[:, 3]
    return int(d["scene"].split("_")[1]), d["arm"], rows[:, :2], (V[a] - V[b]).astype(np.float32), (cnt[a] - cnt[b]).astype(np.int16)


def run_splits(procs, src):
    import a5_analyse as A
    sets, names = split_sets(src), None
    names = list(sets)
    meta = json.load(open(LABELS / "meta.json"))
    p_target = json.load(open(A.ROOT / "runs/swarmwm/planning3/p3a2.json"))["p_target"]
    fs = [f for f in files(src) if int(f.split("_scene_")[1].split(".")[0]) in set(sets["all"])]
    base = {}
    with Pool(procs) as pool:
        for f, (s, a, b) in zip(fs, pool.imap(base_job, fs, chunksize=8)):
            base.setdefault(s, []).append((a, b, A.ARMS[0] in os.path.basename(f)))
    assert set(base) == set(sets["all"])
    refs, sop = [], []
    for n in names:
        S, T, B = (np.concatenate(v) for v in zip(*[(a, b, np.full(len(a), bg)) for s in sets[n] for a, b, bg in base[s]]))
        refs.append(table(S, T))
        S, T = S[B], T[B]                                           # operating score of a5_analyse.s_op_from_base on the same scenes
        o = np.argsort(-S, kind="stable")
        ok = np.nonzero(np.cumsum(T[o]) / np.arange(1, len(o) + 1) >= p_target)[0]
        sop.append(float(S[o][ok.max()]))
        print(f"{n}: {len(sets[n])} scenes, {refs[-1]['n']} estimates, s_op {sop[-1]:.3f}, h1/h0 at 0: "
              f"{np.interp(0, refs[-1]['s'], refs[-1]['h1']):.3f} {np.interp(0, refs[-1]['s'], refs[-1]['h0']):.4f}", flush=True)
    del base
    _S.update(curves=merge(refs), s_op=np.r_[meta["s_op"], sop])
    scene, arm = np.load(LABELS / "scene.npy"), np.load(LABELS / "arm.npy")
    M, L = np.load(LABELS / "M.npy", mmap_mode="r"), np.load(LABELS / "L.npy", mmap_mode="r")
    cols = [meta["labs"].index(c) for c in ("dTP", "dFP")]
    b = np.r_[0, np.nonzero((np.diff(scene) != 0) | (np.diff(arm) != 0))[0] + 1, len(scene)]
    where = {(int(scene[x]), int(arm[x])): (x, y) for x, y in zip(b[:-1], b[1:])}
    U = np.full((len(names), len(scene)), np.nan, np.float32)
    C = np.zeros((len(names), len(scene), 2), np.int16)
    bad = 0
    with Pool(procs) as pool:
        for s, a, k, v, c in pool.imap_unordered(splits_job, fs, chunksize=4):
            if not len(k):
                continue
            x, y = where[(s, A.ARMS.index(a) if a in A.ARMS else len(A.ARMS))]
            ok = y - x == len(k) and np.array_equal(np.asarray(M[x:y][:, [0, 3]]), k) and np.array_equal(np.asarray(L[x:y][:, cols]), c[:, 0].astype(np.float32))
            bad += not ok
            if ok:
                U[:, x:y], C[:, x:y] = v.T, c[:, 1:].transpose(1, 0, 2)
    want = np.isin(scene, sets["all"])
    old = np.load(OUT / f"Uap_{src}.npy")
    dif = float(np.abs(U[0, want] - old[want]).max())
    dU = np.asarray(L[:, meta["labs"].index("dU")])
    rep = dict(src=src, names=names, n_scenes=[len(sets[n]) for n in names], s_op_common=meta["s_op"], p_target=p_target, blocks_with_mismatch=int(bad),
               missing=int(np.isnan(U[:, want]).sum()), max_abs_diff_all_vs_pooled=dif, splits={})
    for i, n in enumerate(names):
        m = np.isin(scene, sets[n])
        u, o, l = U[i, m].astype(float), old[m].astype(float), C[i, m].astype(float)
        fit = np.linalg.lstsq(np.c_[l[:, 0], -l[:, 1]], u, rcond=None)[0]
        com = np.linalg.lstsq(np.c_[L[m][:, cols[0]], -L[m][:, cols[1]]].astype(float), u, rcond=None)[0]
        rep["splits"][n] = dict(s_op=sop[i], beta=float(com[1] / com[0]), beta_own_s_op=float(fit[1] / fit[0]),
                                rmse_vs_pooled=float(np.sqrt(np.mean((u - o) ** 2))), sd_pooled=float(o.std()), corr_vs_pooled=float(np.corrcoef(u, o)[0, 1]),
                                slope_on_pooled=float(np.polyfit(o, u, 1)[0]), sign_differs=float((np.sign(u) != np.sign(o)).mean()),
                                dU_changed_by_own_s_op=float((l[:, 0] - l[:, 1] != dU[m]).mean()))
    np.save(OUT / f"Uap_splits_{src}.npy", U)
    np.save(OUT / f"dTPdFP_splits_{src}.npy", C)
    json.dump(rep, open(OUT / f"Uap_splits_{src}.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))
    sys.exit(0 if bad == 0 and rep["missing"] == 0 and dif < 1e-3 else 3)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["ref", "labels", "splits"])
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--src", choices=["dec", "v2"], default="dec")
    a_ = ap.parse_args()
    dict(ref=run_ref, labels=run_labels, splits=run_splits)[a_.stage](a_.procs, a_.src)
