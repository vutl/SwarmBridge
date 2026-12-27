"""Deployment models of the label-scaled PRM rules for the closed loop (predictive-receiver-model.md s9.5, label-scaling.md
s8-9). prm_scale.py fitted its models on pool splits only to score held-out rows; this module trains the models that
prm_policy.action serves, from the same memory-mapped cache (prm_scale.build_cache), with the estimators, the two-half scene
cross-fitting of stage A and the threshold rule of prm_policy.train2 / prm_lossy.train (prm_policy.fit_job does the work).

Scene sets (training scenes only; the 47 closed-loop scenes -- row-1 offsets 0, 3, 6, 9 -- and every scene outside the
official train list are refused):
  full   every scene of the cache = the 639 pool scenes (686 pool minus the 47 closed-loop scenes)
  n93c   the 93 December row-1 scenes of the same cache (control: same code path as `full`, small set). The frozen models of
         prm2_closed.sh (train2) were trained on exactly these scenes (prm/v2/thresholds.json n_scenes 93, n_rows 222262);
         `compare` quantifies how close the new models are.
Rules written: AB2 [S, AB] (new, no geometry, no z), ABPRMg [S, AB, G], HYB2 [S, AB, G, z] + stage_a.pkl (24 classifiers
P(obs_k), P(fused coverage under SKIP_k), P(G+_k), P(G-_k), k over PD.K, trained on [S, AB, G]); file format of
prm_policy.train2: stage_a.pkl (cols, models, variant, nS, n_ab, n_g, train_ch 'R0', version), <rule>.pkl (rule, model,
version), thresholds json (thresholds[rule] = threshold per RATES, _mean_bits, n_rows, n_scenes).
Serving: prm_policy.action with PRM_MODELS = the output directory; the arm rule names AB2Full / ABPRMgFull / HYB2Full (set
full) and AB2N93 ... (set n93c) resolve to AB2 / ABPRMg / HYB2 (prm_policy.base_rule) so that reports keep the families apart.
Inputs follow train2 (S: nan -> 0, +-inf -> +-1e6 as prm_analyse2.build; AB and G are NaN-free in the cache).
Stages (python -I prm_deploy.py <stage> ...):
  train   <set> --out DIR --thr JSON [--order cache|frozen] [--max_scenes N (smoke only)]   env PRM_JOBS = forked workers
          (default 2). Row order: n93c is trained in the row order of the frozen models (prm_analyse2.build; the inputs are
          identical, only the order differs and HistGradientBoosting's early-stopping split / bin thresholds depend on it:
          in cache order the n93c ABPRMg differs from the frozen one by rms 0.27 = 13% of the score std on 222262 rows),
          full in cache order (scene-sorted).
  compare n93c --models DIR --thr JSON --frozen DIR --frozen_thr JSON --out JSON [--tol 1e-6]
          predictions of ABPRMg / HYB2 of the new and the frozen models on the n93c rows, thresholds, decision agreement;
          writes `differ_rules` (rules whose closed loop is worth re-running) = rules with a difference above tol
  scenes  <set>   print the scene list size / head
"""
import argparse
import gc
import hashlib
import json
import os
import pickle
import resource
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a5_analyse as AA  # noqa: E402
import prm_analyse2 as P2A  # noqa: E402
import prm_cf as PC  # noqa: E402
import prm_data as PD  # noqa: E402
import prm_policy as PP  # noqa: E402
import prm_scale as PS  # noqa: E402

MANIFEST_FULL = PS.ROOT / "runs/swarmwm/uav3d_v1_manifest_full.json"      # "train" = the 686 official train scenes of the pool
RULES_DEPLOY = ("AB2", "ABPRMg", "HYB2")
SETS = ("full", "n93c")
ZT = P2A.ZT


# ----------------------------------------------------------------------------- scene sets and checks
def scene_set(name, splits=None, dec=None):
    """sorted scene numbers of a set; `dec` (December scene list, PS.extraction_scenes()[1]) enables the n93c identity check."""
    if name not in SETS:
        raise ValueError(f"unknown scene set {name}")
    sp = splits if splits is not None else PS.make_splits()[0]
    if name == "full":
        out = PS.pool_scenes(sp)
    else:
        out = sorted(sp["n93"][0])
        if dec is not None and out != sorted(dec):
            raise AssertionError("n93 training scenes differ from the December scenes")
    return sorted(int(s) for s in out)


def check_scenes(scenes, excluded=None, manifest=None):
    """the 47 closed-loop scenes never appear; with the full UAV3D manifest (686 train scenes of the pool), every scene is
    an official TRAIN scene (val and test scenes are refused)."""
    excluded = set(PS.closed_loop_scenes() if excluded is None else excluded)
    ov = sorted(set(int(s) for s in scenes) & excluded)
    if ov:
        raise AssertionError(f"closed-loop scenes in the training set: {ov}")
    man = Path(manifest) if manifest is not None else MANIFEST_FULL
    if man.exists():
        tr = {int(n.split("_")[-1]) for n in json.load(open(man))["train"]}
        bad = sorted(set(int(s) for s in scenes) - tr)
        if bad:
            raise AssertionError(f"scenes outside the official train list: {bad[:10]}")
    return dict(n=len(scenes), excluded_overlap=0, in_train_list=man.exists())


# ----------------------------------------------------------------------------- data
def _keys(scene, arm, di, ci):
    return ((np.asarray(scene, np.int64) * 10 + np.asarray(arm, np.int64)) * 100_000 + np.asarray(di, np.int64)) * 1000 \
        + np.asarray(ci, np.int64)


def frozen_order(idx, cache=None, labels=None, labels_npz=None):
    """permutation of the cache rows `idx` (ascending cache indices) that puts them in the row order of the frozen models'
    training matrix (prm_analyse2.build: label rows of the a5 label cache npz, off >= 0, in file order). The inputs are
    identical row by row (checked on the n93c rows: max abs diff 0 after key alignment); only the order differs, and
    HistGradientBoosting early stopping / bin thresholds depend on it."""
    lab = Path(labels or PS.LABELS)
    rows = np.load(Path(cache or PS.CACHE) / "rows.npy")[idx]
    M = np.load(lab / "M.npy", mmap_mode="r")
    kc = _keys(np.load(lab / "scene.npy")[rows], np.load(lab / "arm.npy")[rows], np.asarray(M[rows, 0]), np.asarray(M[rows, 3]))
    z = np.load(labels_npz or AA.CACHE, allow_pickle=False)
    keep = z["off"] >= 0
    Mz = z["M"]
    kb = _keys(z["scene"][keep], z["arm"][keep], Mz[keep, 0], Mz[keep, 3])
    srt = np.argsort(kc, kind="stable")
    pos = np.searchsorted(kc[srt], kb)
    pos[pos >= len(kc)] = 0
    hit = kc[srt][pos] == kb
    perm = srt[pos[hit]]                                    # cache position of each frozen-file row (in file order)
    if len(perm) != len(kc) or len(np.unique(perm)) != len(kc):
        raise ValueError(f"frozen row order does not cover the cache rows ({len(perm)} of {len(kc)})")
    return perm


def _drop_maps():
    """release the memory maps of the cache (their touched pages count in the RSS of this process and of forked workers)."""
    PS._D.clear()
    gc.collect()


def load_rows(scenes, cache=None, labels=None, order="cache", light=False):
    """training matrices of the scenes from the prm_scale cache, in the layout of prm_policy._T: one float32 buffer XA =
    [S, AB, G] (S, AB, G are column views of it), targets Y (n, K, 4) with NaN where a target is undefined, dU, decision ids,
    mean message bits of the rows (prm_policy mb). light: only idx (cache rows in training order), scene, gid, U, mb."""
    D = PS.data(cache)
    lab = Path(labels or PS.LABELS)
    idx = PS.rows_of(D, scenes)
    n = len(idx)
    if n == 0:
        raise SystemExit("no rows")
    if order == "frozen":                  # row order of prm_policy.train2 (control against the frozen models)
        idx = idx[frozen_order(idx, cache, lab)]
    elif order != "cache":
        raise ValueError(order)
    XA = Y = None
    if not light:
        nS, nAB, nG = (D[k].shape[1] for k in ("S", "AB", "G"))
        XA = np.empty((n, nS + nAB + nG), np.float32)
        XA[:, :nS] = _s_clean(D["S"][idx])
        XA[:, nS:nS + nAB] = np.asarray(D["AB"][idx])
        XA[:, nS + nAB:] = np.asarray(D["G"][idx])
        if not np.isfinite(XA).all():
            raise ValueError("non-finite inputs in the cache rows")
        Z = np.asarray(D["Z"][idx])
        Y = np.full((n, len(PD.K), len(ZT)), np.nan, np.float32)
        for c, (t, k) in enumerate(PS.ZCOLS):
            Y[:, k, ZT.index(t)] = np.where(Z[:, c] < 0, np.nan, Z[:, c]).astype(np.float32)
        del Z
    scene = np.asarray(D["scene"][idx]).astype(np.int64)
    rows = np.load(Path(cache or PS.CACHE) / "rows.npy")[idx]
    bits = np.asarray(np.load(lab / "M.npy", mmap_mode="r")[rows, 4]).astype(np.float64)
    gid = np.unique(np.asarray(D["gid"][idx]), return_inverse=True)[1].ravel()
    U = np.asarray(D["U"][idx], np.float64)
    out = dict(U=U, scene=scene, gid=gid, mb=float(bits.mean()), idx=idx)
    if not light:
        out.update(XA=XA, S=XA[:, :nS], AB=XA[:, nS:nS + nAB], G=XA[:, nS + nAB:], Y=Y)
    del D
    _drop_maps()
    return out


def _s_clean(S):
    """S as train2 / prm_analyse2.build: nan -> 0, +-inf -> +-1e6 (float32)."""
    return np.nan_to_num(np.asarray(S, np.float32), nan=0.0, posinf=1e6, neginf=-1e6)


def design_matrix(rule, idx, Zm=None, cache=None):
    """float64 stage-B design of the rule for the cache rows idx, filled chunk-wise from the memory maps (no float32 [S,AB,G]
    buffer next to it): the same values as prm_policy.design on [S, AB, G, z] of load_rows. Zm: cross-fitted z (n, 24)."""
    D = PS.data(cache)
    out = None
    for a in range(0, len(idx), CHUNK):
        ci = idx[a:a + CHUNK]
        S, AB, G = _s_clean(D["S"][ci]), np.asarray(D["AB"][ci]), np.asarray(D["G"][ci])
        X = PP.design(S, AB, G, None if Zm is None else np.asarray(Zm[a:a + CHUNK]), rule)
        if out is None:
            out = np.empty((len(idx), X.shape[1]), np.float64)
        out[a:a + CHUNK] = X
    del D
    _drop_maps()
    return out


def _halves(scene):
    """the two scene halves of train2 (default_rng(0).permutation of the sorted scene ids, first half)."""
    us = np.unique(scene)
    half = np.random.default_rng(0).permutation(us)[:len(us) // 2]
    return np.isin(scene, half)


# ----------------------------------------------------------------------------- fit jobs (prm_policy.fit_job, low memory)
CHUNK = 100_000
_B = {}                      # stage-B state (small: row index, dU, decision ids, mean bits, path of the cross-fitted z)


def _take64(X, sel):
    """X[sel] as a C-contiguous float64 array, filled chunk-wise (no float32 intermediate copy of the selection)."""
    idx = np.nonzero(sel)[0] if np.asarray(sel).dtype == bool else np.asarray(sel)
    out = np.empty((len(idx), X.shape[1]), np.float64)
    for a in range(0, len(idx), CHUNK):
        out[a:a + CHUNK] = X[idx[a:a + CHUNK]]
    return out


def _proba(model, X, sel):
    idx = np.nonzero(sel)[0]
    out = np.empty(len(idx))
    for a in range(0, len(idx), CHUNK):
        out[a:a + CHUNK] = model.predict_proba(np.asarray(X[idx[a:a + CHUNK]], np.float64))[:, 1]
    return out


def fit_job(a):
    """prm_policy.fit_job with the same estimators, cross-fitting and threshold rule (identical models, checked in
    test_prm_deploy.py and on the real n93c rows against the frozen models), but the float64 training matrices that
    HistGradientBoosting needs are filled directly from the float32 buffer: ('a', c) -> (stage-A model of column c, 2-fold
    cross-fitted z); ('b', rule) -> (stage-B model, thresholds). Stage A: arrays in prm_policy._T (fork-shared); stage B:
    the design is built from the cache maps in the worker (state _B) so that no process holds [S, AB, G] next to the float64
    design and sklearn's early-stopping copy of it (peak memory of the 97-column HYB2 fit)."""
    import prm_analyse as PA
    T = PP._T
    kind, x = a
    if kind == "a":
        t, j = T["cols"][x]
        y = T["Y"][:, j, T["names"].index(t)]
        ok, XA, h = ~np.isnan(y), T["XA"], T["h"]
        z = np.zeros(len(y))
        for a_, b_ in ((h, ~h), (~h, h)):
            m = PP.fit_clf(_take64(XA, a_ & ok), y[a_ & ok].astype(int))
            z[b_] = _proba(m, XA, b_)
            del m
        return PP.fit_clf(_take64(XA, ok), y[ok].astype(int)), z
    B = _B
    Zm = np.load(B["zpath"], mmap_mode="r") if B.get("zpath") else None
    Xs = design_matrix(x, B["idx"], Zm, B.get("cache"))
    del Zm
    g = PA.hgb_reg().fit(Xs, B["U"])
    s = g.predict(Xs)
    del Xs
    gid = B["gid"]
    smax = np.full(gid.max() + 1, -np.inf)
    np.maximum.at(smax, gid, s)
    row = []
    for rate in PP.RATES:
        q = min(rate * 1000 * 0.5 / B["mb"], 1.0)
        row.append(float(np.quantile(smax, 1 - q)) if q < 1 else float(smax.min() - 1))
    return g, row


# ----------------------------------------------------------------------------- training
def train(name, out, thr_path, scenes=None, cache=None, labels=None, rules=RULES_DEPLOY, order="cache", extra_rates=()):
    """models of a scene set -> out (stage_a.pkl, <rule>.pkl), thresholds -> thr_path. Returns the thresholds dict.
    order 'frozen' = row order of the frozen models (n93c control)."""
    scenes = scene_set(name) if scenes is None else sorted(int(s) for s in scenes)
    chk = check_scenes(scenes)
    d = load_rows(scenes, cache, labels, order)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cols = list(PS.ZCOLS)
    PP._T.clear()
    PP._T.update(S=d["S"], AB=d["AB"], G=d["G"], XA=d["XA"], Y=d["Y"], U=d["U"], names=list(ZT), cols=cols,
                 h=_halves(d["scene"]), mb=d["mb"], gid=d["gid"])
    P2A._G.clear()
    print(f"deploy {name}: scenes {len(scenes)} rows {len(d['U'])} decisions {int(d['gid'].max()) + 1} mean bits {d['mb']:.3f} "
          f"jobs {P2A.JOBS}", flush=True)
    ra = P2A.pmap(fit_job, [("a", c) for c in range(len(cols))])
    pickle.dump(dict(cols=cols, models={c: m for c, (m, _) in zip(cols, ra)}, variant=PP.VARIANT, nS=d["S"].shape[1],
                     n_ab=d["AB"].shape[1], n_g=d["G"].shape[1], train_ch="R0", version=PC.VERSION),
                open(out / "stage_a.pkl", "wb"))
    zpath = out / "z_crossfit.tmp.npy"
    base_rates, PP.RATES = PP.RATES, tuple(extra_rates) + tuple(PP.RATES)      # read by fit_job in the forked workers
    np.save(zpath, np.column_stack([z for _, z in ra]))
    del ra
    n_rows, n_dec, mb = len(d["U"]), int(d["gid"].max()) + 1, d["mb"]
    _B.clear()
    _B.update(idx=d["idx"], U=d["U"], gid=d["gid"], mb=d["mb"], zpath=str(zpath), cache=cache)
    PP._T.clear()                                        # stage A is done: stage B reads the maps itself (see fit_job)
    d = None
    gc.collect()
    thr = {"_mean_bits": mb}
    for rule, (g, row) in zip(rules, P2A.pmap(fit_job, [("b", r) for r in rules])):
        pickle.dump(dict(rule=rule, model=g, version=PC.VERSION), open(out / f"{rule}.pkl", "wb"))
        thr[rule] = row
        print(name, rule, row, flush=True)
    zpath.unlink()
    _B.clear()
    peak = dict(parent_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                largest_child_mb=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024)
    Path(thr_path).parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(design="predictive-receiver-model.md s9.5 / label-scaling.md s9 (prm_deploy.py)", set=name, version=PC.VERSION,
                   rates_kbit_s=PP.RATES, thresholds=thr, n_rows=int(n_rows), n_scenes=int(len(scenes)),
                   n_decisions=n_dec, row_order=order, scenes_sha1=hashlib.sha1(json.dumps(scenes).encode()).hexdigest(),
                   checks=chk, peak_rss=peak, rules=list(rules), jobs=P2A.JOBS), open(thr_path, "w"), indent=1)
    PP.RATES = base_rates
    print("peak RSS (MB)", json.dumps(peak), flush=True)
    return thr


# ----------------------------------------------------------------------------- comparison with the frozen models
def _scores(adir, rule, S, AB, G):
    """what prm_policy.action computes for the rows: stage-A z (final models) if the rule uses it, then the rule model."""
    A = pickle.load(open(Path(adir) / "stage_a.pkl", "rb"))
    g = pickle.load(open(Path(adir) / f"{rule}.pkl", "rb"))["model"]
    Z = None
    if rule in PP.Z_RULES:
        XA = np.c_[S, AB, G]
        Z = np.column_stack([A["models"][c].predict_proba(XA)[:, 1] for c in A["cols"]])
    return g.predict(PP.design(S, AB, G, Z, rule))


def _choice(score, gid, thr):
    """chosen row (global index) per decision, -1 = SKIP: argmax score of the decision if it exceeds thr."""
    order = np.lexsort((-score, gid))
    g = gid[order]
    first = np.r_[True, g[1:] != g[:-1]]
    top = order[first]
    return np.where(score[top] > thr, top, -1)


def compare(models, thr_json, frozen, frozen_thr, out=None, tol=1e-6, rules=("ABPRMg", "HYB2"), scenes=None, cache=None,
            labels=None):
    scenes = scene_set("n93c") if scenes is None else scenes
    d = load_rows(scenes, cache, labels)         # scoring rows: order irrelevant
    new_t, old_t = json.load(open(thr_json)), json.load(open(frozen_thr))
    res = dict(n_rows=int(len(d["U"])), n_scenes=len(scenes), frozen_n_rows=old_t.get("n_rows"), frozen_n_scenes=old_t.get("n_scenes"),
               new_n_rows=new_t.get("n_rows"), mean_bits_new=new_t["thresholds"]["_mean_bits"],
               mean_bits_frozen=old_t["thresholds"]["_mean_bits"], tol=tol, rules={})
    differ = []
    for rule in rules:
        a = _scores(models, rule, d["S"], d["AB"], d["G"])
        b = _scores(frozen, rule, d["S"], d["AB"], d["G"])
        ta, tb = new_t["thresholds"][rule], old_t["thresholds"][rule]
        dd = a - b
        agree = {}
        for r, x, y in zip(PP.RATES, ta, tb):
            ca, cb = _choice(a, d["gid"], x), _choice(b, d["gid"], y)
            agree[str(r)] = dict(decision_agreement=float((ca == cb).mean()), send_frac_new=float((ca >= 0).mean()),
                                 send_frac_frozen=float((cb >= 0).mean()))
        m = dict(max_abs_score_diff=float(np.abs(dd).max()), rms_score_diff=float(np.sqrt((dd ** 2).mean())),
                 score_corr=float(np.corrcoef(a, b)[0, 1]), score_std_frozen=float(b.std()),
                 thr_new=[float(x) for x in ta], thr_frozen=[float(x) for x in tb],
                 max_abs_thr_diff=float(np.max(np.abs(np.asarray(ta) - np.asarray(tb)))), agreement=agree)
        m["identical"] = bool(m["max_abs_score_diff"] <= tol and m["max_abs_thr_diff"] <= tol)
        if not m["identical"]:
            differ.append(rule)
        res["rules"][rule] = m
        print(rule, json.dumps({k: v for k, v in m.items() if k not in ("agreement", "thr_new", "thr_frozen")}), flush=True)
    res["differ_rules"] = differ
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(out, "w"), indent=1)
    return res


# ----------------------------------------------------------------------------- cli
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["train", "compare", "scenes"])
    ap.add_argument("set", choices=list(SETS))
    ap.add_argument("--out")
    ap.add_argument("--thr")
    ap.add_argument("--models")
    ap.add_argument("--frozen")
    ap.add_argument("--frozen_thr")
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--order", choices=["cache", "frozen"], default=None,
                    help="training row order (default: frozen for n93c = control of the frozen models, cache for full)")
    ap.add_argument("--max_scenes", type=int, default=0, help="smoke runs only: first N scenes of the set")
    a = ap.parse_args()
    dec = PS.extraction_scenes()[1]
    sc = scene_set(a.set, dec=dec)
    check_scenes(sc)
    if a.max_scenes:
        sc = sc[:a.max_scenes]
    if a.stage == "scenes":
        print(json.dumps(dict(set=a.set, n=len(sc), head=sc[:5], tail=sc[-3:])))
    elif a.stage == "train":
        train(a.set, a.out, a.thr, scenes=sc, order=a.order or ("frozen" if a.set == "n93c" else "cache"),
              extra_rates=(0.015,) if a.set == "full" else ())      # one higher threshold, for closed-loop rates near 0.10
    else:
        r = compare(a.models, a.thr, a.frozen, a.frozen_thr, out=a.out, tol=a.tol, scenes=sc)
        print("differ_rules", r["differ_rules"], flush=True)


if __name__ == "__main__":
    main()
