"""A5 scaling retrain (reports/phases/2026-12-15_cisdm/label-scaling.md s8). Training scenes only.

Stages (python -I a5scale.py <stage> ...):
  cache     labels of all 2,744 PAIR5 files (December pair5 + pair5_full) at the December s_op, written as .npy arrays
            (memory-mapped by the fit workers) to ~/work/swarmwm/a5/scale/cache/.
  fit       one job per (split, model): train on the split's training scenes, predict its test scenes, fit the
            decision threshold on training decisions; for closed-loop splits also export the model in a5policy format
            plus rate-matched thresholds. Resumable (skips finished jobs), --procs workers, completeness check.
  offline   metrics of 8a (scaling curve on E) and 8b (LORO / LOTO vs random CV), scene-cluster bootstrap.
  closed    matched-rate report of the closed loop (8c) from planning3 dumps (reused baselines + scaling runs).
  splits    print the split table (scenes per split) as json.
"""
import argparse
import collections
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
ROOT = Path(__file__).resolve().parents[4]
W = Path(os.environ.get("A5_WORK", "/home/uservutl/work/swarmwm/a5"))
SC = W / "scale"
CACHE = SC / "cache"
PRED = SC / "pred"
MODELS = SC / "models"
RES = ROOT / "runs/swarmwm/a5/scale"
SEED = 20261223
MODELS_ALL = {"gbdt_S": ("gbdt", "S"), "gbdt_SC": ("gbdt", "S+C"), "mlp_S": ("mlp", "S"), "mlp_SC": ("mlp", "S+C")}
CLOSED_RULES = ("gbdt_S", "gbdt_SC", "mlp_SC")
RATES = (0.03, 0.06, 0.09, 0.12, 0.15)
HEADS = ["dTP", "dFP", "dFP_far", "dG4", "dE_loc", "L_valid", "dU"]


def sname(x):
    return x if isinstance(x, str) else f"scene_{int(x):04d}"


def snum(x):
    return int(str(x).split("_")[-1]) if isinstance(x, str) else int(x)


# ----------------------------------------------------------------------------- scene sets and splits
def scene_sets():
    sub = json.load(open(ROOT / "runs/swarmwm/a5/subsets_full.json"))["subsets"]
    man = json.load(open(ROOT / "runs/swarmwm/uav3d_v1_manifest_full.json"))
    sub = {k: sorted(snum(x) for x in v) for k, v in sub.items()}
    cell = {snum(n): man["scenes"][n]["row"] for n in man["train"]}
    dec = sorted(int(x) for x in np.unique(np.load(W / "labels.npz")["scene"]))
    E = sorted(set(sub["686"]) - set(sub["500"]))
    return sub, cell, dec, E


def strat_folds(scenes, cell, k, seed):
    """k folds stratified by (town, row) cell: each cell's scenes in a seeded random order, dealt round robin with a
    running offset so fold sizes stay balanced across cells."""
    by = collections.defaultdict(list)
    for s in sorted(scenes):
        by[cell[s]].append(s)
    folds, off = [[] for _ in range(k)], 0
    for c in sorted(by):
        order = list(np.random.default_rng((seed, sum(map(ord, c)))).permutation(by[c]))
        for i, s in enumerate(order):
            folds[(off + i) % k].append(int(s))
        off += len(order)
    return [sorted(f) for f in folds]


def splits():
    sub, cell, dec, E = scene_sets()
    pool = sub["686"]
    out = {"n93": (dec, E)}
    for k in ("140", "300", "500"):
        out[f"s{k}"] = (sub[k], E)
    for i, f in enumerate(strat_folds(E, cell, 5, SEED)):
        out[f"e686_f{i}"] = (sorted(set(pool) - set(f)), f)
    for i, f in enumerate(strat_folds(pool, cell, 5, SEED + 1)):
        out[f"rcv_f{i}"] = (sorted(set(pool) - set(f)), f)
    for r in range(1, 6):
        te = [s for s in pool if cell[s].endswith(f"_row{r}")]
        out[f"loro_row{r}"] = (sorted(set(pool) - set(te)), te)
    for t in sorted({c.split("_")[0] for c in cell.values()}):
        te = [s for s in pool if cell[s].startswith(t + "_")]
        out[f"loto_{t}"] = (sorted(set(pool) - set(te)), te)
    for n, (tr, te) in out.items():
        assert not set(tr) & set(te), n
        assert set(tr) | set(te) <= set(pool), n
    return out


CLOSED_SPLITS = ("s140", "s300", "s500", "e686_f0", "e686_f1", "e686_f2", "e686_f3", "e686_f4")


# ----------------------------------------------------------------------------- label cache
def build_cache(procs):
    import a5_analyse as A
    files = sorted(glob.glob(str(W / "pair5" / "pair5_*.pkl.gz"))) + sorted(glob.glob(str(W / "pair5_full" / "pair5_*.pkl.gz")))
    D0 = np.load(W / "labels.npz")
    s_op = float(D0["s_op"])
    out = collections.defaultdict(list)
    feats = None
    seen = set()
    with Pool(procs) as pool:
        for scene, off, arm, L, X, M, fe in pool.imap_unordered(A.labels_file, [(f, s_op) for f in files], chunksize=4):
            key = (scene, arm)
            assert key not in seen, key
            seen.add(key)
            if feats is None:
                feats = list(fe)
            assert list(fe) == feats
            if not len(L):
                continue
            n = len(L)
            out["L"].append(L)
            out["X"].append(X)
            out["M"].append(M)
            out["scene"].append(np.full(n, snum(scene), np.int32))
            out["arm"].append(np.full(n, A.ARMS.index(arm) if arm in A.ARMS else len(A.ARMS), np.int8))
    CACHE.mkdir(parents=True, exist_ok=True)
    for k, v in out.items():
        np.save(CACHE / f"{k}.npy", np.concatenate(v))
    meta = dict(feats=feats, labs=A.LAB, s_op=s_op, n_files=len(files), n_pairs=len(seen),
                n_cands=int(sum(len(x) for x in out["L"])), n_scenes=len({k[0] for k in seen}))
    json.dump(meta, open(CACHE / "meta.json", "w"), indent=1)
    return meta


_D = {}


def data():
    if not _D:
        meta = json.load(open(CACHE / "meta.json"))
        for k in ("L", "X", "M", "scene", "arm"):
            _D[k] = np.load(CACHE / f"{k}.npy", mmap_mode="r")
        _D["meta"] = meta
        import a5_analyse as A
        _D["gid"] = A.groups_of(dict(scene=np.asarray(_D["scene"]), arm=np.asarray(_D["arm"]), M=np.asarray(_D["M"])))
    return _D


def cols_of(feats, fs):
    nS = feats.index("frames_rem") + 1
    return list(range(nS)) if fs == "S" else list(range(len(feats) - 1))


def rate_thresholds(score, gid, bits):
    """a5policy.thresholds on the given (training) decisions."""
    ng_ = np.unique(gid, return_inverse=True)[1].ravel()
    smax = np.full(ng_.max() + 1, -np.inf)
    np.maximum.at(smax, ng_, score)
    mb = float(bits.mean())
    out = []
    for rate in RATES:
        q = min(rate * 1000 * 0.5 / mb, 1.0)
        out.append(float(np.quantile(smax, 1 - q)) if q < 1 else float(smax.min() - 1))
    return out, mb


def fit_job(args):
    split, mname = args
    out = PRED / f"{split}__{mname}.npz"
    if out.exists():
        return split, mname, "exists"
    import a5_analyse as A
    from sklearn.ensemble import HistGradientBoostingRegressor
    D = data()
    feats, labs = D["meta"]["feats"], D["meta"]["labs"]
    tr_s, te_s = SPLITS[split]
    scene = np.asarray(D["scene"])
    tr = np.isin(scene, tr_s)
    te = np.isin(scene, te_s)
    kind, fs = MODELS_ALL[mname]
    cols = cols_of(feats, fs)
    X = np.nan_to_num(np.asarray(D["X"], np.float64)[:, cols], nan=0.0, posinf=1e6, neginf=-1e6)
    L = np.asarray(D["L"], np.float64)
    U = L[:, labs.index("dU")]
    obj = None
    if kind == "gbdt":
        mdl = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(X[tr], U[tr])
        s_all = mdl.predict(X[tr | te])
        obj = dict(kind="gbdt", cols=cols, model=mdl)
    else:
        import torch
        Y = L[:, [labs.index(h) for h in HEADS]]
        Xtr = X[tr]
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        ysd = Y[tr].std(0) + 1e-6
        st = {}

        def hook(net):
            st["layers"] = [(m.weight.detach().numpy().T.copy(), m.bias.detach().numpy().copy())
                            for m in net if isinstance(m, torch.nn.Linear)]
        P = A.mlp_fit_predict(Xtr, Y[tr], X[tr | te], groups=scene[tr], on_done=hook)
        s_all = P[:, HEADS.index("dU")]
        obj = dict(kind="mlp", cols=cols, mu=mu, sd=sd, ysd=ysd, layers=st["layers"], head=HEADS.index("dU"))
    sel = tr | te
    s_tr, s_te = s_all[tr[sel]], s_all[te[sel]]
    gid = D["gid"]
    thr = A.fit_thr(s_tr, U[tr], gid[tr])
    rthr, mb = rate_thresholds(s_tr, gid[tr], np.asarray(D["M"])[tr, 4].astype(float))
    PRED.mkdir(parents=True, exist_ok=True)
    tmp = PRED / f"{split}__{mname}.tmp.npz"
    np.savez(tmp, idx=np.nonzero(te)[0].astype(np.int64), score=s_te.astype(np.float64), thr=thr,
             rate_thr=np.array(rthr), mean_bits=mb, n_train=int(tr.sum()), n_train_scenes=len(tr_s))
    if split in CLOSED_SPLITS and mname in CLOSED_RULES:
        md = MODELS / split
        md.mkdir(parents=True, exist_ok=True)
        pickle.dump(obj, open(md / f"{mname}.pkl", "wb"))
        th = json.load(open(md / "thresholds.json")) if (md / "thresholds.json").exists() else {}
        th[mname] = rthr
        json.dump(th, open(md / "thresholds.json", "w"), indent=1)
    os.replace(tmp, out)
    return split, mname, "done"


SPLITS = {}


def run_fit(procs, only=None):
    SPLITS.update(splits())
    jobs = [(s, m) for s in SPLITS for m in MODELS_ALL if (only is None or s in only)]
    # closed-loop splits first (they gate the closed loop), gbdt before mlp within each
    jobs.sort(key=lambda j: (j[0] not in CLOSED_SPLITS, j[1].startswith("mlp")))
    todo = [j for j in jobs if not (PRED / f"{j[0]}__{j[1]}.npz").exists()]
    print(f"fit: {len(jobs)} jobs, {len(todo)} to do", flush=True)
    with Pool(procs, maxtasksperchild=1) as pool:
        for s, m, st in pool.imap_unordered(fit_job, todo):
            print("fit", s, m, st, flush=True)
    miss = [j for j in jobs if not (PRED / f"{j[0]}__{j[1]}.npz").exists()]
    if miss:
        print("INCOMPLETE fit:", miss[:5], len(miss), flush=True)
        sys.exit(3)
    for s in CLOSED_SPLITS:
        th = json.load(open(MODELS / s / "thresholds.json"))
        assert set(CLOSED_RULES) <= set(th), (s, th.keys())
    print("fit complete", flush=True)


# ----------------------------------------------------------------------------- offline metrics
def dec_arrays(score, U, gid, scene, thr):
    """per decision (re-indexed): scene, chosen U at thr, best U (incl. SKIP = 0), min U, top score, top-candidate U,
    within-decision Spearman (nan if not rankable)."""
    from scipy.stats import rankdata
    g = np.unique(gid, return_inverse=True)[1].ravel()
    order = np.lexsort((-score, g))
    gs = g[order]
    first = np.r_[True, gs[1:] != gs[:-1]]
    top = order[first]
    ng = g.max() + 1
    best = np.zeros(ng)
    np.maximum.at(best, g, U)
    mn = np.zeros(ng)
    np.minimum.at(mn, g, U)
    send = score[top] > thr
    chosen = np.where(send, U[top], 0.0)
    dscene = scene[top]
    sp = np.full(ng, np.nan)
    o2 = np.argsort(g, kind="stable")
    b = np.r_[0, np.nonzero(np.diff(g[o2]))[0] + 1, len(o2)]
    for k, (a, c) in enumerate(zip(b[:-1], b[1:])):
        ix = o2[a:c]
        if len(ix) >= 3 and np.ptp(U[ix]) > 0 and np.ptp(score[ix]) > 0:
            ra, rb = rankdata(score[ix]), rankdata(U[ix])
            ra -= ra.mean()
            rb -= rb.mean()
            sp[g[ix[0]]] = float((ra * rb).sum() / np.sqrt((ra ** 2).sum() * (rb ** 2).sum()))
    return dict(scene=dscene, chosen=chosen, best=best, mn=mn, top_score=score[top], top_u=U[top], sp=sp, send=send)


def scene_sums(d, uniq, qthr):
    """per-scene sums of the decision metrics (ratio estimators; utility at fixed send fractions uses the
    full-sample top-score quantiles qthr, held fixed under resampling)."""
    si = np.searchsorted(uniq, d["scene"])
    n = len(uniq)
    span = d["best"] - d["mn"]
    ok = span > 0
    nreg = np.where(ok, (d["best"] - d["chosen"]) / np.where(ok, span, 1), 0.0)
    cols = {"n_dec": np.ones_like(span), "chosen": d["chosen"], "nreg": nreg, "n_rank": ok.astype(float),
            "top1": np.isclose(d["chosen"], d["best"]).astype(float), "best": d["best"],
            "sp": np.nan_to_num(d["sp"]), "n_sp": (~np.isnan(d["sp"])).astype(float), "send": d["send"].astype(float)}
    for q, t in qthr.items():
        cols[f"u_q{q}"] = np.where(d["top_score"] > t, d["top_u"], 0.0)
    return {k: np.bincount(si, weights=v, minlength=n) for k, v in cols.items()}


def metrics_from(S, w=None):
    f = (lambda v: v.sum()) if w is None else (lambda v: (w * v).sum(axis=-1))
    n = f(S["n_dec"])
    out = dict(U_per_dec=f(S["chosen"]) / n, norm_regret=f(S["nreg"]) / f(S["n_rank"]), top1=f(S["top1"]) / n,
               within_spearman=f(S["sp"]) / f(S["n_sp"]), send_rate=f(S["send"]) / n, oracle_U_per_dec=f(S["best"]) / n)
    for k in S:
        if k.startswith("u_q"):
            out[f"U_at_send{k[3:]}"] = f(S[k]) / n
    return out


def auc_pair(score, U, gid, scene, weights_by_scene=None):
    from sklearn.metrics import roc_auc_score
    w = None if weights_by_scene is None else weights_by_scene[scene]
    out = {}
    pos = U > 0
    if 0 < pos.mean() < 1:
        out["signed_auc"] = float(roc_auc_score(pos, score, sample_weight=w))
    g = np.unique(gid, return_inverse=True)[1].ravel()
    smax = np.full(g.max() + 1, -np.inf)
    np.maximum.at(smax, g, score)
    umax = np.zeros(g.max() + 1)
    np.maximum.at(umax, g, U)
    dsc = np.zeros(g.max() + 1, np.int64)
    dsc[g] = scene
    wd = None if weights_by_scene is None else weights_by_scene[dsc]
    lab = umax > 0
    if 0 < lab.mean() < 1:
        out["send_skip_auc"] = float(roc_auc_score(lab, smax, sample_weight=wd))
    return out


def assemble(names):
    """concatenate the predictions of several splits (disjoint test sets) into one score vector over their union."""
    idx, sc, thr = [], [], []
    for n in names:
        z = np.load(PRED / f"{n}.npz")
        idx.append(z["idx"])
        sc.append(z["score"])
        thr.append(np.full(len(z["idx"]), float(z["thr"])))
    idx = np.concatenate(idx)
    o = np.argsort(idx)
    assert len(np.unique(idx)) == len(idx)
    return idx[o], np.concatenate(sc)[o], np.concatenate(thr)[o]


def evaluate(groups, nboot=1000, nboot_auc=200, seed=0):
    """groups: {label: [split__model names]} all covering the SAME candidate rows. Paired scene bootstrap."""
    D = data()
    labs = D["meta"]["labs"]
    Lall = np.asarray(D["L"])
    res, sums, ref_idx = {}, {}, None
    for lab_, names in groups.items():
        idx, score, thr = assemble(names)
        if ref_idx is None:
            ref_idx = idx
        assert np.array_equal(idx, ref_idx), lab_
        U = Lall[idx, labs.index("dU")].astype(np.float64)
        gid = D["gid"][idx]
        scene = np.asarray(D["scene"])[idx]
        # thresholds differ per fold: decisions are within one scene and one fold, so apply each row's own threshold
        d = dec_arrays(score - thr, U, gid, scene, 0.0)
        uniq = np.unique(scene)
        qthr = {q: float(np.quantile(d["top_score"], 1 - q)) for q in (0.1, 0.3)}
        sums[lab_] = (scene_sums(d, uniq, qthr), uniq, score, U, gid, scene)
    uniq = sums[next(iter(sums))][1]
    rng = np.random.default_rng(seed)
    Wb = np.stack([np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq)) for _ in range(nboot)]).astype(float)
    smap = {s: i for i, s in enumerate(uniq)}
    for lab_, (S, _, score, U, gid, scene) in sums.items():
        est = metrics_from(S)
        bs = metrics_from(S, Wb)
        res[lab_] = {k: [float(v), float(np.nanquantile(bs[k], .025)), float(np.nanquantile(bs[k], .975))] for k, v in est.items()}
        sid = np.array([smap[s] for s in scene])
        a0 = auc_pair(score, U, gid, sid)
        ab = [auc_pair(score, U, gid, sid, Wb[b]) for b in range(min(nboot_auc, nboot))]
        for k, v in a0.items():
            vals = [x[k] for x in ab if k in x]
            res[lab_][k] = [v, float(np.quantile(vals, .025)), float(np.quantile(vals, .975))]
    con = {}
    labsg = list(sums)
    for i, a in enumerate(labsg):
        for b in labsg[:i]:
            Sa, Sb = sums[a][0], sums[b][0]
            ea, eb = metrics_from(Sa), metrics_from(Sb)
            ba, bb = metrics_from(Sa, Wb), metrics_from(Sb, Wb)
            con[f"{a} - {b}"] = {k: [float(ea[k] - eb[k]), float(np.nanquantile(ba[k] - bb[k], .025)),
                                     float(np.nanquantile(ba[k] - bb[k], .975))] for k in ea}
    return dict(n_scenes=int(len(uniq)), n_cands=int(len(ref_idx)), levels=res, contrasts=con)


def run_offline(nboot):
    SPLITS.update(splits())
    out = dict(design="label-scaling.md s8", splits={k: dict(n_train_scenes=len(v[0]), n_test_scenes=len(v[1]))
                                                     for k, v in SPLITS.items()})
    out["scaling_E"] = {}
    for m in MODELS_ALL:
        groups = {"n93": [f"n93__{m}"], "s140": [f"s140__{m}"], "s300": [f"s300__{m}"], "s500": [f"s500__{m}"],
                  "686cv": [f"e686_f{i}__{m}" for i in range(5)]}
        out["scaling_E"][m] = evaluate(groups, nboot)
        print("scaling", m, {k: round(v["U_per_dec"][0], 4) for k, v in out["scaling_E"][m]["levels"].items()}, flush=True)
    out["transfer"] = {}
    rows = [f"loro_row{r}" for r in range(1, 6)]
    towns = sorted(k for k in SPLITS if k.startswith("loto_"))
    rcv = [f"rcv_f{i}" for i in range(5)]
    for m in MODELS_ALL:
        # random-CV OOF restricted to each held-out group: rebuild it by filtering the assembled rcv predictions
        out["transfer"][m] = {}
        for grp, names in (("loro", rows), ("loto", towns)):
            t = {}
            for n in names:
                te = SPLITS[n][1]
                t[n] = evaluate_pair(f"{n}__{m}", [f"{x}__{m}" for x in rcv], te, nboot)
            t["pooled"] = evaluate_pair_multi([f"{n}__{m}" for n in names], [f"{x}__{m}" for x in rcv], nboot)
            out["transfer"][m][grp] = t
        print("transfer", m, {g: round(out["transfer"][m][g]["pooled"]["contrasts"]["held - rcv"]["U_per_dec"][0], 4)
                              for g in ("loro", "loto")}, flush=True)
    RES.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(RES / "offline_scaling.json", "w"), indent=1)


def _subset_pred(names, keep_scenes):
    """write a temporary prediction restricted to keep_scenes (for pairing random-CV OOF with a held-out group)."""
    D = data()
    idx, sc, thr = assemble(names)
    m = np.isin(np.asarray(D["scene"])[idx], keep_scenes)
    return idx[m], sc[m], thr[m]


def evaluate_pair(held, rcv_names, te_scenes, nboot):
    return evaluate_pair_multi([held], rcv_names, nboot, te_scenes)


def evaluate_pair_multi(held_names, rcv_names, nboot, te_scenes=None):
    D = data()
    idx_h, s_h, t_h = assemble(held_names)
    keep = np.unique(np.asarray(D["scene"])[idx_h]) if te_scenes is None else np.asarray(te_scenes)
    idx_r, s_r, t_r = _subset_pred(rcv_names, keep)
    assert np.array_equal(idx_h, idx_r)
    tmp = SC / "tmp_pair"
    tmp.mkdir(parents=True, exist_ok=True)
    tag = f"{os.getpid()}"
    for nm, (i_, s_, t_) in (("held", (idx_h, s_h, t_h)), ("rcv", (idx_r, s_r, t_r))):
        # assemble() reads one threshold per file: store rows with per-row thresholds by shifting the score instead
        np.savez(PRED / f"_tmp_{tag}_{nm}.npz", idx=i_, score=s_ - t_, thr=0.0)
    try:
        r = evaluate({"rcv": [f"_tmp_{tag}_rcv"], "held": [f"_tmp_{tag}_held"]}, nboot, nboot_auc=100)  # -> "held - rcv"
    finally:
        for nm in ("held", "rcv"):
            os.remove(PRED / f"_tmp_{tag}_{nm}.npz")
    return r


# ----------------------------------------------------------------------------- closed-loop report (8c)
def closed_report(out_json, tb_json, dumps, rename_json, nboot=1000, keep=None):
    """dumps: comma list of planning3 --dump files over the SAME timebase (scene index si = position in sorted names
    of tb_json). rename_json: {dump_path: {"prefix": "s300", "thr": {rule: [5 thresholds]}}} for scaling runs
    (arms renamed to <prefix>-<rule>-Q<i>-Rc0.1); dumps without an entry keep their arm names, except frozen
    round-2 A5 arms that get prefix 'r2'. Scenes = intersection over dumps of scenes present."""
    from coverage2 import pr_summary
    from plan2_analyse import family, interp
    tb = json.load(open(tb_json))
    names = sorted(tb)
    ren = json.load(open(rename_json)) if rename_json else {}
    per = collections.defaultdict(dict)
    for p in dumps.split(","):
        part = pickle.load(gzip.open(p, "rb"))
        cfg = ren.get(p)
        for si, arms in part.items():
            for arm, v in arms.items():
                new = arm
                if cfg is not None:
                    if not arm.startswith("a5-"):
                        continue
                    rule, t = arm.split("-")[1], arm.split("-")[2]
                    th = cfg["thr"][rule]
                    tv = float(t[1:].replace("n", "-"))
                    q = int(np.argmin([abs(tv - x) for x in th]))
                    assert abs(th[q] - tv) <= 1e-4 * max(1.0, abs(tv)), (p, arm, th)
                    new = f"{cfg['prefix']}-{rule}-Q{q}-Rc0.1"
                elif p.endswith(("_r2.pkl.gz", "_base.pkl.gz")) and arm.startswith("a5-"):   # frozen round-2 arms
                    new = "r2-" + arm[3:]
                if keep is None or names[si] in keep:
                    per[names[si]][new] = v
    arms_all = collections.Counter(a for s in per for a in per[s])
    order = sorted(per)
    if keep is not None:
        assert set(order) == set(keep), ("scenes missing from the dumps", sorted(set(keep) - set(order))[:5])
    # 686-cv arms come from 5 fold dumps over disjoint scenes; once merged every arm must cover every scene
    arms = sorted(arms_all)
    incomplete = [a for a in arms if arms_all[a] != len(order)]
    assert not incomplete, ("arms missing on some scenes", incomplete[:5])
    ref = "O-OBJT-Rc0.1" if "O-OBJT-Rc0.1" in arms else arms[0]

    def pooled(arm, idx):
        recs = np.concatenate([per[s][arm]["recs"] for s in idx])
        n_gt = collections.Counter()
        for s in idx:
            n_gt.update(per[s][arm]["n_gt"])
        return recs, n_gt
    r_ref, _ = pooled(ref, order)
    p_target = float(r_ref[:, 1].mean())
    rate = {a: sum(per[s][a]["bits"] for s in order) / sum(per[s][a]["rx_time"] for s in order) / 1000.0 for a in arms}

    def met(a, idx):
        recs, n_gt = pooled(a, idx)
        s = pr_summary(recs, n_gt, p_target)
        return np.array([s["AP"], s["F1"], s["recall_at_p_by_group"]["G3"], s["recall_at_p_by_group"]["G4"]])
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, len(order), len(order)) for _ in range(nboot)]
    E = {a: met(a, order) for a in arms}
    B = {a: np.array([met(a, [order[k] for k in b]) for b in boots]) for a in arms}
    fams = collections.defaultdict(list)
    for a in arms:
        fams[family(a)].append(a)
    rates = (0.05, 0.08, 0.10, 0.12, 0.15)

    def curve(f, bi):
        al = fams[f]
        xs = [rate[a] for a in al]
        V = np.array([E[a] if bi < 0 else B[a][bi] for a in al])
        return np.array([[interp(xs, V[:, m], r) for m in range(4)] for r in rates])
    est = {f: curve(f, -1) for f in fams}
    bs = {f: np.array([curve(f, b) for b in range(nboot)]) for f in fams}
    M4 = ("AP", "F1", "G3_at_p", "G4_at_p")
    out = dict(scenes=len(order), scene_names=order, p_target=p_target, rates=rates,
               arms={a: dict(kbit_s=rate[a], **{m: float(E[a][j]) for j, m in enumerate(M4)}) for a in arms},
               families={f: {f"{r:.2f}": {m: float(est[f][i, j]) for j, m in enumerate(M4)} for i, r in enumerate(rates)}
                         for f in fams}, contrasts={})
    sizes = [f for f in fams if f.split("-")[0] in ("s140", "s300", "s500", "s686")]
    base = [f for f in fams if f.startswith(("greedy-objt", "q3u-", "r2-gbdt_SC"))]
    pairs = []
    for f in sizes:
        rule = f.split("-")[1]
        pre = f.split("-")[0]
        for g in sizes:
            if g.split("-")[1] == rule and g != f and (g.startswith("s140") or (pre == "s686" and g.startswith("s500"))):
                pairs.append((f, g))
        pairs += [(f, b) for b in base]
    pairs += [(f, b) for f in fams if f.startswith("r2-gbdt_SC") for b in fams if b.startswith(("greedy-objt", "q3u-"))]
    for fa, fb in pairs:
        for i, r in enumerate(rates):
            e = est[fa][i] - est[fb][i]
            if np.all(np.isnan(e)):
                continue
            d = bs[fa][:, i] - bs[fb][:, i]
            out["contrasts"][f"{fa} - {fb} @ {r:.2f}"] = {
                m: [float(e[j]), float(np.nanquantile(d[:, j], .025)), float(np.nanquantile(d[:, j], .975))]
                for j, m in enumerate(M4)}
    json.dump(out, open(out_json, "w"), indent=1)
    print("closed report", out_json, "scenes", len(order), "arms", len(arms), flush=True)


def evalsets():
    """C = E scenes of the frozen new-row run (its timebase keeps their seeds); C+ = 32 further E scenes, 8 per town,
    rows dealt round robin over the (town, row) cells that still have E scenes, seeded order inside each cell;
    efold = E-fold of every E scene (which 686-cv model predicts it). Writes RES/evalsets.json and the C+ timebase."""
    sub, cell, dec, E = scene_sets()
    sel = json.load(open(ROOT / "runs/swarmwm/a5/gen_newrows/selection.json"))["scenes"]
    C = sorted(sname(s) for s in E if sname(s) in set(sel))
    rest = [s for s in E if sname(s) not in set(sel)]
    cplus = []
    for town in sorted({cell[s].split("_")[0] for s in rest}):
        cells = collections.defaultdict(list)
        for s in rest:
            if cell[s].startswith(town + "_"):
                cells[cell[s]].append(s)
        for c in cells:
            cells[c] = list(np.random.default_rng((SEED, sum(map(ord, c)))).permutation(sorted(cells[c])))
        picked, keys = [], sorted(cells)
        while len(picked) < 8 and any(cells.values()):
            for c in keys:
                if cells[c] and len(picked) < 8:
                    picked.append(int(cells[c].pop(0)))
        cplus += picked
    cplus = sorted(sname(s) for s in cplus)
    efold = {}
    for i, f in enumerate(strat_folds(E, cell, 5, SEED)):
        for s in f:
            efold[sname(s)] = i
    tb = json.load(open(ROOT / "runs/swarmwm/data_audit/timebase_trainval_full.json"))
    assert all(s in tb for s in cplus)
    json.dump({s: tb[s] for s in cplus}, open(ROOT / "runs/swarmwm/data_audit/timebase_scale_cplus.json", "w"))
    RES.mkdir(parents=True, exist_ok=True)
    out = dict(C=C, Cplus=cplus, efold=efold, rule="label-scaling.md s8c",
               C_by_town=dict(collections.Counter(cell[snum(s)].split("_")[0] for s in C)),
               Cplus_by_cell=dict(collections.Counter(cell[snum(s)] for s in cplus)))
    json.dump(out, open(RES / "evalsets.json", "w"), indent=1)
    for nm in ("C", "Cplus"):
        json.dump(out[nm], open(RES / f"keep_{nm}.json", "w"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["cache", "fit", "offline", "closed", "splits", "evalsets"])
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--only", default=None, help="comma list of splits (fit)")
    ap.add_argument("--nboot", type=int, default=1000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--tb", default=None)
    ap.add_argument("--dumps", default=None)
    ap.add_argument("--rename", default=None)
    ap.add_argument("--keep", default=None, help="json file with a list of scene names (closed)")
    a = ap.parse_args()
    if a.stage == "cache":
        print(json.dumps(build_cache(a.procs), indent=1))
    elif a.stage == "fit":
        run_fit(a.procs, a.only.split(",") if a.only else None)
    elif a.stage == "offline":
        run_offline(a.nboot)
    elif a.stage == "evalsets":
        o = evalsets()
        print(len(o["C"]), len(o["Cplus"]), o["C_by_town"], o["Cplus_by_cell"])
    elif a.stage == "closed":
        closed_report(a.out, a.tb, a.dumps, a.rename, a.nboot, set(json.load(open(a.keep))) if a.keep else None)
    else:
        sp = splits()
        sub, cell, dec, E = scene_sets()
        print(json.dumps({k: dict(n_train=len(v[0]), n_test=len(v[1]), test=v[1] if k.startswith("e686") else None)
                          for k, v in sp.items()}, indent=1))


if __name__ == "__main__":
    main()
