"""PRM offline analysis, version 2 (predictive-receiver-model.md s9): counterfactual targets of prm_cf.py and the
matched-input direct utility baseline. Rows, utility labels, offset folds, cross-fitting and metrics as prm_analyse.

stages (python -I prm_analyse2.py <stage>):
  audit    label error of version 1 against version 2 on the same rows: disagreement of SKIP coverage and gain, overall
           and separately for executed / non-executed candidates (non-executed split by whether any message was executed
           at the decision), per horizon; own-or-held proxy against fused and matched coverage; prevalence of G+ / G-;
           with PRM_V1 (dir of the preserved version-1 files): the recomputed version-1 labels equal the stored ones.
  offline  stage A: P(obs), P(fused coverage | SKIP), P(G+), P(G-) per horizon on [S, AB, G], cross-fitted;
           stage B (A5 utility GBDT, dU labels), all arms with identical rows, folds, labels and estimator:
             S, S+AB, S+PRMg [S,G], S+AB+PRMg [S,AB,G] (direct utility on exactly the stage-A inputs),
             S+PRM [S,z], S+AB+PRM [S,AB,z], S+AB+PRMg+PRM [S,AB,G,z] (hybrid),
             diagnostics (privileged): S+C, S+Z (true future z), S+AB+PRMg+Z (true z on top of the matched inputs);
           each arm twice: the declared fixed hyperparameters, and the same grid (GRID) tuned per arm and outer fold on
           2 inner scene halves of the training folds (tuned results are reported next to the fixed ones).
Environment: PRM_OUT (version-2 files), PRM_JOBS (forked worker processes, 1 thread each), PRM_CH only R0 here.
Output runs/swarmwm/prm/v2/{label_audit,offline_R0}.json; per-scene curves for the contrasts in the npz next to it.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a5_analyse as AA  # noqa: E402
import prm_analyse as PA  # noqa: E402
import prm_cf as PC  # noqa: E402
import prm_data as PD  # noqa: E402
import rxb_analyse as RA  # noqa: E402
import rxbelief as RB  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
RES = Path(os.environ.get("PRM_RES", str(ROOT / "runs/swarmwm/prm/v2")))
JOBS = int(os.environ.get("PRM_JOBS", "2"))
ZT = ("obs", "fcov0", "fgp", "fgn")
QS = RA.QS
FIXED = dict(learning_rate=0.05, max_iter=300)
GRID = [FIXED,
        dict(learning_rate=0.05, max_iter=300, max_leaf_nodes=15, l2_regularization=1.0),
        dict(learning_rate=0.05, max_iter=300, max_leaf_nodes=63, min_samples_leaf=50),
        dict(learning_rate=0.03, max_iter=600, max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=10.0),
        dict(learning_rate=0.03, max_iter=600, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=10.0),
        dict(learning_rate=0.1, max_iter=300, max_leaf_nodes=15, min_samples_leaf=200, l2_regularization=10.0)]
CONTRASTS = [("S+AB+PRMg+PRM", "S+AB+PRMg"), ("S+AB+PRM", "S+AB+PRMg"), ("S+PRM", "S+AB+PRMg"), ("S+PRM", "S+PRMg"),
             ("S+AB+PRMg", "S+AB"), ("S+AB+PRMg", "S+PRMg"), ("S+AB+PRM", "S+AB"), ("S+AB+PRMg+PRM", "S+AB"),
             ("S+C", "S+AB+PRMg"), ("S+AB+PRMg+Z", "S+AB+PRMg")]


# ----------------------------------------------------------------------------- data
def files(suffix=""):
    out = sorted(Path(PC.OUT).glob(f"prm2_scene_*{suffix}.npz"))
    return [p for p in out if p.stem.count("_") == 2 + suffix.count("_")]


def load_v2(D):
    """inputs X (n, V, K, IN), targets Y (n, K, T), meta (n, 3: gid, delay, executed) aligned to the label rows D."""
    n = len(D["L"])
    idx = {(int(s), int(a), int(di), int(ci)): i for i, (s, a, di, ci) in
           enumerate(zip(D["scene"], D["arm"], D["M"][:, 0], D["M"][:, 3]))}
    X = np.full((n, len(PD.VARIANTS), len(PD.K), len(PD.IN_K)), np.nan, np.float32)
    Y = np.full((n, len(PD.K), len(PC.TARGETS)), np.nan, np.float32)
    meta = np.full((n, 3), -9, np.int32)
    hit = 0
    for p in files():
        z = np.load(p)
        if int(z["version"]) != PC.VERSION or [str(x) for x in z["targets"]] != PC.TARGETS or str(z["ch"]) != "R0":
            raise ValueError(f"{p}: not a version-{PC.VERSION} R0 target file")
        sc = int(z["scene"])
        zx, zy = z["X"], z["Y"]
        for row, m in enumerate(z["meta"]):
            i = idx.get((sc, int(m[0]), int(m[1]), int(m[2])))
            if i is not None:
                X[i], Y[i], meta[i] = zx[row], zy[row], (m[5], m[6], m[7])
                hit += 1
    print(f"PRM v2 rows joined {hit} / {n}", flush=True)
    return X, Y, meta


def build():
    D, _ = RA.load()
    Xp, Y, pm = load_v2(D)
    m = D["has"] & ~np.isnan(Xp[:, 0, 0, PD.IN_K.index("p_arr")])
    feats, labs = [str(x) for x in D["feats"]], [str(x) for x in D["labs"]]
    nS = feats.index("frames_rem") + 1
    X = np.nan_to_num(D["X"][m].astype(np.float32), nan=0.0, posinf=1e6, neginf=-1e6)
    F = np.nan_to_num(D["F"][m].astype(np.float32), nan=-1.0, posinf=1e6, neginf=-1e6)
    fi = {n: i for i, n in enumerate(RB.FEATS)}
    G = np.nan_to_num(Xp[m][:, PD.VARIANTS.index("pred")].reshape(int(m.sum()), -1), nan=-1.0)
    return dict(S=X[:, :nS], C=X[:, [feats.index(c) for c in RA.AA_FEAT_C()]], AB=F[:, [fi[n] for n in RB.F_BELIEF]],
                G=G, Y=Y[m], pm=pm[m], U=D["L"][m][:, labs.index("dU")].astype(np.float64), scene=D["scene"][m],
                arm=D["arm"][m], off=D["off"][m], M=D["M"][m])


# ----------------------------------------------------------------------------- audit
def rate_table(a, b, groups):
    """disagreement a != b with the two error directions, per group mask."""
    out = {}
    for n, m in groups.items():
        k = m & ~np.isnan(a) & ~np.isnan(b)
        c = int(k.sum())
        out[n] = dict(n=c, v1_rate=float(a[k].mean()) if c else None, v2_rate=float(b[k].mean()) if c else None,
                      disagree=float((a[k] != b[k]).mean()) if c else None,
                      v1_only=float((a[k] > b[k]).mean()) if c else None, v2_only=float((a[k] < b[k]).mean()) if c else None)
    return out


def audit():
    T = {t: j for j, t in enumerate(PC.TARGETS)}
    Ys, ms, sc = [], [], []
    v1 = dict(files=0, rows=0, mismatch=0, x_mismatch=0)
    for p in files():
        z = np.load(p)
        assert int(z["version"]) == PC.VERSION
        Ys.append(z["Y"]), ms.append(z["meta"]), sc.append(np.full(len(z["Y"]), int(z["scene"])))
        old = Path(os.environ["PRM_V1"]) / p.name.replace("prm2_", "prm_") if os.environ.get("PRM_V1") else None
        if old is not None and old.exists():
            o = np.load(old)
            OT = [str(x) for x in o["targets"]]
            assert np.array_equal(o["meta"], z["meta"][:, :7]), p
            for a, b in (("obs", "obs"), ("own", "own"), ("held", "heldL"), ("cov", "covL"), ("send", "send"),
                         ("gain", "gainL")):
                v1["mismatch"] += int((np.nan_to_num(o["Y"][:, :, OT.index(a)], nan=-1) !=
                                       np.nan_to_num(z["Y"][:, :, T[b]], nan=-1)).sum())
            v1["x_mismatch"] += int((np.nan_to_num(o["X"], nan=-1) != np.nan_to_num(z["X"], nan=-1)).sum())
            v1["files"] += 1
            v1["rows"] += len(z["Y"])
    Y, m, sc = np.concatenate(Ys), np.concatenate(ms), np.concatenate(sc)
    ex = m[:, 7] == 1
    dec = np.unique(np.c_[sc, m[:, 0], m[:, 1]], axis=0, return_inverse=True)[1].ravel()
    sent = np.zeros(dec.max() + 1, bool)
    np.logical_or.at(sent, dec, ex)
    # a decision whose executed message is not among the rows cannot occur (PAIR5 always lists it)
    grp = {"all": np.ones(len(Y), bool), "executed": ex, "non_executed": ~ex, "non_executed_other_sent": ~ex & sent[dec],
           "non_executed_none_sent": ~ex & ~sent[dec]}
    out = dict(version=PC.VERSION, n_rows=int(len(Y)), n_scenes=int(len(np.unique(sc))), v1_reproduction=v1, horizons={})
    for j, k in enumerate(PD.K):
        y = {t: Y[:, j, T[t]] for t in PC.TARGETS}
        arr = grp | {f"{n}_arrived": g & (m[:, 6] >= 0) & (m[:, 6] <= k) for n, g in grp.items()}
        h = dict(cov_skip=rate_table(y["covL"], y["cov0"], arr), gain=rate_table(y["gainL"], y["pgp"], arr),
                 gain_vs_fused=rate_table(y["gainL"], y["fgp"], arr),
                 proxy_vs_fused_skip=rate_table(y["cov0"], y["fcov0"], grp),
                 proxy_vs_fused_send=rate_table(y["cov1"], y["fcov1"], grp),
                 matched_vs_fused_skip=rate_table(y["mcov0"], y["fcov0"], grp),
                 proxy_vs_fused_gain=rate_table(y["pgp"], y["fgp"], grp),
                 prevalence={t: {n: float(np.nanmean(y[t][g])) for n, g in arr.items() if (~np.isnan(y[t][g])).any()}
                             for t in ("obs", "fcov0", "fcov1", "fgp", "fgn", "pgp", "pgn", "mgp", "mgn")})
        out["horizons"][str(k)] = h
        a, g = h["cov_skip"], h["gain"]
        print(f"k={k} cov_SKIP disagree all {a['all']['disagree']:.4f} exec {a['executed']['disagree']:.4f} non-exec "
              f"{a['non_executed']['disagree']:.4f} | gain disagree all {g['all']['disagree']:.4f} exec "
              f"{g['executed']['disagree']:.4f} non-exec {g['non_executed']['disagree']:.4f} | proxy vs fused SKIP "
              f"{h['proxy_vs_fused_skip']['all']['disagree']:.4f} | G+ {h['prevalence']['fgp']['all']:.4f} G- "
              f"{h['prevalence']['fgn']['all']:.4f}", flush=True)
    print(v1, flush=True)
    RES.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(RES / "label_audit.json", "w"), indent=1)


# ----------------------------------------------------------------------------- fits (worker functions, 1 thread each)
def clf_proba(Xtr, y, Xte):
    if len(np.unique(y)) < 2:
        return np.full(len(Xte), float(y.mean()) if len(y) else 0.0)
    return PA.hgb_clf().fit(Xtr, y).predict_proba(Xte)[:, 1]


def halves(scene_tr, seed):
    u = np.unique(scene_tr)
    half = set(np.random.default_rng(seed).permutation(u)[:len(u) // 2].tolist())
    return np.array([x in half for x in scene_tr])


_G = {}                                          # arrays shared with the forked workers (read-only)


def tr_te(f):
    te = np.isin(_G["d"]["off"], AA.FOLDS[f])
    return np.nonzero(~te)[0], np.nonzero(te)[0]


def job_a(a):
    """stage A of one target-horizon c and outer fold f: (test predictions, cross-fitted training predictions)."""
    c, f = a
    d, XA = _G["d"], _G["XA"]
    t, k = _G["cols"][c]
    y = d["Y"][:, k, PC.TARGETS.index(t)]
    ok = ~np.isnan(y)
    trs, te = tr_te(f)
    fr = trs[ok[trs]]
    p_te = clf_proba(XA[fr], y[fr].astype(int), XA[te])
    h = halves(d["scene"][trs], f)
    p_tr = np.zeros(len(trs))
    for a_, b_ in ((h, ~h), (~h, h)):
        fr = trs[a_ & ok[trs]]
        p_tr[b_] = clf_proba(XA[fr], y[fr].astype(int), XA[trs[b_]])
    return p_te, p_tr


def reg(cfg):
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(random_state=0, **cfg)


def mean_util(pred, U, gid, scene):
    """matched-rate utility per decision averaged over the send fractions QS."""
    num, den = RA.per_scene_curve(pred, U, gid, scene, QS)
    return float((num.sum(0) / den.sum()).mean())


ARMS = {"S": "S", "S+AB": "S AB", "S+PRMg": "S G", "S+AB+PRMg": "S AB G", "S+PRM": "S z", "S+AB+PRM": "S AB z",
        "S+AB+PRMg+PRM": "S AB G z", "S+C": "S C", "S+Z": "S Z", "S+AB+PRMg+Z": "S AB G Z"}


def mats(arm, f):
    """(training matrix, test matrix) of an arm for outer fold f; z of the training side is cross-fitted."""
    d = _G["d"]
    trs, te = tr_te(f)
    A, B = [], []
    for p in ARMS[arm].split():
        if p == "z":
            A.append(_G["inner"][f]), B.append(_G["oof"][te])
        else:
            X = _G["Zt"] if p == "Z" else d[p]
            A.append(X[trs]), B.append(X[te])
    return np.concatenate(A, 1), np.concatenate(B, 1)


def job_b(a):
    """stage B of one arm and outer fold: test and training predictions, chosen grid index."""
    arm, f, tune = a
    d = _G["d"]
    trs, _ = tr_te(f)
    Xtr, Xte = mats(arm, f)
    Utr, gid_tr, scene_tr = d["U"][trs], _G["gid"][trs], d["scene"][trs]
    best = 0
    if tune:
        h = halves(scene_tr, 100 + f)
        sc = []
        for cfg in GRID:
            p = np.zeros(len(Utr))
            for a_, b_ in ((h, ~h), (~h, h)):
                p[b_] = reg(cfg).fit(Xtr[a_], Utr[a_]).predict(Xtr[b_])
            sc.append(mean_util(p, Utr, gid_tr, scene_tr))
        best = int(np.argmax(sc))
    g = reg(GRID[best]).fit(Xtr, Utr)
    return g.predict(Xte), g.predict(Xtr), best


def pmap(fn, jobs):
    """fork pool (arrays in _G are shared copy-on-write), one job per task, order kept. A killed worker (out of memory)
    raises BrokenProcessPool instead of hanging; the missing jobs are then retried with one worker less."""
    if JOBS <= 1:
        return [fn(j) for j in jobs]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from concurrent.futures.process import BrokenProcessPool
    out, n_w = {}, JOBS
    while len(out) < len(jobs):
        try:
            with ProcessPoolExecutor(n_w, mp_context=mp.get_context("fork")) as ex:
                fut = {ex.submit(fn, j): n for n, j in enumerate(jobs) if n not in out}
                for x in as_completed(fut):
                    out[fut[x]] = x.result()
                    print(f"{fn.__name__} {len(out)}/{len(jobs)} {jobs[fut[x]]}", flush=True)
        except BrokenProcessPool:
            if n_w == 1:
                raise
            n_w -= 1
            print(f"{fn.__name__}: a worker was killed; retrying {len(jobs) - len(out)} jobs with {n_w} workers", flush=True)
    return [out[n] for n in range(len(jobs))]


def stage_a_all():
    d, cols = _G["d"], _G["cols"]
    jobs = [(c, f) for c in range(len(cols)) for f in range(len(AA.FOLDS))]
    oof = np.zeros((len(d["U"]), len(cols)), np.float32)
    inner = {f: np.zeros((len(tr_te(f)[0]), len(cols)), np.float32) for f in range(len(AA.FOLDS))}
    for (c, f), (pte, ptr) in zip(jobs, pmap(job_a, jobs)):
        oof[tr_te(f)[1], c] = pte
        inner[f][:, c] = ptr
    return oof, inner


def pred_metrics(cols, oof, d, names):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
    out, scene, off = {}, d["scene"], d["off"]
    dr = d["G"][:, [k * len(PD.IN_K) + PD.IN_K.index("d_r") for k in range(len(PD.K))]]
    for c, (t, k) in enumerate(cols):
        y = d["Y"][:, k, names.index(t)]
        ok = ~np.isnan(y)
        yy = y[ok].astype(int)
        if not 0 < yy.mean() < 1:
            out[f"{t}@{PD.K[k]}"] = dict(n=int(ok.sum()), rate=float(yy.mean()))
            continue
        x = np.log1p(np.maximum(dr[:, k:k + 1], 0))
        geo, base = np.zeros(len(y)), np.zeros(len(y))
        for fold in AA.FOLDS:
            te = np.isin(off, fold)
            geo[te] = LogisticRegression().fit(x[~te & ok], y[~te & ok].astype(int)).predict_proba(x[te])[:, 1]
            base[te] = y[~te & ok].mean()
        p = np.clip(oof[ok, c].astype(float), 1e-6, 1 - 1e-6)
        out[f"{t}@{PD.K[k]}"] = r = dict(
            n=int(ok.sum()), rate=float(yy.mean()), auc=float(roc_auc_score(yy, p)), auc_ci=PA.auc_ci(yy, p, scene[ok]),
            auc_geo=float(roc_auc_score(yy, geo[ok])), auc_diff_ci=PA.auc_diff_ci(yy, p, geo[ok], scene[ok]),
            brier=float(brier_score_loss(yy, p)), brier_geo=float(brier_score_loss(yy, geo[ok])),
            brier_base=float(brier_score_loss(yy, base[ok])), logloss=float(log_loss(yy, p)))
        print(f"{t}@{PD.K[k]} n={r['n']} rate={r['rate']:.4f} AUC {r['auc']:.3f} (geo {r['auc_geo']:.3f}) Brier "
              f"{r['brier']:.4f} (geo {r['brier_geo']:.4f}, base {r['brier_base']:.4f})", flush=True)
    return out


def curves_report(curves):
    base, den = curves["S"]
    cnum = curves["S+C"][0]
    glo = RA.cluster_boot((cnum - base, den))[1]                  # rec CIs are unusable where the gap CI reaches 0
    res = {}
    for n, (num, _) in curves.items():
        e, lo, hi = RA.cluster_boot((num, den))
        dS, dlo, dhi = RA.cluster_boot((num - base, den))
        gap = np.maximum(cnum.sum(0) - base.sum(0), 1e-12)        # rec = ratio of sums; read it with dS of S+C
        g = np.random.default_rng(1)
        rb = []
        for _ in range(RA.NB):
            i = g.integers(0, len(den), len(den))
            rb.append((num[i].sum(0) - base[i].sum(0)) / np.maximum(cnum[i].sum(0) - base[i].sum(0), 1e-12))
        rb = np.asarray(rb)
        res[n] = {str(q): dict(U=float(e[j]), U_lo=float(lo[j]), U_hi=float(hi[j]), dS=float(dS[j]), dS_lo=float(dlo[j]),
                               dS_hi=float(dhi[j]), rec=float((num.sum(0) - base.sum(0))[j] / gap[j]),
                               rec_lo=float(np.percentile(rb[:, j], 2.5)), rec_hi=float(np.percentile(rb[:, j], 97.5)),
                               rec_stable=bool(glo[j] > 0))
                  for j, q in enumerate(QS)}
    con = {}
    for a, b in CONTRASTS:
        if a in curves and b in curves:
            e, lo, hi = RA.cluster_boot((curves[a][0] - curves[b][0], den))
            con[f"{a} - {b}"] = {str(q): [float(e[j]), float(lo[j]), float(hi[j])] for j, q in enumerate(QS)}
    return res, con


def offline():
    d = build()
    U, scene, names = d["U"], d["scene"], PC.TARGETS
    gid = AA.groups_of(dict(scene=scene, arm=d["arm"], M=d["M"]))
    print(f"rows {len(U)}, scenes {len(np.unique(scene))}, S {d['S'].shape[1]}, AB {d['AB'].shape[1]}, G {d['G'].shape[1]}",
          flush=True)
    RES.mkdir(parents=True, exist_ok=True)
    cols = [(t, k) for t in ZT for k in range(len(PD.K))]
    _G.update(d=d, gid=gid, cols=cols, XA=np.concatenate([d["S"], d["AB"], d["G"]], 1),
              Zt=np.nan_to_num(np.stack([d["Y"][:, k, names.index(t)] for t, k in cols], 1), nan=-1.0))
    zf = Path(PC.OUT) / "stage_a_oof_R0.npz"
    key = f"v{PC.VERSION}|{ZT}|{sorted(np.unique(scene).tolist())}|{float(np.nansum(d['Y'])):.1f}"
    if zf.exists():
        z = np.load(zf)
        assert int(z["n"]) == len(U) and str(z["key"]) == key, f"{zf} belongs to other data: delete it"
        oof, inner = z["oof"], {f: z[f"inner{f}"] for f in range(len(AA.FOLDS))}
    else:
        oof, inner = stage_a_all()
        np.savez_compressed(zf, oof=oof, n=len(U), key=key, **{f"inner{f}": v for f, v in inner.items()})
    _G.update(oof=oof, inner=inner)
    pm = pred_metrics(cols, oof, d, names)
    out = dict(version=PC.VERSION, ch="R0", n_rows=int(len(U)), n_dec=int(len(np.unique(gid))), qs=list(QS),
               n_scenes=int(len(np.unique(scene))), K=list(PD.K), z_targets=list(ZT), arms=ARMS, grid=GRID, prediction=pm)
    json.dump(out, open(RES / "offline_R0.json", "w"), indent=1)
    keep = {}
    for mode in ("fixed", "tuned"):
        jobs = [(n, f, mode == "tuned") for n in ARMS for f in range(len(AA.FOLDS))]
        pred = {n: np.zeros(len(U)) for n in ARMS}
        thr, chosen = {n: [] for n in ARMS}, {n: [] for n in ARMS}
        for (n, f, _), (pte, ptr, best) in zip(jobs, pmap(job_b, jobs)):
            tr, te = tr_te(f)
            pred[n][te] = pte
            t = AA.fit_thr(ptr, U[tr], gid[tr])
            thr[n].append(AA.decision_eval(pte, U[te], gid[te], t)[0])
            chosen[n].append(best)
        curves = {n: RA.per_scene_curve(p, U, gid, scene, QS) for n, p in pred.items()}
        curves["oracle"] = RA.per_scene_curve(U, U, gid, scene, QS)
        r, con = curves_report(curves)
        out[mode] = dict(curves=r, contrasts=con, grid_choice=chosen,
                         at_thr={n: {k: float(np.mean([x[k] for x in v])) for k in v[0]} for n, v in thr.items()})
        keep |= {f"{mode}|{n}": v[0] for n, v in curves.items()} | {f"{mode}|den": curves["S"][1]}
        print(mode, json.dumps(con, indent=0), flush=True)
        json.dump(out, open(RES / "offline_R0.json", "w"), indent=1)
    np.savez_compressed(Path(PC.OUT) / "offline_curves_R0.npz", **keep)


if __name__ == "__main__":
    {"audit": audit, "offline": offline}[sys.argv[1]]()
