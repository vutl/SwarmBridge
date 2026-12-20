"""Frozen row-1 A5 models on the new UAV3D train rows (a5_gen_newrows.sh): per row / per town reading and G4 dependence.

Inputs: planning3 dumps of the round-1 run (baselines + round-1 learned arms) and of the round-2 run (round-2 learned
arms; renamed a5r2-* here so the two rounds stay separate families), the selection timebase (defines the scene order of
the dumps: sorted names of GT n timebase), and the full-pool audit (per-scene descriptors of the train scenes).
1. AP of every family interpolated at common rates (linear in kbit/s within the family, as gen_town.py), pooled per
   group (all / town / row), with a within-group scene bootstrap (200) for contrasts.
2. G4 dependence: per scene gain over own view (AP of the family's middle-threshold arm - own-view AP) for round-1 and
   round-2 gbdt S+C and greedy L0, regressed on the G4 share with detector covariates (per-UAV recall, near and far
   false detections per UAV-frame; FP = score >= 0.3 detection not matched to GT within 2 m, far = nearest GT > 4 m as
   in a5_analyse.py). Inference accounts for clustering: town fixed effects with a wild cluster bootstrap over the
   town-row cells (Rademacher, 999 draws), a pooled slope with a cluster bootstrap over the 4 towns, and within-town
   Spearman correlations. With 4 towns, town-level inference is weak; this is reported, not hidden.
Usage (WSL, from w0/): python -I newrows_analyse.py <dump_r1> <dump_r2> <selection timebase> <coverage_full.json> <out>
"""
import collections
import gzip
import json
import pickle
import re
import sys

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, ".")
import coverage2 as C2  # noqa: E402
from tracks import load_dets  # noqa: E402

W = "/home/uservutl/work/swarmwm"
V1 = "/home/uservutl/data/uav3d/v1.0"
OWN, G0 = "O-OBJT-Rc0.1", "greedy-objt-L0-Rc0.1-Osn7"
FAMS = ["greedy-objt-Rc0.1-Osn7", "q3u-Rc0.1", "a5-gbdt_SC-Rc0.1", "a5-mlp_SC-Rc0.1", "a5-mlp_S-Rc0.1",
        "a5r2-gbdt_SC-Rc0.1", "a5r2-mlp_SC-Rc0.1", "a5r2-mlp_S-Rc0.1"]
CONTR = [("a5-gbdt_SC-Rc0.1", "greedy-objt-Rc0.1-Osn7"), ("a5r2-gbdt_SC-Rc0.1", "greedy-objt-Rc0.1-Osn7"),
         ("a5r2-mlp_SC-Rc0.1", "greedy-objt-Rc0.1-Osn7"), ("a5-gbdt_SC-Rc0.1", "q3u-Rc0.1"),
         ("a5r2-gbdt_SC-Rc0.1", "a5-gbdt_SC-Rc0.1"), ("a5-gbdt_SC-Rc0.1", OWN), ("a5r2-gbdt_SC-Rc0.1", OWN),
         ("greedy-objt-Rc0.1-Osn7", OWN)]


def family(arm):
    return "-".join(x for x in arm.split("-") if not re.fullmatch(r"[LTQ]n?[0-9.e+]+", x))


def det_quality(names):
    """per scene: near / far false detections per UAV-frame (score >= 0.3, unmatched within 2 m, far = nearest GT > 4 m)."""
    g = np.load(f"{W}/gt_full/gt_tracks_train.npz")["a"]
    scenes = json.load(open(f"{V1}/v1.0-trainval/scene.json"))
    samples = {s["token"]: s for s in json.load(open(f"{V1}/v1.0-trainval/sample.json"))}
    want = set(names)
    tok2sf = {}
    for s in scenes:
        if s["name"] in want:
            t, k = s["first_sample_token"], 0
            while t:
                tok2sf[t] = (s["name"], k)
                t, k = samples[t]["next"], k + 1
    D = [load_dets(f"{W}/det_train_full", j, 0.3, tok2sf) for j in range(5)]
    out = {}
    for n in names:
        sid = int(n.split("_")[1])
        gs = g[g[:, 0] == sid]
        near = far = cnt = 0
        for f in range(20):
            xy = gs[gs[:, 2] == f][:, 3:5]
            for j in range(5):
                d = D[j][n][f]
                cnt += 1
                if not len(d):
                    continue
                d = d[np.argsort(-d[:, 2])]
                free = np.ones(len(xy), bool)
                for p in d[:, :2]:
                    if len(xy):
                        dist = np.linalg.norm(xy - p, axis=1)
                        dd = np.where(free, dist, np.inf)
                        k = int(np.argmin(dd))
                        if dd[k] <= 2.0:
                            free[k] = False
                            continue
                        nearest = float(dist.min())
                    else:
                        nearest = np.inf
                    if nearest > 4.0:
                        far += 1
                    else:
                        near += 1
        out[n] = dict(fp_near=near / cnt, fp_far=far / cnt)
    return out


def ols(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta, y - X @ beta


def main():
    d1, d2, tbp, covp, outp = sys.argv[1:6]
    rates = [0.05, 0.10, 0.15]
    p1 = pickle.load(gzip.open(d1, "rb"))
    p2 = pickle.load(gzip.open(d2, "rb"))
    per = {si: dict(p1[si]) for si in p1}
    for si in p2:
        per[si].update({a.replace("a5-", "a5r2-", 1): v for a, v in p2[si].items()})
    tb = json.load(open(tbp))
    g = np.load(f"{W}/gt_full/gt_tracks_train.npz")["a"]
    names = [n for n in sorted({f"scene_{int(s):04d}" for s in np.unique(g[:, 0])}) if n in tb]
    assert len(names) == len(per), (len(names), len(per))
    cov = json.load(open(covp))["per_scene"]
    row = {si: cov[names[si]]["row"] for si in per}
    town = {si: row[si].split("_")[0] for si in per}
    fams = collections.defaultdict(list)
    for a in per[0]:
        fams[family(a)].append(a)

    def pooled(arm, idx):
        recs = np.concatenate([per[s][arm]["recs"] for s in idx])
        n_gt = collections.Counter()
        for s in idx:
            n_gt.update(per[s][arm]["n_gt"])
        return recs, n_gt
    p_target = float(pooled(OWN, sorted(per))[0][:, 1].mean())

    def ap(arm, idx):
        r, n = pooled(arm, idx)
        return C2.pr_summary(r, n, p_target)["AP"]

    def rate(arm, idx):
        return sum(per[s][arm]["bits"] for s in idx) / sum(per[s][arm]["rx_time"] for s in idx) / 1000.0

    def at_rate(fam, idx, q):
        if fam == OWN:
            return ap(OWN, idx)
        pts = sorted((rate(a, idx), ap(a, idx)) for a in fams[fam])
        x = np.array([p[0] for p in pts]); y = np.array([p[1] for p in pts])
        return float(np.interp(q, x, y)) if x[0] <= q <= x[-1] else np.nan
    rng = np.random.default_rng(0)
    res = dict(p_target=p_target, n_scenes=len(per), groups={})
    groups = {"all": sorted(per)}
    for t in sorted(set(town.values())):
        groups[t] = sorted(s for s in per if town[s] == t)
    for r in sorted(set(row.values())):
        groups[r] = sorted(s for s in per if row[s] == r)
    for gname, idx in groups.items():
        out = dict(n=len(idx), own_AP=ap(OWN, idx), at_rate={})
        boots = [list(rng.choice(idx, len(idx))) for _ in range(200)]
        for q in rates:
            cell = {f: at_rate(f, idx, q) for f in FAMS if f in fams}
            for a, b in CONTR:
                if a not in fams or (b != OWN and b not in fams):
                    continue
                est = at_rate(a, idx, q) - at_rate(b, idx, q)
                bs = np.array([at_rate(a, bi, q) - at_rate(b, bi, q) for bi in boots], float)
                bs = bs[np.isfinite(bs)]
                cell[f"{a} - {b}"] = [est, float(np.percentile(bs, 2.5)) if len(bs) else None,
                                      float(np.percentile(bs, 97.5)) if len(bs) else None]
            out["at_rate"][str(q)] = cell
        res["groups"][gname] = out
        print(gname, len(idx), "own %.4f" % out["own_AP"],
              {q: {k: (None if v is None else (round(v, 4) if not isinstance(v, list) else [None if x is None else round(x, 4) for x in v]))
                   for k, v in c.items() if " - " in k} for q, c in out["at_rate"].items()}, flush=True)
    # ---- G4 dependence
    dq = det_quality(names)
    mids = {f: sorted(fams[f], key=lambda a: rate(a, sorted(per)))[len(fams[f]) // 2]
            for f in ("a5-gbdt_SC-Rc0.1", "a5r2-gbdt_SC-Rc0.1") if f in fams}
    sc = []
    for s in sorted(per):
        n = names[s]
        o = ap(OWN, [s])
        x = dict(scene=n, row=row[s], town=town[s], g4=cov[n]["g4"], recall_uav_mean=cov[n]["recall_uav_mean"],
                 union_recall=cov[n]["union_recall"], fp_per_uav_frame=cov[n]["fp_per_uav_frame"], own_AP=o, **dq[n],
                 gain_greedy_L0=ap(G0, [s]) - o)
        for f, a in mids.items():
            x["gain_" + f.split("-")[0] + "_" + f.split("-")[1] + "_mid"] = ap(a, [s]) - o
        sc.append(x)
    res["per_scene"] = sc
    res["g4_dependence"] = {}
    towns = sorted({x["town"] for x in sc})
    cells = sorted({x["row"] for x in sc})
    covn = ["g4", "recall_uav_mean", "fp_near", "fp_far"]
    for yk in [k for k in sc[0] if k.startswith("gain_")]:
        y = np.array([x[yk] for x in sc])
        Z = np.array([[x[c] for c in covn] for x in sc])
        Zs = (Z - Z.mean(0)) / (Z.std(0) + 1e-12)
        FE = np.array([[1.0 * (x["town"] == t) for t in towns] for x in sc])
        X = np.c_[Zs, FE]
        beta, e = ols(X, y)
        cid = np.array([cells.index(x["row"]) for x in sc])
        bs = []
        yhat = X @ beta
        for _ in range(999):
            w = rng.choice([-1.0, 1.0], len(cells))[cid]
            bb, _ = ols(X, yhat + w * e)
            bs.append(bb[: len(covn)])
        bs = np.array(bs)
        fe_model = {c: dict(beta_per_sd=float(beta[i]), ci95=[float(np.percentile(bs[:, i], 2.5)),
                                                              float(np.percentile(bs[:, i], 97.5))])
                    for i, c in enumerate(covn)}
        fe_model["town_effects"] = {t: float(beta[len(covn) + i]) for i, t in enumerate(towns)}
        # pooled slope on g4 (no FE), cluster bootstrap over towns
        Xp = np.c_[np.ones(len(y)), Zs]
        bp, _ = ols(Xp, y)
        tid = np.array([towns.index(x["town"]) for x in sc])
        bt = []
        for _ in range(999):
            pick = rng.choice(len(towns), len(towns))
            ii = np.concatenate([np.where(tid == k)[0] for k in pick])
            if len(set(tid[ii])) < 2:
                continue
            b_, _ = ols(Xp[ii], y[ii])
            bt.append(b_[1])
        within = {t: list(map(float, spearmanr([x["g4"] for x in sc if x["town"] == t],
                                               [x[yk] for x in sc if x["town"] == t]))) for t in towns}
        res["g4_dependence"][yk] = dict(
            town_fe_wild_cluster_cells=fe_model,
            pooled_g4_slope_town_cluster_bootstrap=dict(beta_per_sd=float(bp[1]), ci95=[float(np.percentile(bt, 2.5)),
                                                                                        float(np.percentile(bt, 97.5))]),
            within_town_spearman_g4=within,
            spearman_all=list(map(float, spearmanr([x["g4"] for x in sc], y))))
        print(yk, json.dumps(res["g4_dependence"][yk]["town_fe_wild_cluster_cells"]["g4"]),
              "pooled", res["g4_dependence"][yk]["pooled_g4_slope_town_cluster_bootstrap"], flush=True)
    json.dump(res, open(outp, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
