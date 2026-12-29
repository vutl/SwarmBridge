"""Offline comparison of the two labels on the regenerated full pool (639 training scenes; predictive-receiver-model.md s10.7).

Direct utility rules S, AB2 [S, AB], ABPRMg [S, AB, G] and the privileged SC [S, C], label dU or U_ap, splits of prm_scale.make_splits
(47 closed-loop scenes never used): training size (93 / 300 / 500 / ~602 by CV, common test scenes E), leave one formation row
out, leave one town out, random 5-fold CV. Geometry blocks (ABGs static, ABGcv constant velocity, ABGo OBJ-T) in the random CV.
Every scorer is judged by all outcomes (dU, U_ap, dTP, dFP, far dFP, dG4 per decision) at matched send fractions, as in
prm_align.outcome_sums. Same estimator as the deployed rules. No predicted state z here.
Labels: du = dTP - dFP; apl = U_ap with the reference curve of the training scenes of the split only (prm_aplab.py splits; primary,
review of 30/12); btl = dTP - beta dFP with beta fitted on the training rows of the split against apl (ABPRMg only); ap = U_ap with
the reference pooled over all 639 scenes (first version, kept as a sensitivity analysis: held-out scenes enter the label there).
du and btl count at the frozen operating score of the deployed labels (greedy trajectories of the 93 December scenes), which some splits hold
out; dul and bts repeat them (ABPRMg only) with the operating score of the training scenes of the split (review of a5ff82e3, s10.11).
The outcome 'Uap' always uses the pooled reference: one common yardstick, never seen by the fits of du, apl, btl.
usage: python -I prm_v2off.py fit [--groups scale,rcv,geo,loro,loto] [--labs du,apl,btl,ap] [--procs 1]    (resumable, one file per fit)
       python -I prm_v2off.py eval [--nboot 1000]      -> runs/swarmwm/prm/v2n/offline_labels.json
env: PRMS_WORK, PRMS_LABELS as prm_v2_data.sh
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prm_analyse as PA  # noqa: E402
import prm_deploy as DP  # noqa: E402
import prm_geom as PG  # noqa: E402
import prm_scale as PS  # noqa: E402

W = Path("/home/uservutl/work/swarmwm")
PRED = PS.WORK / "pred_labels"
GEOM = W / "prm/objective/geom_v2"
UAP, UAPL, CNTL = W / "prm/objective/Uap_v2.npy", W / "prm/objective/Uap_splits_v2", W / "prm/objective/dTPdFP_splits_v2.npy"
OUT = PS.ROOT / "runs/swarmwm/prm/v2n"
ARMS, GEO, LABS = ("S", "AB2", "ABPRMg", "SC"), ("ABGs", "ABGcv", "ABGo", "ABGu"), ("du", "apl", "btl", "dul", "bts", "ap")
OUTC = ("dU", "Uap", "dTP", "dFP", "dFP_far", "dG4")
QS = (0.1, 0.2, 0.3, 0.5)


def splits():
    sp = PS.make_splits()[0]
    g = PS.group_splits(sp)
    bad = set(PS.closed_loop_scenes()) & {s for tr, te in sp.values() for s in list(tr) + list(te)}
    assert not bad, bad
    return sp, g


def arms_of(lab, geo=False):
    """arms fitted with a label: btl, dul, bts only for ABPRMg; the geometry blocks with du and apl."""
    if geo:
        return GEO if lab in ("du", "apl") else ()
    return ("ABPRMg",) if lab in ("btl", "dul", "bts") else ARMS


def jobs(groups, labs=LABS):
    _, g = splits()
    return [(s, lab, a) for k in groups for s in g["rcv" if k == "geo" else k] for lab in labs for a in arms_of(lab, k == "geo")]


def target(D, split, lab, tr):
    """training label of the cache rows tr, and beta for btl / bts."""
    if lab == "du":
        return np.asarray(D["U"][tr], np.float64), None
    rows = np.load(PS.CACHE / "rows.npy")[tr]
    if lab == "ap":
        return np.load(UAP, mmap_mode="r")[rows].astype(np.float64), None
    k = json.load(open(str(UAPL) + ".json"))["names"].index(split)
    y = np.load(str(UAPL) + ".npy", mmap_mode="r")[k][rows].astype(np.float64)
    if lab == "apl":
        return y, None
    if lab in ("dul", "bts"):                                       # counts at the operating score of the split
        tp, fp = np.load(CNTL, mmap_mode="r")[k][rows].astype(np.float64).T
        if lab == "dul":
            return tp - fp, None
    else:
        L = np.load(PS.LABELS / "L.npy", mmap_mode="r")[rows]
        names = json.load(open(PS.LABELS / "meta.json"))["labs"]
        tp, fp = (np.asarray(L[:, names.index(c)], np.float64) for c in ("dTP", "dFP"))
    a, b = np.linalg.lstsq(np.c_[tp, -fp], y, rcond=None)[0]
    return tp - b / a * fp, float(b / a)


def path(j):
    return PRED / ("%s__%s__%s.npz" % j)


def geometry(rows, scene, key):
    st = np.full((len(rows), 4), np.nan, np.float32) if key == "static" else np.full((len(rows), len(PG.K), PG.NC), np.nan, np.float32)
    for s in np.unique(scene):
        z = np.load(GEOM / f"geom_{PS.sname(s)}.npz")
        i = np.nonzero(scene == s)[0]
        p = np.searchsorted(z["rows"], rows[i])
        assert np.array_equal(z["rows"][p], rows[i]), s
        st[i] = z[key][p]
    return st


def design(D, idx, arm):
    """float64 design of the rule for the cache rows idx."""
    parts = [DP._s_clean(D["S"][idx])]
    if arm == "SC":
        parts.append(np.asarray(D["C"][idx]))
    elif arm != "S":
        parts.append(np.asarray(D["AB"][idx]))
        if arm == "ABPRMg":
            parts.append(np.asarray(D["G"][idx]))
        elif arm in ("ABGo", "ABGu"):
            parts.append(PG.block(arm, G=np.asarray(D["G"][idx])))
        elif arm in GEO:
            rows, sc = np.load(PS.CACHE / "rows.npy")[idx], np.asarray(D["scene"][idx])
            parts.append(PG.block(arm, static=geometry(rows, sc, "static")) if arm == "ABGs" else PG.block(arm, cv=geometry(rows, sc, "cv")))
    X = np.concatenate([np.asarray(p, np.float64) for p in parts], 1)
    assert np.isfinite(X).all(), arm
    return X


def fit_job(j):
    if path(j).exists():
        return j, "exists"
    split, lab, arm = j
    D, (sp, _) = PS.data(), splits()
    tr, te = PS.rows_of(D, sp[split][0]), PS.rows_of(D, sp[split][1])
    assert not set(sp[split][0]) & set(sp[split][1])
    y, beta = target(D, split, lab, tr)
    assert np.isfinite(y).all(), (j, int((~np.isfinite(y)).sum()))
    g = PA.hgb_reg().fit(design(D, tr, arm), y)
    s = g.predict(design(D, te, arm))
    tmp = path(j).with_suffix(".tmp%d.npz" % os.getpid())
    np.savez(tmp, idx=te.astype(np.int64), score=s, n_train=len(tr), n_scenes=len(sp[split][0]), beta=np.nan if beta is None else beta)
    os.replace(tmp, path(j))
    return j, "done"


def fit(groups, labs, procs):
    PRED.mkdir(parents=True, exist_ok=True)
    js = [j for j in jobs(groups, labs) if not path(j).exists()]
    print(f"{len(js)} fits to do", flush=True)
    with Pool(procs, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(fit_job, js):
            print("fit", *r, flush=True)
    assert all(path(j).exists() for j in jobs(groups, labs))


def gather(names, lab, arm):
    z = [np.load(path((n, lab, arm))) for n in names]
    idx = np.concatenate([x["idx"] for x in z])
    assert len(np.unique(idx)) == len(idx), "test sets overlap"
    o = np.argsort(idx)
    return idx[o], np.concatenate([x["score"] for x in z])[o]


def outcomes(D, idx):
    lab = json.load(open(PS.LABELS / "meta.json"))["labs"]
    rows = np.load(PS.CACHE / "rows.npy")[idx]
    L = np.asarray(np.load(PS.LABELS / "L.npy", mmap_mode="r")[rows], np.float64)
    Y = {k: L[:, lab.index(k)] for k in OUTC if k != "Uap"}
    Y["Uap"] = np.load(UAP, mmap_mode="r")[rows].astype(np.float64)
    return Y


def sums(Y, score, gid, si, n):
    """[q][scene, outcome] sums when the q share of decisions with the highest best score is sent (prm_align.outcome_sums)."""
    o = np.lexsort((-score, gid))
    top = o[np.r_[True, gid[o][1:] != gid[o][:-1]]]
    out = []
    for q in QS:
        send = score[top] > np.quantile(score[top], 1 - q)
        out.append(np.stack([np.bincount(si[top], weights=np.where(send, Y[k][top], 0.0), minlength=n) for k in OUTC], 1))
    return np.array(out), np.bincount(si[top], minlength=n).astype(float)


def evaluate(D, sets, pairs, nboot, keep=None):
    """sets {name: (split names, label, arm)} scored on the same rows (restricted to scenes `keep`); per decision, scene bootstrap."""
    S, nd, ref = {}, None, None
    for n, (names, lab, arm) in sets.items():
        idx, sc = gather(names, lab, arm)
        if keep is not None:
            m = np.isin(np.asarray(D["scene"][idx]), keep)
            idx, sc = idx[m], sc[m]
        if ref is None:
            ref = idx
            uniq, si = np.unique(np.asarray(D["scene"][idx]), return_inverse=True)
            gid, Y = np.asarray(D["gid"][idx]), outcomes(D, idx)
        assert np.array_equal(ref, idx), (n, "different test rows")
        S[n], nd = sums(Y, sc, gid, si, len(uniq))
    Wb = PS.boot_weights(len(uniq), nboot)
    def ci(v):
        e, b = v.sum(1) / nd.sum(), np.einsum("bs,qso->qbo", Wb, v) / (Wb @ nd)[None, :, None]
        lo, hi = np.quantile(b, [.025, .975], axis=1)
        return {str(q): {o: [float(e[i, k]), float(lo[i, k]), float(hi[i, k])] for k, o in enumerate(OUTC)} for i, q in enumerate(QS)}
    return dict(n_scenes=len(uniq), n_decisions=int(nd.sum()), levels={n: ci(S[n]) for n in S},
                contrasts={f"{a} - {b}": ci(S[a] - S[b]) for a, b in pairs})


def run_eval(nboot):
    D, (sp, g) = PS.data(), splits()
    def labs_of(names, geo=False):
        """labels whose fits are all there."""
        return [x for x in LABS if arms_of(x, geo) and all(path((n, x, a)).exists() for n in names for a in arms_of(x, geo))]
    STEP = (("AB2", "S"), ("ABPRMg", "AB2"), ("SC", "ABPRMg"))
    def pairs(pre, labs, steps=STEP, geo=False):
        """within one family of fits: input steps, label contrasts."""
        al = lambda x: arms_of(x) + (GEO if geo and arms_of(x, True) else ())  # noqa: E731
        p = [(f"{pre}{x}:{a}", f"{pre}{x}:{b}") for x in labs for a, b in steps if a in al(x) and b in al(x)]
        return p + [(f"{pre}{x}:{a}", f"{pre}{y}:{a}") for x, y in (("apl", "du"), ("apl", "btl"), ("btl", "du"), ("apl", "dul"), ("apl", "bts"), ("dul", "du"), ("bts", "btl"), ("ap", "du"), ("apl", "ap"))
                    if x in labs and y in labs for a in al(x) if a in al(y)]
    res = dict(design="predictive-receiver-model.md s10.8, s10.9", outcomes=OUTC, qs=QS, nboot=nboot, primary_label="apl", sets={})
    lv = {k: labs_of(v) for k, v in PS.SCALE_LEVELS.items()}
    lv = {k: v for k, v in lv.items() if v}
    if lv:
        s = {f"{k}|{x}:{a}": (PS.SCALE_LEVELS[k], x, a) for k in lv for x in lv[k] for a in arms_of(x)}
        p = [(f"{b}|{x}:{a}", f"{c}|{x}:{a}") for b, c in (("s300", "n93"), ("s500", "s300"), ("686cv", "s500"), ("686cv", "n93"))
             if b in lv and c in lv for x in lv[b] if x in lv[c] for a in arms_of(x)]
        for k in lv:
            p += pairs(k + "|", lv[k])
        res["sets"]["size"] = dict(evaluate(D, s, p, nboot), train_scenes={k: [len(sp[n][0]) for n in PS.SCALE_LEVELS[k]] for k in lv})
        print("size", lv, flush=True)
    rcv, lr = g["rcv"], labs_of(g["rcv"])
    lg = [x for x in labs_of(g["rcv"], True) if x in lr]
    if lg:
        s = {f"{x}:{a}": (rcv, x, a) for x in lr for a in arms_of(x) + (GEO if x in lg else ())}
        st = STEP + (("ABGs", "AB2"), ("ABGcv", "ABGs"), ("ABGo", "ABGcv"), ("ABPRMg", "ABGo"), ("ABPRMg", "ABGcv"), ("ABGcv", "AB2"), ("ABGo", "AB2"),
                     ("ABGu", "AB2"), ("ABPRMg", "ABGu"))
        q = [x for x in pairs("", lr, st, True) if x[0] in s and x[1] in s]
        res["sets"]["geometry_rcv"] = evaluate(D, s, q, nboot)
        print("geometry", lr, lg, flush=True)
    for kind in ("loro", "loto"):
        lk = [x for x in labs_of(g[kind]) if x in lr]
        if not lk:
            continue
        for n in ["pooled"] + g[kind]:
            names = g[kind] if n == "pooled" else [n]
            keep = np.array(sorted({x for m in names for x in sp[m][1]}))
            s = {f"{w}|{x}:{a}": (v, x, a) for w, v in (("held", names), ("rcv", rcv)) for x in lk for a in arms_of(x)}
            p = [(f"held|{x}:{a}", f"rcv|{x}:{a}") for x in lk for a in arms_of(x)] + pairs("held|", lk)
            res["sets"][n if n != "pooled" else f"{kind}_pooled"] = evaluate(D, s, p, nboot, keep)
        print(kind, lk, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "offline_labels.json", "w"), indent=1)
    print("wrote", OUT / "offline_labels.json", list(res["sets"]), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["fit", "eval"])
    ap.add_argument("--groups", default="scale,rcv,geo,loro,loto")
    ap.add_argument("--labs", default=",".join(LABS))
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--nboot", type=int, default=1000)
    a_ = ap.parse_args()
    fit(a_.groups.split(","), a_.labs.split(","), a_.procs) if a_.stage == "fit" else run_eval(a_.nboot)
