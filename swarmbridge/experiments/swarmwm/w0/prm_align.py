"""Objective alignment and geometry ablation on matched rows (declared in predictive-receiver-model.md s10 before evaluation).

Everything is trained on the 93 December scenes in the row order of the frozen rules of prm2_closed.sh (same rows, inputs,
estimator, stage-A models and threshold rule), so a rule differs from its frozen counterpart in exactly one thing:
  set ap   label U_ap (prm_aplab.py) instead of dU:               AB2Ap, ABPRMgAp, HYB2Ap   vs SAB, ABPRMg, HYB2 (frozen)
  set bt   label dTP - beta dFP, beta = least squares fit of U_ap on (dTP, dFP) over the training rows:  ABPRMgBt
  set apx  label U_ap for the sender-only and the privileged rule: SAp, SCAp            vs S, SC (frozen, rxb_policy.py)
  set geo  label dU, nested geometry blocks (prm_geom.py):        ABGs, ABGcv, ABGo         vs SAB (none) and ABPRMg (full)
  set geoap  label U_ap, OBJ-T positions or forecast std alone:   ABGoAp, ABGuAp            vs AB2Ap (none) and ABPRMgAp (full)
Stages:
  train    models -> PRMA_WORK/models_<set>, thresholds -> runs/swarmwm/prm/objective/thr_<set>.json; control: ABPRMg with
           label dU through this code must reproduce the frozen model (exit 3 otherwise)
  offline  5-fold scene cross-validation on the same rows: S, AB2, ABGs, ABGcv, ABGo, ABPRMg, SC (privileged) x label {dU, U_ap};
           every scorer is judged by all outcomes (dU, U_ap, dTP, dFP, far dFP, dG4 per decision) at matched send fractions
           (labels apl, btl: reference curve and beta of the training folds only, prm_aplab.py splits --src dec)
usage: python -I prm_align.py train <set>[,<set>] | offline   [--procs 2]
"""
import argparse
import json
import os
import pickle
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prm_analyse as PA  # noqa: E402
import prm_deploy as DP  # noqa: E402
import prm_geom as PG  # noqa: E402
import prm_policy as PP  # noqa: E402
import prm_scale as PS  # noqa: E402

W = Path("/home/uservutl/work/swarmwm")
WORK = Path(os.environ.get("PRMA_WORK", str(W / "prm/objective")))
RES = PS.ROOT / "runs/swarmwm/prm/objective"
FROZEN, FROZEN_THR = W / "prm/v2/models", PS.ROOT / "runs/swarmwm/prm/v2/thresholds.json"
RATES = (0.015,) + tuple(PP.RATES)
SETS = {"apx": ("S", "SC"), "ap": ("AB2", "ABPRMg", "HYB2"), "bt": ("ABPRMg",), "geo": ("ABGs", "ABGcv", "ABGo"), "geoap": ("ABGo", "ABGu")}
QS = (0.1, 0.2, 0.3, 0.5)
OUTC = ("dU", "Uap", "dTP", "dFP", "dFP_far", "dG4")
D = {}


# ----------------------------------------------------------------------------- data
def geometry(lab_rows, scene):
    """static (n, 4) and cv (n, 30) blocks of the label-cache rows, from the per-scene files of prm_geom.py."""
    st, cv = np.full((len(lab_rows), 4), np.nan, np.float32), np.full((len(lab_rows), len(PG.K), PG.NC), np.nan, np.float32)
    for s in np.unique(scene):
        z = np.load(WORK / "geom" / f"geom_{PS.sname(s)}.npz")
        i = np.nonzero(scene == s)[0]
        p = np.searchsorted(z["rows"], lab_rows[i])
        assert np.array_equal(z["rows"][p], lab_rows[i]), s
        st[i], cv[i] = z["static"][p], z["cv"][p]
    return st, cv


def load(geo=True):
    """training rows of the 93 scenes in the order of the frozen models: S, AB, G, geometry blocks, labels, decision ids."""
    d = DP.load_rows(DP.scene_set("n93c"), order="frozen")
    rows = np.load(PS.CACHE / "rows.npy")[d["idx"]]
    lab = json.load(open(PS.LABELS / "meta.json"))["labs"]
    L = np.asarray(np.load(PS.LABELS / "L.npy", mmap_mode="r")[rows], np.float64)
    Y = {k: L[:, lab.index(k)] for k in OUTC if k != "Uap"}
    Y["Uap"] = np.load(WORK / "Uap_dec.npy", mmap_mode="r")[rows].astype(np.float64)
    assert np.isfinite(Y["Uap"]).all() and np.array_equal(Y["dU"], d["U"])
    D.update(S=np.asarray(d["S"]), AB=np.asarray(d["AB"]), G=np.asarray(d["G"]), XA=d["XA"], Yz=d["Y"], Y=Y, scene=d["scene"], gid=d["gid"], mb=d["mb"],
             C=np.asarray(np.load(PS.CACHE / "C.npy", mmap_mode="r")[d["idx"]]))
    if geo:
        st, cv = geometry(rows, d["scene"])
        D["ABGs"], D["ABGcv"] = PG.block("ABGs", static=st), PG.block("ABGcv", cv=cv)
    D["ABGo"], D["ABGu"] = PG.block("ABGo", G=D["G"]), PG.block("ABGu", G=D["G"])
    D["lab_rows"] = rows


def folds(n):
    """fold of the n sorted training scenes (5-fold scene CV of the offline stage)."""
    f = np.empty(n, int)
    f[np.random.default_rng(1).permutation(n)] = np.arange(n) % 5
    return f


def design(rule):
    if rule == "S":
        return D["S"].astype(np.float64)
    if rule == "SC":
        return np.c_[D["S"], D["C"]].astype(np.float64)
    return PP.design(D["S"], D["AB"], D.get(rule, D["G"]), D.get("Z"), rule).astype(np.float64)


def beta():
    """least squares U_ap = a dTP - b dFP over the training rows; beta = b / a."""
    A = np.c_[D["Y"]["dTP"], -D["Y"]["dFP"]]
    a, b = np.linalg.lstsq(A, D["Y"]["Uap"], rcond=None)[0]
    return float(b / a), float(a)


def label(name):
    if name == "bt":
        return D["Y"]["dTP"] - beta()[0] * D["Y"]["dFP"]
    return D["Y"]["Uap"] if name in ("ap", "apx", "geoap") else D["Y"]["dU"]


# ----------------------------------------------------------------------------- deployment models
def z_job(c):
    """two-half cross-fitted stage-A prediction of target column c (prm_deploy.fit_job, final model not refitted)."""
    t, j = PS.ZCOLS[c]
    y, h = D["Yz"][:, j, DP.ZT.index(t)], D["h"]
    ok, z = ~np.isnan(y), np.zeros(len(y))
    for a, b in ((h, ~h), (~h, h)):
        z[b] = DP._proba(PP.fit_clf(DP._take64(D["XA"], a & ok), y[a & ok].astype(int)), D["XA"], b)
    return z


def fit_rule(a):
    lab, rule = a
    X = design(rule)
    g = PA.hgb_reg().fit(X, label(lab))
    s = g.predict(X)
    top = np.full(D["gid"].max() + 1, -np.inf)
    np.maximum.at(top, D["gid"], s)
    q = [min(r * 1000 * 0.5 / D["mb"], 1.0) for r in RATES]
    return g, [float(np.quantile(top, 1 - x)) if x < 1 else float(top.min() - 1) for x in q]


def train(sets, procs):
    load(geo="geo" in sets)
    fr = json.load(open(FROZEN_THR))["thresholds"]
    g, thr = fit_rule(("du", "ABPRMg"))                                 # control
    X = design("ABPRMg")
    dif = float(np.abs(g.predict(X) - pickle.load(open(FROZEN / "ABPRMg.pkl", "rb"))["model"].predict(X)).max())
    dt = float(np.abs(np.array(thr[1:]) - np.array(fr["ABPRMg"])).max())
    print(f"control: ABPRMg on dU vs frozen, max score difference {dif:.3g}, threshold difference {dt:.3g}", flush=True)
    if max(dif, dt) > 1e-9:
        sys.exit(3)
    if "ap" in sets:
        D["h"] = DP._halves(D["scene"])
        with Pool(procs) as pool:
            D["Z"] = np.column_stack(pool.map(z_job, range(len(PS.ZCOLS)), chunksize=1))
        _, t2 = fit_rule(("du", "HYB2"))
        dt = float(np.abs(np.array(t2[1:]) - np.array(fr["HYB2"])).max())
        print(f"control: HYB2 on dU vs frozen, threshold difference {dt:.3g}", flush=True)
        if dt > 1e-9:
            sys.exit(3)
    if "apx" in sets:                                                   # control: S and SC on dU vs the frozen rxb models
        for r in SETS["apx"]:
            g, t2 = fit_rule(("du", r))
            old = pickle.load(open(W / f"rxb/models/{r}.pkl", "rb"))["model"]
            ot = json.load(open(PS.ROOT / "runs/swarmwm/rxb/thresholds.json"))["thresholds"][r]
            print(f"control: {r} on dU vs frozen, max score difference {np.abs(g.predict(design(r)) - old.predict(design(r))).max():.3g}, "
                  f"threshold difference {np.abs(np.array(t2[1:]) - np.array(ot)).max():.3g}", flush=True)
    for st in sets:
        out = WORK / f"models_{st}"
        out.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(FROZEN / "stage_a.pkl", out / "stage_a.pkl")
        todo = [("du" if st == "geo" else st, r) for r in SETS[st]]
        if procs == 1:                                      # no fork: a child hangs once the parent has used OpenMP threads (30/12)
            res = [fit_rule(x) for x in todo]
        else:
            with Pool(min(procs, len(SETS[st]))) as pool:
                res = pool.map(fit_rule, todo, chunksize=1)
        th = {"_mean_bits": D["mb"]}
        for r, (g, t) in zip(SETS[st], res):
            pickle.dump(dict(rule=r, model=g, version=2, label=st), open(out / f"{r}.pkl", "wb"))
            th[r] = t
            print(st, r, [round(x, 4) for x in t], flush=True)
        RES.mkdir(parents=True, exist_ok=True)
        json.dump(dict(design="predictive-receiver-model.md s10", set=st, rates_kbit_s=RATES, thresholds=th, n_rows=len(D["scene"]),
                       n_scenes=int(len(np.unique(D["scene"]))), beta=beta()[0], beta_scale=beta()[1]), open(RES / f"thr_{st}.json", "w"), indent=1)


# ----------------------------------------------------------------------------- offline
ARMS = ("S", "AB2", "ABGs", "ABGcv", "ABGo", "ABGu", "ABPRMg", "SC")
PAIRS = [("ABPRMg", "ABGu"), ("ABGu", "AB2"), ("ABGo", "AB2"), ("ABGs", "AB2"), ("ABGcv", "ABGs"), ("ABGcv", "AB2"), ("ABGo", "ABGcv"), ("ABPRMg", "ABGo"), ("ABPRMg", "ABGcv"), ("ABPRMg", "AB2"),
         ("AB2", "S"), ("SC", "ABPRMg")]


def cv_job(a):
    lab, rule = a
    X, s = design(rule), np.zeros(len(D["gid"]))
    for k in range(5):
        te = D["fold"] == k
        if lab in ("apl", "btl", "dul", "bts"):                     # reference and beta of the training folds only
            y = D["UapCV"][k]
            assert np.isfinite(y[~te]).all()
            tp, fp = (D["Y"]["dTP"], D["Y"]["dFP"]) if lab in ("apl", "btl") else D["CntCV"][k].T     # dul, bts: their operating score too
            if lab in ("btl", "bts"):
                a_, b_ = np.linalg.lstsq(np.c_[tp[~te], -fp[~te]], y[~te], rcond=None)[0]
                y = tp - b_ / a_ * fp
            elif lab == "dul":
                y = tp - fp
        else:
            y = label(lab)
        s[te] = PA.hgb_reg().fit(X[~te], y[~te]).predict(X[te])
    return a, s


def outcome_sums(score, uniq, si):
    """{q: per-scene sums of every outcome} when the q share of decisions with the highest best score is sent."""
    gid = D["gid"]
    o = np.lexsort((-score, gid))
    top = o[np.r_[True, gid[o][1:] != gid[o][:-1]]]
    out = {}
    for q in QS:
        send = score[top] > np.quantile(score[top], 1 - q)
        out[q] = np.stack([np.bincount(si[top], weights=np.where(send, D["Y"][k][top], 0.0), minlength=len(uniq)) for k in OUTC], 1)
    return out, np.bincount(si[top], minlength=len(uniq)).astype(float)


def offline(procs, nboot=1000, only_sop=False):
    """only_sop: the four labels that test the operating score (du, dul, btl, bts) and apl, rule ABPRMg only -> align_offline93_sop.json."""
    load(geo=not only_sop)
    uniq, si = np.unique(D["scene"], return_inverse=True)
    D["fold"] = folds(len(uniq))[si]
    rep = json.load(open(WORK / "Uap_splits_dec.json"))
    D["UapCV"] = np.load(WORK / "Uap_splits_dec.npy", mmap_mode="r")[[rep["names"].index(f"cv{k}") for k in range(5)]][:, D["lab_rows"]].astype(np.float64)
    D["CntCV"] = np.load(WORK / "dTPdFP_splits_dec.npy", mmap_mode="r")[[rep["names"].index(f"cv{k}") for k in range(5)]][:, D["lab_rows"]].astype(np.float64)
    labs = ("du", "apl", "ap")
    jobs = [(lab, r) for lab in labs for r in ARMS] + [("bt", "ABPRMg"), ("btl", "ABPRMg")]
    if only_sop:
        labs, jobs = (), [(x, "ABPRMg") for x in ("du", "dul", "btl", "bts", "apl")]
    with Pool(procs) as pool:
        sc = dict(pool.imap_unordered(cv_job, jobs))
    S, nd = {}, None
    for k, s in sc.items():
        S[k], nd = outcome_sums(s, uniq, si)
    Wb = PS.boot_weights(len(uniq), nboot)
    mean = lambda v: v.sum(0) / nd.sum()  # noqa: E731
    boot = lambda v: (Wb @ v) / (Wb @ nd)[:, None]  # noqa: E731
    ci = lambda e, b: {o: [float(e[j]), *map(float, np.quantile(b[:, j], [.025, .975]))] for j, o in enumerate(OUTC)}  # noqa: E731
    con = {f"{lab}: {a} - {b}": ((lab, a), (lab, b)) for lab in labs for a, b in PAIRS}
    if only_sop:
        con = {f"ABPRMg: {x} - {y}": ((x, "ABPRMg"), (y, "ABPRMg")) for x, y in (("dul", "du"), ("bts", "btl"), ("apl", "du"), ("apl", "dul"), ("apl", "btl"), ("apl", "bts"))}
    else:
        con.update({f"{r}: {x} - {y}": ((x, r), (y, r)) for r in ARMS for x, y in (("ap", "du"), ("apl", "du"), ("apl", "ap"))})
        con["ABPRMg: apl - btl"] = (("apl", "ABPRMg"), ("btl", "ABPRMg"))
        con["ABPRMg: ap - bt"] = (("ap", "ABPRMg"), ("bt", "ABPRMg"))
        con["ABPRMg: bt - du"] = (("bt", "ABPRMg"), ("du", "ABPRMg"))
    res = dict(design="predictive-receiver-model.md s10", n_scenes=len(uniq), n_decisions=int(nd.sum()), outcomes=OUTC, qs=QS, beta=beta()[0],
               levels={f"{k[0]}:{k[1]}": {str(q): ci(mean(S[k][q]), boot(S[k][q])) for q in QS} for k in S},
               contrasts={n: {str(q): ci(mean(S[a][q] - S[b][q]), boot(S[a][q] - S[b][q])) for q in QS} for n, (a, b) in con.items()})
    res["beta_folds"] = [rep["splits"][f"cv{k}"]["beta"] for k in range(5)]
    name = "align_offline93_sop.json" if only_sop else "align_offline93_fold.json"
    res["s_op_folds"], res["s_op_frozen"] = [rep["splits"][f"cv{k}"]["s_op"] for k in range(5)], rep["s_op_common"]
    json.dump(res, open(RES / name, "w"), indent=1)
    print("wrote", RES / name, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["train", "offline", "offline_sop"])
    ap.add_argument("sets", nargs="?", default="ap,bt,geo")
    ap.add_argument("--procs", type=int, default=2)
    a_ = ap.parse_args()
    train(a_.sets.split(","), a_.procs) if a_.stage == "train" else offline(a_.procs, only_sop=a_.stage == "offline_sop")
