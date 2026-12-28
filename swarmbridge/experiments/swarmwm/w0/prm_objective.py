"""Objective alignment of the PRM rules (review of Report 2, item 3; predictive-receiver-model.md s10).

Stage `realised` (existing closed-loop dumps only, nothing is simulated): the utility the rules were trained on,
dTP - dFP at the operating score s_op, is measured in the closed loop as (TP - FP) of the rule minus (TP - FP) of the
receiver without communication (arm O-OBJT-Rc0.1 of the same scenes), per decision (receiver x frame), with its parts by
receiver group G1..G5, next to AP / F1 / G4 of the same arms. Families are interpolated at the same actual rates and
bootstrapped over scenes exactly as chan_report.py. The nominal rate of every threshold (fitted send fraction) is listed
next to the realised rate (rate calibration).
usage: python -I prm_objective.py realised [--procs 3] [--nboot 1000]  -> runs/swarmwm/prm/objective/realised.json
"""
import argparse
import collections
import gzip
import json
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plan2_analyse import family, interp  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
W = Path("/home/uservutl/work/swarmwm")
OUT = ROOT / "runs/swarmwm/prm/objective"
RATES = (0.08, 0.10, 0.12, 0.15)
UM = ("dU", "dTP", "dFP", "dTP_G1", "dTP_G2", "dTP_G3", "dG4", "dTP_G5", "send")      # per decision, vs no communication
AM = ("AP", "F1", "G4_at_p")
NOCOMM = "O-OBJT-Rc0.1"
V = "-CHR0-Vack"
FAM = dict(S="a5-rxb_S-Rc0.1", SAB="a5-rxb_SAB-Rc0.1", SC="a5-rxb_SC-Rc0.1", greedy="greedy-objt-Rc0.1-Osn7", q3u="q3u-Rc0.1",
           AB2_full=f"a5-prm_AB2Full-Rc0.1{V}", ABPRMg_full=f"a5-prm_ABPRMgFull-Rc0.1{V}", HYB2_full=f"a5-prm_HYB2Full-Rc0.1{V}",
           ABPRMg_frozen=f"a5-prm_ABPRMg-Rc0.1{V}", HYB2_frozen=f"a5-prm_HYB2-Rc0.1{V}")
PAIRS = [("ABPRMg_full", "ABPRMg_frozen"), ("HYB2_full", "HYB2_frozen"), ("AB2_full", "SAB"), ("HYB2_full", "ABPRMg_full"),
         ("HYB2_frozen", "ABPRMg_frozen"), ("ABPRMg_full", "AB2_full"), ("ABPRMg_frozen", "SAB"), ("SAB", "S"), ("SC", "ABPRMg_full"),
         ("SC", "ABPRMg_frozen"), ("SC", "SAB"), ("ABPRMg_frozen", "q3u"), ("ABPRMg_frozen", "greedy"), ("SC", "greedy"), ("SC", "q3u"),
         ("greedy", "q3u")]


def dumps(tag):
    cd = [W / "w0/planning3_p3base.pkl.gz", W / "w0/planning3_p3a2.pkl.gz", W / "rxb/closed_design.pkl.gz"] if tag == "design" \
        else [W / "a5/gen_oof.pkl.gz", W / "rxb/closed_oof.pkl.gz"]
    return cd + [W / f"prm/v2_scale_closed/dumps/closed_R0_{tag}_full_{r}.pkl.gz" for r in ("AB2", "ABPRMg", "HYB2")] \
        + [W / f"prm/v2/dumps/closed_R0_{tag}_{r}.pkl.gz" for r in ("ABPRMg", "HYB2")]


def counts(recs, s_op):
    """[TP, FP, TP_G1 .. TP_G5] of the estimates reported at the operating score."""
    m = recs[:, 0] >= s_op
    tp = m & (recs[:, 1] == 1)
    return np.r_[tp.sum(), (m & ~tp).sum(), [(tp & (recs[:, 2] == g)).sum() for g in (1, 2, 3, 4, 5)]].astype(float)


def scene_vector(d, d0, s_op):
    """per-scene sums of UM (not yet divided by the number of decisions)."""
    c = counts(d["recs"], s_op) - counts(d0["recs"], s_op)
    return np.r_[c[0] - c[1], c[0], c[1], c[2:7], d["n_pkts"]]


def load(tag):
    want = set(FAM.values())
    per = {}
    for p in dumps(tag):
        for s, d in pickle.load(gzip.open(p, "rb")).items():
            per.setdefault(int(s), {}).update({k: v for k, v in d.items() if family(k) in want or k == NOCOMM})
    return per


def ap_job(a):
    import rxb_closed_report as RR
    arm, order, boots = a
    ix = [RR.METRICS.index(m) for m in AM]
    return arm, RR.metrics(arm, order)[ix], np.array([RR.metrics(arm, [order[k] for k in b])[ix] for b in boots])


def realised(procs, nboot):
    import rxb_closed_report as RR
    s_op = float(json.load(open(W / "a5/scale/cache/meta.json"))["s_op"])
    res = dict(design="predictive-receiver-model.md s10", s_op=s_op, nboot=nboot, rates=RATES, sets={})
    nominal = {}
    for f, p in (("full", "scale_closed/thresholds_full.json"), ("frozen", "thresholds.json")):
        J = json.load(open(ROOT / "runs/swarmwm/prm/v2" / p))
        rt = list(J["rates_kbit_s"])
        for r in ("AB2", "ABPRMg", "HYB2"):
            if r in J["thresholds"]:
                nominal[f"{r}_{f}"] = {("%.5g" % t).replace("-", "n"): x for t, x in zip(J["thresholds"][r], rt + [0.015])}
    # OOF and design use their own p_target (as in the reports); `all` (47 scenes) is reported for dU only
    for tag in ("oof", "design"):
        per = load(tag)
        arms = sorted(set.union(*[set(d) for d in per.values()]) - {NOCOMM})
        order = sorted(per)
        assert all(k in per[s] for s in order for k in arms + [NOCOMM]), "incomplete dumps"
        RR.PER = per
        RR.P_TARGET = json.load(open(ROOT / f"runs/swarmwm/rxb/matched_{tag}.json"))["p_target"]
        rng = np.random.default_rng(0)
        boots = [rng.integers(0, len(order), len(order)) for _ in range(nboot)]
        rate = {k: sum(per[s][k]["bits"] for s in order) / sum(per[s][k]["rx_time"] for s in order) / 1000.0 for k in arms}
        U = {k: np.array([scene_vector(per[s][k], per[s][NOCOMM], s_op) for s in order]) for k in arms}
        nd = np.array([per[s][NOCOMM]["frames"] for s in order], float)
        W_ = np.stack([np.bincount(b, minlength=len(order)) for b in boots]).astype(float)
        with Pool(procs) as pool:
            ap = {a: (e, b) for a, e, b in pool.imap_unordered(ap_job, [(k, order, boots) for k in arms])}
        est, bs = {}, {}
        for k in arms:
            est[k] = np.r_[U[k].sum(0) / nd.sum(), ap[k][0]]
            bs[k] = np.c_[(W_ @ U[k]) / (W_ @ nd)[:, None], ap[k][1]]
        names = list(UM) + list(AM)
        fams = collections.defaultdict(list)
        for k in arms:
            fams[family(k)].append(k)
        F = {f: fams[v] for f, v in FAM.items() if v in fams}

        def curve(al, get):
            xs = [rate[k] for k in al]
            V_ = np.array([get(k) for k in al])
            return np.array([[interp(xs, V_[:, m], r) for m in range(len(names))] for r in RATES])
        E = {f: curve(al, lambda k: est[k]) for f, al in F.items()}
        B = {f: np.array([curve(al, lambda k, b=b: bs[k][b]) for b in range(nboot)]) for f, al in F.items()}
        q = lambda x: [float(np.nanquantile(x, .025)), float(np.nanquantile(x, .975))] if np.isfinite(x).any() else [None, None]  # noqa: E731
        o = dict(scenes=len(order), decisions=int(nd.sum()), points={}, levels={}, contrasts={})
        for f, al in F.items():
            o["points"][f] = [dict(arm=k, kbit_s=rate[k], nominal=nominal.get(f, {}).get(_t(k)), **dict(zip(names, map(float, est[k]))))
                              for k in sorted(al, key=lambda k: rate[k])]
            o["levels"][f] = {f"{r:.2f}": dict(zip(names, map(float, E[f][i]))) for i, r in enumerate(RATES)}
        for x, b in PAIRS:
            if x in F and b in F:
                for i, r in enumerate(RATES):
                    if np.isfinite(E[x][i] - E[b][i]).any():
                        d = B[x][:, i] - B[b][:, i]
                        o["contrasts"][f"{x} - {b} @ {r:.2f}"] = {n: [float(E[x][i, j] - E[b][i, j])] + q(d[:, j])
                                                                   for j, n in enumerate(names)}
        res["sets"][tag] = o
        print(tag, "done", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "realised.json", "w"), indent=1)


def _t(arm):
    """threshold token of an arm name ('T0.12' -> '0.12')."""
    return next((x[1:] for x in arm.split("-") if x[:1] == "T"), None)


def linear():
    """first-order AP change (prm_aplab.influence of the no-communication curve) against the measured AP gain, over all arms of
    the OOF dumps (diagnostic on evaluation scenes; nothing here enters training) -> linear.json."""
    import prm_aplab as PL
    s_op = float(json.load(open(W / "a5/scale/cache/meta.json"))["s_op"])
    per = load("oof")
    order = sorted(per)
    pool = lambda a: np.concatenate([per[s][a]["recs"] for s in order])  # noqa: E731
    n_gt = sum(sum(per[s][NOCOMM]["n_gt"].values()) for s in order)
    nd = sum(per[s][NOCOMM]["frames"] for s in order)
    b = pool(NOCOMM)
    ref = PL.table(b[:, 0], b[:, 1] == 1)
    ev = lambda r: np.c_[r[:, 0], np.where(r[:, 1] == 1, 0, -1)]  # noqa: E731

    def ap(r):
        t = r[np.argsort(-r[:, 0]), 1]
        p = np.cumsum(t) / np.arange(1, len(t) + 1)
        return float(np.sum(t * np.maximum.accumulate(p[::-1])[::-1]) / n_gt)
    v0, a0, c0, rows = PL.value(ev(b), ref), ap(b), counts(b, s_op), []
    for a in sorted(set.intersection(*[set(per[s]) for s in order]) - {NOCOMM}):
        r = pool(a)
        c = counts(r, s_op) - c0
        rows.append(dict(arm=a, dAP=ap(r) - a0, dAP_linear=(PL.value(ev(r), ref) - v0) / n_gt, dTP=c[0] / nd, dFP=c[1] / nd))
    A = np.array([[x["dAP"], x["dAP_linear"], x["dTP"], x["dFP"]] for x in rows])
    out = dict(n_arms=len(rows), AP_nocomm=a0, corr_linear=float(np.corrcoef(A[:, 0], A[:, 1])[0, 1]),
               corr_dU=float(np.corrcoef(A[:, 0], A[:, 2] - A[:, 3])[0, 1]), arms=rows,
               price={str(x): float(-np.interp(x, ref["s"], ref["h0"]) / np.interp(x, ref["s"], ref["h1"])) for x in (2, 1, 0, -1, -2, -4)})
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT / "linear.json", "w"), indent=1)
    print({k: v for k, v in out.items() if k != "arms"})


if __name__ == "__main__":
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("stage", choices=["realised", "linear"])
    ap_.add_argument("--procs", type=int, default=3)
    ap_.add_argument("--nboot", type=int, default=1000)
    a_ = ap_.parse_args()
    realised(a_.procs, a_.nboot) if a_.stage == "realised" else linear()
