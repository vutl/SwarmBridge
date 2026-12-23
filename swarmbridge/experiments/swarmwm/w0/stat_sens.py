"""Statistics sensitivity for the receiver-belief / channel-regime closed-loop reports (workplan-2026-12-21.md amendment
of 23/12, item 3). POST-HOC SENSITIVITY: the preregistered analysis (rxb_closed_report.py / chan_report.py, rate
coordinates fixed at the full-sample rates) is kept as the primary reading; this script adds
  - 'rateboot': every bootstrap replicate recomputes each arm's rate coordinate (bits / rx time over the resampled
    scenes) before interpolation, so rate uncertainty enters the interval;
  - TOST at margins 0.0005 / 0.001 / 0.002 AP: equivalence if the 90% percentile interval lies within (-m, +m)
    (margins chosen after seeing the results: not confirmatory);
  - recovery ratios with the absolute numerator and denominator gaps and a flag when the denominator is unstable
    (95% lower bound <= 0.0005 AP or more than 2.5% of replicates <= 0);
  - optional charged readings: --charge_ack (ACK bits), --charge_pose (dump key pose_bits of pose-view arms, plus
    64 bit per receiver-frame for the exact-pose families named in --exact_pose; broadcast model of chan_ctl, x5 with
    --pose_unicast), and the coordination overhead of arms
    with the dump key coord (chan_ctl message models M1-M3, reported only).
Same inputs as chan_report.py; same scene resamples (default_rng(0) over sorted scene names) and metrics.
usage: python -I stat_sens.py <tag> <out.json> <arms1.json,...> <dumps,...> --p_target P --fam k=family,...
       --pairs x:b,... [--recover x,... --base S --top SC] [--charge_ack] [--charge_pose --exact_pose SG,SAB]
       [--nboot 1000] [--procs 2]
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
import chan_ctl as CC  # noqa: E402
import rxb_closed_report as RR  # noqa: E402
from plan2_analyse import family, interp  # noqa: E402

RATES = RR.RATES
METRICS = RR.METRICS
MARGINS = (0.0005, 0.001, 0.002)


def tost(d):
    lo, hi = float(np.nanquantile(d, .05)), float(np.nanquantile(d, .95))
    return dict(ci90=[lo, hi], **{f"eq_{m:g}": bool(-m < lo and hi < m) for m in MARGINS})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("out")
    ap.add_argument("arms_json")
    ap.add_argument("dumps")
    ap.add_argument("--p_target", type=float, required=True)
    ap.add_argument("--fam", required=True)
    ap.add_argument("--pairs", default="")
    ap.add_argument("--recover", default="")
    ap.add_argument("--base", default="S")
    ap.add_argument("--top", default="SC")
    ap.add_argument("--charge_ack", action="store_true")
    ap.add_argument("--charge_pose", action="store_true")
    ap.add_argument("--exact_pose", default="")
    ap.add_argument("--pose_unicast", action="store_true")
    ap.add_argument("--nboot", type=int, default=1000)
    ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    FAM = dict(x.split("=", 1) for x in a.fam.split(",") if x)
    arms, n_sc = [], None
    for p in a.arms_json.split(","):
        J = json.load(open(p))
        arms += [k for k in J["arms"] if k not in arms]
        n_sc = J["scenes"] if n_sc is None else n_sc
    arms = [k for k in arms if family(k) in FAM.values()]
    PER = {}
    for p in a.dumps.split(","):
        for s, d in pickle.load(gzip.open(p, "rb")).items():
            PER.setdefault(s, {}).update({k: v for k, v in d.items() if k in arms})
    order = sorted(s for s in PER if all(k in PER[s] for k in arms))
    assert len(order) == n_sc, (len(order), n_sc)
    RR.PER = {s: PER[s] for s in order}
    RR.P_TARGET = a.p_target
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, len(order), len(order)) for _ in range(a.nboot)]
    exact = {FAM[k] for k in a.exact_pose.split(",") if k in FAM}

    def extra_bits(d, k):
        e = 0.0
        if a.charge_ack:
            e += d["ack_bits"] if "ack_bits" in d else 16 * d["n_pkts"]
        if a.charge_pose:
            if "pose_bits" in d:
                e += d["pose_bits"] * (CC.N_POSES if a.pose_unicast else 1)
            elif family(k) in exact:
                e += CC.pose_bits_per_frame(None, a.pose_unicast) * d["frames"]
        return e
    bits = {k: np.array([RR.PER[s][k]["bits"] + extra_bits(RR.PER[s][k], k) for s in order], float) for k in arms}
    rt = {k: np.array([RR.PER[s][k]["rx_time"] for s in order], float) for k in arms}
    rate = {k: bits[k].sum() / rt[k].sum() / 1000.0 for k in arms}
    B = np.array(boots)
    rate_b = {k: bits[k][B].sum(1) / rt[k][B].sum(1) / 1000.0 for k in arms}
    with Pool(a.procs) as pool:
        res = {arm: (e, b) for arm, e, b in pool.imap_unordered(RR.job, [(k, order, boots) for k in arms])}
    fams = collections.defaultdict(list)
    for k in arms:
        fams[family(k)].append(k)
    FAM = {k: v for k, v in FAM.items() if v in fams}

    def curve(fk, bi, rateboot):
        al = fams[FAM[fk]]
        xs = [rate[k] if (bi < 0 or not rateboot) else rate_b[k][bi] for k in al]
        V = np.array([res[k][0] if bi < 0 else res[k][1][bi] for k in al])
        return np.array([[interp(xs, V[:, m], r) for m in range(len(METRICS))] for r in RATES])

    est = {f: curve(f, -1, False) for f in FAM}
    bs = {mode: {f: np.array([curve(f, b, mode == "rateboot") for b in range(a.nboot)]) for f in FAM}
          for mode in ("fixed", "rateboot")}
    q = lambda x: [float(np.nanquantile(x, .025)), float(np.nanquantile(x, .975))] if np.isfinite(x).any() \
        else [np.nan, np.nan]  # noqa: E731
    out = dict(tag=a.tag, note="post-hoc sensitivity; primary = preregistered fixed-rate analysis", scenes=len(order),
               p_target=a.p_target, rates=RATES, nboot=a.nboot, margins=MARGINS, charge_ack=a.charge_ack,
               charge_pose=a.charge_pose, pose_unicast=a.pose_unicast, exact_pose=sorted(exact), families=FAM,
               rate=dict((f, [rate[k] for k in fams[FAM[f]]]) for f in FAM), contrasts={}, recovery={}, coord={})
    for pr in [x for x in a.pairs.split(",") if x]:
        x, b = pr.split(":")
        if x not in FAM or b not in FAM:
            continue
        for i, r in enumerate(RATES):
            e = est[x][i, 0] - est[b][i, 0]
            if np.isnan(e):
                continue
            row = dict(AP=float(e))
            for mode in ("fixed", "rateboot"):
                d = bs[mode][x][:, i, 0] - bs[mode][b][:, i, 0]
                row[mode] = dict(ci95=q(d), nan_frac=float(np.mean(np.isnan(d))), **tost(d))
            out["contrasts"][f"{x} - {b} @ {r:.2f}"] = row
    for x in [x for x in a.recover.split(",") if x in FAM]:
        if a.base not in FAM or a.top not in FAM:
            break
        for i, r in enumerate(RATES):
            num, den = est[x][i, 0] - est[a.base][i, 0], est[a.top][i, 0] - est[a.base][i, 0]
            if np.isnan(num) or np.isnan(den):
                continue
            row = dict(ratio=float(num / den), num_AP=float(num), den_AP=float(den))
            for mode in ("fixed", "rateboot"):
                nb = bs[mode][x][:, i, 0] - bs[mode][a.base][:, i, 0]
                db = bs[mode][a.top][:, i, 0] - bs[mode][a.base][:, i, 0]
                dq = q(db)
                row[mode] = dict(ratio_ci95=q(nb / db), num_ci95=q(nb), den_ci95=dq,
                                 frac_den_le0=float(np.nanmean(db <= 0)),
                                 den_unstable=bool(dq[0] <= 0.0005 or np.nanmean(db <= 0) > 0.025))
            out["recovery"][f"{x} @ {r:.2f}"] = row
    for f in FAM:                     # coordination overhead (chan_ctl message models), only arms with the dump key
        for k in fams[FAM[f]]:
            c = [RR.PER[s][k].get("coord") for s in order]
            if any(x is None for x in c):
                continue
            dec = sum(x["decisions"] for x in c)
            T = float(rt[k].sum())
            out["coord"][k] = dict(decisions=dec, cands_per_dec=sum(x["n_cands"] for x in c) / dec,
                                   own_per_dec=sum(x["n_own"] for x in c) / dec,
                                   M1_kbit_s=4 * CC.BID_BITS * dec / T / 1000,
                                   M2_kbit_s=CC.CAND_BITS * sum(x["n_cands"] for x in c) / T / 1000,
                                   M3_kbit_s=CC.OWN_BITS * sum(x["n_own"] for x in c) / T / 1000,
                                   pose_kbit_s=(sum(RR.PER[s][k].get("pose_bits", 0.0) for s in order) / T / 1000))
    json.dump(out, open(a.out, "w"), indent=1)
    print(a.tag, "scenes", len(order), "families", list(FAM), flush=True)
    for k, v in out["contrasts"].items():
        fx, rb = v["fixed"], v["rateboot"]
        print(f"{k:24s} AP {v['AP']:+.5f} fixed95 [{fx['ci95'][0]:+.5f},{fx['ci95'][1]:+.5f}] "
              f"90 [{fx['ci90'][0]:+.5f},{fx['ci90'][1]:+.5f}] eq {[m for m in MARGINS if fx[f'eq_{m:g}']]} | "
              f"rateboot95 [{rb['ci95'][0]:+.5f},{rb['ci95'][1]:+.5f}] eq {[m for m in MARGINS if rb[f'eq_{m:g}']]}",
              flush=True)
    for k, v in out["recovery"].items():
        print(f"recovery {k:12s} {v['ratio']:.3f} fixed {[round(x, 3) for x in v['fixed']['ratio_ci95']]} "
              f"rateboot {[round(x, 3) for x in v['rateboot']['ratio_ci95']]} num {v['num_AP']:+.5f} den {v['den_AP']:+.5f}"
              f" unstable {v['fixed']['den_unstable']}/{v['rateboot']['den_unstable']}", flush=True)


if __name__ == "__main__":
    main()
