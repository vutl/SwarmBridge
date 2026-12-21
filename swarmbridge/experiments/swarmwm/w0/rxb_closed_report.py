"""Receiver-belief closed-loop report (receiver-belief.md s6; review of 21/12). Reads the planning3 dumps that
rxb_matched.sh analysed (no re-simulation) and adds what plan2_analyse does not give:
  - contrasts against q3uc as well as greedy-objt and q3u,
  - gap recovery (X - S) / (SC - S) with a scene-bootstrap percentile interval (same resamples for numerator and
    denominator; SC is a diagnostic with true C, not a certified upper bound),
  - false-positive / tracking decomposition: FP per received frame and TP per received frame at the full estimate
    set, precision, recall, and localisation error of TPs.
Bootstrap resamples are drawn exactly as coverage2.main (default_rng(0), over sorted scene names), so the shared
metrics reproduce runs/swarmwm/rxb/matched_<tag>.json; this is checked and printed.
usage: python -I rxb_closed_report.py <tag> <out.json> <matched_tag.json> <dump1,dump2,...> [--nboot 1000] [--procs 2]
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
from coverage2 import pr_summary  # noqa: E402
from plan2_analyse import family, interp  # noqa: E402

RATES = (0.05, 0.08, 0.10, 0.12, 0.15)
METRICS = ("AP", "F1", "G3_at_p", "G4_at_p", "precision", "recall", "FP_per_frame", "TP_per_frame", "loc_err")
X = "a5-rxb_"
FAM = {k: f"{X}{k}-Rc0.1" for k in ("S", "SL", "SAB", "SLB", "SC", "SG")}
FAM.update(greedy="greedy-objt-Rc0.1-Osn7", q3u="q3u-Rc0.1", q3uc="q3uc-Rc0.1")
PER = None
P_TARGET = None


def metrics(arm, idx):
    recs = np.concatenate([PER[s][arm]["recs"] for s in idx])
    n_gt = collections.Counter()
    for s in idx:
        n_gt.update(PER[s][arm]["n_gt"])
    frames = sum(PER[s][arm]["frames"] for s in idx)
    s = pr_summary(recs, n_gt, P_TARGET)
    tp = float(recs[:, 1].sum())
    return np.array([s["AP"], s["F1"], s["recall_at_p_by_group"]["G3"], s["recall_at_p_by_group"]["G4"],
                     s["precision"], s["recall"], (len(recs) - tp) / frames, tp / frames,
                     s["loc_err"] if s["loc_err"] is not None else np.nan])


def job(args):
    arm, order, boots = args
    return arm, metrics(arm, order), np.array([metrics(arm, [order[k] for k in b]) for b in boots])


def main():
    global PER, P_TARGET
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("out")
    ap.add_argument("matched")
    ap.add_argument("dumps")
    ap.add_argument("--nboot", type=int, default=1000)
    ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    M = json.load(open(a.matched))
    arms = list(M["arms"])
    PER = {}
    for p in a.dumps.split(","):
        for s, d in pickle.load(gzip.open(p, "rb")).items():
            PER.setdefault(s, {}).update({k: v for k, v in d.items() if k in arms})
    order = sorted(s for s in PER if all(k in PER[s] for k in arms))
    assert len(order) == M["scenes"], (len(order), M["scenes"])
    PER = {s: PER[s] for s in order}
    P_TARGET = M["p_target"]
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, len(order), len(order)) for _ in range(a.nboot)]
    rate = {k: sum(PER[s][k]["bits"] for s in order) / sum(PER[s][k]["rx_time"] for s in order) / 1000.0 for k in arms}
    with Pool(a.procs) as pool:
        res = {arm: (e, b) for arm, e, b in pool.imap_unordered(job, [(k, order, boots) for k in arms])}
    fams = collections.defaultdict(list)
    for k in arms:
        fams[family(k)].append(k)
    for f_ in [f_ for f_ in FAM if FAM[f_] not in fams]:     # e.g. SG before its closed-loop run exists
        FAM.pop(f_)

    def curve(fk, bi):          # interpolated metric vector of family fk at every rate, estimate (bi < 0) or boot
        al = fams[FAM[fk]]
        xs = [rate[k] for k in al]
        V = np.array([res[k][0] if bi < 0 else res[k][1][bi] for k in al])
        return np.array([[interp(xs, V[:, m], r) for m in range(len(METRICS))] for r in RATES])

    est = {f: curve(f, -1) for f in FAM}
    bs = {f: np.array([curve(f, b) for b in range(a.nboot)]) for f in FAM}
    q = lambda x: [float(np.nanquantile(x, .025)), float(np.nanquantile(x, .975))]  # noqa: E731
    out = dict(tag=a.tag, scenes=len(order), p_target=P_TARGET, rates=RATES, metrics=METRICS, nboot=a.nboot,
               levels={}, contrasts={}, recovery={}, check={})
    for f in FAM:
        out["levels"][f] = {f"{r:.2f}": {m: float(est[f][i, j]) for j, m in enumerate(METRICS)} for i, r in enumerate(RATES)}
    pairs = [(x, "S") for x in ("SL", "SAB", "SLB", "SC", "SG")]
    pairs += [(x, b) for x in ("S", "SL", "SAB", "SLB", "SC", "SG") for b in ("greedy", "q3u", "q3uc")]
    pairs += [("SC", "SAB"), ("SC", "SLB"), ("SAB", "SLB"), ("SAB", "SG"), ("SC", "SG"), ("SLB", "SG")]
    pairs = [(x, b) for x, b in pairs if x in FAM and b in FAM]
    for x, b in pairs:
        for i, r in enumerate(RATES):
            e = est[x][i] - est[b][i]
            if np.all(np.isnan(e)):
                continue
            d = bs[x][:, i] - bs[b][:, i]
            out["contrasts"][f"{x} - {b} @ {r:.2f}"] = {m: [float(e[j])] + q(d[:, j]) for j, m in enumerate(METRICS)}
    for x in [x for x in ("SL", "SAB", "SLB", "SG") if x in FAM]:
        for i, r in enumerate(RATES):
            num, den = est[x][i, 0] - est["S"][i, 0], est["SC"][i, 0] - est["S"][i, 0]
            if np.isnan(num) or np.isnan(den):
                continue
            rb = (bs[x][:, i, 0] - bs["S"][:, i, 0]) / (bs["SC"][:, i, 0] - bs["S"][:, i, 0])
            out["recovery"][f"{x} @ {r:.2f}"] = dict(AP=[float(num / den)] + q(rb), den_AP=[float(den)] + q(
                bs["SC"][:, i, 0] - bs["S"][:, i, 0]), frac_den_le0=float(np.mean(bs["SC"][:, i, 0] - bs["S"][:, i, 0] <= 0)))
    # reproduction check against plan2_analyse (AP, F1, G3, G4 point estimates of the matched contrasts)
    for k, v in M.get("matched_rate", {}).items():
        lhs, r = k.split(" @ ")
        fa, fb = [t.strip() for t in lhs.split(" - ")]
        inv = {v_: k_ for k_, v_ in FAM.items()}
        if fa in inv and fb in inv:
            i = RATES.index(round(float(r), 2)) if round(float(r), 2) in RATES else None
            if i is None:
                continue
            mine = est[inv[fa]][i, :4] - est[inv[fb]][i, :4]
            ref = np.array([v[m][0] for m in ("AP", "F1", "G3_at_p", "G4_at_p")])
            out["check"][k] = float(np.nanmax(np.abs(mine - ref)))
    out["check_max_abs"] = max(out["check"].values()) if out["check"] else None
    json.dump(out, open(a.out, "w"), indent=1)
    print("scenes", len(order), "check max |diff| vs plan2_analyse", out["check_max_abs"], flush=True)
    for k, v in out["recovery"].items():
        print("recovery", k, [round(x, 3) for x in v["AP"]], "den", [round(x, 5) for x in v["den_AP"]])
    for k, v in out["contrasts"].items():
        print(f"{k:24s} AP {v['AP'][0]:+.5f} [{v['AP'][1]:+.5f},{v['AP'][2]:+.5f}]  G4 {v['G4_at_p'][0]:+.4f}  "
              f"FP/fr {v['FP_per_frame'][0]:+.3f} [{v['FP_per_frame'][1]:+.3f},{v['FP_per_frame'][2]:+.3f}]")


if __name__ == "__main__":
    main()
