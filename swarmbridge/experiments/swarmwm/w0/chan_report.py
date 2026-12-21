"""Per-regime closed-loop report (channel-regimes-design.md s5). Same metrics, interpolation and scene bootstrap as
rxb_closed_report.py (its metrics() / job() are reused; resamples default_rng(0) over sorted scene names), with
configurable families: --fam key=family,... (family = arm name without its T/L/Q rate token, plan2_analyse.family).
Adds: optional ACK charging (--charge_ack: ACK bits of the dump added to each arm's rate), channel statistics per family
from the action jsons (--actions dirs: delivered / ACKed fractions), gap recovery (X - base)/(top - base) for --recover.
usage: python -I chan_report.py <tag> <out.json> <arms1.json,...> <dump1,...> --p_target P --fam ... --pairs x:b,...
       --recover x,... [--base S --top SC] [--charge_ack] [--actions dir1,dir2] [--nboot 1000] [--procs 2]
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
import rxb_closed_report as RR  # noqa: E402
from plan2_analyse import family, interp  # noqa: E402

RATES = RR.RATES
METRICS = RR.METRICS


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
    ap.add_argument("--actions", default="")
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
    rate = {}

    def ack_bits(d):            # legacy (reliable) arms have no ack_bits key: every packet is delivered and ACKed
        return d["ack_bits"] if "ack_bits" in d else 16 * d["n_pkts"]
    for k in arms:
        bits = sum(RR.PER[s][k]["bits"] + (ack_bits(RR.PER[s][k]) if a.charge_ack else 0) for s in order)
        rate[k] = bits / sum(RR.PER[s][k]["rx_time"] for s in order) / 1000.0
    with Pool(a.procs) as pool:
        res = {arm: (e, b) for arm, e, b in pool.imap_unordered(RR.job, [(k, order, boots) for k in arms])}
    fams = collections.defaultdict(list)
    for k in arms:
        fams[family(k)].append(k)
    FAM = {k: v for k, v in FAM.items() if v in fams}

    def curve(fk, bi):
        al = fams[FAM[fk]]
        xs = [rate[k] for k in al]
        V = np.array([res[k][0] if bi < 0 else res[k][1][bi] for k in al])
        return np.array([[interp(xs, V[:, m], r) for m in range(len(METRICS))] for r in RATES])

    est = {f: curve(f, -1) for f in FAM}
    bs = {f: np.array([curve(f, b) for b in range(a.nboot)]) for f in FAM}
    q = lambda x: [float(np.nanquantile(x, .025)), float(np.nanquantile(x, .975))] if np.isfinite(x).any() \
        else [np.nan, np.nan]  # noqa: E731
    out = dict(tag=a.tag, scenes=len(order), p_target=a.p_target, rates=RATES, metrics=METRICS, nboot=a.nboot,
               charge_ack=a.charge_ack, families=FAM, points={}, levels={}, contrasts={}, recovery={}, channel={})
    for f in FAM:
        out["points"][f] = [dict(arm=k, kbit_s=rate[k], **{m: float(res[k][0][j]) for j, m in enumerate(METRICS)})
                            for k in fams[FAM[f]]]
        out["levels"][f] = {f"{r:.2f}": {m: float(est[f][i, j]) for j, m in enumerate(METRICS)}
                            for i, r in enumerate(RATES)}
    for pr in [x for x in a.pairs.split(",") if x]:
        x, b = pr.split(":")
        if x not in FAM or b not in FAM:
            continue
        for i, r in enumerate(RATES):
            e = est[x][i] - est[b][i]
            if np.all(np.isnan(e)):
                continue
            d = bs[x][:, i] - bs[b][:, i]
            out["contrasts"][f"{x} - {b} @ {r:.2f}"] = {m: [float(e[j])] + q(d[:, j]) for j, m in enumerate(METRICS)}
    for x in [x for x in a.recover.split(",") if x in FAM]:
        if a.base not in FAM or a.top not in FAM:
            break
        for i, r in enumerate(RATES):
            num, den = est[x][i, 0] - est[a.base][i, 0], est[a.top][i, 0] - est[a.base][i, 0]
            if np.isnan(num) or np.isnan(den):
                continue
            db = bs[a.top][:, i, 0] - bs[a.base][:, i, 0]
            rb = (bs[x][:, i, 0] - bs[a.base][:, i, 0]) / db
            out["recovery"][f"{x} @ {r:.2f}"] = dict(AP=[float(num / den)] + q(rb), den_AP=[float(den)] + q(db),
                                                    frac_den_le0=float(np.nanmean(db <= 0)))
    for d in [x for x in a.actions.split(",") if x]:            # channel statistics from the action jsons
        for p in glob.glob(os.path.join(d, "*.json")):
            j = json.load(open(p))
            fk = family(j["arm"])
            if fk not in FAM.values() or "n_sent" not in j:
                continue
            c = out["channel"].setdefault(fk, dict(n_sent=0, n_delivered=0, n_acked=0, ack_bits=0, bits=0, files=0))
            for k in ("n_sent", "n_delivered", "n_acked", "ack_bits", "bits"):
                c[k] += j[k]
            c["files"] += 1
    for c in out["channel"].values():
        c["delivered_frac"] = c["n_delivered"] / max(c["n_sent"], 1)
        c["acked_frac"] = c["n_acked"] / max(c["n_sent"], 1)
    json.dump(out, open(a.out, "w"), indent=1)
    print(a.tag, "scenes", len(order), "families", list(FAM), flush=True)
    for k, v in out["recovery"].items():
        print("recovery", k, [round(x, 3) for x in v["AP"]], "den", [round(x, 5) for x in v["den_AP"]], flush=True)
    for k, v in out["contrasts"].items():
        print(f"{k:28s} AP {v['AP'][0]:+.5f} [{v['AP'][1]:+.5f},{v['AP'][2]:+.5f}]  G4 {v['G4_at_p'][0]:+.4f}", flush=True)


if __name__ == "__main__":
    main()
