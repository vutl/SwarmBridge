"""Per-town and per-scene reading of the frozen generalisation runs (a5_gen.sh; uav3d-coverage-audit.md s4).

For a dump of planning3 per-scene results (si -> arm -> recs/n_gt/bits/rx_time) on a set of stride-12 offsets:
  - AP of every family interpolated at common rates (linear in kbit/s within the family, as plan2_analyse), pooled per
    town, with a within-town scene bootstrap for contrasts (gbdt S+C - greedy, gbdt S+C - q3u, best causal - own view);
  - per scene: own-view AP, AP gain of gbdt S+C (middle threshold) and greedy L0 over own view, and the scene's G4 share
    from runs/swarmwm/data_audit/uav3d_coverage.json; Spearman correlation gain vs G4.
The precision target is the pooled own-view precision over all scenes of the dump (as coverage2).
Usage (WSL): python -I gen_town.py <dump.pkl.gz> <offsets e.g. 3,6,9> <out.json> [rate ...]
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

R = "/mnt/c/Users/USER/Documents/SwarmBridge"
W = "/home/uservutl/work/swarmwm"


def family(arm):
    return "-".join(x for x in arm.split("-") if not re.fullmatch(r"[LTQ]n?[0-9.e+]+", x))


def main():
    dump, offs, out = sys.argv[1], [int(x) for x in sys.argv[2].split(",")], sys.argv[3]
    rates = [float(x) for x in sys.argv[4:]] or [0.05, 0.10, 0.15]
    per = pickle.load(gzip.open(dump, "rb"))
    tb = json.load(open(f"{R}/runs/swarmwm/data_audit/timebase_trainval.json"))
    g = np.load(f"{W}/gt/gt_tracks_train.npz")["a"]
    names = [n for n in sorted({f"scene_{int(s):04d}" for s in np.unique(g[:, 0])}) if n in tb]
    sel = sorted(set().union(*[names[o::12] for o in offs]))
    assert len(sel) == len(per), (len(sel), len(per))
    cov = json.load(open(f"{R}/runs/swarmwm/data_audit/uav3d_coverage.json"))["per_scene"]
    town = {si: cov[sel[si]]["row"] for si in per}
    arms = list(per[0])
    fams = collections.defaultdict(list)
    for a in arms:
        fams[family(a)].append(a)

    def pooled(arm, idx):
        recs = np.concatenate([per[s][arm]["recs"] for s in idx])
        n_gt = collections.Counter()
        for s in idx:
            n_gt.update(per[s][arm]["n_gt"])
        return recs, n_gt
    own = "O-OBJT-Rc0.1"
    p_target = float(pooled(own, sorted(per))[0][:, 1].mean())

    def ap(arm, idx):
        r, n = pooled(arm, idx)
        return C2.pr_summary(r, n, p_target)["AP"]

    def rate(arm, idx):
        return sum(per[s][arm]["bits"] for s in idx) / sum(per[s][arm]["rx_time"] for s in idx) / 1000.0

    def at_rate(fam, idx, q):
        pts = sorted((rate(a, idx), ap(a, idx)) for a in fams[fam])
        x = np.array([p[0] for p in pts]); y = np.array([p[1] for p in pts])
        if q < x[0] or q > x[-1]:
            return np.nan
        return float(np.interp(q, x, y))
    GB, G, Q = "a5-gbdt_SC-Rc0.1", "greedy-objt-Rc0.1-Osn7", "q3u-Rc0.1"
    contr = [(GB, G), (GB, Q), (G, Q), (GB, own)]
    rng = np.random.default_rng(0)
    res = {"dump": dump, "offsets": offs, "p_target": p_target, "towns": {}}
    for t in sorted(set(town.values())) + ["all"]:
        idx = sorted(s for s in per if t == "all" or town[s] == t)
        row = {"n": len(idx), "own_AP": ap(own, idx), "at_rate": {}}
        boots = [rng.choice(idx, len(idx)) for _ in range(200)]
        for q in rates:
            row["at_rate"][str(q)] = {f: at_rate(f, idx, q) for f in (GB, G, Q, "a5-mlp_SC-Rc0.1", "q3uc-Rc0.1")}
            for a, b in contr:
                est = (at_rate(a, idx, q) - (ap(own, idx) if b == own else at_rate(b, idx, q)))
                bs = []
                for bi in boots:
                    bi = list(bi)
                    va = at_rate(a, bi, q)
                    vb = ap(own, bi) if b == own else at_rate(b, bi, q)
                    bs.append(va - vb)
                bs = np.array(bs, float)
                bs = bs[np.isfinite(bs)]
                row["at_rate"][str(q)][f"{a} - {b}"] = [est, float(np.percentile(bs, 2.5)) if len(bs) else None,
                                                        float(np.percentile(bs, 97.5)) if len(bs) else None]
        res["towns"][t] = row
        print(t, row["n"], "own %.4f" % row["own_AP"], json.dumps(row["at_rate"], default=lambda v: None), flush=True)
    gb_mid = sorted(fams[GB], key=lambda a: rate(a, sorted(per)))[2]
    sc = []
    for s in sorted(per):
        o = ap(own, [s])
        sc.append(dict(scene=sel[s], town=town[s], g4=cov[sel[s]]["g4"], union_recall=cov[sel[s]]["union_recall"],
                       own_AP=o, gain_gbdt_mid=ap(gb_mid, [s]) - o, gain_greedy_L0=ap("greedy-objt-L0-Rc0.1-Osn7", [s]) - o))
    g4 = [x["g4"] for x in sc]
    res["per_scene"] = sc
    res["spearman_gain_vs_g4"] = {k: list(spearmanr(g4, [x[k] for x in sc])) for k in ("gain_gbdt_mid", "gain_greedy_L0")}
    print("spearman gain vs g4", res["spearman_gain_vs_g4"])
    json.dump(res, open(out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
