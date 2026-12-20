"""Matched-rate analysis for planner v2 from a coverage2 dump (--load). Families = arm without its rate parameter
(-L<lambda> for planners, -T<threshold> for q3u/q3uc). Each family's (actual kbit/s, metric) points are interpolated
linearly at PLAN_RATES; contrasts are bootstrapped over scenes. Rates outside a family's measured range give NaN
(no extrapolation). Single-point families are compared only at their own rate (reported as 'point').
usage: same CLI as planning2.py plus --load <dump>; env PLAN_RATES="0.10,0.15", PLAN_MATCHED="roll-objt-H3:q3u,..."
"""
import collections
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import coverage2 as C2  # noqa: E402
import planning2  # noqa: E402,F401


def family(arm):
    return "-".join(x for x in arm.split("-") if not (x[:1] in ("L", "T", "Q") and x[1:].lstrip("n")[:1].replace(".", "").isdigit()))


def interp(xs, ys, r):
    o = np.argsort(xs)
    xs, ys = np.asarray(xs, float)[o], np.asarray(ys, float)[o]
    if len(xs) == 1:
        return float(ys[0]) if abs(xs[0] - r) < 1e-9 else np.nan
    if r < xs[0] - 1e-9 or r > xs[-1] + 1e-9:
        return np.nan
    return float(np.interp(r, xs, ys))


def post_hook(res, arms, order, boots, stat, summ):
    fams = collections.defaultdict(list)
    for a in arms:
        if a in summ and a != "O-OBJT":
            fams[family(a)].append(a)
    res["families"] = {f: [dict(arm=a, kbit_s=summ[a]["kbit_per_rx_s"], AP=summ[a]["AP"], F1=summ[a]["F1"],
                                G3_at_p=summ[a]["recall_at_p_by_group"]["G3"],
                                G4_at_p=summ[a]["recall_at_p_by_group"]["G4"]) for a in al] for f, al in fams.items()}
    rates = [float(x) for x in os.environ.get("PLAN_RATES", "0.12,0.15").split(",")]
    pairs = [tuple(x.split(":")) for x in os.environ.get("PLAN_MATCHED", "").split(",") if x]
    nb = int(os.environ.get("PLAN_NBOOT", "200"))
    cache = {}

    def st(a, bi):
        if (a, bi) not in cache:
            cache[(a, bi)] = stat(a, order if bi < 0 else [order[k] for k in boots[bi]])
        return cache[(a, bi)]

    res["matched_rate"] = {}
    for fa, fb in pairs:
        A, B = fams.get(fa), fams.get(fb)
        if not A or not B:
            continue
        xa = [summ[a]["kbit_per_rx_s"] for a in A]
        xb = [summ[b]["kbit_per_rx_s"] for b in B]
        own = [x[0] for x in (xa, xb) if len(x) == 1]      # single-point family: compare at its own rate
        for r in (own if own else rates):
            def diff(bi):
                va = np.array([st(a, bi) for a in A])
                vb = np.array([st(b, bi) for b in B])
                return np.array([interp(xa, va[:, m], r) - interp(xb, vb[:, m], r) for m in range(4)])
            est = diff(-1)
            if np.all(np.isnan(est)):
                continue
            bs = np.array([diff(bi) for bi in range(min(nb, len(boots)))])
            res["matched_rate"][f"{fa} - {fb} @ {r:.4f}"] = {
                k: [float(est[m]), float(np.nanquantile(bs[:, m], .025)), float(np.nanquantile(bs[:, m], .975)),
                    float(np.nanquantile(bs[:, m], .05)), float(np.nanquantile(bs[:, m], .95))]   # 95% then 90% (TOST)
                for m, k in enumerate(("AP", "F1", "G3_at_p", "G4_at_p"))}
            print(f"{fa} - {fb} @ {r}: AP {est[0]:+.5f} [{np.nanquantile(bs[:, 0], .025):+.5f},"
                  f"{np.nanquantile(bs[:, 0], .975):+.5f}] G4@p {est[3]:+.4f}", flush=True)


C2.POST_HOOK = post_hook

if __name__ == "__main__":
    C2.scene_job = planning2.scene_job
    C2.main()
