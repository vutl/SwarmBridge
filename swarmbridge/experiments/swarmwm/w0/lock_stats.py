"""Statistics of the validation lock (reports/phases/2026-12-15_cisdm/validation-lock.md s3).

Paired scene bootstrap of pooled AP at one realised rate. In every replicate the scenes are resampled with replacement, the same draw for all
rules; AP and the realised rate of every threshold are both recomputed and the curve is interpolated at the target rate again. (chan_report.py
keeps the rates of the full sample; this is the difference.) AP is that of coverage2.pr_summary: resampling is done with scene multiplicities on
arrays sorted once, which equals the AP of the concatenated records up to ties of the score.
  fixed sequence  --tests a:b,c:d,...   two-sided 95% interval above 0 passes; the confirmatory claim stops at the first test not passed
  descriptive     --pairs ...           95% intervals
  TOST            --tost a:b --margins  90% interval inside (-m, m): sensitivity analysis, no equivalence claim
  rate            first rate of --rates at which every rule of --tests is supported (inside its rate range in the full sample and in at least 99%
                  of the replicates). If none, each test is reported at its own first supported rate and is not confirmatory.
  comparator      --choose name=x,y,z : `name` stands for the member with the highest AP at the first rate (development data only)
usage: python -I lock_stats.py <out.json> <dump1,dump2,...> --fam key=family,... --tests ... [--scenes file.json:key] [--nboot 10000] [--procs 3]
"""
import argparse
import collections
import ctypes
import gzip
import hashlib
import json
import os
import pickle
import subprocess
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plan2_analyse import family  # noqa: E402

_G = {}


def ap_weighted(tp, si, w, n_gt):
    """AP of records sorted by descending score (tp 0/1, scene index si) when scene s occurs w[s] times. w: scenes; n_gt: objects per scene."""
    k = w[si]
    ctp = np.cumsum(k * tp)
    n = np.cumsum(k)
    p = ctp / np.maximum(n, 1)
    env = np.maximum.accumulate(p[::-1])[::-1]
    return float((k * tp * env).sum() / max((w * n_gt).sum(), 1))


# The same number in C (about 50 times faster): the envelope is attained at true positives of nonzero weight, so one forward pass keeps the precision
# there and one backward pass takes the running maximum. Equality with ap_weighted is tested; without a compiler ap_weighted is used.
_C = b"""
double ap(const int *tp, const int *si, long n, const int *w, double *p, int *k) {
  long c = 0, m = 0, j = 0; double s = 0, e = 0;
  for (long i = 0; i < n; i++) { int v = w[si[i]]; if (!v) continue; m += v; if (tp[i]) { c += v; p[j] = (double)c / (double)m; k[j++] = v; } }
  while (j-- > 0) { if (p[j] > e) e = p[j]; s += k[j] * e; }
  return s;
}
"""


def kernel():
    so = Path(tempfile.gettempdir()) / f"lock_ap_{os.getuid() if hasattr(os, 'getuid') else 0}_{hashlib.sha256(_C).hexdigest()[:12]}.so"
    try:
        if not so.exists():
            tmp = so.with_suffix(f".{os.getpid()}")
            subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-x", "c", "-", "-o", str(tmp)], input=_C, check=True, capture_output=True)
            os.replace(tmp, so)
        f = ctypes.CDLL(str(so)).ap
    except (OSError, subprocess.CalledProcessError):
        return None
    i32, f64 = np.ctypeslib.ndpointer(np.int32, flags="C"), np.ctypeslib.ndpointer(np.float64, flags="C")
    f.argtypes, f.restype = [i32, i32, ctypes.c_long, i32, f64, i32], ctypes.c_double
    return f


def ap_fast(tp, si, w, n_gt, f, buf):
    return f(tp, si, len(tp), w, *buf) / max(float((w * n_gt).sum()), 1.0)


def arm_job(arm):
    """(rate, AP) of one threshold: full sample first, then every replicate."""
    recs, si, n_gt, bits, sec = _G["arms"][arm]
    out = np.empty((len(_G["W"]) + 1, 2))
    f, buf = kernel(), (np.empty(len(recs)), np.empty(len(recs), np.int32))
    for i, w in enumerate([np.ones(len(n_gt), np.int32), *_G["W"]]):
        out[i] = (w @ bits) / (w @ sec) / 1000.0, ap_fast(recs, si, w, n_gt, f, buf) if f else ap_weighted(recs, si, w, n_gt)
    assert abs(out[0, 1] - ap_weighted(recs, si, np.ones(len(n_gt), np.int32), n_gt)) < 1e-12
    return arm, out


def curve_at(v, r):
    """v [threshold, replicate, (rate, AP)] -> AP at rate r per replicate; nan outside the rate range of the replicate."""
    o = np.argsort(v[:, :, 0], axis=0, kind="stable")
    x, y = np.take_along_axis(v[:, :, 0], o, 0), np.take_along_axis(v[:, :, 1], o, 0)
    hi = np.clip((x < r).sum(0), 1, len(x) - 1)
    c = np.arange(x.shape[1])
    x0, x1, y0, y1 = x[hi - 1, c], x[hi, c], y[hi - 1, c], y[hi, c]
    t = np.where(x1 > x0, (r - x0) / np.where(x1 > x0, x1 - x0, 1.0), 0.0)
    return np.where((r < x[0] - 1e-9) | (r > x[-1] + 1e-9), np.nan, y0 + np.clip(t, 0, 1) * (y1 - y0))


def share(z):
    return float(np.isfinite(z[1:]).mean())


def supported(z):
    return bool(np.isfinite(z[0]) and share(z) >= 0.99)


def contrast(a, b):
    """estimate, 95% and 90% percentile intervals of a - b (index 0 = full sample)."""
    d = a - b
    q = [float(x) for x in np.nanquantile(d[1:], [.025, .975, .05, .95])]
    return dict(diff=float(d[0]), ci95=q[:2], ci90=q[2:], boot_share_le0=float(np.nanmean(d[1:] <= 0)))


def load(dumps, fam, keep=None):
    per = {}
    for p in dumps:
        for s, d in pickle.load(gzip.open(p, "rb")).items():
            per.setdefault(s, {}).update({k: (v["recs"], v["n_gt"], v["bits"], v["rx_time"]) for k, v in d.items() if family(k) in fam.values()})
    if keep is not None:
        per = {s: v for s, v in per.items() if s in keep}
        assert set(per) == set(keep), sorted(set(keep) ^ set(per))[:5]
    names = sorted(per)
    arms = sorted(set().union(*[set(v) for v in per.values()]))
    for s in names:
        assert set(per[s]) == set(arms), (s, sorted(set(arms) ^ set(per[s]))[:5])
    out, ref = {}, None
    for k in arms:
        n = np.array([sum(per[s][k][1].values()) for s in names], float)
        ref = n if ref is None else ref
        assert np.array_equal(ref, n), k
        sc = np.concatenate([per[s][k][0][:, 0] for s in names])
        tp = np.concatenate([per[s][k][0][:, 1] for s in names])
        si = np.repeat(np.arange(len(names)), [len(per[s][k][0]) for s in names])
        o = np.argsort(-sc, kind="stable")
        out[k] = (tp[o].astype(np.int32), si[o].astype(np.int32), n, np.array([per[s][k][2] for s in names], float), np.array([per[s][k][3] for s in names], float))
    return names, out


def analyse(names, arms, fam, tests, pairs, tost, margins, rates, nboot, procs, seed=0, choose=()):
    rng = np.random.default_rng(seed)
    _G["arms"] = arms
    _G["W"] = np.stack([np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names)) for _ in range(nboot)]).astype(np.int32)
    with Pool(procs) as pool:
        V = dict(pool.imap_unordered(arm_job, sorted(arms), chunksize=1))
    fams = collections.defaultdict(list)
    for k in sorted(arms):
        fams[family(k)].append(k)
    missing = {k: v for k, v in fam.items() if v not in fams}
    assert not missing, missing
    Z = {k: {r: curve_at(np.stack([V[a] for a in fams[v]]), r) for r in rates} for k, v in fam.items()}
    res = dict(scenes=len(names), nboot=nboot, seed=seed, rates=list(rates), families=fam, chosen={}, sequence=[], pairs={}, tost={},
               points={k: [dict(arm=a, kbit_s=float(V[a][0, 0]), AP=float(V[a][0, 1])) for a in fams[v]] for k, v in fam.items()},
               levels={k: {str(r): dict(AP=float(z[0]), supported=supported(z), share=share(z)) for r, z in Z[k].items()} for k in fam})
    for name, members in choose:
        ap = {m: float(Z[m][rates[0]][0]) for m in members}
        best = max((m for m in ap if np.isfinite(ap[m])), key=lambda m: (ap[m], m))
        res["chosen"][name] = dict(rule=best, AP=ap)
        Z[name] = Z[best]
    ok = lambda ks, r: all(supported(Z[k][r]) for k in ks)  # noqa: E731
    common = next((r for r in rates if ok({k for t in tests for k in t}, r)), None)
    alive = common is not None
    for a, b in tests:
        r = common if common is not None else next((r for r in rates if ok((a, b), r)), None)
        if r is None:
            res["sequence"].append(dict(test=f"{a} - {b}", rate=None, passed=False, confirmatory=False)); alive = False
            continue
        c = contrast(Z[a][r], Z[b][r])
        p = c["ci95"][0] > 0
        res["sequence"].append(dict(test=f"{a} - {b}", rate=r, **c, passed=bool(p), confirmatory=bool(alive and p)))
        alive = alive and p
    res["common_rate"] = common
    for a, b in pairs:
        res["pairs"][f"{a} - {b}"] = {str(r): contrast(Z[a][r], Z[b][r]) for r in rates if ok((a, b), r)}
    for a, b in tost:
        for r in rates:
            if ok((a, b), r):
                c = contrast(Z[a][r], Z[b][r])
                res["tost"].setdefault(f"{a} - {b}", {})[str(r)] = dict(**c, inside={str(m): bool(-m < c["ci90"][0] and c["ci90"][1] < m) for m in margins})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("dumps")
    ap.add_argument("--fam", required=True); ap.add_argument("--tests", required=True)
    ap.add_argument("--pairs", default=""); ap.add_argument("--tost", default=""); ap.add_argument("--choose", default="", help="name=x,y,z;name2=...")
    ap.add_argument("--margins", default="0.00025,0.0005"); ap.add_argument("--rates", default="0.12,0.10,0.15")
    ap.add_argument("--scenes", default="", help="file.json:key, list of scene names")
    ap.add_argument("--nboot", type=int, default=10000); ap.add_argument("--procs", type=int, default=3); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    pr = lambda s: [tuple(x.split(":")) for x in s.split(",") if x]  # noqa: E731
    keep = None
    if a.scenes:
        p, k = a.scenes.rsplit(":", 1)
        keep = json.load(open(p))[k]
    fam = dict(x.split("=", 1) for x in a.fam.split(",") if x)
    names, arms = load(a.dumps.split(","), fam, keep)
    res = analyse(names, arms, fam, pr(a.tests), pr(a.pairs), pr(a.tost), [float(x) for x in a.margins.split(",")], [float(x) for x in a.rates.split(",")],
                  a.nboot, a.procs, a.seed, [(x.split("=")[0], x.split("=")[1].split(",")) for x in a.choose.split(";") if x])
    json.dump(res, open(a.out, "w"), indent=1)
    f = lambda c: f"{c['diff']:+.5f} [{c['ci95'][0]:+.5f}, {c['ci95'][1]:+.5f}]"  # noqa: E731
    print(f"{res['scenes']} scenes, {res['nboot']} replicates, common rate {res['common_rate']}, chosen {({k: v['rule'] for k, v in res['chosen'].items()})}")
    for t in res["sequence"]:
        print("TEST", t["test"], t["rate"], f(t) if t["rate"] else "unsupported", "passed" if t["passed"] else "not passed", "confirmatory" if t["confirmatory"] else "descriptive")
    for k, v in res["pairs"].items():
        print("PAIR", k, {r: f(c) for r, c in v.items()})
    for k, v in res["tost"].items():
        print("TOST", k, {r: (f"{c['diff']:+.5f} 90% [{c['ci90'][0]:+.5f}, {c['ci90'][1]:+.5f}]", c["inside"]) for r, c in v.items()})


if __name__ == "__main__":
    main()
