"""The remaining rules of the main table on the 639 clean training scenes (validation-lock.md s2: same training scenes for every label variant).

prm_deploy.py trains AB2, ABPRMg and HYB2 with the count label (V2) and U_ap (V2Ap). This module adds, on the same rows, estimator and threshold rule:
  v2bt   ABPRMg, scalar label dTP - beta dFP, beta = least squares of U_ap on (dTP, dFP) over the 639-scene training rows    arm rule ABPRMgV2Bt
  v2s    S, count label                                                                                                     arm rule SV2
  v2apx  S and SC (privileged), label U_ap                                                                                  arm rules SV2Ap, SCV2Ap
Control (exit 3 if it fails): ABPRMg with the count label through this code equals the model of prm_deploy.py (models_v2), when that exists.
usage: PRMS_WORK=<scale_v2 work dir> PRMS_LABELS=<v2 label cache> python -I prm_v2extra.py --out DIR --thr DIR [--max_scenes N (smoke only)] [--control DIR]
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prm_analyse as PA  # noqa: E402
import prm_deploy as DP  # noqa: E402
import prm_policy as PP  # noqa: E402
import prm_scale as PS  # noqa: E402

UAP = Path("/home/uservutl/work/swarmwm/prm/objective/Uap_v2.npy")
STAGE_A = Path("/home/uservutl/work/swarmwm/prm/v2/models/stage_a.pkl")      # version and column header only; none of these rules reads z
SETS = {"v2bt": ("ABPRMg",), "v2s": ("S",), "v2apx": ("S", "SC")}
RATES = (0.015,) + tuple(PP.RATES)


def beta(uap, tp, fp):
    a, b = np.linalg.lstsq(np.c_[tp, -fp], uap, rcond=None)[0]
    return float(b / a)


def design(rule, idx):
    if rule != "SC":
        return DP.design_matrix(rule, idx)
    D = PS.data()
    return np.c_[DP._s_clean(D["S"][idx]), np.asarray(D["C"][idx])].astype(np.float64)


def fit(rule, idx, y, gid, mb):
    """model and thresholds; the same estimator and threshold rule as prm_deploy.fit_job."""
    X = design(rule, idx)
    g = PA.hgb_reg().fit(X, y)
    s = g.predict(X)
    top = np.full(gid.max() + 1, -np.inf)
    np.maximum.at(top, gid, s)
    q = [min(r * 1000 * 0.5 / mb, 1.0) for r in RATES]
    return g, [float(np.quantile(top, 1 - x)) if x < 1 else float(top.min() - 1) for x in q]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--thr", required=True)
    ap.add_argument("--sets", default=",".join(SETS)); ap.add_argument("--max_scenes", type=int, default=0); ap.add_argument("--control", default="")
    a = ap.parse_args()
    sc = DP.scene_set("full", dec=PS.extraction_scenes()[1])
    DP.check_scenes(sc)
    sc = sc[:a.max_scenes] if a.max_scenes else sc
    d = DP.load_rows(sc, light=True)
    rows = np.load(PS.CACHE / "rows.npy")[d["idx"]]
    lab = json.load(open(PS.LABELS / "meta.json"))["labs"]
    L = np.load(PS.LABELS / "L.npy", mmap_mode="r")
    col = {k: np.asarray(L[:, lab.index(k)])[rows].astype(np.float64) for k in ("dU", "dTP", "dFP")}
    assert np.array_equal(col["dU"], d["U"]), "PRMS_WORK must be the cache with the count label"
    uap = np.asarray(np.load(UAP, mmap_mode="r"))[rows].astype(np.float64)
    assert np.isfinite(uap).all()
    b = beta(uap, col["dTP"], col["dFP"])
    y = dict(v2bt=col["dTP"] - b * col["dFP"], v2s=d["U"], v2apx=uap)
    print(f"{len(sc)} scenes, {len(rows)} rows, beta {b:.4f}", flush=True)
    if a.control and (Path(a.control) / "ABPRMg.pkl").exists():
        g, _ = fit("ABPRMg", d["idx"], d["U"], d["gid"], d["mb"])
        k = d["idx"][:: max(1, len(d["idx"]) // 50_000)]
        X = design("ABPRMg", k)
        dif = float(np.abs(g.predict(X) - pickle.load(open(Path(a.control) / "ABPRMg.pkl", "rb"))["model"].predict(X)).max())
        print(f"control: ABPRMg on dU vs prm_deploy, max score difference {dif:.3g} on {len(k)} rows", flush=True)
        if dif > 1e-9:
            sys.exit(3)
    for st in a.sets.split(","):
        out = Path(a.out) / f"models_{st}"
        out.mkdir(parents=True, exist_ok=True)
        (out / "stage_a.pkl").write_bytes(STAGE_A.read_bytes())
        th = {"_mean_bits": d["mb"]}
        for r in SETS[st]:
            g, th[r] = fit(r, d["idx"], y[st], d["gid"], d["mb"])
            pickle.dump(dict(rule=r, model=g, version=2, label=st), open(out / f"{r}.pkl", "wb"))
            print(st, r, [round(x, 4) for x in th[r]], flush=True)
        json.dump(dict(design="validation-lock.md s2 (prm_v2extra.py)", set=st, rates_kbit_s=RATES, thresholds=th, n_rows=int(len(rows)),
                       n_scenes=int(len(sc)), beta=b), open(Path(a.thr) / f"thr_{st}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
