"""Audit of the arrival-probability input p_arr of the PRM rules (review of Report 2, item 2).

prm_data.p_arrive(k, ch) is one number per horizon inside a training regime, so a model trained on one regime cannot
learn a dependence on it. For every stored model set this script reports
  - the number of distinct values and the share of missing rows of each p_arr column on the training rows (pool cache);
  - the number of tree splits on every input column family, counted in the fitted HistGradientBoosting trees (stage A and
    stage B), p_arr separately;
  - the largest change of prediction (stage A, stage B) and the share of decisions whose action changes when the p_arr
    columns of the same candidate rows are replaced by the Li30 / Lb30 values, and by arbitrary values (0, 1).
usage: python -I prm_parr_audit.py [--rows 200000]   -> runs/swarmwm/prm/objective/parr_audit.json
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prm_data as PD  # noqa: E402
import prm_policy as PP  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
W = Path("/home/uservutl/work/swarmwm/prm")
SETS = {"R0_93": W / "v2/models", "R0_639": W / "v2_scale_closed/models_full", "R0_32": W / "matched/models_32r",
        "Li30_32": W / "matched/models_32l_Li30", "Lb30_32": W / "matched/models_32l_Lb30"}
RULES = ("ABPRMg", "HYB2")


def split_counts(model, n):
    """number of split nodes per input column of a HistGradientBoosting model (empty for a constant classifier)."""
    c = np.zeros(n, int)
    for it in getattr(model, "_predictors", []):
        for tree in it:
            nd = tree.nodes
            c += np.bincount(nd["feature_idx"][~nd["is_leaf"].astype(bool)], minlength=n)[:n]
    return c


def families(cols, counts):
    out = {}
    for name, k in zip(cols, counts):
        f = name if name in ("p_arr",) else name
        out[f] = out.get(f, 0) + int(k)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=200000)
    a = ap.parse_args()
    C = W / "scale/cache"
    meta = json.load(open(C / "meta.json"))
    nS, nAB, nG = len(meta["S"]), len(meta["AB"]), len(meta["G"])
    pj = [i for i, g in enumerate(meta["G"]) if g.startswith("p_arr")]
    G_all = np.load(C / "G.npy", mmap_mode="r")
    out = dict(p_arr_values={r: [round(float(PD.p_arrive(k, r)), 6) for k in PD.K] for r in ("R0", "Li10", "Li30", "Lb10", "Lb30", "D4")
                             if _ok(r)}, columns={}, sets={})
    for j in pj:
        v = np.asarray(G_all[:, j])
        out["columns"][meta["G"][j]] = dict(distinct=[float(x) for x in np.unique(v)], missing=float((v == -1).mean()), variance=float(v.var()))
    gid = np.load(C / "gid.npy", mmap_mode="r")
    n = min(a.rows, len(gid))
    while n < len(gid) and gid[n] == gid[n - 1]:
        n += 1
    S, AB, G = (np.asarray(np.load(C / f"{k}.npy", mmap_mode="r")[:n], np.float64) for k in ("S", "AB", "G"))
    g = np.unique(np.asarray(gid[:n]), return_inverse=True)[1].ravel()
    names = {"S": meta["S"], "AB": meta["AB"], "G": [x.rsplit("_k", 1)[0] for x in meta["G"]]}

    def top(score):
        o = np.lexsort((-score, g))
        return o[np.r_[True, g[o][1:] != g[o][:-1]]]
    for sname, md in SETS.items():
        if not (md / "stage_a.pkl").exists():
            out["sets"][sname] = "missing"
            continue
        A = pickle.load(open(md / "stage_a.pkl", "rb"))
        res = dict(train_ch=A.get("train_ch"), stage_a_splits={}, rules={})
        nXA = nS + nAB + nG
        tot = np.zeros(nXA, int)
        for c in A["cols"]:
            tot += split_counts(A["models"][c], nXA)
        res["stage_a_splits"] = families(names["S"] + names["AB"] + names["G"], tot)
        served = {"train": [PD.p_arrive(k, A.get("train_ch") or "R0") for k in PD.K], "R0": [PD.p_arrive(k, "R0") for k in PD.K],
                  "Li30": [PD.p_arrive(k, "Li30") for k in PD.K], "zero": [0.0] * len(PD.K), "one": [1.0] * len(PD.K)}
        Gv = {}
        for k, v in served.items():
            Gv[k] = G.copy()
            Gv[k][:, pj] = v
        Z = {k: np.column_stack([A["models"][c].predict_proba(np.c_[S, AB, Gv[k]])[:, 1] for c in A["cols"]]) for k in served}
        res["stage_a_max_change"] = {k: float(np.abs(Z[k] - Z["train"]).max()) for k in served if k != "train"}
        for rule in RULES:
            m = pickle.load(open(md / f"{rule}.pkl", "rb"))["model"]
            zn = [f"z_{t}" for t, _ in A["cols"]] if rule == "HYB2" else []
            nm = names["S"] + names["AB"] + names["G"] + zn
            cnt = split_counts(m, len(nm))
            sc = {k: m.predict(PP.design(S, AB, Gv[k], Z[k], rule)) for k in served}
            t0 = top(sc["train"])
            r = dict(splits=families(nm, cnt), total=int(cnt.sum()), change={})
            for k in served:
                if k == "train":
                    continue
                tk = top(sc[k])
                r["change"][k] = dict(max_score_change=float(np.abs(sc[k] - sc["train"]).max()), decisions_changed=float((tk != t0).mean()))
            res["rules"][rule] = r
        out["sets"][sname] = res
        print(sname, res["train_ch"], "stage A p_arr splits", res["stage_a_splits"].get("p_arr"),
              {k: (v["splits"].get("p_arr"), v["total"], v["change"]) for k, v in res["rules"].items()}, flush=True)
    out["n_rows"], out["n_decisions"] = int(n), int(g.max() + 1)
    O = ROOT / "runs/swarmwm/prm/objective"
    O.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(O / "parr_audit.json", "w"), indent=1)
    print("columns", out["columns"])


def _ok(r):
    try:
        PD.p_arrive(0, r)
        return True
    except Exception:
        return False


if __name__ == "__main__":
    main()
