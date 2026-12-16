"""Why does the learned A5 policy favour G3 over G4 at higher rates? (16/12 review of ac5c3395, A5 item 'decompose the
counterfactual labels and selected actions before changing the objective').

Offline, on a frozen PAIR5 label cache (default labels_round1.npz: 93 A5 train scenes; design / val / test never read).
Part A, labels: per non-SKIP candidate the group-wise dTP (G1..G5 of the receiver at the decision), dFP, dFP_far, dU and
  bits, summarised by candidate type (G4-gaining: dTP_G4 > 0; G3-gaining: dTP_G3 > 0 and dTP_G4 <= 0; other), and the
  composition of the per-decision best candidate (O-local).
Part B, selected actions: out-of-fold scores (4 offset-pair folds, the a5_analyse GBDT S+C / S settings) and the classical
  greedy-v3 and q3u scores; for send fractions q, the top-q decisions by best score, and the totals per decision of
  dTP_G3, dTP_G4, dFP, dFP_far, dU of what each scorer selects, next to O-local at the same q.
Output: runs/swarmwm/a5/g34_<tag>.json
Usage (WSL): A5_CACHE=<labels npz> python -I a5_g34.py <tag>
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a5_analyse as A  # noqa: E402

QS = (0.05, 0.1, 0.2, 0.3, 0.5)
COLS = ["dTP_G1", "dTP_G2", "dTP_G3", "dG4", "dTP_G5", "dTP", "dFP", "dFP_far", "dU"]


def top_per_decision(score, gid):
    order = np.lexsort((-score, gid))
    g_s = gid[order]
    return order[np.r_[True, g_s[1:] != g_s[:-1]]]


def selected(score, L, gid, bits, q):
    """top-q decisions by their best-scored candidate; totals per decision (all decisions in the denominator)."""
    top = top_per_decision(score, gid)
    ng = len(top)
    o = np.argsort(-score[top], kind="stable")
    k = max(1, int(round(q * ng)))
    pick = top[o[:k]]
    out = {c: float(L[pick, i].sum() / ng) for i, c in enumerate(COLS)}
    out["bits"] = float(bits[pick].sum() / ng)
    out["share_G4_gaining"] = float((L[pick, COLS.index("dG4")] > 0).mean())
    out["share_G3_gaining"] = float(((L[pick, COLS.index("dTP_G3")] > 0) & (L[pick, COLS.index("dG4")] <= 0)).mean())
    return out


def main():
    from sklearn.ensemble import HistGradientBoostingRegressor
    tag = sys.argv[1] if len(sys.argv) > 1 else "round1"
    D = dict(np.load(A.CACHE, allow_pickle=False))
    feats = [str(x) for x in D["feats"]]
    labs = [str(x) for x in D["labs"]]
    X = np.nan_to_num(D["X"].astype(np.float64), nan=0.0, posinf=1e6, neginf=-1e6)
    Lall = D["L"].astype(np.float64)
    L = Lall[:, [labs.index(c) for c in COLS]]
    gid = np.unique(A.groups_of(D), return_inverse=True)[1].ravel()
    bits = D["M"][:, 4].astype(np.float64)
    nS = feats.index("frames_rem") + 1
    res = {"cache": A.CACHE, "n_cands": int(len(L)), "n_decisions": int(gid.max() + 1), "cols": COLS}

    # ---- Part A: labels
    g4 = L[:, COLS.index("dG4")] > 0
    g3 = (L[:, COLS.index("dTP_G3")] > 0) & ~g4
    other = ~g4 & ~g3
    A_ = {}
    for name, m in (("G4_gaining", g4), ("G3_gaining", g3), ("other", other), ("all", np.ones(len(L), bool))):
        A_[name] = dict(n=int(m.sum()), share=float(m.mean()),
                        mean={c: float(L[m, i].mean()) for i, c in enumerate(COLS)},
                        mean_bits=float(bits[m].mean()),
                        P_dU_pos=float((L[m, COLS.index("dU")] > 0).mean()),
                        fp_per_tp=float(L[m, COLS.index("dFP")].sum() / max(L[m, COLS.index("dTP")].sum(), 1e-9)))
    U = L[:, COLS.index("dU")]
    best = top_per_decision(U, gid)
    pos = U[best] > 0
    bb = best[pos]
    A_["O_local_best"] = dict(n=int(len(bb)), share_G4_gaining=float(g4[bb].mean()), share_G3_gaining=float(g3[bb].mean()),
                              mean={c: float(L[bb, i].mean()) for i, c in enumerate(COLS)})
    res["labels"] = A_
    print(json.dumps(A_, indent=1), flush=True)

    # ---- Part B: out-of-fold scores
    cls = A.classical_scores(X, feats)
    sc = {k: np.zeros(len(L)) for k in ("gbdt:S+C", "gbdt:S")}
    for fold in A.FOLDS:
        te = np.isin(D["off"], fold)
        tr = ~te & (D["off"] >= 0)
        for name, cols in (("gbdt:S+C", list(range(len(feats) - 1))), ("gbdt:S", list(range(nS)))):
            m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0)
            m.fit(X[tr][:, cols], U[tr])
            sc[name][te] = m.predict(X[te][:, cols])
        print(f"fold {fold} done", flush=True)
    sc["classical:greedy_v3"] = cls["greedy_v3"]
    sc["classical:q3u_score"] = cls["q3u_score"]
    sc["oracle:O-local"] = U
    B = {}
    for name, s in sc.items():
        B[name] = {str(q): selected(s, L, gid, bits, q) for q in QS}
    res["selected"] = B
    for q in QS:
        print(f"q={q}: " + " | ".join(f"{n}: G3 {B[n][str(q)]['dTP_G3']:.3f} G4 {B[n][str(q)]['dG4']:.3f} "
                                       f"FP {B[n][str(q)]['dFP']:.3f} U {B[n][str(q)]['dU']:.3f}" for n in B), flush=True)
    out = A.RES / f"g34_{tag}.json"
    json.dump(res, open(out, "w"), indent=1)
    print("->", out)


if __name__ == "__main__":
    main()
