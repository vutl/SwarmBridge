"""Per-regime C-hat for the SLBr rule (channel-regimes-design.md s3).

Training rows come from chan_sim with CHAN_LOG set: [scene id, r, f | S (a5data.FEAT_S) | online belief (rxbelief
F_BELIEF) | true C (rxb_policy.FEAT_C)], logged for the behaviour arms q3u-T9.21-Rc0.1 and rand-P0.3-Rc0.1 run under
the regime with the ACK-only sender view (-V ack, as the belief rules) on the 93 A5 train scenes. Labels are the true
receiver-side C features of the simulation; no counterfactual rollouts. Same MLP and input as the reliable-regime
C-hat (rxb_policy.train: a5_analyse.mlp_fit_predict on [S, F_BELIEF] -> FEAT_C, groups = scene).
Writes <out>/chat_mlp_<regime>.pkl and <out>/chat_<regime>_eval.json (2-fold scene-split R2 per C column).
usage: python -I chan_chat.py <regime> <log_dir> <out_dir>
"""
import glob
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def load(reg, log_dir):
    import a5data as AD
    import rxb_policy as RP
    import rxbelief as RB
    files = sorted(glob.glob(os.path.join(log_dir, f"*-CH{reg}-Vack.npz")))
    Z = np.concatenate([np.load(p)["X"] for p in files]).astype(np.float64)
    nS, nB, nC = len(AD.FEAT_S), len(RB.F_BELIEF), len(RP.FEAT_C)
    assert Z.shape[1] == 3 + nS + nB + nC, Z.shape
    scene = Z[:, 0].astype(int)
    XA = Z[:, 3:3 + nS + nB]
    Cb = Z[:, 3 + nS + nB:]
    return files, scene, XA, Cb


def main():
    import a5_analyse as AA
    import rxb_policy as RP
    reg, log_dir, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    files, scene, XA, Cb = load(reg, log_dir)
    out.mkdir(parents=True, exist_ok=True)
    state = {}

    def hook(net):
        import torch
        state["layers"] = [(mm.weight.detach().numpy().T.copy(), mm.bias.detach().numpy().copy())
                           for mm in net if isinstance(mm, torch.nn.Linear)]
    us = np.unique(scene)
    half = set(np.random.default_rng(0).permutation(us)[:len(us) // 2].tolist())
    h = np.array([x in half for x in scene])
    pred = np.zeros_like(Cb)
    for a_, b_ in ((h, ~h), (~h, h)):
        pred[b_] = AA.mlp_fit_predict(XA[a_], Cb[a_], XA[b_], groups=scene[a_])
    r2 = {c: float(1 - np.mean((Cb[:, j] - pred[:, j]) ** 2) / max(np.var(Cb[:, j]), 1e-12))
          for j, c in enumerate(RP.FEAT_C)}
    AA.mlp_fit_predict(XA, Cb, XA[:1], groups=scene, on_done=hook)
    model = dict(mu=XA.mean(0), sd=XA.std(0) + 1e-6, ysd=Cb.std(0) + 1e-6, layers=state["layers"], regime=reg,
                 n_rows=int(len(XA)), n_scenes=int(len(us)))
    tmp = out / f"chat_mlp_{reg}.pkl.tmp"
    pickle.dump(model, open(tmp, "wb"))
    os.replace(tmp, out / f"chat_mlp_{reg}.pkl")
    json.dump(dict(regime=reg, files=len(files), rows=int(len(XA)), scenes=int(len(us)), r2_2fold=r2),
              open(out / f"chat_{reg}_eval.json", "w"), indent=1)
    print(reg, "rows", len(XA), "scenes", len(us), "R2", {k: round(v, 3) for k, v in r2.items()}, flush=True)


if __name__ == "__main__":
    main()
