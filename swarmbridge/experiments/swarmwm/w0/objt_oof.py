"""Out-of-fold OBJ-T for learned Q/C training logs (review of e489a01f, section 4).

Train scenes are split into scene-grouped folds. For each fold k, OBJ-T is trained on the anchors of the other folds
(same recipe as W0 run1: train_w0.run_model, 8 epochs, fold-internal input normalisation) and saved with its
normalisation. scene_map.json maps every train scene to the model of the fold that excludes it, so the Q/C logging
run (iswm.py, ISWM_MODEL_MAP) sees out-of-fold physical predictions and uncertainties. Validation scenes are not used.
usage: python objt_oof.py <tracks_train npz> <out dir> [--folds 5] [--seed 0] [--epochs 8] [--threads 6]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_w0 as W  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train"); ap.add_argument("out")
    ap.add_argument("--folds", type=int, default=5); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=8); ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    F, NB, T, M = W.load(a.train)
    sc = M[:, 0].astype(int)
    scenes = np.unique(sc)
    perm = np.random.default_rng(1234).permutation(scenes)
    fold_of = {int(s): int(k % a.folds) for k, s in enumerate(perm)}
    fold = np.array([fold_of[int(s)] for s in sc])
    smap = {}
    for k in range(a.folds):
        tr = fold != k
        mF, sF = F[tr].mean(0), F[tr].std(0) + 1e-3
        norm = (mF, sF, None, np.array([20.0, 20.0, 5.0, 5.0, 1.0], np.float32))
        t0 = time.time()
        net = W.run_model("objt", a.seed, F[tr], NB[tr], T[tr], norm, a.epochs, a.threads)
        pt = os.path.join(a.out, f"objt_oof{k}_s{a.seed}.pt")
        torch.save(net.state_dict(), pt)
        np.savez(os.path.join(a.out, f"objt_oof{k}_s{a.seed}_norm.npz"), mean=mF, std=sF)
        for s in scenes[[fold_of[int(x)] == k for x in scenes]]:
            smap[f"scene_{int(s):04d}"] = [os.path.basename(pt), f"objt_oof{k}_s{a.seed}_norm.npz"]   # relative
        print(f"fold {k}: {tr.sum()} train anchors, {sum(fold_of[int(x)] == k for x in scenes)} "
              f"held-out scenes, {time.time() - t0:.0f}s", flush=True)
    json.dump(dict(folds=a.folds, seed=a.seed, epochs=a.epochs, fold_of=fold_of, scene_map=smap),
              open(os.path.join(a.out, "scene_map.json"), "w"), indent=1)
    print("saved", os.path.join(a.out, "scene_map.json"))


if __name__ == "__main__":
    main()
