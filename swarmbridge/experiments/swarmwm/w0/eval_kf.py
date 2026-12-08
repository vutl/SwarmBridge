"""KF constant-velocity baseline error per horizon bin from a tracks npz (target = GT minus current KF position).
Usage: python -I eval_kf.py <npz> [...]"""
import sys

import numpy as np

BINS = (0.5, 1.0, 2.0, 3.0, 5.0)
L = 6


def kf_errors(npz):
    d = np.load(npz)
    v = d["feats"][:, L * 5:L * 5 + 2]
    tg = d["tgts"]
    out = {}
    for b in BINS:
        e = []
        for k in range(tg.shape[1]):
            m = np.isfinite(tg[:, k, 0]) & (np.abs(tg[:, k, 0] - b) <= 0.25 * b)
            if m.any():
                e.append(np.linalg.norm(tg[m, k, 1:] - v[m] * tg[m, k, :1], axis=1))
        e = np.concatenate(e)
        out[b] = (float(e.mean()), float(np.median(e)), float(np.quantile(e, .9)), e.size)
    return out


if __name__ == "__main__":
    for p in sys.argv[1:]:
        r = kf_errors(p)
        print(p.split("/")[-1], " ".join(f"{b}s:{v[0]:.2f}/{v[1]:.2f}/{v[2]:.2f}" for b, v in r.items()), flush=True)
