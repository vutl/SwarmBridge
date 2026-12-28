"""Input normalisation of a trained OBJ-T model (correction of 28/12, predictive-receiver-model.md s9.11).

The harness computed the normalisation from the training-track file given on the command line. The network objt_s0.pt was
trained with the statistics of tracks_train_m0.npz (December tracks), but every full-pool run passed
tracks_train_full_m0.npz, so the network received inputs on another scale and its forecasts degraded. The statistics belong
to the model: they are stored next to it (<model stem>_norm.npz) and used whatever track file is passed.
usage: python -I objt_norm.py write <tracks npz the model was trained on> <model.pt>
"""
import os
import sys
from pathlib import Path

import numpy as np


def sidecar(model):
    m = Path(model)
    return m.with_name(m.stem + "_norm.npz")


def from_tracks(npz):
    F = np.load(npz)["feats"].astype(np.float32)
    return F.mean(0), F.std(0) + 1e-3


def load(model, train_npz):
    """(mean, std): the stored statistics of the model if present, else those of train_npz (old behaviour)."""
    s = sidecar(model)
    if s.exists() and os.environ.get("OBJT_NORM") != "tracks":      # OBJT_NORM=tracks: reproduce runs before 28/12
        z = np.load(s)
        if str(z["tracks"]) != Path(train_npz).name:
            print(f"OBJ-T normalisation from {s.name} ({z['tracks']}), not from {Path(train_npz).name}", flush=True)
        return z["mean"], z["std"]
    print(f"WARNING: {s.name} missing or ignored; OBJ-T normalisation computed from {Path(train_npz).name}", flush=True)
    return from_tracks(train_npz)


if __name__ == "__main__":
    assert sys.argv[1] == "write"
    m, s = from_tracks(sys.argv[2])
    np.savez(sidecar(sys.argv[3]), mean=m, std=s, tracks=Path(sys.argv[2]).name)
    a, b = load(sys.argv[3], sys.argv[2])
    assert np.array_equal(a, m) and np.array_equal(b, s) and a.dtype == m.dtype
    print("wrote", sidecar(sys.argv[3]))
