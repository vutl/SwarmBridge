"""Nested, stratified A5 training subsets over the full UAV3D train pool (workplan 2026-12-21 s2).

Scene index i (scene_%04d): town = (03, 06, 07, 10)[i // 250], row = (i % 250) // 50 + 1; official split by i mod 20:
val {1, 3, 5}, test {11, 13, 15}, train otherwise (UAV3D splits.py, reports/phases/2026-12-15_cisdm/
uav3d-full-inventory.md). The town/row map is checked against the sweeps folders by `verify()` when they exist.

Sizes 140 / 300 / 500 / 700 (train scenes only; test and val never enter):
  - 140 = every row-1 train scene (the pool all A5 results so far were drawn from; existing labels are reused);
  - 300, 500, 700 add rows 2-5 scenes: inside each (town, row) cell the 35 train scenes are put in one fixed random
    order (numpy default_rng((SEED, town, row))), and a size takes a prefix of every cell's order. The number of
    new scenes is spread over the 16 cells as evenly as possible (cells ordered town, row; the first cells get the
    extra scene). Subsets are therefore nested: S140 < S300 < S500 < S700, so a label cache computed for a smaller
    size is reused unchanged by every larger one.
Usage: python a5subsets.py [out_json]  -> writes runs/swarmwm/a5/subsets_full.json by default.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

SEED = 20261221
TOWNS = ("town03", "town06", "town07", "town10")
SIZES = (140, 300, 500, 700)
VAL_MOD, TEST_MOD = {1, 3, 5}, {11, 13, 15}


def town_row(i):
    return TOWNS[i // 250], (i % 250) // 50 + 1


def split(i):
    m = i % 20
    return "val" if m in VAL_MOD else "test" if m in TEST_MOD else "train"


def train_cells():
    cells = {}
    for i in range(1000):
        if split(i) == "train":
            cells.setdefault(town_row(i), []).append(i)
    return cells


def subsets():
    cells = train_cells()
    assert sum(len(v) for v in cells.values()) == 700, sum(len(v) for v in cells.values())
    order = {}
    for (t, r), ids in cells.items():
        g = np.random.default_rng((SEED, TOWNS.index(t), r))
        order[(t, r)] = [ids[k] for k in g.permutation(len(ids))]
    row1 = sorted(i for (t, r), ids in cells.items() if r == 1 for i in ids)
    new_cells = sorted(k for k in cells if k[1] > 1)
    out = {}
    for size in SIZES:
        n_new = size - len(row1)
        base, extra = divmod(n_new, len(new_cells))
        take = {c: base + (1 if k < extra else 0) for k, c in enumerate(new_cells)}
        chosen = list(row1) + [i for c in new_cells for i in order[c][:take[c]]]
        out[size] = sorted(chosen)
    for a, b in zip(SIZES, SIZES[1:]):
        assert set(out[a]) <= set(out[b])
    assert len(out[700]) == 700 and all(split(i) == "train" for i in out[700])
    return out


def verify(sweeps="/home/uservutl/data/uav3d/v1.0"):
    """check town/row of every train scene against sample_data paths (first CAM sample of each scene)."""
    root = Path(sweeps)
    tv = root / "v1.0-trainval"
    if not (tv / "scene.json").exists():
        return None
    scenes = json.load(open(tv / "scene.json"))
    samples = {s["token"]: s for s in json.load(open(tv / "sample.json"))}
    sd = {}
    for x in json.load(open(tv / "sample_data.json")):
        if x.get("is_key_frame", True):
            sd.setdefault(x["sample_token"], x["filename"])
    bad = []
    for sc in scenes:
        i = int(sc["name"].split("_")[-1])
        fn = sd.get(sc["first_sample_token"], "")
        t, r = town_row(i)
        if f"{t}_row{r}" not in fn:
            bad.append((sc["name"], fn))
    return bad


if __name__ == "__main__":
    out = subsets()
    rep = {str(k): v for k, v in out.items()}
    cells = {}
    for size, ids in out.items():
        c = {}
        for i in ids:
            t, r = town_row(i)
            c[f"{t}_row{r}"] = c.get(f"{t}_row{r}", 0) + 1
        cells[str(size)] = c
    v = verify() if os.path.isdir("/home/uservutl/data/uav3d/v1.0") else None
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[4] / "runs/swarmwm/a5/subsets_full.json"
    json.dump(dict(design="workplan-2026-12-21 s2: nested stratified train subsets (a5subsets.py)", seed=SEED,
                   sizes=list(SIZES), subsets=rep, cells=cells,
                   verify_mismatches=(None if v is None else v[:20]), verify_n_mismatch=(None if v is None else len(v))),
              open(path, "w"), indent=1)
    print({k: len(x) for k, x in out.items()}, "verify mismatches:", None if v is None else len(v))
