"""Nested, stratified A5 training subsets over the full UAV3D train pool (workplan 2026-12-21 s2).

Scene index i (scene_%04d): town = (03, 06, 07, 10)[i // 250], row = (i % 250) // 50 + 1; official split by i mod 20:
val {1, 3, 5}, test {11, 13, 15}, train otherwise (UAV3D splits.py, reports/phases/2026-12-15_cisdm/
uav3d-full-inventory.md). The town/row map and split are checked against the full manifest by `verify_manifest()`
(the 21/12 commit d342e4a7 also checked it against sample_data: 0 mismatches).

Sizes 140 / 300 / 500 / 686 (train scenes only; test and val never enter). The nominal 700 of the workplan is the whole
train pool by the index rule; scene_0850..0869 are v1.0-mini (development / decoder fine-tuning) and excluded by the
full manifest (runs/swarmwm/uav3d_v1_manifest_full.json), which leaves 686 train scenes, so the top size is all of them.
The 14 excluded train scenes sit in town10_row3 (21 train scenes left there).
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
SIZES = (140, 300, 500, 686)
MINI = set(range(850, 870))                     # v1.0-mini scenes, excluded from the full pool
VAL_MOD, TEST_MOD = {1, 3, 5}, {11, 13, 15}


def town_row(i):
    return TOWNS[i // 250], (i % 250) // 50 + 1


def split(i):
    m = i % 20
    return "val" if m in VAL_MOD else "test" if m in TEST_MOD else "train"


def train_cells():
    cells = {}
    for i in range(1000):
        if split(i) == "train" and i not in MINI:
            cells.setdefault(town_row(i), []).append(i)
    return cells


def subsets():
    cells = train_cells()
    assert sum(len(v) for v in cells.values()) == 686, sum(len(v) for v in cells.values())
    order = {}
    for (t, r), ids in cells.items():
        g = np.random.default_rng((SEED, TOWNS.index(t), r))
        order[(t, r)] = [ids[k] for k in g.permutation(len(ids))]
    row1 = sorted(i for (t, r), ids in cells.items() if r == 1 for i in ids)
    new_cells = sorted(k for k in cells if k[1] > 1)
    out = {}
    for size in SIZES:
        take = water_fill(size - len(row1), [len(cells[c]) for c in new_cells])
        take = dict(zip(new_cells, take))
        chosen = list(row1) + [i for c in new_cells for i in order[c][:take[c]]]
        out[size] = sorted(chosen)
    for a, b in zip(SIZES, SIZES[1:]):
        assert set(out[a]) <= set(out[b])
    top = SIZES[-1]
    assert len(out[top]) == top and all(split(i) == "train" and i not in MINI for i in out[top])
    assert all(len(out[k]) == k for k in SIZES)
    return out


def water_fill(n, caps):
    """n items over cells with capacities caps: common level L = max with sum(min(cap, L)) <= n, the remainder one
    each to the first cells with cap > L. Monotone in n per cell, so prefixes stay nested."""
    assert 0 <= n <= sum(caps)
    lvl = 0
    while lvl < max(caps) and sum(min(c, lvl + 1) for c in caps) <= n:
        lvl += 1
    take = [min(c, lvl) for c in caps]
    rest = n - sum(take)
    for k, c in enumerate(caps):
        if rest and c > lvl:
            take[k] += 1
            rest -= 1
    assert rest == 0
    return take


MANIFEST = Path(__file__).resolve().parents[4] / "runs/swarmwm/uav3d_v1_manifest_full.json"


def verify_manifest(path=MANIFEST):
    """check town/row and split of every scene against the full manifest (row read from sample_data by
    uav3d_manifest_full.py), and that every subset scene is a manifest train scene. Cheap; the default check."""
    if not Path(path).exists():
        return None
    man = json.load(open(path))
    bad = []
    for name, sc in man["scenes"].items():
        i = int(name.split("_")[-1])
        t, r = town_row(i)
        if sc["row"] != f"{t}_row{r}":
            bad.append((name, sc["row"]))
        if sc.get("split") is not None and i not in MINI and sc["split"] != split(i):
            bad.append((name, sc["split"]))
    train = set(man["train"])
    bad += [("not-in-manifest-train", i) for i in subsets()[SIZES[-1]] if "scene_%04d" % i not in train]
    return bad


def verify(sweeps="/home/uservutl/data/uav3d/v1.0"):
    """check town/row of every scene against sample_data paths (first CAM sample of each scene). Loads the full
    sample_data.json (many GB of RAM with all 20 rows); only with A5_SUBSETS_SAMPLEDATA=1."""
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
    v = verify() if os.environ.get("A5_SUBSETS_SAMPLEDATA") else verify_manifest()
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[4] / "runs/swarmwm/a5/subsets_full.json"
    json.dump(dict(design="workplan-2026-12-21 s2: nested stratified train subsets (a5subsets.py)", seed=SEED,
                   sizes=list(SIZES), subsets=rep, cells=cells, excluded_mini=sorted(MINI),
                   verify_source=("sample_data" if os.environ.get("A5_SUBSETS_SAMPLEDATA") else "manifest_full"),
                   verify_mismatches=(None if v is None else v[:20]), verify_n_mismatch=(None if v is None else len(v))),
              open(path, "w"), indent=1)
    print({k: len(x) for k, x in out.items()}, "verify mismatches:", None if v is None else len(v))
