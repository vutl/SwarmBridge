"""Resumable PAIR5 label driver for the full-pool label-scaling runs (workplan 2026-12-21 s2).

Same inputs and output format as a5data.py (pair5_<ARM>_<scene>.pkl.gz in A5_OUT), with three differences:
  - the scene (OBJ-T tracker state, ~108 s) is built once per scene and shared by all source arms (a5data builds it
    once per (scene, arm));
  - labels come from a5fast.pair5_scene (exact; test_a5fast.py, reports/phases/2026-12-15_cisdm/label-scaling.md);
  - per-(scene, arm) files are skipped when they already exist in A5_OUT or in any directory of A5_REUSE (e.g. the
    row-1 labels in ~/work/swarmwm/a5/pair5), and are written atomically (tmp + rename), so a killed run resumes.
  - the scene seed is the scene number (a5fast.stable_seed), the rule used by a5srclog.py for the source logs, not
    the position of the scene in the selected list (coverage2.main's si), so resumed runs keep each scene's seed.
Scene selection is done by the caller (a timebase file holding only the scenes still to label, as a5_gen_newrows.sh).
Environment: A5_ARMS (comma list of source arms), A5_SRC (source action dir), A5_OUT, A5_REUSE (comma dirs, optional),
A5_RX, PLAN_VALID, as for a5data. Command line: the coverage2 / a5data command line.
"""
import collections
import gzip
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a5data as AD  # noqa: E402
import a5fast  # noqa: E402
import coverage2 as C2  # noqa: E402

ARMS = [a for a in os.environ.get("A5_ARMS", AD.ARM or "").split(",") if a]
REUSE = [Path(d) for d in os.environ.get("A5_REUSE", "").split(",") if d]


def done(name, arm):
    fn = f"pair5_{arm}_{name}.pkl.gz"
    return any((d / fn).exists() for d in [AD.OUT] + REUSE)


def scene_job(args):
    name, T, dets, gt, bad, arms, model, norm, _ = args
    si = a5fast.stable_seed(name)
    import torch
    torch.set_num_threads(1)
    todo = [a for a in ARMS if not done(name, a)]
    missing = [a for a in todo if not (Path(AD.SRC) / f"{name}_{a}.json").exists()]
    if missing:
        print(f"NOSRC {name} {missing}", flush=True)
    todo = [a for a in todo if a not in missing]
    if todo:
        t0 = time.time()
        net = AD.C.W.make("objt", len(norm[0]))
        net.load_state_dict(torch.load(model, map_location="cpu"))
        net.eval()
        scene = AD.C.Scene(name, T, dets, gt, net, norm, 1.5, 0.8)
        groups, _ = AD.C.scene_groups(scene, gt, bad)
        t_build = time.time() - t0
        AD.OUT.mkdir(parents=True, exist_ok=True)
        for arm in todo:
            t1 = time.time()
            actions = json.load(open(Path(AD.SRC) / f"{name}_{arm}.json"))["actions"]
            base, decisions, n_gt, base_gospa = a5fast.pair5_scene(scene, gt, bad, groups, si, actions)
            out = AD.OUT / f"pair5_{arm}_{name}.pkl.gz"
            tmp = out.with_name(out.name + f".tmp{os.getpid()}")
            with gzip.open(tmp, "wb") as fh:
                pickle.dump(dict(scene=name, si=si, off=-1, arm=arm, rx=AD.RX_CODE, feats=AD.FEATS,
                                 n_s=len(AD.FEAT_S), n_c=len(AD.FEAT_C), impl="a5fast", base=base,
                                 decisions=decisions, n_gt=n_gt, base_gospa=base_gospa), fh)
            os.replace(tmp, out)
            print(f"FINISHED {name} PAIR5 {arm} cands={sum(len(d['keys']) for d in decisions)} "
                  f"build={t_build:.0f}s label={time.time() - t1:.0f}s", flush=True)
    else:
        print(f"SKIP {name} (all arms labelled or no source actions)", flush=True)
    recs, counts = [], collections.Counter()           # placeholder own-view summary so coverage2.main can finish
    for r in range(5):
        for f in range(AD.NF):
            counts.update([1])
    recs.append((1.0, 1, 1, 0.5))
    results = {arms[0]: dict(recs=np.asarray(recs).reshape(-1, 4), n_gt=dict(counts), bits=0,
                             rx_time=5 * (T[-1] - T[0]), frames=5 * AD.NF, n_pkts=0, id_collisions=0,
                             disc=np.empty((0, 2)), reacq=np.empty((0, 2)))}
    return si, results


if __name__ == "__main__":
    assert ARMS, "set A5_ARMS"
    C2.scene_job = scene_job
    C2.main()
