"""Profile the A5 PAIR5 label generation (a5data.pair5_scene) per scene with cProfile.

Same command line and environment as a5data.py (runs/swarmwm/scripts/a5_pair5.sh); extra env:
  A5_PROF_OUT  directory for <scene>.prof / <scene>.txt (default $A5_OUT/prof)
  A5_IMPL      'orig' (a5data.pair5_scene) or 'fast' (a5fast.pair5_scene)
Writes the scene pickle like a5data (to A5_OUT) so the output can be compared between implementations.
"""
import cProfile
import gzip
import io
import json
import os
import pickle
import pstats
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a5data as AD  # noqa: E402
import coverage2 as C2  # noqa: E402

C = C2.C


def scene_job(args):
    name, T, dets, gt, bad, arms, model, norm, si = args
    import torch
    torch.set_num_threads(1)
    t_build = time.perf_counter()
    net = C.W.make("objt", len(norm[0]))
    net.load_state_dict(torch.load(model, map_location="cpu"))
    net.eval()
    scene = C.Scene(name, T, dets, gt, net, norm, 1.5, 0.8)
    groups, _ = C.scene_groups(scene, gt, bad)
    t_build = time.perf_counter() - t_build
    actions = json.load(open(Path(AD.SRC) / f"{name}_{AD.ARM}.json"))["actions"]
    impl = os.environ.get("A5_IMPL", "orig")
    if impl == "fast":
        import a5fast
        fn = a5fast.pair5_scene
        a5fast.STATS.clear()
    else:
        fn = AD.pair5_scene
    out_dir = Path(os.environ.get("A5_PROF_OUT", str(AD.OUT / "prof")))
    out_dir.mkdir(parents=True, exist_ok=True)
    noprof = bool(os.environ.get("A5_NOPROF"))          # wall time without cProfile overhead
    pr = cProfile.Profile()
    t0 = time.perf_counter()
    if not noprof:
        pr.enable()
    out = fn(scene, gt, bad, groups, si, actions)
    if not noprof:
        pr.disable()
    wall = time.perf_counter() - t0
    s, s2 = io.StringIO(), io.StringIO()
    if not noprof:
        pr.dump_stats(str(out_dir / f"{name}_{impl}.prof"))
        pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(45)
        pstats.Stats(pr, stream=s2).sort_stats("tottime").print_stats(30)
    if impl == "fast":
        s2.write("\nSTATS " + json.dumps(dict(a5fast.STATS)) + "\n")
    base, decisions, n_gt, base_gospa = out
    ncand = sum(len(d["keys"]) for d in decisions)
    tag = impl + ("_noprof" if noprof else "")
    head = (f"scene {name} impl {tag} build {t_build:.1f}s pair5 {wall:.1f}s decisions {len(decisions)} "
            f"candidates {ncand} per-decision {wall / max(len(decisions), 1) * 1e3:.0f} ms "
            f"per-candidate {wall / max(ncand, 1) * 1e3:.1f} ms\n")
    open(out_dir / f"{name}_{tag}.txt", "w").write(head + s.getvalue() + "\n\n" + s2.getvalue())
    AD.OUT.mkdir(parents=True, exist_ok=True)
    pickle.dump(dict(scene=name, si=si, arm=AD.ARM, rx=AD.RX_CODE, feats=AD.FEATS, base=base, decisions=decisions,
                     n_gt=n_gt, base_gospa=base_gospa),
                gzip.open(AD.OUT / f"pair5_{impl}_{AD.ARM}_{name}.pkl.gz", "wb"))
    print("PROF " + head.strip(), flush=True)
    import numpy as np                    # placeholder summary row: coverage2.main needs one arm result per scene
    return si, {arms[0]: dict(recs=np.array([[1.0, 1, 1, 0.5]]), n_gt={1: 1}, bits=0, rx_time=1.0, frames=1,
                              n_pkts=0, id_collisions=0, disc=np.empty((0, 2)), reacq=np.empty((0, 2)))}


if __name__ == "__main__":
    C2.scene_job = scene_job
    C2.main()
