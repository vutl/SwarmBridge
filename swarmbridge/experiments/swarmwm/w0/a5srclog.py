"""Source-arm behaviour logging for the full-pool label-scaling runs: planning3's harness, with two changes.

1. Stable per-scene seed (seed = scene number, e.g. scene_0412 -> 412) instead of the position of the scene in the
   selected list. coverage2.main passes si = index in the selected scene list as the scene seed (delivery delays,
   random candidates); with resumable runs over changing scene lists that index changes, the scene number does not.
   The PAIR5 labels of these scenes (a5labels.py) use the same rule, so each source log and its labels share one seed.
   (The 93 row-1 scenes labelled in December keep their offset-position seeds; their logs and labels are reused.)
   A5_SEED_RULE=index restores coverage2's rule (used to reproduce committed logs).
2. planning3.Planner.shortlist is replaced by a5fast.FastPlanner.shortlist (bit-identical priorities, the measured
   hot spot of the planner arms). A5_SRCLOG_FAST=0 keeps the original.
Command line and environment: as planning3.py (PLAN_OUT = action dir, A5_MODELS for a5-* arms).
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a5fast  # noqa: E402
import coverage2 as C2  # noqa: E402
import planning3 as P3  # noqa: E402

SEED_RULE = os.environ.get("A5_SEED_RULE", "scene")
stable_seed = a5fast.stable_seed


def scene_job(args):
    if SEED_RULE == "scene":
        args = tuple(args[:-1]) + (stable_seed(args[0]),)
    return P3.scene_job(args)


if __name__ == "__main__":
    if os.environ.get("A5_SRCLOG_FAST", "1") != "0":       # patched in the main process only (forked workers inherit)
        P3.Planner.shortlist = a5fast.FastPlanner.shortlist
    C2.scene_job = scene_job
    C2.main()
