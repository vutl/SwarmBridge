"""Post-hoc zero-shot stress evaluation of finished A1-0 / A1-1a comm policies (no training).
Usage: posthoc_eval.py [tag]   (default "screen" = A1-0; "mp10" / "mp05" = moving prey, p_move from the checkpoint).

Evaluates every finished screen comm checkpoint on harsher link levels that were not trained:
R3 p = 0.5 and 0.7 (i.i.d.), R5 burst 16 (mean loss 0.3). Same 500 held-out episodes (CRN).
Writes runs/swarmwm/a1/results/posthoc_stress.json. These are TR-mismatch numbers (lower bounds for a policy
trained in that level), labelled exploratory.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import channel  # noqa: E402
from channel import Regime  # noqa: E402
from agents import Agent  # noqa: E402
from run_a10 import evaluate, EVAL_SEEDS, OUT  # noqa: E402

EXTRA = {"R3p5": Regime("R3p5", "iid", p=0.5), "R3p7": Regime("R3p7", "iid", p=0.7)}
channel.REGIMES.update(EXTRA)          # R5b16 is already defined in channel.REGIMES
STRESS = ["R3p5", "R3p7", "R5b16"]


def main():
    torch.set_num_threads(1)
    tag = sys.argv[1] if len(sys.argv) > 1 else "screen"      # A1-0: screen; A1-1a: mp10 / mp05
    out = {}
    for ck in sorted(glob.glob(os.path.join(OUT, "ckpt", tag + "_*.pt"))):
        d = torch.load(ck, weights_only=False)
        a = d["args"]
        if not d.get("final") or a["method"] not in ("obsshare", "learned") or a.get("env", "pp") != "pp":
            continue
        agent = Agent(a["method"], 3, 27, B=a["B"], hid=a["hid"])
        pm = a.get("p_move", 0.0)
        agent.load_state_dict(d["model"])
        run = os.path.basename(ck)[:-3]
        out[run] = dict(method=a["method"], regime=a["regime"], seed=a["seed"],
                        final={r: evaluate(agent, r, EVAL_SEEDS, p_move=pm) for r in STRESS})
        print(run, {r: round(v["ret"], 4) for r, v in out[run]["final"].items()}, flush=True)
    name = "posthoc_stress.json" if tag == "screen" else f"posthoc_stress_{tag}.json"
    json.dump(out, open(os.path.join(OUT, "results", name), "w"), indent=1)


if __name__ == "__main__":
    main()
