"""Job queue for the A1-0 screen: runs run_a10.py jobs with at most --procs parallel processes (CPU only).
Skips jobs whose results JSON exists; run_a10.py resumes from its checkpoint, so relaunching is safe.

  .venv\\Scripts\\python.exe swarmbridge\\experiments\\swarmwm\\a1\\launch_a10.py --matrix pilot --procs 4
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
OUT = os.path.join(ROOT, "runs", "swarmwm", "a1")
PY = sys.executable


def matrix(name, steps):
    jobs = []
    if name == "pilot":
        for m, r in [("nocomm", "R0"), ("obsshare", "R1"), ("learned", "R1"), ("refc", "R0")]:
            jobs.append(dict(method=m, regime=r, seed=100, steps=steps, tag="pilot"))
    elif name == "screen":
        for s in (0, 1, 2):
            jobs.append(dict(method="nocomm", regime="R0", seed=s, steps=steps, tag="screen"))
            jobs.append(dict(method="refc", regime="R0", seed=s, steps=steps, tag="screen"))
            for r in ("R1", "R3", "R5b4", "R5b1"):
                for m in ("learned", "obsshare"):
                    jobs.append(dict(method=m, regime=r, seed=s, steps=steps, tag="screen"))
        # slowest (learned) first within each seed is already the case; put seed-major order for early D1
    elif name == "mp_pilot":           # A1-1a moving prey, pilot seed 100
        for pm, tg in [(1.0, "mppilot10"), (0.5, "mppilot05")]:
            for m, r in [("learned", "R1"), ("obsshare", "R1"), ("nocomm", "R0"), ("refc", "R0")]:
                jobs.append(dict(method=m, regime=r, seed=100, steps=steps, tag=tg, p_move=pm))
    elif name in ("mp_screen10", "mp_screen05"):
        pm, tg = (1.0, "mp10") if name.endswith("10") else (0.5, "mp05")
        for s in (0, 1, 2):
            for r in ("R1", "R5b4"):
                for m in ("learned", "obsshare"):
                    jobs.append(dict(method=m, regime=r, seed=s, steps=steps, tag=tg, p_move=pm))
            jobs.append(dict(method="reflstate", regime="R5b4", seed=s, steps=steps, tag=tg, p_move=pm))
            for r in ("R3", "R5b1"):
                for m in ("learned", "obsshare"):
                    jobs.append(dict(method=m, regime=r, seed=s, steps=steps, tag=tg, p_move=pm))
            jobs.append(dict(method="refc", regime="R0", seed=s, steps=steps, tag=tg, p_move=pm))
            jobs.append(dict(method="nocomm", regime="R0", seed=s, steps=steps, tag=tg, p_move=pm))
    elif name in ("disc_pilot", "disc_d1", "disc_ret"):     # A1-1b Discovery-lite
        dx = ["--env", "disc", "--B", "76", "--hid", "64", "--n-envs", "128", "--n-mb", "1", "--n-curve", "64",
              "--eval-every", "250000"]
        if name == "disc_pilot":
            for m, r in [("learned", "R1"), ("obsshare", "R1"), ("nocomm", "R0"), ("refc", "R0")]:
                jobs.append(dict(method=m, regime=r, seed=100, steps=steps, tag="discpilot", extra=dx))
        elif name == "disc_d1":
            for s in (0, 1, 2):
                for m, r in [("learned", "R1"), ("obsshare", "R1"), ("nocomm", "R0"), ("refc", "R0")]:
                    jobs.append(dict(method=m, regime=r, seed=s, steps=steps, tag="disc", extra=dx))
        else:
            for s in (0, 1, 2):
                for r in ("R5b4", "R3", "R5b1"):
                    for m in ("learned", "obsshare"):
                        jobs.append(dict(method=m, regime=r, seed=s, steps=steps, tag="disc", extra=dx))
                jobs.append(dict(method="reflstate", regime="R5b4", seed=s, steps=steps, tag="disc", extra=dx))
    else:
        raise ValueError(name)
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--procs", type=int, default=6)
    args = ap.parse_args()
    os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    lf = open(os.path.join(OUT, "logs", f"launcher_{args.matrix}.log"), "a", buffering=1)

    def log(m):
        lf.write(time.strftime("%Y-%m-%d %H:%M:%S ") + m + "\n")

    jobs = matrix(args.matrix, args.steps)
    todo = []
    for j in jobs:
        run = f"{j['tag']}_{j['method']}_{j['regime']}_s{j['seed']}"
        if os.path.exists(os.path.join(OUT, "results", run + ".json")):
            continue
        todo.append((run, j))
    log(f"launcher start matrix={args.matrix} steps={args.steps} todo={len(todo)}/{len(jobs)} procs={args.procs}")
    running = []
    while todo or running:
        while todo and len(running) < args.procs:
            run, j = todo.pop(0)
            cmd = [PY, os.path.join(HERE, "run_a10.py"), "--method", j["method"], "--regime", j["regime"],
                   "--seed", str(j["seed"]), "--steps", str(j["steps"]), "--tag", j["tag"],
                   "--p-move", str(j.get("p_move", 0.0))] + list(j.get("extra", []))
            err = open(os.path.join(OUT, "logs", run + ".stderr"), "a")
            p = subprocess.Popen(cmd, stdout=err, stderr=err, cwd=ROOT)
            running.append((run, p, time.time()))
            log(f"started {run} pid={p.pid}")
        time.sleep(5)
        still = []
        for run, p, t0 in running:
            rc = p.poll()
            if rc is None:
                still.append((run, p, t0))
            else:
                log(f"finished {run} rc={rc} wall={time.time() - t0:.0f}s")
        running = still
    log("ALL DONE")


if __name__ == "__main__":
    main()
