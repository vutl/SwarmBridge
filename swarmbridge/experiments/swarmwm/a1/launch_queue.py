"""Long-lived job queue for A1-1 (CPU, detached). Re-reads a queue file and re-imports the matrix definitions
(launch_a10.matrix) every loop, so matrices can be added while it runs. It adopts run_a10.py processes that are
already running (found by command line), so the launcher itself can be restarted without duplicating jobs.

Queue file (runs/swarmwm/a1/queue.txt), one directive per line:
  procs 5                      # max parallel run_a10.py runs, counting adopted ones (re-read every loop)
  matrix mp_screen10 4000000   # a matrix name from launch_a10.matrix and its env-step budget
  stop                         # exit once everything listed is done
Jobs whose results JSON exists are skipped; run_a10.py resumes from its checkpoint after a crash/restart.
"""
from __future__ import annotations

import importlib
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import launch_a10  # noqa: E402

OUT, ROOT, PY = launch_a10.OUT, launch_a10.ROOT, launch_a10.PY
QF = os.path.join(OUT, "queue.txt")


def parse(log):
    procs, jobs, end = 5, [], False
    if not os.path.exists(QF):
        return procs, jobs, end
    try:
        importlib.reload(launch_a10)
    except Exception as ex:  # noqa: BLE001
        log(f"reload failed: {ex!r}")
    for line in open(QF):
        w = line.split("#")[0].split()
        if not w:
            continue
        try:
            if w[0] == "procs":
                procs = int(w[1])
            elif w[0] == "matrix":
                jobs += launch_a10.matrix(w[1], int(w[2]))
            elif w[0] in ("stop", "end"):
                end = True
        except Exception as ex:  # noqa: BLE001
            log(f"bad queue line {line.strip()!r}: {ex!r}")
    return procs, jobs, end


def run_name(j):
    return f"{j['tag']}_{j['method']}_{j['regime']}_s{j['seed']}"


def external_runs():
    """Run names of run_a10.py processes currently alive (any parent)."""
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | ForEach-Object { $_.CommandLine }"],
            capture_output=True, text=True, timeout=60).stdout
    except Exception:  # noqa: BLE001
        return None
    names = set()
    for cl in out.splitlines():
        if "run_a10.py" not in cl:
            continue
        g = {k: re.search(rf"--{k}\s+(\S+)", cl) for k in ("tag", "method", "regime", "seed")}
        if all(g.values()):
            names.add(f"{g['tag'].group(1)}_{g['method'].group(1)}_{g['regime'].group(1)}_s{g['seed'].group(1)}")
    return names


def main():
    lf = open(os.path.join(OUT, "logs", "launcher_queue.log"), "a", buffering=1)

    def log(m):
        lf.write(time.strftime("%Y-%m-%d %H:%M:%S ") + m + "\n")

    log("queue launcher start (v2: reload + adopt)")
    own, fails, known_ext = [], {}, set()
    while True:
        procs, jobs, end = parse(log)
        ext = external_runs()
        if ext is None:
            time.sleep(20)
            continue
        own_names = {r for r, _, _ in own}
        adopted = ext - own_names
        if adopted != known_ext:
            log(f"adopted running: {sorted(adopted)}")
            known_ext = adopted
        busy = own_names | ext
        todo = [j for j in jobs if run_name(j) not in busy and fails.get(run_name(j), 0) <= 2
                and not os.path.exists(os.path.join(OUT, "results", run_name(j) + ".json"))]
        n_running = len(busy)
        while todo and n_running < procs:
            j = todo.pop(0)
            run = run_name(j)
            cmd = [PY, os.path.join(HERE, "run_a10.py"), "--method", j["method"], "--regime", j["regime"],
                   "--seed", str(j["seed"]), "--steps", str(j["steps"]), "--tag", j["tag"],
                   "--p-move", str(j.get("p_move", 0.0))] + list(j.get("extra", []))
            err = open(os.path.join(OUT, "logs", run + ".stderr"), "a")
            p = subprocess.Popen(cmd, stdout=err, stderr=err, cwd=ROOT)
            own.append((run, p, time.time()))
            n_running += 1
            log(f"started {run} pid={p.pid} (procs={procs}, running={n_running}, queued={len(todo)})")
        time.sleep(20)
        still = []
        for run, p, t0 in own:
            rc = p.poll()
            if rc is None:
                still.append((run, p, t0))
            else:
                log(f"finished {run} rc={rc} wall={time.time() - t0:.0f}s")
                if rc != 0:
                    fails[run] = fails.get(run, 0) + 1
        own = still
        if end and not own and not todo and not (ext - {r for r, _, _ in own}):
            log("ALL DONE (stop)")
            break


if __name__ == "__main__":
    main()
