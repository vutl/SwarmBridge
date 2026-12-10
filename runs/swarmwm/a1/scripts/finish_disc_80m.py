"""Summarize the 12 post-hoc Discovery-lite runs once their final JSON files exist."""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "swarmbridge/experiments/swarmwm/a1"))
from analyse_a10 import curve_stats, plot_curves, welch_ci  # noqa: E402
from launch_a10 import matrix  # noqa: E402

STEPS = 80_000_000


def collect(results):
    runs, pending = {}, []
    for job in matrix("disc_d1", STEPS):
        method, regime, seed = job["method"], job["regime"], job["seed"]
        name = f"disc_{method}_{regime}_s{seed}"
        path = results / f"{name}.json"
        if not path.exists():
            pending.append(name)
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if (data["method"], data["regime"], data["seed"]) != (method, regime, seed):
            raise ValueError(f"{path}: run metadata mismatch")
        if data["args"]["steps"] != STEPS or data["env_steps"] < STEPS or regime not in data["final"]:
            pending.append(name)
            continue
        runs.setdefault(method, []).append(data)
    return runs, pending


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-hours", type=float, default=0)
    args = parser.parse_args()
    out = Path(__file__).resolve().parents[1]
    deadline = time.monotonic() + args.wait_hours * 3600
    previous = None
    while True:
        runs, pending = collect(out / "results")
        if not pending:
            break
        if pending != previous:
            print(f"Waiting for {len(pending)}/12: {', '.join(pending)}", flush=True)
            previous = pending
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise SystemExit("Incomplete 80M matrix; no summary written.")
        time.sleep(min(60, remaining))

    values = {
        method: [row["final"][row["regime"]]["ret"] for row in rows]
        for method, rows in runs.items()
    }
    control = values["nocomm"]
    summary = {
        "design": "post-hoc 80M continuation; the pre-registered D1 result stays at 40M",
        "steps": STEPS,
        "primary_family_selected_on_original_pilot": "obsshare",
        "return_by_seed": values,
        "coverage_by_seed": {
            method: [row["final"][row["regime"]]["covered"] for row in rows]
            for method, rows in runs.items()
        },
        "contrasts_vs_nocomm": {
            m: {"delta": (sum(v) - sum(control)) / len(v), "welch_ci_95": list(welch_ci(v, control))}
            for m, v in values.items() if m != "nocomm"
        },
    }
    groups = {m: curve_stats(rows) for m, rows in runs.items()}
    lo = min(min(c["min"]) for c in groups.values())
    hi = max(max(c["max"]) for c in groups.values())
    pad = 0.05 * (hi - lo + 1e-9)
    plot_curves([groups], ["Discovery-lite 80M (post-hoc)"], str(out / "a11_disc_80M_curves.png"),
                ylim=(lo - pad, hi + pad),
                note="Training-seed means and min-max bands, three seeds per method.")
    result = out / "a11_disc_80M_summary.json"
    temp = result.with_suffix(".tmp.json")
    temp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temp.replace(result)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
