"""Markdown tables from w0_results.json (W0-lite) and ha3 json. Usage: python summarize.py <w0_results.json> [<ha3.json>]"""
import json
import sys

BINS = ("0.5", "1.0", "2.0", "3.0", "5.0")


def w0(p):
    r = json.load(open(p))
    print(f"Val pairs: {r['n_val_pairs']:,}; train anchors: {r['n_train_anchors']:,}.\n")
    print("**Mean / p90 position error (m), all val pairs**\n")
    print("| Arm | " + " | ".join(f"{b} s" for b in BINS) + " |")
    print("|---|" + "---|" * len(BINS))
    for name, d in r["arms"].items():
        print(f"| {name} | " + " | ".join(f"{d['bins'][b]['all']['mean']:.2f} / {d['bins'][b]['all']['p90']:.2f}" for b in BINS) + " |")
    print("\n**Mean-error difference vs KF-CV (m), scene-bootstrap 95% CI (negative = better than KF)**\n")
    for sub in ("all", "turning", "missed", "young"):
        print(f"\n*Subset: {sub}*\n")
        print("| Arm | " + " | ".join(f"{b} s" for b in BINS) + " |")
        print("|---|" + "---|" * len(BINS))
        for name, d in r["vs_kf"].items():
            if name in ("hold", "ca"):
                continue
            cells = []
            for b in BINS:
                x = d[b][sub]
                cells.append(f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]")
            print(f"| {name} | " + " | ".join(cells) + " |")
    print("\n**Calibration: Laplace NLL / 90% coverage (all)**\n")
    print("| Arm | " + " | ".join(f"{b} s" for b in BINS) + " |")
    print("|---|" + "---|" * len(BINS))
    for name, d in r["arms"].items():
        print(f"| {name} | " + " | ".join(f"{d['bins'][b]['all']['nll']:.2f} / {d['bins'][b]['all']['cov90']:.2f}" for b in BINS) + " |")
    n = {s: r["arms"]["kf"]["bins"]["1.0"][s]["n"] for s in ("all", "turning", "missed", "young")}
    print(f"\nSubset sizes at 1 s: {n}")


def ha3(p):
    r = json.load(open(p))
    for reg, d in r["regimes"].items():
        print(f"\n*{reg}, mean age {d['mean_age_s']:.2f} s, {d['anchors']:,} anchors*\n")
        print("| Message | " + " | ".join(d["arms"].keys()) + " |")
        print("|---|" + "---|" * len(d["arms"]))
        names = list(next(iter(d["arms"].values())).keys())
        for nm in names:
            cells = []
            for tag in d["arms"]:
                x = d["arms"][tag].get(nm)
                cells.append("—" if x is None else f"{x['mean_err_m']:.3f} ({x['diff_vs_A3-0']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}])")
            print(f"| {nm} | " + " | ".join(cells) + " |")
        sw = d["kf_split_sweep_32bit"]
        best = min(sw, key=sw.get)
        print(f"\nKF 32-bit split sweep (mean error, m): " + ", ".join(f"{k} {v:.3f}" for k, v in sw.items()) + f"; best {best}.")


if __name__ == "__main__":
    w0(sys.argv[1])
    if len(sys.argv) > 2:
        ha3(sys.argv[2])
