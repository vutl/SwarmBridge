"""Print markdown tables from a coverage2 / iswm result json. Usage: python -I cov2_tables.py <json> [arm prefix ...]"""
import json
import sys


def row(a, s):
    rp, rf = s["recall_at_p_by_group"], s["recall_full_by_group"]
    d, r = s["discovery_km"], s["reacq_km"]
    f = lambda x: "—" if x is None else f"{x:.2f}"
    return (f"| {a} | {s['kbit_per_rx_s']:.1f} | {s['AP']:.3f} | {s['precision']:.3f} | {s['F1']:.3f} | {s['maxF1']:.3f} | "
            f"{rp['G2']:.3f} / {rp['G3']:.3f} / {rp['G4']:.3f} | {rf['G3']:.3f} / {rf['G4']:.3f} | "
            f"{f(d[1])} / {f(d[2])} / {f(d[3])} | {f(r[1])} / {f(r[2])} / {f(r[3])} |")


def main():
    res = json.load(open(sys.argv[1]))
    pre = sys.argv[2:]
    print(f"scenes {res['scenes']}, p_target {res['p_target']:.3f} ({res['p_target_from']})\n")
    print("| Arm | kbit/s per rx | AP | P | F1 | maxF1 | R@P G2 / G3 / G4 | full R G3 / G4 | disc by 0.5/1/2 s | reacq by 0.5/1/2 s |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for a, s in res["arms"].items():
        if not pre or any(a.startswith(p) for p in pre):
            print(row(a, s))
    if res.get("contrasts"):
        print("\n| Contrast | AP | F1 | G3@P | G4@P |\n|---|---|---|---|---|")
        for k, v in res["contrasts"].items():
            if not pre or any(k.startswith(p) for p in pre):
                print(f"| {k} | " + " | ".join(f"{v[m][0]:+.3f} [{v[m][1]:+.3f}, {v[m][2]:+.3f}]" for m in ("AP", "F1", "G3_at_p", "G4_at_p")) + " |")
    if res.get("factorial"):
        print("\n| Policy-delay | metric | sender (content) | receiver (memory) | interaction |\n|---|---|---|---|---|")
        for k, v in res["factorial"].items():
            for m in ("AP", "G2", "G3", "G4"):
                print(f"| {k} | {m} | {v[m]['sender']:+.3f} | {v[m]['receiver']:+.3f} | {v[m]['interaction']:+.3f} |")
    if res.get("pareto"):
        print("\n| Family | cap: kbit/s -> AP / G4@P |\n|---|---|")
        for k, pts in res["pareto"].items():
            print(f"| {k} | " + "; ".join(f"{p['cap']}: {p['kbit_s']:.1f} -> {p['AP']:.3f} / {p['G4_at_p']:.3f}" for p in pts) + " |")


if __name__ == "__main__":
    main()
