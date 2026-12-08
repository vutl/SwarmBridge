"""Print markdown tables from the W0 uncertainty results (w0u_main.json, w0u_loto.json).
Usage: python -I uncertainty_tables.py <w0u_main.json> [<w0u_loto.json>]"""
import json
import sys

BINS = ("0.5", "1.0", "2.0", "3.0", "5.0")


def ci(t, f="{:+.2f}"):
    return f"{f.format(t[0])} [{f.format(t[1])}, {f.format(t[2])}]" if t else "–"


def main_tables(r):
    A = r["arms"]
    kinds = sorted({n.rsplit("_s", 1)[0] for n in A}, key=lambda k: list(A).index(k + "_s0"))
    seeds = sorted({n.rsplit("_s", 1)[1] for n in A})
    print("params:", {k: A[f"{k}_s0"]["params"] for k in kinds})
    print("subset sizes:", r["subset_sizes"])
    for var in ("raw", "glob", "ctx", "ctxhr"):
        for sn in ("all", "turning", "nonturn", "missed", "young"):
            print(f"\n### {var} / {sn}: err | NLL | HPD cov90 | cov50 | marg90 | box90 (seed {'/'.join(seeds)})")
            print("| head | " + " | ".join(f"{b} s" for b in BINS) + " |")
            print("|---|" + "---|" * len(BINS))
            for k in kinds:
                cells = []
                for b in BINS:
                    vals = [A[f"{k}_s{s}"]["tables"][var][b].get(sn) for s in seeds]
                    if vals[0] is None:
                        cells.append("–")
                        continue
                    cells.append(" / ".join(f"{v['mean']:.2f}" for v in vals) + " · " + " / ".join(f"{v['nll']:.2f}" for v in vals)
                                 + " · " + " / ".join(f"{v['cov90']:.2f}" for v in vals) + " · " + " / ".join(f"{v['cov50']:.2f}" for v in vals)
                                 + " · " + f"{vals[0]['marg90']:.2f} · {vals[0]['box90']:.2f}")
                print(f"| {k} | " + " | ".join(cells) + " |")
    for var in ("glob", "ctx"):
        for sn in ("all", "turning", "nonturn"):
            print(f"\n### diff vs lap1-glob ({var}, {sn}), seed 0 then seed 1: dNLL ; dcov90 ; derr")
            for k in kinds:
                if k == "lap1":
                    continue
                row = []
                for b in BINS:
                    parts = []
                    for s in seeds:
                        v = A[f"{k}_s{s}"]["tables"][var][b].get(sn, {}).get("vs_lap1glob")
                        if v:
                            parts.append(f"{ci(v['nll'])} ; {ci(v['cov90'], '{:+.3f}')} ; {ci(v['err'])}")
                    row.append(" // ".join(parts))
                print(f"- {k}: " + " | ".join(f"{b}s {c}" for b, c in zip(BINS, row)))
    for s in seeds:
        L = A[f"lap1_s{s}"]
        for m in ("ctx", "ctxhr"):
            print(f"\n### lap1 s{s} {m} - glob: dNLL ; dcov90 ; dcov50")
            for sn in ("all", "turning", "nonturn", "missed", "young"):
                print(f"- {sn}: " + " | ".join(
                    f"{b}s {ci(L['tables_ctx_vs_glob'][m][b][sn]['nll'])} ; {ci(L['tables_ctx_vs_glob'][m][b][sn]['cov90'], '{:+.3f}')} ; "
                    f"{ci(L['tables_ctx_vs_glob'][m][b][sn]['cov50'], '{:+.3f}')}" for b in BINS if L['tables_ctx_vs_glob'][m][b].get(sn)))
        print(f"\n### lap1 s{s} diagnosis of turning")
        for b in BINS:
            d = L["diag_turning"][b]
            print(f"- {b}s: " + json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items()}))
        print(f"calibration lap1 s{s}: " + json.dumps({b: L["calibration"][b]["glob"] for b in BINS}))
    for k in kinds:
        if "diag_modes" in A[f"{k}_s0"]:
            print(f"\n### modes {k} (s0)")
            for b in BINS:
                print(f"- {b}s: " + json.dumps({sn: {kk: round(vv, 3) for kk, vv in d.items()} for sn, d in A[f"{k}_s0"]["diag_modes"][b].items()}))
    print("\n### ADE/FDE (dt <= 5 s), seed 0: ade | ade_top | minade | fde | fde_top | minfde ; minade/minfde vs lap1")
    for sn in ("all", "turning", "all_long", "turning_long"):
        print(f"\n{sn}")
        for k in kinds:
            v = A[f"{k}_s0"]["ade_fde"].get(sn)
            if not v:
                continue
            extra = ""
            if "minade_vs_lap1_ade" in v:
                extra = f" ; ade {ci(v['ade_vs_lap1_ade'])} minade {ci(v['minade_vs_lap1_ade'])} minfde {ci(v['minfde_vs_lap1_fde'])}"
            print(f"- {k} (n {v['n']}): {v['ade']:.2f} | {v['ade_top']:.2f} | {v['minade']:.2f} | {v['fde']:.2f} | {v['fde_top']:.2f} | {v['minfde']:.2f}{extra}")
    print("\n### reliability (HPD coverage at 0.1..0.9), glob, seed 0")
    for sn in ("all", "turning"):
        for b in ("1.0", "5.0"):
            print(f"{sn} {b}s")
            for k in kinds:
                v = A[f"{k}_s0"]["tables"]["glob"][b].get(sn)
                if v:
                    print(f"  {k}: " + " ".join(f"{x:.2f}" for x in v["hpd"]) + "  pit " + " ".join(f"{x:.3f}" for x in v["pit_hist"]))


def loto_tables(r):
    print("\n## LOTO towns:", r["towns_train_scenes"], r["towns_val_scenes"])
    for name, a in r["arms"].items():
        print(f"\n### {name}: control {a.get('control_info')}")
        for m in ("glob", "ctx"):
            for sn in ("all", "turning", "nonturn"):
                print(f"{m} {sn}: unseen / seen-ctl / seen-main cov90 ; NLL ; err ; unseen-ctl dcov90, dNLL")
                for b in BINS:
                    o = a["pooled_unseen_town"][m][b].get(sn)
                    if not o:
                        continue
                    u, c, mm = o["unseen"], o["seen_ctl"], o["seen_main"]
                    print(f"  {b}s: {u['cov90']:.3f}/{c['cov90']:.3f}/{mm['cov90']:.3f} ; {u['nll']:.2f}/{c['nll']:.2f}/{mm['nll']:.2f} ; "
                          f"{u['mean']:.2f}/{c['mean']:.2f}/{mm['mean']:.2f} ; {ci(o['unseen_minus_ctl']['cov90'], '{:+.3f}')} {ci(o['unseen_minus_ctl']['nll'])}")
        for t, f in a["folds"].items():
            print(f"  fold {t} {f['info']}: train-town glob cov90 all/turn " + " ".join(
                f"{b}s {f['train_town']['glob'][b].get('all', {}).get('cov90', float('nan')):.3f}/{f['train_town']['glob'][b].get('turning', {}).get('cov90', float('nan')):.3f}" for b in BINS)
                + " | val-town " + " ".join(f"{b}s {f['val_town']['glob'][b].get('all', {}).get('cov90', float('nan')):.3f}" for b in BINS)
                + " | scales " + " ".join(f"{f['calibration'][b]['glob']:.2f}" for b in BINS))


if __name__ == "__main__":
    main_tables(json.load(open(sys.argv[1])))
    if len(sys.argv) > 2:
        loto_tables(json.load(open(sys.argv[2])))
