"""external-benchmark.md s9: tables for the s8 comparison (pre-declared statistics, s8d) from compare.jsonl and the
s8e supplement compare_supp.jsonl. Analysis only (no episodes are run).

- Contrasts are paired by block (5 blocks x 2,000 episodes), 95% t interval with df 4 (compare.ci).
- win / tie / loss = CI above 0 / containing 0 / below 0, counted once per point.
- Primary grid = the 48 d=0 points; secondary = the 12 delay-u points. On the delay-u points the Bayes decomposition
  uses the in-flight-aware privileged variants bayes_He / bayes_HCe (s8e); the s8a variants are listed beside them.
usage: python report9.py <compare.jsonl> <compare_supp.jsonl> <out.json>
"""
import json
import sys

import numpy as np

T95_4 = 2.776
POLS = ["never", "first", "periodic", "onchange", "voi", "bayes", "rollout"]
PRIV = ["bayes_H", "bayes_C", "bayes_HC", "rollout_H", "rollout_C", "rollout_HC"]


def ci(x):
    x = np.asarray(x, float)
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    return [float(m), float(m - T95_4 * se), float(m + T95_4 * se)]


def cls(c):
    return "win" if c[1] > 0 else "loss" if c[2] < 0 else "tie"


def tally(cs):
    out = {"mean": float(np.mean([c[0] for c in cs])) if cs else None, "n": len(cs), "win": 0, "tie": 0, "loss": 0}
    for c in cs:
        out[cls(c)] += 1
    return out


def main(src, supp, dst):
    rows = [json.loads(l) for l in open(src) if l.strip()]
    sup = {json.loads(l)["key"]: json.loads(l)["blocks"] for l in open(supp) if l.strip()}
    R = lambda bl, k: np.array(bl[k]["ret"])
    sets = {"primary_d0": [r for r in rows if r["point"]["delay"] == 0],
            "delay_u": [r for r in rows if r["point"]["delay"] != 0]}
    rep = {"n_points": {k: len(v) for k, v in sets.items()}, "subsets": {}}
    for sname, rs in sets.items():
        S = {}
        # every policy - send-on-change and - Bayes
        for base in ("onchange", "bayes"):
            for k in POLS + PRIV + ["oracle_listener"]:
                if k != base:
                    S[f"{k} - {base}"] = tally([ci(R(r["blocks"], k) - R(r["blocks"], base)) for r in rs])
        # decomposition, overall and by loss regime
        dec = {}
        for fam in ("bayes", "rollout"):
            for lo in ("all", "R1", "R3", "R5b4"):
                rr = [r for r in rs if lo == "all" or r["point"]["loss"] == lo]
                d = {}
                for sfx in ("_H", "_C", "_HC"):
                    d[sfx[1:]] = tally([ci(R(r["blocks"], fam + sfx) - R(r["blocks"], fam)) for r in rr])
                d["interaction"] = tally([ci(R(r["blocks"], fam + "_HC") - R(r["blocks"], fam + "_H")
                                             - R(r["blocks"], fam + "_C") + R(r["blocks"], fam)) for r in rr])
                if sname == "delay_u" and fam == "bayes":      # s8e in-flight-aware variants
                    He = lambda r: np.array(sup[r["key"]]["bayes_He"]["ret"])
                    HCe = lambda r: np.array(sup[r["key"]]["bayes_HCe"]["ret"])
                    d["He"] = tally([ci(He(r) - R(r["blocks"], "bayes")) for r in rr])
                    d["HCe"] = tally([ci(HCe(r) - R(r["blocks"], "bayes")) for r in rr])
                    d["interaction_e"] = tally([ci(HCe(r) - He(r) - R(r["blocks"], "bayes_C") + R(r["blocks"], "bayes"))
                                                for r in rr])
                    d["He - onchange"] = tally([ci(He(r) - R(r["blocks"], "onchange")) for r in rr])
                    d["HCe - onchange"] = tally([ci(HCe(r) - R(r["blocks"], "onchange")) for r in rr])
                dec[f"{fam}|{lo}"] = d
        S["_decomposition"] = dec
        # traffic and the oracle-listener gap
        S["_mean"] = {k: {m: float(np.mean([np.mean(r["blocks"][k][m]) for r in rs])) for m in ("ret", "sends", "bits")}
                      for k in POLS + PRIV + ["oracle_listener"]}
        best = [max(np.mean(r["blocks"][k]["ret"]) for k in POLS if k != "never") for r in rs]
        S["_oracle_minus_best_nonpriv"] = float(np.mean([np.mean(r["blocks"]["oracle_listener"]["ret"]) - b
                                                         for r, b in zip(rs, best)]))
        # by loss regime: Bayes / Rollout - send-on-change
        S["_by_loss"] = {lo: {k: tally([ci(R(r["blocks"], k) - R(r["blocks"], "onchange")) for r in rs
                                        if r["point"]["loss"] == lo]) for k in ("bayes", "rollout", "periodic", "voi")}
                         for lo in ("R1", "R3", "R5b4")}
        # points where nobody can gain: the best non-privileged policy ties send-on-change
        rep["subsets"][sname] = S
    json.dump(rep, open(dst, "w"), indent=1)
    for sname, S in rep["subsets"].items():
        print(f"== {sname} ({rep['n_points'][sname]} points)  oracle-best gap {S['_oracle_minus_best_nonpriv']:+.3f}")
        for k, v in S.items():
            if not k.startswith("_"):
                print(f"  {k:28s} mean {v['mean']:+.3f}  w/t/l {v['win']}/{v['tie']}/{v['loss']}")
        for k, d in S["_decomposition"].items():
            print("  dec", k, "  ".join(f"{a} {v['mean']:+.3f} ({v['win']}/{v['tie']}/{v['loss']})" for a, v in d.items()))
        for lo, d in S["_by_loss"].items():
            print("  loss", lo, "  ".join(f"{a} {v['mean']:+.3f} ({v['win']}/{v['tie']}/{v['loss']})" for a, v in d.items()))
        print("  traffic", {k: (round(v["ret"], 2), round(v["sends"], 2)) for k, v in S["_mean"].items()})


if __name__ == "__main__":
    main(*sys.argv[1:4])
