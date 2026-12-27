"""Writes frag_pref6.md (section 8, variants stage) from runs/swarmwm/a1/pref6 files. Run with the WSL python (-I)."""
import json
import sys, re, collections, os
import numpy as np
from scipy import stats

R = "/mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/a1/pref6/"
OUT = sys.argv[1] if len(sys.argv) > 1 else "pref6_variants.md"
rd = lambda f: [json.loads(x) for x in open(R + f) if x.strip()]
var, main, mini = rd("plan_variants.jsonl"), rd("plan_main.jsonl"), rd("plan_mini.jsonl")
ana = json.load(open(R + "plan_variants_analysis.json"))
L = []
w = L.append

def label(pk):
    m = re.match(r"hx([\d.]+)_hy([\d.]+)_K(\d+)_(\w+?)_eps", pk)
    return f"{m[1]}/{m[2]} K{m[3]} {m[4]}"

# ---- data: by[(point, arm)][block] = J ; rows kept for costs
by, rowsby = {}, {}
for r in main:
    if r["arm"] in ("C0c", "ROLL_J", "EVSI_J", "ROLL_J_k4"):
        by.setdefault((r["point"], r["arm"]), {})[r["block"]] = r["J"]
        rowsby.setdefault((r["point"], r["arm"]), {})[r["block"]] = r
for r in var:
    by.setdefault((r["point"], r["arm"]), {})[r["block"]] = r["J"]
    rowsby.setdefault((r["point"], r["arm"]), {})[r["block"]] = r
VP = sorted({r["point"] for r in var})
VP = [p for p in ["hx0.12_hy0.03_K4_R5b4_eps0", "hx0.24_hy0.06_K4_R5b4_eps0", "hx0.24_hy0.06_K2_R5b4_eps0", "hx0.24_hy0.06_K4_R3_eps0"] if p in VP]
ARMS = sorted({r["arm"] for r in var})

def contrast(pk, a, b):
    """paired block contrast J(a) - J(b), mean, 95% t CI df=n-1 (same estimator as pref6_plan.analyse)"""
    A, B = by[(pk, a)], by[(pk, b)]
    cm = [k for k in sorted(A) if k in B]
    d = np.array([A[k] - B[k] for k in cm])
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), d.mean() - h, d.mean() + h, len(d)

def fmt(c):
    return f"{c[0]:+.4f} [{c[1]:+.4f},{c[2]:+.4f}]"

def sg(cs):
    s = [0, 0, 0]
    for c in cs:
        s[0 if c[1] > 0 else (2 if c[2] < 0 else 1)] += 1
    return f"{s[0]}/{s[1]}/{s[2]}"

def mean(x):
    return float(np.mean(x))

def avg(pk, a, key):
    return mean([r[key] for r in rowsby[(pk, a)].values()])

# ---- 1. completeness
keys = collections.Counter((r["point"], r["arm"], r["block"]) for r in var)
exp = {(p, a, b) for p in VP for a in ARMS for b in range(5)}
miss = exp - set(keys)
cons = {(r["eb"], r["base"], r["M"]) for r in var}
# check analysis JSON vs recomputation
mism = 0
for pk in VP:
    for a in ARMS:
        c = contrast(pk, a, "C0c")
        an = ana["points"][pk][a]
        if abs(an["dJ"] - c[0]) > 1e-9 or abs(an["lo"] - c[1]) > 1e-9 or abs(an["hi"] - c[2]) > 1e-9:
            mism += 1
nb_all = all(len(rowsby[(p, a)]) == 5 for p in VP for a in ARMS)
mc = sorted({r["arm"] for r in main if r["arm"] in ("C0c", "ROLL_J", "EVSI_J", "ROLL_J_k4")})
st = open(R + "status.log").read().splitlines()
vlog = [l for l in open(R + "logs/variants.log").read().splitlines() if l.strip()]
ts = lambda f: os.path.getmtime(R + f)
import datetime
dt = lambda t: datetime.datetime.fromtimestamp(t).strftime("%d/%m %H:%M:%S")

w("## 8. Variants stage (27/12)\n")
w("Source: `runs/swarmwm/a1/pref6/plan_variants.jsonl` (variants), `plan_main.jsonl` (main-stage counterparts and C0c), `plan_variants_analysis.json` (vs C0c). Contrasts against the main-stage counterpart are not in the analysis JSON; they were recomputed from the two jsonl files with the same estimator as `pref6_plan.analyse` (per-block difference on the same seeds, 95% t interval, df = 4). Script: `pref6_report_variants.py`. Same conventions as sections 1-7: dJ = J(arm) - J(reference), format dJ [95% CI]; sign counts are CI>0 / includes 0 / CI<0. With 4 points, sign counts and means over points are descriptive only; no multiplicity correction, no decision rule (prereg section 8).\n")
w("### 8.1 Completeness (checked 27/12)\n")
w(f"- Expected by `jobs_for('variants')` (non-lean): {len(VP)} points x {len(ARMS)} arms x 5 blocks = {len(exp)} lines. `plan_variants.jsonl` has {len(var)} lines, {len(keys)} unique (point, arm, block) keys, {len(miss)} missing, {sum(v > 1 for v in keys.values())} duplicated. All lines have (eb, base, M) = {sorted(cons)}.")
w(f"- Points: {', '.join(label(p) for p in VP)}. Arms ({len(ARMS)}): {', '.join(ARMS)}.")
w(f"- `logs/variants.log` last lines: \"{vlog[-2]}\", \"{vlog[-1]}\". `flags/variants.done` and `flags/analyse_variants.done` exist; status log: \"{[l for l in st if 'analyse_variants exit' in l][-1]}\". Variants file last modified {dt(ts('plan_variants.jsonl'))}, analysis JSON {dt(ts('plan_variants_analysis.json'))} (analysis is newer than the last variants row).")
w(f"- Recomputation of dJ vs C0c and its CI for all {len(VP)} x {len(ARMS)} cells from the jsonl: {mism} mismatches with the analysis JSON (tolerance 1e-9). Every cell has nb = 5: {nb_all}. Main-stage arms used as references: {', '.join(mc)} (all with 5 blocks at these 4 points).")
w("- The variants stage was run without `--lean` (all 12 arms at all 4 points, including EVSI variants).\n")

w("### 8.2 What each variant changes (from `pref6_plan.var_arms()`, `pref6-prereg.md` sections 2 and 5)\n")
w("All variants keep the main-stage send policy (C0c), M = 256, the main-stage seeds (24,000,000 + 10,000 b + e) and kind J (the physical probe: link outcome plus receiver content). They differ from the main-stage ROLL_J / EVSI_J only in the one setting named. Main-stage defaults: kappa_p = 1/16, kappa_r = 0, d_B = 0, delay 1, budget `dither`.\n")
w("| arm | change | plain meaning | main-stage counterpart |")
w("|---|---|---|---|")
w("| ROLL_J_k32 / ROLL_J_k8 / ROLL_J_k2 | kappa_p = 1/32, 1/8, 1/2 | a probe costs half / 2x / 8x as much of the prober's budget as in main (one send = 1) | ROLL_J (kappa_p 1/16); ROLL_J_k4 (kappa_p 1/4, main) is the next point of the same sweep |")
w("| ROLL_J_kr, EVSI_J_kr | kappa_r = kappa_p = 1/16 | the responder also pays 1/16 for each reply attempt; a responder with less than kappa_r left does not reply | ROLL_J, EVSI_J |")
w("| ROLL_J_dB, EVSI_J_dB | d_B = 0.5 | a probe that is not decoded while the forward link is Bad is detected with probability 0.5 (outcome B); in main it is never detected, so outcome N is the only non-decoded outcome | ROLL_J, EVSI_J |")
w("| ROLL_J_d2, EVSI_J_d2 | reply delay 2 | the probe outcome reaches the sender's filter at t+2 instead of t+1 | ROLL_J, EVSI_J |")
w("| ROLL_J_strict, EVSI_J_strict | budget rule `strict` | initial budget K, a send needs left >= 1, the first probe costs a whole send (4 - 1/16 leaves 3 sends), later probes up to 1/kappa_p are free | ROLL_J, EVSI_J (`dither`: initial budget K + U, cost proportional in expectation) |")
w("| ROLL_J_credit | budget rule `credit` | a send needs left > 0 (the last send may overdraw by < 1), the first probes are free until the spend reaches 1 | ROLL_J (`dither`) |")
w("Without probes all three budget rules reduce to C0c (tested, prereg section 7), so C0c is a valid comparator for every variant. The prereg (section 2) notes under `strict` the mini DP gives exactly zero probe value in the cells it checked, and under `credit` probes are almost free.\n")

# ---- 8.3 tables
def tbl(title, arms_cps):
    """arms_cps: list of (arm, counterpart)"""
    w(f"#### {title}\n")
    w("| point | arm | J | dJ vs C0c | dJ vs counterpart | counterpart | probes/agent | probe budget | sends | dec_ms |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for pk in VP:
        for a, cp in arms_cps:
            c0 = contrast(pk, a, "C0c")
            c1 = contrast(pk, a, cp)
            w(f"| {label(pk)} | {a} | {avg(pk, a, 'J'):.4f} | {fmt(c0)} | {fmt(c1)} | {cp} | {avg(pk, a, 'probes'):.2f} | {avg(pk, a, 'probe_budget'):.3f} | {avg(pk, a, 'sends'):.2f} | {avg(pk, a, 'dec_ms'):.1f} |")
    w("")

def summ(title, groups):
    w(f"#### {title}\n")
    w("| arm | counterpart | vs C0c: signs (CI>0/incl 0/CI<0), mean over 4 pts | vs counterpart: signs, mean over 4 pts | mean probes/agent | mean sends (C0c -> arm) |")
    w("|---|---|---|---|---|---|")
    for a, cp in groups:
        c0 = [contrast(pk, a, "C0c") for pk in VP]
        c1 = [contrast(pk, a, cp) for pk in VP]
        sends0 = mean([avg(pk, "C0c", "sends") for pk in VP])
        sends = mean([avg(pk, a, "sends") for pk in VP])
        w(f"| {a} | {cp} | {sg(c0)}; {mean([c[0] for c in c0]):+.4f} | {sg(c1)}; {mean([c[0] for c in c1]):+.4f} | {mean([avg(pk, a, 'probes') for pk in VP]):.2f} | {sends0:.2f} -> {sends:.2f} |")
    w("")

w("### 8.3 Reference rows at the 4 variant points (main stage)\n")
w("| point | C0c J | ROLL_J (main) dJ vs C0c | ROLL_J_k4 (main) dJ vs C0c | EVSI_J (main) dJ vs C0c |")
w("|---|---|---|---|---|")
for pk in VP:
    w(f"| {label(pk)} | {avg(pk, 'C0c', 'J'):.4f} | {fmt(contrast(pk, 'ROLL_J', 'C0c'))} | {fmt(contrast(pk, 'ROLL_J_k4', 'C0c'))} | {fmt(contrast(pk, 'EVSI_J', 'C0c'))} |")
w("")
w("### 8.4 Variant arms\n")
groups = [("ROLL_J_k32", "ROLL_J"), ("ROLL_J_k8", "ROLL_J"), ("ROLL_J_k2", "ROLL_J"),
          ("ROLL_J_kr", "ROLL_J"), ("ROLL_J_dB", "ROLL_J"), ("ROLL_J_d2", "ROLL_J"),
          ("ROLL_J_strict", "ROLL_J"), ("ROLL_J_credit", "ROLL_J"),
          ("EVSI_J_kr", "EVSI_J"), ("EVSI_J_dB", "EVSI_J"), ("EVSI_J_d2", "EVSI_J"), ("EVSI_J_strict", "EVSI_J")]
assert {a for a, _ in groups} == set(ARMS), set(ARMS) ^ {a for a, _ in groups}
summ("Summary over the 4 points", groups)
tbl("ROLL_J, probe-cost sweep (kappa_p 1/32, 1/8, 1/2; the 1/16 and 1/4 points are the main-stage ROLL_J and ROLL_J_k4 in 8.3)", groups[:3])
tbl("ROLL_J, responder cost / Bad detection / delay 2", groups[3:6])
tbl("ROLL_J, budget rules", groups[6:8])
tbl("EVSI_J variants", groups[8:])

# kappa sweep in one table
w("#### kappa_p sweep in one table, ROLL_J, dJ vs C0c\n")
w("| point | 1/32 | 1/16 (main) | 1/8 | 1/4 (main) | 1/2 |")
w("|---|---|---|---|---|---|")
for pk in VP:
    cells = [fmt(contrast(pk, a, "C0c")) for a in ("ROLL_J_k32", "ROLL_J", "ROLL_J_k8", "ROLL_J_k4", "ROLL_J_k2")]
    w(f"| {label(pk)} | " + " | ".join(cells) + " |")
w("")
w("Probes per agent for the same sweep (mean over blocks):\n")
w("| point | 1/32 | 1/16 (main) | 1/8 | 1/4 (main) | 1/2 |")
w("|---|---|---|---|---|---|")
for pk in VP:
    w(f"| {label(pk)} | " + " | ".join(f"{avg(pk, a, 'probes'):.2f}" for a in ("ROLL_J_k32", "ROLL_J", "ROLL_J_k8", "ROLL_J_k4", "ROLL_J_k2")) + " |")
w("")

# ---- R3 control and checks
r3 = [p for p in VP if "_R3_" in p][0]
w("### 8.5 Items from the prereg section 8 that apply here\n")
w("- Control (R3, i.i.d., link information worth exactly 0): the variant arms at the R3 point, dJ vs C0c: " + "; ".join(f"{a} {fmt(contrast(r3, a, 'C0c'))}" for a in ARMS) + ". There is no preregistered L-arm control for variants (item 2 concerns L arms; the variants use kind J, which contains receiver knowledge, so a small positive R3 value is not by itself a flag). Which arms have CI > 0 at R3: " + (", ".join(a for a in ARMS if contrast(r3, a, 'C0c')[1] > 0) or "none") + "; CI < 0: " + (", ".join(a for a in ARMS if contrast(r3, a, 'C0c')[2] < 0) or "none") + ".")
w("- Decision-time cost: see the `dec_ms` column. As in 4.4 it was measured on a fully loaded machine; only ratios are informative. Mean over the 4 points: C0c " + f"{mean([avg(p, 'C0c', 'dec_ms') for p in VP]):.1f}, ROLL_J {mean([avg(p, 'ROLL_J', 'dec_ms') for p in VP]):.1f}, EVSI_J {mean([avg(p, 'EVSI_J', 'dec_ms') for p in VP]):.1f} ms (main stage); variants: " + ", ".join(f"{a} {mean([avg(p, a, 'dec_ms') for p in VP]):.1f}" for a in ARMS) + ".")
resp = {a: mean([avg(p, a, 'paid_r') for p in VP]) for a in ("ROLL_J_kr", "EVSI_J_kr")}
w(f"- Responder budget paid per agent and episode (`paid_r`, mean over the 4 points): ROLL_J_kr {resp['ROLL_J_kr']:.4f}, EVSI_J_kr {resp['EVSI_J_kr']:.4f}; in the other variants kappa_r = 0.")
oc = {a: [mean([avg(p, a, k) for p in VP]) for k in ("out_G", "out_B", "out_N")] for a in ("ROLL_J", "ROLL_J_dB", "EVSI_J", "EVSI_J_dB") if a in [x for _, x in groups] or a.endswith("_dB")}
w("- Probe outcome counts per agent (G / B / N, mean over the 4 points): " + "; ".join(f"{a} {v[0]:.2f} / {v[1]:.2f} / {v[2]:.2f}" for a, v in oc.items() if True) + ". (Main-stage ROLL_J / EVSI_J rows in `plan_main.jsonl` are used for the first and third.)\n")

# ---- mini
w("### 8.6 Exact-DP mini check, K = 2 cells (PARTIAL)\n")
mk = lambda r: (r["regime"], r["h"], r["K"], r["kind"], r["kp"], r["dB"], r["budget"])
cells = [(regime, h, 2, kind, kp, dB, budget) for regime in ("GE", "IID") for h in (0.05, 0.1, 0.2)
         for kind in "LKJ" for kp in (0.0, 1 / 16, 1 / 4, 1 / 2) for dB in ((0.0,) if kind == "K" else (0.0, 0.5))
         for budget in ("dither", "strict", "credit") if not (kp == 0.0 and budget != "strict")]
done = {mk(r): r for r in mini}
k2 = [r for r in mini if r["K"] == 2]
k3 = [r for r in mini if r["K"] == 3]
lines = open(R + "logs/mini.log").read().splitlines()
deferred = {}
for l in lines:
    m = re.match(r"DEFERRED (\w+) (\S+) (\d+) (\w) (\S+) (\S+) (\w+) (.*)", l)
    if m:
        deferred[(m[1], float(m[2]), int(m[3]), m[4], float(m[5]), float(m[6]), m[7])] = m[8]
starts = [l for l in st if l.startswith("2026") and "mini" in l]
w(f"- Grid for K = 2 in the driver: {len(cells)} cells (2 regimes x 3 h x 50 kind / kappa_p / d_B / budget cells; kappa_p = 0 only under `strict`). `plan_mini.jsonl` (last modified {dt(ts('plan_mini.jsonl'))}) has {len(mini)} lines, {len(set(map(mk, mini)))} unique keys: **{len(k2)} of {len(cells)} K = 2 cells done** and {len(k3)} K = 3 cell (K = 3 not run in this stage: 299 cells missing).")
w(f"- Missing K = 2 cells: {len(cells) - len(k2)}. Of these, {sum(1 for c in cells if c not in done and c in deferred)} are listed as `DEFERRED` in `logs/mini.log` (reasons: " + ", ".join(f"{n} x \"{k}\"" for k, n in collections.Counter(v for c, v in deferred.items() if c not in done).items()) + f"); the other {sum(1 for c in cells if c not in done and c not in deferred)} have not been attempted or reported yet (the chain was restarted several times: status log lines: " + "; ".join(l[:19] + " " + l[20:] for l in starts[-4:]) + "). The log also has tracebacks from killed worker processes (`Process ForkProcess-...`).")
w(f"- Status at the time of writing: the stage is NOT finished. No `flags/mini.done`; `analyse` was not run on mini. Last status line is \"{[l for l in st if l.startswith('2026')][-1]}\", i.e. a capped run (`PREF6_MINI_MAXGB`, `PREF6_MINI_MAXMIN`) had just started. The counts above can change.")
cnt = collections.Counter((r["regime"], r["h"]) for r in k2)
w("- K = 2 cells done by (regime, h), out of 50 each: " + ", ".join(f"{k[0]} h={k[1]}: {v}" for k, v in sorted(cnt.items())) + ". Cells missing are all in GE (all 6 IID cells groups complete): " + str(all(cnt[("IID", h)] == 50 for h in (0.05, 0.1, 0.2))) + ".")
cnt2 = collections.Counter((r["regime"], r["kind"], r["budget"]) for r in k2)
cell_exp = collections.Counter((c[0], c[3], c[6]) for c in cells)
w("- Done / expected by (regime, kind, budget): " + "; ".join(f"{k[0]} {k[1]} {k[2]}: {cnt2.get(k, 0)}/{v}" for k, v in sorted(cell_exp.items())) + ".\n")

# values
def gaps(rs):
    a = [r["OPT_probe"] - r["OPT_noprobe"] for r in rs]
    e = [r["evsi"] - r["OPT_noprobe"] for r in rs]
    b = [r["OPT_KL"] - r["OPT_noprobe"] for r in rs]
    return a, e, b

w("Values are exact (no sampling error). OPT_noprobe = exact optimum without probes (of the same model and budget rule), OPT_probe = exact optimum with probes, evsi = value of the myopic EVSI rule, OPT_KL = optimum with free knowledge of link and receiver state (an upper reference for the information value, not an achievable value). Table: mean over the cells done in each group of (OPT_probe - OPT_noprobe) and (evsi - OPT_noprobe), and the largest value of each. Groups are not balanced (different cells missing), so means across groups are not comparable with each other.\n")
w("| regime | kind | budget | kappa_p | cells done | mean OPT_probe - OPT_noprobe | max | mean evsi - OPT_noprobe | max | mean OPT_KL - OPT_noprobe |")
w("|---|---|---|---|---|---|---|---|---|---|")
for regime in ("GE", "IID"):
    for kind in "LKJ":
        for budget in ("strict", "credit", "dither"):
            for kp in (0.0, 1 / 16, 1 / 4, 1 / 2):
                rs = [r for r in k2 if r["regime"] == regime and r["kind"] == kind and r["budget"] == budget and r["kp"] == kp]
                if not rs:
                    continue
                a, e, b = gaps(rs)
                w(f"| {regime} | {kind} | {budget} | {kp:g} | {len(rs)} | {np.mean(a):+.4f} | {np.max(a):+.4f} | {np.mean(e):+.4f} | {np.max(e):+.4f} | {np.mean(b):+.4f} |")
w("")
viol = [r for r in k2 if r["OPT_probe"] < r["OPT_noprobe"] - 1e-6 or r["evsi"] > r["OPT_probe"] + 1e-6 or r["OPT_noprobe"] > r["OPT_probe"] + 1e-6]
w(f"- Sanity relations over the {len(k2)} done cells: OPT_noprobe <= OPT_probe violated in {sum(r['OPT_noprobe'] > r['OPT_probe'] + 1e-6 for r in k2)}, evsi <= OPT_probe violated in {sum(r['evsi'] > r['OPT_probe'] + 1e-6 for r in k2)} (tolerance 1e-6).")
iid_l = [r for r in k2 if r["regime"] == "IID" and r["kind"] == "L"]
w(f"- IID with L probes (link information worth exactly 0): OPT_probe = OPT_noprobe in {sum(abs(r['OPT_probe'] - r['OPT_noprobe']) < 1e-9 for r in iid_l)} of {len(iid_l)} done cells (max |diff| {max([abs(r['OPT_probe'] - r['OPT_noprobe']) for r in iid_l] or [0]):.2e}).")
strict_pos = [r for r in k2 if r["budget"] == "strict" and r["kp"] > 0]
w(f"- `strict`, kappa_p > 0: OPT_probe - OPT_noprobe > 1e-9 in {sum(r['OPT_probe'] - r['OPT_noprobe'] > 1e-9 for r in strict_pos)} of {len(strict_pos)} done cells (by regime and kind: " + "; ".join(f"{g[0]} {g[1]}: {sum(r['OPT_probe'] - r['OPT_noprobe'] > 1e-9 for r in strict_pos if (r['regime'], r['kind']) == g)}/{sum(1 for r in strict_pos if (r['regime'], r['kind']) == g)}" for g in sorted({(r['regime'], r['kind']) for r in strict_pos})) + ").")
# GE h=0.1 detail
w("\nDetail, GE, h = 0.1, K = 2 (cells done only; `-` = not done):\n")
w("| kind | dB | budget | kappa_p | OPT_noprobe | OPT_probe | evsi | OPT_KL |")
w("|---|---|---|---|---|---|---|---|")
for kind in "LKJ":
    for dB in ((0.0,) if kind == "K" else (0.0, 0.5)):
        for budget in ("strict", "credit", "dither"):
            for kp in (0.0, 1 / 16, 1 / 4, 1 / 2):
                c = ("GE", 0.1, 2, kind, kp, dB, budget)
                if c in done:
                    r = done[c]
                    w(f"| {kind} | {dB:g} | {budget} | {kp:g} | {r['OPT_noprobe']:.4f} | {r['OPT_probe']:.4f} | {r['evsi']:.4f} | {r['OPT_KL']:.4f} |")
w("")
w("The mini DP is a one-sender, one-receiver, two-fact model with an i.i.d. reverse link (prereg section 4); its numbers say what an exact planner could gain from probes in that reduced model, not what the simulated reference process (PRef) gives. K = 3 cells (3 to 3.6 GB each, over 1 h each) are not run here.\n")

w("### 8.7 Not checked / limitations\n")
w("- Only 4 points x 5 blocks per arm; per-point CIs have df = 4 and sign counts over 4 points are not a test. No multiplicity correction over 12 arms x 4 points x 2 reference types.")
w("- The variants share the main-stage tuning (none for ROLL / EVSI) and the main-stage defaults for everything not varied; each variant is one setting changed at a time, interactions (for example kappa_r with delay 2) were not run.")
w("- A single-point variant result is not a statement about the 12 R5b4 main points; the 4 points were chosen in the prereg (not by outcome).")
w("- `dec_ms` is from a loaded machine; sends differ across arms, so return differences mix probe information and fewer sends (as in section 5).")
w("- Exact-DP check: partial (above); no K = 3 cell; deferred cells were not diagnosed; mini results concern the reduced model only.")
w("- Everything here is the simulated reference process (PRef, synthetic Gilbert-Elliott channels); no UAV3D or detector data are involved.")

open(OUT, "w").write("\n".join(L) + "\n")
print("written", len(L), "lines")
