"""Combined communication-budget analysis under one accounting (23-26/12 review item; channel-regimes-design.md s8,
stat-sensitivity-results.md). Reads existing closed-loop dumps only (no simulation); reuses the metric code of
rxb_closed_report (same scene resamples default_rng(0) over sorted scene names, so AP equals the existing reports).

ACCOUNTING UNIT (stated once, applied to every component)
  Primary unit "tx": per-UAV transmit airtime in kbit/s = fleet transmitted bits / (N_UAV x scene duration). A unicast
  transmission counts once, a broadcast counts once (one airtime slot). The existing rate axis of all earlier reports
  (bits / rx_time, rx_time = N_UAV x duration = 5 x duration) is the same number for every unicast component, so the
  message, ACK and coordination components are directly comparable with the earlier tables.
  Per-component conversion (tx events per receiver decision-frame -> bits per receiver-frame, divided by rx_time):
    messages      unicast sender -> r         factor 1   (decoded packet bits, 'bits' of the dump)
    ACK           unicast r -> sender         factor 1   (16 bit per delivered packet, ACK_BITS)
    pose          broadcast, shared by 5 rx   factor 1   (64 bit per receiver-frame; unicast upper bound x5)
    coordination  unicast sender/r -> scheduler  factor 1 (M1 / M2 / M3 of chan_ctl, per decision)
  Alternative unit "rx": reception load of an ordinary UAV acting as receiver. Messages x1, ACK x1 (each UAV receives
  the ACKs of the packets it sent), pose broadcast x4 (hears the 4 other UAVs; own pose not received), coordination
  traffic converges on the scheduler (aggregate 5x the per-UAV figure there, 0 at an ordinary UAV). The alternative
  only changes the pose component (x4) and re-labels the coordination component; the AP-vs-budget analysis below uses
  "tx" and carries the pose x5 (unicast upper bound) as a scenario.

Coordination message models (chan_ctl, unchanged): M1 one bid per sender, 4 x 32 bit per decision; M2 every
fleet-wide candidate summary, 32 bit each; M3 upload of r's own estimate set to the scheduler, 36 bit per estimate.
Per-method charging (declared, see METHODS): sender-side A5 rules S / SG / SAB / SLB need the argmax over senders (M1);
centralised baselines greedy-objt / q3u / q3uc need every candidate and the receiver's own set at the scheduler
(M2 + M3); SC (privileged) is charged M1 + M3 as a lower bound (its true packet table is not charged either).

usage:
  python -I budget_combined.py compute <design|oof> [--nboot 1000] [--procs 2]   (slow; caches per-arm bootstrap)
  python -I budget_combined.py report [--out runs/swarmwm/chan/budget_combined.json] [--md ...]
"""
import argparse
import collections
import gzip
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import chan_ctl as CC  # noqa: E402

REPO = HERE.parents[3]
W = Path("/home/uservutl/work/swarmwm")
CACHE = W / "budget"
ACK_BITS = 16
RATES = (0.05, 0.08, 0.10, 0.12, 0.15)
GRID = (0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 1.0, 2.0, 5.0, 6.0, 10.0, 15.0, 18.0, 20.0, 25.0, 30.0, 40.0)   # total budgets, kbit/s per UAV (tx unit)
X = "a5-rxb_"
FAM = {"S": X + "S-Rc0.1", "SG": X + "SG-Rc0.1", "SAB": X + "SAB-Rc0.1", "SLB": X + "SLB-Rc0.1", "SC": X + "SC-Rc0.1",
       "greedy": "greedy-objt-Rc0.1-Osn7", "q3u": "q3u-Rc0.1", "q3uc": "q3uc-Rc0.1"}
# per method: pose telemetry used (exact pose of the other UAVs at the scheduler), coordination models charged,
# access class. coord_alt = scheduler co-located with the receiver (own set local, no M3; the grant to the winning
# sender is NOT charged because no message model for it exists in chan_ctl).
METHODS = {
    "S":      dict(pose=False, coord=("M1",), coord_alt=("M1",), cls="sender-side"),
    "SG":     dict(pose=True,  coord=("M1",), coord_alt=("M1",), cls="sender-side"),
    "SAB":    dict(pose=True,  coord=("M1",), coord_alt=("M1",), cls="sender-side"),
    "SLB":    dict(pose=True,  coord=("M1",), coord_alt=("M1",), cls="sender-side"),
    "SC":     dict(pose=False, coord=("M1", "M3"), coord_alt=("M1",), cls="privileged diagnostic"),
    "greedy": dict(pose=False, coord=("M2", "M3"), coord_alt=("M2",), cls="centralised"),
    "q3u":    dict(pose=False, coord=("M2", "M3"), coord_alt=("M2",), cls="centralised"),
    "q3uc":   dict(pose=False, coord=("M2", "M3"), coord_alt=("M2",), cls="centralised"),
}
# telemetry scenarios: 'cc' = poses already broadcast for command and control, marginal cost 0;
# 'charged' = 64 bit per receiver-frame for the pose users; 'charged_all' = charged to every method (fleet-wide cost);
# 'unicast' = pose users charged x5 (upper bound of chan_ctl)
TEL = ("cc", "charged", "charged_all", "unicast")
CRD = ("none", "declared", "colocated")
SCENARIOS = [(t, c) for t in TEL for c in CRD]
PAIRS = [("SAB", "S"), ("SG", "S"), ("SLB", "S"), ("SAB", "SG"), ("SC", "SAB"), ("S", "greedy"), ("S", "q3u"),
         ("S", "q3uc"), ("SG", "greedy"), ("SAB", "greedy"), ("SAB", "q3u"), ("SAB", "q3uc"), ("SLB", "greedy"),
         ("greedy", "q3u"), ("q3uc", "q3u")]
DUMPS = {
    "design": ["w0/planning3_p3base.pkl.gz", "w0/planning3_p3a2.pkl.gz", "rxb/closed_design.pkl.gz",
               "rxb/closed_sg_design.pkl.gz"],
    "oof": ["a5/gen_oof.pkl.gz", "rxb/closed_oof.pkl.gz", "rxb/closed_sg_oof.pkl.gz"]}
ARMS_JSON = {"design": ["rxb/matched_design.json", "rxb/closed_sg_design.json"],
             "oof": ["rxb/matched_oof.json", "rxb/closed_sg_oof.json"]}
COORD_DUMPS = {tag: [f"chan/ctl/dumps/ctl_R0_{tag}_{a}.pkl.gz" for a in ("q3uSL0", "q3uSLG", "q3ucSL0")]
               for tag in ("design", "oof")}
COORD_CHECK_LB30 = {tag: f"chan/ctl/dumps/ctl_Lb30_{tag}_q3uSL0.pkl.gz" for tag in ("design", "oof")}


# ---------------------------------------------------------------- pure accounting functions (tested)
def coord_bits(counts, models):
    """counts: dict(decisions, n_cands, n_own) of ONE scene; models: subset of M1, M2, M3. Returns bits (float)."""
    b = 0.0
    if "M1" in models:
        b += 4 * CC.BID_BITS * counts["decisions"]
    if "M2" in models:
        b += CC.CAND_BITS * counts["n_cands"]
    if "M3" in models:
        b += CC.OWN_BITS * counts["n_own"]
    return b


def pose_bits_scene(frames, scenario, uses_pose):
    """telemetry bits of one scene (frames = receiver-frames). Broadcast 64 bit per receiver-frame."""
    if scenario == "cc":
        return 0.0
    if scenario == "charged":
        return CC.POSE_BITS * frames if uses_pose else 0.0
    if scenario == "charged_all":
        return float(CC.POSE_BITS * frames)
    if scenario == "unicast":
        return CC.N_POSES * CC.POSE_BITS * frames if uses_pose else 0.0
    raise ValueError(scenario)


def components(rec, counts, method, tel, crd):
    """per-scene bits per component for an arm record (dump entry) of `method` under a (telemetry, coordination)
    scenario. rec: bits, n_pkts, frames, optional ack_bits. Returns dict(msg, ack, pose, coord)."""
    m = METHODS[method]
    models = {"none": (), "declared": m["coord"], "colocated": m["coord_alt"]}[crd]
    return dict(msg=float(rec["bits"]),
                ack=float(rec["ack_bits"] if "ack_bits" in rec else ACK_BITS * rec["n_pkts"]),
                pose=pose_bits_scene(rec["frames"], tel, m["pose"]),
                coord=coord_bits(counts, models))


def to_rx_unit(kbit_s):
    """per-UAV reception load of an ordinary UAV (alternative unit): only the pose broadcast changes (x4)."""
    return dict(msg=kbit_s["msg"], ack=kbit_s["ack"], pose=4 * kbit_s["pose"], coord=0.0)


def budget_value(xs, ys, grid):
    """AP at total budget g from operating points (xs = total kbit/s, ys = AP): linear interpolation inside the range
    of the points, NaN below the lowest point (budget cannot pay for it), and the AP of the highest-x point above the
    range (budget not binding; flagged capped). Returns (values, capped bool array)."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    o = np.argsort(xs)
    xs, ys = xs[o], ys[o]
    g = np.asarray(grid, float)
    v = np.interp(g, xs, ys)
    v = np.where(g < xs[0] - 1e-12, np.nan, v)
    cap = g > xs[-1] + 1e-12
    v = np.where(cap, ys[-1], v)
    return v, cap


# ---------------------------------------------------------------- data loading
def slim(rec):
    keep = ("recs", "n_gt", "bits", "rx_time", "frames", "n_pkts", "ack_bits")
    return {k: rec[k] for k in keep if k in rec}


def load_per(tag):
    from plan2_analyse import family
    arms, n_sc, pt = [], None, None
    for p in ARMS_JSON[tag]:
        J = json.load(open(REPO / "runs/swarmwm" / p))
        arms += [k for k in J["arms"] if k not in arms]
        if n_sc is None:
            n_sc = J["scenes"]
        if "p_target" in J and pt is None:
            pt = J["p_target"]
    arms = [k for k in arms if family(k) in FAM.values()]
    PER = {}
    for p in DUMPS[tag]:
        d = pickle.load(gzip.open(W / p, "rb"))
        for s, dd in d.items():
            PER.setdefault(s, {}).update({k: slim(v) for k, v in dd.items() if k in arms})
        del d
    order = sorted(s for s in PER if all(k in PER[s] for k in arms))
    assert len(order) == n_sc, (len(order), n_sc)
    return {s: PER[s] for s in order}, arms, pt


def load_coord(tag):
    """per-scene coordination counts from the ctl dumps (arms with the diag 'coord' key). Returns
    (counts {scene: dict(decisions, n_cands, n_own)}, consistency dict)."""
    counts, seen, mism = {}, 0, []
    for p in COORD_DUMPS[tag]:
        d = pickle.load(gzip.open(W / p, "rb"))
        for s, dd in d.items():
            for a, rec in dd.items():
                c = rec.get("coord")
                if c is None:
                    continue
                seen += 1
                c = {k: int(c[k]) for k in ("decisions", "n_cands", "n_own")}
                if s in counts and counts[s] != c:
                    mism.append((p, s, a, counts[s], c))
                counts.setdefault(s, c)
        del d
    lb = None
    d = pickle.load(gzip.open(W / COORD_CHECK_LB30[tag], "rb"))
    lb = []
    for s, dd in d.items():
        for a, rec in dd.items():
            c = rec.get("coord")
            if c is not None and s in counts and {k: int(c[k]) for k in counts[s]} != counts[s]:
                lb.append((s, a))
    del d
    return counts, dict(records=seen, mismatches_within_R0=len(mism), mismatch_examples=[str(x) for x in mism[:3]],
                        lb30_mismatches=len(lb))


# ---------------------------------------------------------------- compute stage (per-arm bootstrap, cached)
def compute(tag, nboot, procs):
    import rxb_closed_report as RR
    from multiprocessing import Pool
    PER, arms, pt = load_per(tag)
    order = sorted(PER)
    RR.PER, RR.P_TARGET = PER, pt
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, len(order), len(order)) for _ in range(nboot)]
    with Pool(procs) as pool:
        res = {a: (e, b) for a, e, b in pool.imap_unordered(RR.job, [(k, order, boots) for k in arms])}
    CACHE.mkdir(parents=True, exist_ok=True)
    with gzip.open(CACHE / f"res_{tag}.pkl.gz", "wb") as f:
        pickle.dump(dict(order=order, arms=arms, p_target=pt, nboot=nboot, res=res, per=PER,
                         boots=np.array(boots)), f)
    print("computed", tag, len(arms), "arms", len(order), "scenes", flush=True)


# ---------------------------------------------------------------- report stage
def q95(x):
    x = np.asarray(x, float)
    return [float(np.nanquantile(x, .025)), float(np.nanquantile(x, .975))] if np.isfinite(x).any() else [np.nan, np.nan]


def tag_report(tag):
    from plan2_analyse import family, interp
    C = pickle.load(gzip.open(CACHE / f"res_{tag}.pkl.gz", "rb"))
    order, arms, res, PER, B = C["order"], C["arms"], C["res"], C["per"], C["boots"]
    counts, cons = load_coord(tag)
    miss = [s for s in order if s not in counts]
    if miss:
        raise SystemExit(f"coordination counts missing for scenes {miss} ({tag}); not filled in")
    fams = collections.defaultdict(list)
    for k in arms:
        fams[family(k)].append(k)
    rt = {k: np.array([PER[s][k]["rx_time"] for s in order], float) for k in arms}
    nb = len(B)
    out = dict(scenes=len(order), nboot=nb, p_target=C["p_target"], scene_ids=[int(s) if isinstance(s, (int, np.integer))
               else str(s) for s in order], coord_consistency=cons)
    cnt = np.array([[counts[s][k] for k in ("decisions", "n_cands", "n_own")] for s in order], float)
    T = rt[arms[0]]
    # coordination overhead over all scenes (rate = sum bits / sum rx_time of the scene set; same rx_time for all arms)
    def coord_rates(idx):
        t = T[idx].sum()
        d, c, o = cnt[idx].sum(0)
        return dict(M1=4 * CC.BID_BITS * d / t / 1e3, M2=CC.CAND_BITS * c / t / 1e3, M3=CC.OWN_BITS * o / t / 1e3,
                    cands_per_dec=c / d, own_per_dec=o / d)
    allidx = np.arange(len(order))
    est = coord_rates(allidx)
    bsr = [coord_rates(b) for b in B]
    per_scene = [coord_rates(np.array([i])) for i in allidx]
    out["coord"] = {k: dict(all_scenes=est[k], ci95=q95([r[k] for r in bsr]),
                            per_scene_min=min(r[k] for r in per_scene), per_scene_median=float(np.median([r[k] for r in per_scene])),
                            per_scene_max=max(r[k] for r in per_scene), scene0=per_scene[0][k])
                    for k in ("M1", "M2", "M3", "cands_per_dec", "own_per_dec")}
    # per method / arm component bits per scene for each scenario
    pts = {}
    for sc in SCENARIOS:
        for m, fa in FAM.items():
            for k in fams[fa]:
                comp = [components(PER[s][k], counts[s], m, *sc) for s in order]
                pts[(sc, m, k)] = {c: np.array([x[c] for x in comp]) for c in ("msg", "ack", "pose", "coord")}
    def rate_idx(x, idx):
        return {c: float(v[idx].sum() / rt[arms[0]][idx].sum() / 1e3) for c, v in x.items()}
    tables, ap_budget, contrasts, cost_tab = {}, {}, {}, {}
    ge = np.array(GRID)
    for sc in SCENARIOS:
        name = f"{sc[0]}|{sc[1]}"
        xs_b, ys_b, xs_e, ys_e = {}, {}, {}, {}
        for m, fa in FAM.items():
            al = fams[fa]
            xs_e[m] = np.array([sum(rate_idx(pts[(sc, m, k)], allidx).values()) for k in al])
            ys_e[m] = np.array([res[k][0][0] for k in al])
            xs_b[m] = np.array([[sum(rate_idx(pts[(sc, m, k)], b).values()) for b in B] for k in al])   # arm x boot
            ys_b[m] = np.array([res[k][1][:, 0] for k in al])
        est_v, cap_v, boot_v = {}, {}, {}
        for m in FAM:
            est_v[m], cap_v[m] = budget_value(xs_e[m], ys_e[m], ge)
            bv = np.empty((nb, len(ge)))
            for b in range(nb):
                bv[b] = budget_value(xs_b[m][:, b], ys_b[m][:, b], ge)[0]
            boot_v[m] = bv
        ap_budget[name] = {m: dict(grid=list(GRID), AP=[None if np.isnan(v) else float(v) for v in est_v[m]],
                                   capped=[bool(c) for c in cap_v[m]],
                                   ci95=[q95(boot_v[m][:, i]) for i in range(len(ge))],
                                   nan_frac=[float(np.mean(np.isnan(boot_v[m][:, i]))) for i in range(len(ge))],
                                   first_feasible_kbit_s=float(xs_e[m].min()), top_point_kbit_s=float(xs_e[m].max()))
                           for m in FAM}
        contrasts[name] = {}
        for x, y in PAIRS:
            d = boot_v[x] - boot_v[y]
            e = est_v[x] - est_v[y]
            rows = []
            for i, g in enumerate(GRID):
                fin = np.isfinite(d[:, i])
                rows.append(dict(budget=g, AP=None if np.isnan(e[i]) else float(e[i]), ci95=q95(d[:, i]),
                                 finite_frac=float(fin.mean()), capped=[bool(cap_v[x][i]), bool(cap_v[y][i])]))
            contrasts[name][f"{x} - {y}"] = rows
        # component table at matched message rates (per method): interpolate every component against the message rate
        ct = {}
        for m, fa in FAM.items():
            al = fams[fa]
            mrate = [rate_idx(pts[(sc, m, k)], allidx) for k in al]
            xs = [r["msg"] for r in mrate]
            row = {}
            for r in RATES:
                v = {c: interp(xs, [q[c] for q in mrate], r) for c in ("msg", "ack", "pose", "coord")}
                v["total"] = float(sum(v.values()))
                v["AP_uncharged"] = interp(xs, [res[k][0][0] for k in al], r)
                row[f"{r:.2f}"] = v
            ct[m] = dict(rows=row, arms=[dict(arm=k, **{c: mr[c] for c in mr}, total=sum(mr.values()),
                                              AP=float(res[k][0][0])) for k, mr in zip(al, mrate)])
        cost_tab[name] = ct
    out["ap_vs_total_budget"] = ap_budget
    out["contrasts_at_budget"] = contrasts
    out["cost_tables"] = cost_tab
    # reproduction check against the existing R0 report (rxb_closed_report: levels at matched message rates)
    rep = REPO / f"runs/swarmwm/rxb/report_{tag}.json"
    chk = {}
    if rep.exists():
        L = json.load(open(rep))["levels"]
        for m in FAM:
            if m in L:
                for r in ("0.10", "0.15"):
                    mine = cost_tab["cc|none"][m]["rows"][r]["AP_uncharged"]
                    chk[f"{m}@{r}"] = dict(mine=mine, report=L[m][r]["AP"], diff=mine - L[m][r]["AP"])
    out["check_vs_rxb_report"] = chk
    return out


def _f(x, d=3):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def _ci(c, d=4):
    return "n/a" if c is None or not np.isfinite(c[0]) else f"[{c[0]:+.{d}f}, {c[1]:+.{d}f}]"


def write_md(out, path):
    L = []
    P = L.append
    tags = [t for t in ("design", "oof") if t in out]
    nsc = {t: out[t]["scenes"] for t in tags}
    P("# Combined communication budget (R0), one accounting\n")
    P(f"Generated by `budget_combined.py` from `runs/swarmwm/chan/budget_combined.json` (every table below names its JSON "
      f"block). Scenes: {', '.join(f'{t} {nsc[t]}' for t in tags)}; scene bootstrap {out[tags[0]]['nboot']}, resamples "
      "default_rng(0) over sorted scene names (as the existing reports; AP reproduces the existing report levels, see "
      "check below).\n")
    P("## 1. Setup\n")
    P("- One unit for every component: **per-UAV transmit airtime, kbit/s** = fleet transmitted bits / (5 UAVs x scene "
      "duration). A unicast transmission and a broadcast each count once. For the unicast components this equals the "
      "rate axis of all earlier reports (bits / rx_time with rx_time = 5 x duration).")
    P("- Components: messages (perception bits of the dump), ACK (16 bit per delivered packet; all packets are delivered "
      "in R0), pose telemetry (broadcast: 64 bit per receiver-frame; unicast upper bound x5), coordination (chan_ctl "
      "models M1 one bid per sender 4 x 32 bit per decision, M2 every candidate 32 bit, M3 receiver's own set 36 bit per "
      "estimate).")
    P("- Coordination counts (decisions, fleet-wide candidates, own-set size) are measured on **every** scene of the "
      "set from `diag['coord']` of the control dumps (`ctl_R0_<tag>_{q3uSL0,q3uSLG,q3ucSL0}`), not from one scene.")
    P("- AP vs total budget: the operating points of each method (its threshold arms) are re-expressed on the total "
      "rate axis (messages + ACK + telemetry + coordination); AP at a budget B is linear interpolation between points, "
      "n/a below the cheapest point (B cannot pay for it), and the AP of the most expensive point above the range "
      "(marked `c`: the budget does not bind, no higher-rate arm exists). Rates are recomputed inside every bootstrap "
      "replicate. The AP curve is the plain interpolation, not a running maximum.")
    P("- Roles: greedy-objt, q3u, q3uc are CENTRALISED baselines (they read the receiver's own private set); S, SG, SAB, "
      "SLB are sender-side A5 rules; SC is a privileged diagnostic. All arms are the R0 closed-loop arms with the frozen "
      "R0-trained scorers.\n")
    P("## 2. Accounting unit and conversion (per component)\n")
    P("| component | transmission | tx factor (primary) | rx-side factor (alternative: reception load of an ordinary UAV) |")
    P("|---|---|---|---|")
    P("| messages | unicast sender -> r | 1 | 1 |")
    P("| ACK | unicast r -> sender, 16 bit | 1 | 1 |")
    P("| pose telemetry | broadcast, 64 bit per UAV per frame, shared by 5 receivers | 1 (unicast upper bound: 5) | 4 |")
    P("| coordination M1 / M2 / M3 | unicast to the scheduler | 1 | 0 at an ordinary UAV; the scheduler receives 5x the "
      "per-UAV figure |")
    P("\nOnly the pose and coordination entries depend on the unit; the totals in section 5 use the tx unit. "
      "Source: module docstring and `budget_combined.json` keys `unit`, `models`.\n")
    P("## 3. Coordination overhead measured over all scenes (kbit/s per UAV, tx unit)\n")
    P("Source: JSON `<tag>.coord`. 'all scenes' = total bits / total rx_time; CI = scene bootstrap; scene 0 is the value "
      "of the earlier single-scene measurement.\n")
    P("| set | quantity | all scenes | 95% CI | per-scene min / median / max | scene 0 |")
    P("|---|---|---|---|---|---|")
    names = dict(M1="M1 one bid per sender", M2="M2 all candidates", M3="M3 own-set upload",
                 cands_per_dec="candidates per decision", own_per_dec="own-set size per decision")
    for t in tags:
        for k, nm in names.items():
            c = out[t]["coord"][k]
            P(f"| {t} ({nsc[t]}) | {nm} | {_f(c['all_scenes'], 2)} | [{_f(c['ci95'][0], 2)}, {_f(c['ci95'][1], 2)}] | "
              f"{_f(c['per_scene_min'], 2)} / {_f(c['per_scene_median'], 2)} / {_f(c['per_scene_max'], 2)} | "
              f"{_f(c['scene0'], 2)} |")
    P("")
    for t in tags:
        cc = out[t]["coord_consistency"]
        P(f"- {t}: {cc['records']} coord records read; mismatching counts between arms within R0: "
          f"{cc['mismatches_within_R0']}; mismatches against the Lb30 q3uSL0 dump: {cc['lb30_mismatches']}.")
    P("")
    P("## 4. Cost tables per method (separate components, kbit/s per UAV)\n")
    P("Source: JSON `<tag>.cost_tables[<telemetry>|<coordination>][method].rows[<message rate>]`, interpolated at the "
      "matched message rate (msg column). n/a: the method has no operating point at that message rate.\n")
    for t in tags:
        for sc, desc in (("charged|declared", "telemetry charged to pose users, coordination as declared"),):
            for r in ("0.10", "0.15"):
                P(f"**{t}, message rate {r} kbit/s, {desc}**\n")
                P("| method | class | msg | ACK | pose | coordination | total | AP (uncharged level) |")
                P("|---|---|---|---|---|---|---|---|")
                for m in FAM:
                    v = out[t]["cost_tables"][sc][m]["rows"][r]
                    P(f"| {m} | {METHODS[m]['cls']} | {_f(v['msg'])} | {_f(v['ack'])} | {_f(v['pose'])} | "
                      f"{_f(v['coord'])} | {_f(v['total'])} | {_f(v['AP_uncharged'], 4)} |")
                P("")
    P("Lowest and highest total of each method's operating points (kbit/s), telemetry|coordination scenarios "
      "(JSON `<tag>.ap_vs_total_budget[scenario][method].first_feasible_kbit_s / top_point_kbit_s`):\n")
    for t in tags:
        P(f"**{t}**\n")
        scs = ["cc|none", "cc|declared", "charged|declared", "charged|colocated", "charged_all|declared", "unicast|declared"]
        P("| method | " + " | ".join(s.replace("|", "/") for s in scs) + " |")
        P("|---|" + "---|" * len(scs))
        for m in FAM:
            P(f"| {m} | " + " | ".join(
                f"{_f(out[t]['ap_vs_total_budget'][s][m]['first_feasible_kbit_s'], 2)} - "
                f"{_f(out[t]['ap_vs_total_budget'][s][m]['top_point_kbit_s'], 2)}" for s in scs) + " |")
        P("")
    P("## 5. AP as a function of the TOTAL budget\n")
    P("Cell = AP (estimate); `-` = budget below the cheapest operating point; `c` = capped at the most expensive "
      "operating point. Source: JSON `<tag>.ap_vs_total_budget[scenario][method]` (AP, capped, ci95, nan_frac per "
      "budget). The 95% intervals are in the JSON; the contrasts in section 6 carry them.\n")
    G = out["grid"]
    for sc, desc in (("cc|none", "telemetry present as C&C (0), no coordination charged: messages + ACK only"),
                     ("cc|declared", "telemetry free, coordination charged"),
                     ("charged|declared", "telemetry charged to pose users, coordination charged (main combined reading)"),
                     ("charged|colocated", "as above, centralised scheduler co-located with the receiver (no M3, grant not charged)"),
                     ("unicast|declared", "pose telemetry unicast upper bound (x5) for pose users, coordination charged")):
        for t in tags:
            P(f"**{t}: {desc} [{sc}]**\n")
            P("| method | " + " | ".join(f"{g:g}" for g in G) + " |")
            P("|---|" + "---|" * len(G))
            for m in FAM:
                v = out[t]["ap_vs_total_budget"][sc][m]
                cells = []
                for a, c in zip(v["AP"], v["capped"]):
                    cells.append("-" if a is None else f"{a:.4f}" + ("c" if c else ""))
                P(f"| {m} | " + " | ".join(cells) + " |")
            P("")
    P("## 6. Contrasts at equal TOTAL budget (charged|declared; paired scene bootstrap, rates recomputed per replicate)\n")
    P("Source: JSON `<tag>.contrasts_at_budget['charged|declared'][pair]`. Shown only where both methods are feasible in "
      "at least 97.5% of replicates; the last column says whether each method sits at an interior operating point or is capped (`c` rule of section 5; "
      "capped = most expensive point, budget not binding). Interval = 95% percentile.\n")
    for t in tags:
        P(f"**{t}**\n")
        P("| contrast (AP) | budget (consecutive identical rows merged) | estimate | 95% CI | operating point of x / y |")
        P("|---|---|---|---|---|")
        for pair, rows in out[t]["contrasts_at_budget"]["charged|declared"].items():
            ok = [r for r in rows if r["AP"] is not None and r["finite_frac"] >= 0.975]
            if not ok:
                P(f"| {pair} | none | n/a | n/a | no budget on the grid where both are feasible in >= 97.5% of replicates |")
                continue
            grp = []
            for r in ok:                       # merge consecutive budgets with an identical result (both capped)
                if grp and (grp[-1][-1]["AP"], tuple(grp[-1][-1]["ci95"]), grp[-1][-1]["capped"]) == \
                        (r["AP"], tuple(r["ci95"]), r["capped"]):
                    grp[-1].append(r)
                else:
                    grp.append([r])
            for g in grp:
                r = g[0]
                bud = f"{g[0]['budget']:g}" if len(g) == 1 else f"{g[0]['budget']:g} to {g[-1]['budget']:g}"
                cp = "/".join("capped" if c else "interior" for c in r["capped"])
                P(f"| {pair} | {bud} | {r['AP']:+.4f} | {_ci(r['ci95'])} | {cp} |")
        P("")
    P("The same contrasts with messages + ACK only (scenario cc|none; the ACK charge is the only difference from the "
      "uncharged reports) are in the JSON under `cc|none`.\n")
    P("## 7. Reproduction check\n")
    for t in tags:
        ch = out[t]["check_vs_rxb_report"]
        fin = [abs(v["diff"]) for v in ch.values() if v["diff"] is not None and np.isfinite(v["diff"])]
        P(f"- {t}: max |AP(this module, uncharged, matched message rate) - AP(runs/swarmwm/rxb/report_{t}.json levels)| = "
          f"{max(fin) if fin else float('nan'):.2e} over {len(fin)} comparable method/rate cells.")
    P("")
    P("## 8. Implementability under the coordination traffic charged here\n")
    P("- **Not implementable without coordination traffic:** greedy-objt, q3u, q3uc. They fuse the receiver's own "
      "estimate set and score all fleet-wide candidates, so the scheduler needs every candidate summary (M2) and the "
      "receiver's own set (M3), or, if the scheduler sits at the receiver, M2 plus a grant message that no model here "
      "charges. Their M2 + M3 traffic is more than two orders of magnitude above their message traffic at 0.10 kbit/s (section 4).")
    P("- **A5 rules S, SG, SAB, SLB:** the argmax over the four senders per decision needs one bid per sender (M1). "
      "SG, SAB and SLB additionally need the broadcast poses (charged or C&C-provided).")
    P("- **SC** needs the receiver's true packet table and own set (privileged); charged here M1 + M3 only, so its "
      "total is a lower bound and the method is not implementable.")
    P("- Decentralised proxies for the argmax over senders (e.g. overhearing-based or threshold-triggered bids) are a "
      "discussion item only: none was run and none is charged.\n")
    P("## 9. Limitations and inconsistencies\n")
    P("- Message models M1-M3, the 64 bit pose and the 16 bit ACK are declared, not measured on a protocol stack; no "
      "headers, scheduling grants, retransmissions or contention are charged.")
    P("- Coordination counts were logged only by the control arms (q3u / q3uc with -SL0 / -SLG); they are taken as the "
      "counts of every method because the candidate and own-set counts are computed before any policy acts. The "
      "equality of counts across the arms and across regimes is checked in section 3 (JSON `coord_consistency`).")
    P("- Counts vary strongly between scenes (section 3); totals for the centralised methods are dominated by the "
      "few scenes with many candidates and the bootstrap interval is wide.")
    P("- Message rates come from the existing threshold arms only; budgets above a method's most expensive point are "
      "capped, not extrapolated, and budgets below its cheapest point are infeasible by construction (no zero-message "
      "interpolation).")
    P("- Combined totals compare methods at very different coordination levels; at the totals where both a sender-side "
      "and a centralised method are feasible, both are capped at their most expensive operating points, so those "
      "contrasts compare top operating points, not equal message rates.")
    P("- Results are R0 (reliable harness) with frozen R0-trained scorers; lossy regimes are not combined here. "
      "Intervals are 95% scene-bootstrap percentile intervals; no equivalence claim is made.")
    P("- Design (12) and out-of-fold (35) scenes are reported separately, as in the earlier reports; no pooled 47-scene "
      "analysis was run.")
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["compute", "report", "md"])
    ap.add_argument("tag", nargs="?")
    ap.add_argument("--nboot", type=int, default=1000)
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--out", default=str(REPO / "runs/swarmwm/chan/budget_combined.json"))
    ap.add_argument("--md", default=str(REPO / "reports/phases/2026-12-15_cisdm/combined-budget.md"))
    a = ap.parse_args()
    if a.cmd == "md":
        write_md(json.load(open(a.out)), a.md)
        print("wrote", a.md)
        return
    if a.cmd == "compute":
        compute(a.tag, a.nboot, a.procs)
        return
    out = dict(unit="per-UAV transmit airtime kbit/s (see module docstring)", grid=list(GRID), methods={m: dict(v) for m, v in METHODS.items()},
               models=dict(POSE_BITS=CC.POSE_BITS, BID_BITS=CC.BID_BITS, CAND_BITS=CC.CAND_BITS, OWN_BITS=CC.OWN_BITS,
                           ACK_BITS=ACK_BITS), scenarios=[list(s) for s in SCENARIOS])
    for tag in ("design", "oof"):
        out[tag] = tag_report(tag)
    json.dump(out, open(a.out, "w"), indent=1, default=lambda o: o if not isinstance(o, np.generic) else o.item())
    write_md(out, a.md)
    print("wrote", a.out, a.md)


if __name__ == "__main__":
    main()
