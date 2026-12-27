"""Matched test of channel adaptation (review 27/12): rules trained on counterfactual labels of a LOSSY channel against rules
trained on counterfactual labels of the R0 channel, with the SAME scenes, the SAME two source policies (q3u-T9.21, rand-P0.3),
the SAME candidate definitions and label code (a5data / chan_labels), the SAME features, estimator and threshold rule. The
only difference between the two training sets is the channel in which the labels were generated.

Training sets (set = "32" or "93"; t = l lossy of regime Li30 / Lb30, r = R0):
  32   the 32 label scenes of chl_scenes.json (rows 2-5 of the towns). lossy: chl files of chan_labels.py (CHL_OUT) with the
       prm2 chl targets of prm_cf.py; R0: pair5_full labels of the sources q3u / rand with the R0 prm2 files with AB
       (prm_lossy.load_r0, which reads exactly these two source arms).
  93   the 93 December scenes of the frozen R0 rules: coverage2's scene list of the training timebase, offsets 1, 2, 4, 5, 7, 8,
       10, 11 of stride 12 (a5_analyse.OFFS), i.e. everything that is NOT in the 47 closed-loop scenes (offsets 0, 3, 6, 9).
       lossy: new chl files (CHL_OUT = labels93) generated with the closed-loop input files (det_train, gt_tracks_train,
       tracks_train_m0), prm2 chl targets of prm_cf.py; R0: pair5 labels of the same two sources + R0 prm2 files with AB
       (prm_cf.py, PRM_SRC=pair5_full on the pair5 dir; the arm filter below keeps only the two sources).
Rules (prm_policy.design): AB2 [S, AB], ABPRMg [S, AB, G], HYB2 [S, AB, G, z]; stage-A models and thresholds through
prm_policy.fit_job exactly as prm_lossy.train (a retrain of the lossy 32-scene models reproduces the stored thresholds).

stages (python -I prm_matched.py <stage> ...):
  prep                       scene list / timebase of the 93 scenes, all consistency checks -> RES/prep.json
  audit  <set> <reg>         row / decision / source / label statistics of the two training sets
  train  <set> <l|r> [reg]   models + thresholds of the three rules (r: no regime; l: Li30 or Lb30)
  repro  <reg>               retrained lossy 32-scene thresholds == prm2_lossy.sh thresholds
  offline <set> <reg>        PL.offline with the paths of the set (32: reuse of the stored offline_<reg>.json unless
                             PM_RECOMPUTE32=1) and the matched-contrast table RES/matched_offline_<set>_<reg>.json
  verify93                   R0 prm2 files of the 93 scenes == feats_v2 rows of the frozen rules (shared sources)
  r0feats <coverage2 args>   prm_cf.py with PRM_SRC=pair5_full restricted to the sources q3u / rand
  labelcheck <reg> <src> <scene> [cut]   regenerate chl labels of one scene with the 93-scene code path and compare to the
                             stored file (cut = frames: features / keys / actions only; no cut = whole file incl. labels)
  rename ...                 copy a closed-loop json / dump / action dir with the arm names of the rule suffixed
  report <set> <reg> <tag> [--ack]       build the families / pairs and call chan_report.py
  summary                    markdown + json digest of all reports and offline tables
  rules_ok                   prm_policy.design / action support the rules
Environment: PM_RES, PM_WD, PM_RULES (default AB2,ABPRMg,HYB2), PRM_JOBS, A5_CACHE, and the paths of the other modules.
"""
import glob
import gzip
import json
import os
import pickle
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a5_analyse as AA  # noqa: E402
import prm_analyse2 as P2A  # noqa: E402
import prm_cf as PC  # noqa: E402
import prm_data as PD  # noqa: E402
import prm_lossy as PL  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
WORK = Path("/home/uservutl/work/swarmwm")
RES = Path(os.environ.get("PM_RES", str(ROOT / "runs/swarmwm/prm/matched")))
WM = Path(os.environ.get("PM_WD", str(WORK / "prm/matched")))
RULES = tuple(x for x in os.environ.get("PM_RULES", "AB2,ABPRMg,HYB2").split(",") if x)
REGS = ("Li30", "Lb30")
A5_OFFS = tuple(AA.OFFS)                         # (1, 2, 4, 5, 7, 8, 10, 11) of stride 12
STRIDE = 12
SRC_ARMS = (1, 2)                                # rxbelief.ARMS indices of q3u-T9.21-Rc0.1 and rand-P0.3-Rc0.1
# offline arm names of prm_analyse2.ARMS that correspond to the rules
OFF_ARM = {"S": "S", "AB2": "S+AB", "ABPRMg": "S+AB+PRMg", "HYB2": "S+AB+PRMg+PRM"}
TIMEBASE = ROOT / "runs/swarmwm/data_audit/timebase_trainval.json"
TIMEBASE_FULL = ROOT / "runs/swarmwm/data_audit/timebase_trainval_full.json"
GT = WORK / "gt/gt_tracks_train.npz"
GT_FULL = WORK / "gt_full/gt_tracks_train.npz"
TRK = WORK / "w0/tracks_train_m0.npz"
TRK_FULL = WORK / "w0/tracks_train_full_m0.npz"


# ----------------------------------------------------------------------------- scene sets
def a5_scenes(timebase, gt_npz, offs=A5_OFFS):
    """scene names of the A5 label scenes: coverage2.main's list (sorted names present in the gt file and the timebase)
    taken at the offsets `offs` of stride 12 (the A5 train offsets; the closed loop takes 0, 3, 6, 9)."""
    tb = json.load(open(timebase))
    ids = np.unique(np.load(gt_npz)["a"][:, 0])
    names = [n for n in sorted(f"scene_{int(i):04d}" for i in ids) if n in tb]
    return sorted(set().union(*[names[o::STRIDE] for o in offs])), names


class Cfg:
    """paths of one training-set pair (set name '32' or '93')."""

    def __init__(self, name, scenes=None, chl=None, prm=None, r0=None, pair=None):
        self.name = name
        if name == "32":
            self.scenes = scenes or PL.scene_list()
            self.chl = Path(chl or os.environ.get("PM_CHL32", str(WORK / "chan/labels")))
            self.prm = Path(prm or os.environ.get("PM_PRM32", str(WORK / "prm/lossy/feats")))
            self.r0 = Path(r0 or os.environ.get("PM_R032", str(WORK / "prm/lossy/feats_r0")))
            self.pair = Path(pair or os.environ.get("PM_PAIR32", str(WORK / "a5/pair5_full")))
        elif name == "93":
            self.scenes = scenes or json.load(open(RES / "scenes93.json"))["scenes"]
            self.chl = Path(chl or os.environ.get("PM_CHL93", str(WORK / "chan/labels93")))
            self.prm = Path(prm or os.environ.get("PM_PRM93", str(WM / "feats93")))
            self.r0 = Path(r0 or os.environ.get("PM_R093", str(WM / "feats_r0_93")))
            self.pair = Path(pair or os.environ.get("PM_PAIR93", str(WORK / "a5/pair5")))
        else:
            raise ValueError(f"unknown set {name}")

    def models(self, t, reg=None):
        return WM / (f"models_{self.name}r" if t == "r" else f"models_{self.name}l_{reg}")

    def thr(self, t, reg=None):
        return RES / (f"thr_{self.name}r.json" if t == "r" else f"thr_{self.name}l_{reg}.json")


def load_sets(cfg, reg):
    """(lossy rows, R0 rows) of the set: dicts with S, AB, G, Y, U, bits, scene, arm, r, f, gid for the rows that have
    the sender-side forecast. Both are strict: the R0 rows must all have their prm2 file with AB."""
    lo, info = PL.load_regime(reg, cfg.scenes, cfg.chl, cfg.prm)
    a0, b0 = PL.load_r0(cfg.scenes, cfg.pair, cfg.r0)
    if b0 is None or a0 is None:
        raise SystemExit(f"{cfg.name}: R0 rows missing ({cfg.pair}, {cfg.r0})")
    if len(b0["U"]) != len(a0["U"]):
        raise SystemExit(f"{cfg.name}: {len(a0['U']) - len(b0['U'])} R0 rows have no prm2 / AB row (feats_r0 incomplete?)")
    missing = sorted(set(cfg.scenes) - {f"scene_{int(s):04d}" for s in np.unique(b0["scene"])})
    if missing:
        raise SystemExit(f"{cfg.name}: no R0 rows of {missing[:5]}...")
    return lo, b0, info


def audit_one(d):
    """size / source / label statistics of one training set."""
    gid = d["gid"]
    n_dec = int(len(np.unique(gid)))
    out = dict(rows=int(len(d["U"])), decisions=n_dec, scenes=int(len(np.unique(d["scene"]))),
               rows_per_decision=float(len(d["U"]) / max(n_dec, 1)), mean_dU=float(d["U"].mean()),
               std_dU=float(d["U"].std()), frac_dU_pos=float((d["U"] > 0).mean()), frac_dU_neg=float((d["U"] < 0).mean()),
               mean_bits=float(d["bits"].mean()), rows_per_source={}, executed_rows=None)
    for a in np.unique(d["arm"]):
        m = d["arm"] == a
        out["rows_per_source"][str(int(a))] = dict(rows=int(m.sum()), decisions=int(len(np.unique(gid[m]))),
                                                   mean_dU=float(d["U"][m].mean()))
    if "ex" in d:
        out["executed_rows"] = int(np.asarray(d["ex"]).sum())
    return out


def audit(set_name, reg):
    cfg = Cfg(set_name)
    lo, r0, info = load_sets(cfg, reg)
    out = dict(set=set_name, regime=reg, n_scenes=len(cfg.scenes), lossy=audit_one(lo), r0=audit_one(r0), join=info,
               lossy_sources="q3u (index 0), rand (index 1)", r0_sources="q3u-T9.21-Rc0.1 (index 1), rand-P0.3-Rc0.1 (index 2)",
               same_scenes=bool(set(np.unique(lo["scene"])) == set(np.unique(r0["scene"]))))
    out["row_ratio_lossy_over_r0"] = out["lossy"]["rows"] / out["r0"]["rows"]
    out["decision_ratio_lossy_over_r0"] = out["lossy"]["decisions"] / out["r0"]["decisions"]
    RES.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(RES / f"audit_{set_name}_{reg}.json", "w"), indent=1)
    print(json.dumps(out, indent=1), flush=True)
    return out


# ----------------------------------------------------------------------------- deployment models
EXTRA_RATES = (0.005, 0.015)      # 93-scene sets only: two higher thresholds, so that the realised closed-loop rates reach below 0.10


def train_dataset(d, rules, models, thr_path, train_ch, meta=None, extra_rates=()):
    """prm_lossy.train for an arbitrary dataset dict (same estimator, cross-fitted z, thresholds rule); `rules` is any
    subset of prm_policy.RULES2 + RULES_X. Returns the thresholds dict."""
    import prm_policy as PP
    us = np.unique(d["scene"])
    half = set(np.random.default_rng(0).permutation(us)[:len(us) // 2].tolist())
    cols = [(t, j) for t in PL.ZT for j in range(len(PD.K))]
    S, AB, G = d["S"], d["AB"], d["G"]
    old = PP.MODELS, PP.THR, PP.RATES
    PP.MODELS, PP.THR, PP.RATES = Path(models), Path(thr_path), tuple(extra_rates) + tuple(PP.RATES)
    try:
        PP._T.clear()
        PP._T.update(S=S, AB=AB, G=G, XA=np.c_[S, AB, G], Y=d["Y"], U=d["U"], names=list(PL.ZT), cols=cols,
                     h=np.array([int(x) in half for x in d["scene"]]), mb=float(d["bits"].mean()), gid=d["gid"])
        PP.MODELS.mkdir(parents=True, exist_ok=True)
        P2A._G.clear()
        ra = P2A.pmap(PP.fit_job, [("a", c) for c in range(len(cols))])
        pickle.dump(dict(cols=cols, models={c: m for c, (m, _) in zip(cols, ra)}, variant=PP.VARIANT, nS=S.shape[1],
                         n_ab=AB.shape[1], n_g=G.shape[1], train_ch=train_ch, version=PC.VERSION),
                    open(PP.MODELS / "stage_a.pkl", "wb"))
        PP._T["Z"] = np.column_stack([z for _, z in ra])
        thr = {"_mean_bits": PP._T["mb"]}
        for rule, (g, row) in zip(rules, P2A.pmap(PP.fit_job, [("b", r) for r in rules])):
            pickle.dump(dict(rule=rule, model=g, version=PC.VERSION), open(PP.MODELS / f"{rule}.pkl", "wb"))
            thr[rule] = row
            print(train_ch, rule, row, flush=True)
        PP.THR.parent.mkdir(parents=True, exist_ok=True)
        json.dump(dict(design="matched channel-adaptation test (prm_matched.py)", regime=train_ch, version=PC.VERSION,
                       rates_kbit_s=PP.RATES, thresholds=thr, n_rows=int(len(S)), n_scenes=int(len(us)),
                       n_decisions=int(len(np.unique(d["gid"]))), rules=list(rules), **(meta or {})),
                  open(PP.THR, "w"), indent=1)
    finally:
        PP.MODELS, PP.THR, PP.RATES = old
        PP._T.clear()
    return thr


def load_r0_only(cfg):
    """R0 rows of the set (strict, as load_sets) without needing the lossy labels."""
    a0, b0 = PL.load_r0(cfg.scenes, cfg.pair, cfg.r0)
    if b0 is None or a0 is None or len(b0["U"]) != len(a0["U"]):
        raise SystemExit(f"{cfg.name}: R0 rows incomplete ({cfg.pair}, {cfg.r0})")
    got = {f"scene_{int(s):04d}" for s in np.unique(b0["scene"])}
    if set(cfg.scenes) - got:
        raise SystemExit(f"{cfg.name}: no R0 rows of {sorted(set(cfg.scenes) - got)[:5]}")
    return b0


def train(set_name, t, reg=None, rules=None):
    cfg = Cfg(set_name)
    rules = rules or RULES
    if t == "l" and reg is None:
        raise SystemExit("train l needs a regime")
    if t == "r":
        d, ch, what = load_r0_only(cfg), "R0", "R0 pair5 labels (q3u, rand)"
    else:
        d, _ = PL.load_regime(reg, cfg.scenes, cfg.chl, cfg.prm)
        ch, what = reg, f"{reg} chl labels (q3u, rand)"
    print(f"train set {set_name} {t} {ch}: rows {len(d['U'])} decisions {len(np.unique(d['gid']))} "
          f"scenes {len(np.unique(d['scene']))} rules {rules}", flush=True)
    return train_dataset(d, rules, cfg.models(t, reg), cfg.thr(t, reg), ch,
                         dict(set=set_name, trained_on=what, scenes=list(cfg.scenes)),
                         EXTRA_RATES if set_name == "93" else ())


def repro(reg, tol=1e-9):
    """the retrained 32-scene lossy models reproduce the thresholds written by prm2_lossy.sh (ABPRMg, HYB2, mean bits)."""
    ref = json.load(open(PL.RES / f"thresholds_{reg}.json"))
    new = json.load(open(Cfg("32").thr("l", reg)))
    bad = []
    for k in ("_mean_bits",) + tuple(r for r in new["thresholds"] if r in ref["thresholds"] and r != "_mean_bits"):
        a, b = ref["thresholds"][k], new["thresholds"][k]
        a, b = (np.atleast_1d(np.array(a, float)), np.atleast_1d(np.array(b, float)))
        if a.shape != b.shape or not np.allclose(a, b, atol=tol, rtol=0):
            bad.append((k, a.tolist(), b.tolist()))
    out = dict(regime=reg, rules_compared=[r for r in new["thresholds"] if r in ref["thresholds"]], mismatches=bad,
               reproduced=not bad)
    json.dump(out, open(RES / f"repro_{reg}.json", "w"), indent=1)
    print(json.dumps(out), flush=True)
    return not bad


# ----------------------------------------------------------------------------- offline matched contrast
def offline_table(js, qs=None):
    """matched offline contrast of an offline_<reg>.json (prm_lossy.offline output): for every rule, lossy-trained minus
    R0-trained on the SAME lossy test rows and scene-grouped folds, with the scene-bootstrap CI; plus the levels of both
    training sets and the HYB2 - ABPRMg contrast inside each training set."""
    fx = js["fixed"]
    qs = qs or js["qs"]
    out = dict(regime=js["ch"], n_scenes=js["n_scenes"], n_rows=js["n_rows"], n_dec=js["n_dec"], folds=js["folds"],
               r0_rows=js.get("r0"), qs=qs, rules={})
    con, cur = fx["contrasts"], fx["curves"]
    for rule, a in OFF_ARM.items():
        b = a + "@R0"
        row = dict(arm=a, levels={}, contrast={})
        for q in qs:
            q = str(q)
            if a in cur and q in cur[a]:
                row["levels"][q] = dict(lossy=cur[a][q]["U"], r0=cur[b][q]["U"] if b in cur and q in cur[b] else None)
            c = con.get(f"{a} - {b}")
            if c and q in c:
                e, lo, hi = c[q]
                row["contrast"][q] = dict(est=e, lo=lo, hi=hi, ci_excludes_0=bool(lo > 0 or hi < 0))
        out["rules"][rule] = row
    for suf in ("", "@R0"):
        c = con.get(f"{OFF_ARM['HYB2']}{suf} - {OFF_ARM['ABPRMg']}{suf}")
        if c:
            out.setdefault("hyb2_minus_abprmg", {})["r0" if suf else "lossy"] = {q: dict(est=v[0], lo=v[1], hi=v[2]) for q, v in c.items()}
    return out


def offline(set_name, reg):
    cfg = Cfg(set_name)
    RES.mkdir(parents=True, exist_ok=True)
    stored = PL.RES / f"offline_{reg}.json"
    if set_name == "32" and stored.exists() and not os.environ.get("PM_RECOMPUTE32"):
        print(f"32-scene offline: reusing {stored} (same code path, same scenes)", flush=True)
        js = json.load(open(stored))
    else:
        js = run_offline(cfg, reg)
    tab = offline_table(js)
    tab["set"] = set_name
    json.dump(tab, open(RES / f"matched_offline_{set_name}_{reg}.json", "w"), indent=1)
    print(json.dumps(tab["rules"], indent=1), flush=True)
    return tab


def run_offline(cfg, reg):
    """prm_lossy.offline on the paths of the set. Output offline_<reg>.json in RES/offline_<set>; the per-scene curves npz goes
    to PM_WD/offline_curves_<set> (prm_lossy writes it next to the prm2 files: prm_cf.OUT is pointed there for the call while
    the prm2 inputs are read through explicit arguments)."""
    sub = RES / f"offline_{cfg.name}"
    curves = WM / f"offline_curves_{cfg.name}"
    sub.mkdir(parents=True, exist_ok=True)
    curves.mkdir(parents=True, exist_ok=True)
    keep = PL.RES, PL.CHL, PL.R0DIR, PL.PAIRF, PC.OUT, PL.load_regime
    orig = PL.load_regime
    PL.RES, PL.CHL, PL.R0DIR, PL.PAIRF, PC.OUT = sub, cfg.chl, cfg.r0, cfg.pair, curves
    PL.load_regime = lambda r, s, chl_dir=None, prm_dir=None, strict=True: orig(r, s, chl_dir or cfg.chl, prm_dir or cfg.prm, strict)
    try:
        PL.offline(reg, scenes=cfg.scenes)
    finally:
        PL.RES, PL.CHL, PL.R0DIR, PL.PAIRF, PC.OUT, PL.load_regime = keep
    return json.load(open(sub / f"offline_{reg}.json"))


# ----------------------------------------------------------------------------- prep checks
def gt_equal_up_to_ids(ga, gb):
    """(equal, ids differ): the two gt arrays (scene, instance, frame, x, y, ...) hold the same rows apart from the numbering
    of the instance id (column 1), which must be a bijection of the ids of the scene."""
    if ga.shape != gb.shape:
        return False, False
    cols = [0, 2, 3, 4]
    ka, kb = np.lexsort(ga[:, cols].T[::-1]), np.lexsort(gb[:, cols].T[::-1])
    x, y = ga[ka], gb[kb]
    rest = [c for c in range(x.shape[1]) if c != 1]
    if not np.array_equal(x[:, rest], y[:, rest]):
        return False, False
    pairs = np.unique(np.c_[x[:, 0], x[:, 1], y[:, 1]], axis=0)
    bij = len(pairs) == len(np.unique(pairs[:, :2], axis=0)) == len(np.unique(pairs[:, [0, 2]], axis=0))
    return bool(bij), bool(not np.array_equal(x[:, 1], y[:, 1]))


def prep(out_dir=None):
    out_dir = Path(out_dir or RES)
    out_dir.mkdir(parents=True, exist_ok=True)
    a5, names = a5_scenes(TIMEBASE, GT)
    des, oof = PL.closed_loop_scenes(str(TIMEBASE), str(GT))
    lab32 = PL.scene_list()
    chk = dict(n_a5=len(a5), n_names=len(names), disjoint_closed=PL.check_disjoint(a5, des, oof),
               overlap_with_32=sorted(set(a5) & set(lab32)))
    # the 93 scenes of the frozen R0 rules: scenes of the A5 label cache and of the pair5 files
    cache = np.load(os.environ.get("A5_CACHE", str(WORK / "a5/labels.npz")))
    sc = cache["scene"][cache["off"] >= 0]
    chk["cache_scenes"] = int(len(np.unique(sc)))
    chk["cache_equals_a5"] = bool(sorted(f"scene_{int(s):04d}" for s in np.unique(sc)) == a5)
    off_of = {n: i % STRIDE for i, n in enumerate(names)}
    got = {}
    for s, o in zip(cache["scene"], cache["off"]):
        got.setdefault(f"scene_{int(s):04d}", set()).add(int(o))
    chk["cache_offsets_match_name_index"] = bool(all(got[n] <= {off_of[n]} or got[n] == {off_of[n]} for n in got if n in off_of))
    pf = sorted({re.search(r"(scene_\d+)", p).group(1) for p in glob.glob(str(WORK / "a5/pair5/pair5_*.pkl.gz"))})
    chk["pair5_equals_a5"] = bool(pf == a5)
    pff = {re.search(r"(scene_\d+)", p).group(1) for p in glob.glob(str(WORK / "a5/pair5_full/pair5_*.pkl.gz"))}
    chk["a5_in_pair5_full"] = int(len(set(a5) & pff))
    chk["label32_in_pair5_full"] = bool(set(lab32) <= pff)
    tb, tbf = json.load(open(TIMEBASE)), json.load(open(TIMEBASE_FULL))
    chk["timebase_equal_full"] = bool(all(tb[n] == tbf.get(n) for n in a5))
    chk["label32_in_train_timebase"] = int(sum(n in tb for n in lab32))
    g, gf = np.load(GT)["a"], np.load(GT_FULL)["a"]
    ids = np.array([int(n.split("_")[1]) for n in a5])
    ga, gb = g[np.isin(g[:, 0], ids)], gf[np.isin(gf[:, 0], ids)]
    chk["gt_rows"] = [int(len(ga)), int(len(gb))]
    chk["gt_equal_full"], chk["gt_instance_ids_relabelled"] = gt_equal_up_to_ids(ga, gb)
    if not os.environ.get("PM_SKIP_NORM"):
        fa, fb = np.load(TRK)["feats"].astype(np.float32), np.load(TRK_FULL)["feats"].astype(np.float32)
        ma, sa, mb_, sb = fa.mean(0), fa.std(0), fb.mean(0), fb.std(0)
        chk["feature_norm"] = dict(n=[int(len(fa)), int(len(fb))], max_abs_dmean=float(np.abs(ma - mb_).max()),
                                   max_rel_dstd=float((np.abs(sa - sb) / (sa + 1e-3)).max()))
        del fa, fb
    json.dump(dict(scenes=a5, rule="coverage2 names of the training timebase, offsets 1,2,4,5,7,8,10,11 of stride 12"),
              open(out_dir / "scenes93.json", "w"), indent=1)
    json.dump({n: tb[n] for n in a5}, open(out_dir / "tb_m93.json", "w"))
    ok = (chk["n_a5"] == 93 and chk["disjoint_closed"]["disjoint"] and not chk["overlap_with_32"] and chk["pair5_equals_a5"]
          and chk["cache_equals_a5"] and chk["timebase_equal_full"] and chk["gt_equal_full"])
    chk["ok"] = bool(ok)
    json.dump(chk, open(out_dir / "prep.json", "w"), indent=1)
    print(json.dumps(chk, indent=1), flush=True)
    if not ok:
        raise SystemExit("prep: consistency check failed")
    return chk


# ----------------------------------------------------------------------------- R0 features restricted to the two sources
def r0feats():
    """prm_cf.main with load_sources restricted to the source arms q3u / rand (indices SRC_ARMS of rxbelief.ARMS). Rows and
    seeds of these arms are those of the unrestricted run (the arms are independent; the receiver cache is keyed by seed)."""
    import coverage2 as C2
    orig = PC.load_sources

    def only(name):
        srcs, ch = orig(name)
        return [s for s in srcs if s[0] in SRC_ARMS], ch
    PC.load_sources = only
    C2.scene_job = PC.scene_job
    C2.main()


def verify_r0_93(new_dir=None, ref_dir=None, scenes=None):
    """the R0 prm2 files of the 93 scenes written by this chain (sources q3u / rand only) carry the same inputs and targets as
    the existing version-2 files of the frozen rules (feats_v2, all four sources) on every shared (source, decision, candidate)."""
    new_dir = Path(new_dir or WM / "feats_r0_93")
    ref_dir = Path(ref_dir or WORK / "prm/feats_v2")
    scenes = scenes or Cfg("93").scenes
    out = dict(scenes=0, rows=0, mismatched_rows=0, missing_in_ref=0, sources=set(), no_ab=0)
    for name in scenes:
        zn = np.load(new_dir / f"prm2_{name}.npz")
        zr = np.load(ref_dir / f"prm2_{name}.npz")
        ref = {(int(m[0]), int(m[1]), int(m[2])): i for i, m in enumerate(zr["meta"])}
        out["scenes"] += 1
        out["no_ab"] += int("AB" not in zn.files)
        for row, m in enumerate(zn["meta"]):
            i = ref.get((int(m[0]), int(m[1]), int(m[2])))
            out["rows"] += 1
            out["sources"].add(int(m[0]))
            if i is None:
                out["missing_in_ref"] += 1
            elif not (np.array_equal(np.nan_to_num(zn["X"][row], nan=-7.7), np.nan_to_num(zr["X"][i], nan=-7.7))
                      and np.array_equal(np.nan_to_num(zn["Y"][row], nan=-7.7), np.nan_to_num(zr["Y"][i], nan=-7.7))
                      and np.array_equal(zn["meta"][row], zr["meta"][i])):
                out["mismatched_rows"] += 1
    out["sources"] = sorted(out["sources"])
    out["ok"] = bool(out["mismatched_rows"] == 0 and out["missing_in_ref"] == 0 and out["no_ab"] == 0
                     and set(out["sources"]) <= set(SRC_ARMS) and out["scenes"] == len(scenes))
    RES.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(RES / "verify_r0_93.json", "w"), indent=1)
    print(json.dumps(out), flush=True)
    return out["ok"]


# ----------------------------------------------------------------------------- label reproduction
def _cap_job(args):
    """coverage2 scene job that only stores its arguments (labelcheck)."""
    pickle.dump(args, open(os.environ["PM_CAP"], "wb"))
    return 0, {}


def labelcheck(reg, src, scene, cut=None):
    """regenerate chl_<reg>_<src>_<scene> with chan_labels.label_scene (the code path of the 93-scene run) in memory and compare
    with the stored file of the 32-scene run: whole file (labels included) or, with `cut` frames, the decisions of frames < cut
    (features, keys, meta, source actions; the labels need the whole scene). Inputs: the 32-scene (full) input files and the
    timebase file PM_TB32 (chl_scenes timebase). The scene arguments are captured from coverage2.main (same loading code)."""
    import torch
    import a5fast
    import chan as CH
    import chan_labels as CL
    import coverage2 as C2
    import a5data as AD
    torch.set_num_threads(1)
    cap = Path(os.environ.get("PM_CAP", str(WM / f"cap_{scene}.pkl")))
    cap.parent.mkdir(parents=True, exist_ok=True)
    os.environ["PM_CAP"] = str(cap)
    if cap.exists():
        cap.unlink()
    sys.argv = ["x", str(WORK / "det_train_full"), os.environ["PM_TB32"], str(WORK / "gt_full/gt_tracks_train.npz"),
                "/home/uservutl/data/uav3d/v1.0", str(TRK_FULL), str(WORK / "w0/run1/objt_s0.pt"), "/dev/null",
                "--arms", "O-OBJT", "--procs", "1", "--nboot", "1"]
    os.environ["COV2_SCENE_STRIDE"] = "1"
    os.environ["COV2_SCENE_KEEP"] = scene
    C2.scene_job = _cap_job
    try:
        C2.main()
    except Exception as e:                              # the placeholder summary of the stub job is not complete: expected
        print("coverage2.main stopped after the capture:", type(e).__name__, flush=True)
    name, T, dets, gt, bad, arms, model, norm, _ = pickle.load(open(cap, "rb"))
    net = AD.C.W.make("objt", len(norm[0]))
    net.load_state_dict(torch.load(model, map_location="cpu"))
    net.eval()
    sc = AD.C.Scene(name, T, dets, gt, net, norm, 1.5, 0.8)
    groups, _ = AD.C.scene_groups(sc, gt, bad)
    seed = a5fast.stable_seed(name)
    old_nf = CL.NF
    if cut:
        CL.NF = int(cut)
    try:
        new = CL.label_scene(sc, gt, bad, groups, seed, CH.regime(reg), src)
    finally:
        CL.NF = old_nf
    ref = pickle.load(gzip.open(CL.OUT / f"chl_{reg}_{src}_{name}.pkl.gz", "rb"))
    cap.unlink()
    return compare_chl(new, ref, cut)


def compare_chl(new, ref, cut=None):
    """bit-identical comparison of two chl dicts (rows of frames < cut only when cut is given)."""
    keep = np.ones(len(ref["meta"]), bool) if cut is None else ref["meta"][:, 1] < int(cut)
    ka = np.ones(len(ref["act"]), bool) if cut is None else ref["act"][:, 1] < int(cut)
    res = dict(rows_ref=int(keep.sum()), rows_new=int(len(new["meta"])), identical={})
    for k in ("meta", "X", "F", "C", "keys"):
        a, b = np.asarray(new[k]), np.asarray(ref[k])[keep]
        res["identical"][k] = bool(a.shape == b.shape and np.array_equal(np.nan_to_num(a, nan=-7.7), np.nan_to_num(b, nan=-7.7)))
    a, b = np.asarray(new["act"]), np.asarray(ref["act"])[ka]
    res["identical"]["act"] = bool(a.shape == b.shape and np.array_equal(a, b))
    if cut is None:
        a, b = np.asarray(new["L"]), np.asarray(ref["L"])
        res["identical"]["L"] = bool(a.shape == b.shape and np.array_equal(a, b))
    res["ok"] = bool(all(res["identical"].values()) and res["rows_ref"] == res["rows_new"])
    return res


# ----------------------------------------------------------------------------- arm renaming (families of the reports)
_ARM = re.compile(r"^(a5-prm_[A-Za-z0-9]+)(-T.*)$")


def ren_arm(arm, suffix):
    m = _ARM.match(arm)
    return f"{m.group(1)}_{suffix}{m.group(2)}" if m else arm


def rename(jpath, dpath, apath, jout, dout, aout, suffix, rule=None):
    """copy a closed-loop arms json, dump and action dir with the PRM arm names suffixed (rule 'ABPRMg' -> 'ABPRMg_<suffix>'),
    so that rule families of different training sets are distinct families of chan_report. Action files are reduced to the
    channel counters chan_report reads."""
    J = json.load(open(jpath))
    J["arms"] = {ren_arm(k, suffix): v for k, v in J["arms"].items()}
    if J.get("p_target_from"):
        J["p_target_from"] = ren_arm(J["p_target_from"], suffix)
    Path(jout).parent.mkdir(parents=True, exist_ok=True)
    json.dump(J, open(jout, "w"))
    per = pickle.load(gzip.open(dpath, "rb"))
    per = {s: {ren_arm(k, suffix): v for k, v in d.items()} for s, d in per.items()}
    tmp = str(dout) + f".tmp{os.getpid()}"
    with gzip.open(tmp, "wb") as fh:
        pickle.dump(per, fh)
    os.replace(tmp, dout)
    if apath and Path(apath).is_dir():
        Path(aout).mkdir(parents=True, exist_ok=True)
        for p in glob.glob(os.path.join(apath, "*.json")):
            j = json.load(open(p))
            if "n_sent" not in j or not _ARM.match(j.get("arm", "")):
                continue
            if rule and not j["arm"].startswith(f"a5-prm_{rule}-"):       # the directory is shared by all rules of the set
                continue
            small = {k: j[k] for k in ("scene", "arm", "ch", "view", "n_sent", "n_delivered", "n_acked", "ack_bits", "bits") if k in j}
            small["arm"] = ren_arm(j["arm"], suffix)
            json.dump(small, open(os.path.join(aout, f"{j['scene']}_{small['arm']}.json"), "w"))


# ----------------------------------------------------------------------------- reports
CF = ROOT / "runs/swarmwm/chan/flags"
XF = ROOT / "runs/swarmwm/chan/ctl/flags"
CTL = ROOT / "runs/swarmwm/chan/ctl"
LOSSY_RUN = ROOT / "runs/swarmwm/prm/lossy"
LOSSY_WD = WORK / "prm/lossy"
FRZ_RUN = ROOT / "runs/swarmwm/prm/v2"
FRZ_WD = WORK / "prm/v2"
BASE_CHUNKS = ("S", "SAB", "SC", "Sack", "q3uack")


def chunk_key(set_name, t, reg, tag, rule):
    return f"m{set_name}{t}_{reg}_{tag}_{rule}"


def my_chunk(set_name, t, reg, tag, rule):
    k = chunk_key(set_name, t, reg, tag, rule)
    return dict(flag=RES / "flags" / f"{k}.done", json=RES / f"{k}.json", dump=WM / "dumps" / f"{k}.pkl.gz",
                actions=WM / "actions" / f"{set_name}{t}_{reg}_{tag}")


def lossy_chunk(reg, tag, rule):
    """closed-loop chunk of the lossy 32-scene models written by prm2_lossy.sh (same models, same arms)."""
    k = f"closed_{reg}_{tag}_{rule}"
    return dict(flag=LOSSY_RUN / "flags" / f"{k}.done", json=LOSSY_RUN / f"{k}.json", dump=LOSSY_WD / "dumps" / f"{k}.pkl.gz",
                actions=LOSSY_WD / "actions" / f"{reg}_{tag}")


def frozen_chunk(reg, tag, rule):
    k = f"closed_{reg}_{tag}_{rule}"
    return dict(flag=FRZ_RUN / "flags" / f"{k}.done", json=FRZ_RUN / f"{k}.json", dump=FRZ_WD / "dumps" / f"{k}.pkl.gz",
                actions=FRZ_WD / "actions" / f"{reg}_{tag}")


def variant_source(set_name, t, reg, tag, rule):
    """the finished chunk that provides (set, t, rule): for the 32-scene lossy ABPRMg / HYB2 the prm2_lossy.sh chunk when it
    is flagged and `repro` passed for the regime (identical models), else this chain's own chunk. None if neither is flagged."""
    if set_name == "32" and t == "l" and rule in ("ABPRMg", "HYB2") and (RES / "flags" / f"repro_{reg}.done").exists():
        c = lossy_chunk(reg, tag, rule)
        if c["flag"].exists():
            return c
    c = my_chunk(set_name, t, reg, tag, rule)
    return c if c["flag"].exists() else None


def report_spec(set_name, reg, tag, rules=None, ren_dir=None, do_rename=True):
    """everything chan_report.py needs for the (set, regime, tag) report: json / dump lists, --fam, --pairs, --recover, action
    dirs. Variant families are named <rule>_<t><set> (e.g. AB2_l93). Returns (spec, missing)."""
    rules = rules or RULES
    V = f"-CH{reg}-Vack"
    CHAN = ROOT / "runs/swarmwm/chan"
    ren_dir = Path(ren_dir or WM / "ren")
    J, D, A, missing = [], [], [], []
    fam = {}
    for c in BASE_CHUNKS + ("SLB",):
        if (CF / f"closed_{reg}_{tag}_{c}.done").exists():
            J.append(CHAN / f"closed_{reg}_{tag}_{c}.json")
            D.append(WORK / f"chan/dumps/closed_{reg}_{tag}_{c}.pkl.gz")
        elif c in BASE_CHUNKS:
            missing.append(f"chan {c}")
    fam.update(S=f"a5-rxb_S-Rc0.1{V}", SAB=f"a5-rxb_SAB-Rc0.1{V}", SC=f"a5-rxb_SC-Rc0.1{V}", q3u=f"q3u-Rc0.1{V}")
    if (CF / f"closed_{reg}_{tag}_SLB.done").exists():
        fam["SLB"] = f"a5-rxb_SLB-Rc0.1{V}"
    for c in ("Sx", "SABx", "S0x"):
        if (XF / f"ctl_{reg}_{tag}_{c}.done").exists():
            J.append(CTL / f"runs/ctl_{reg}_{tag}_{c}.json")
            D.append(WORK / f"chan/ctl/dumps/ctl_{reg}_{tag}_{c}.pkl.gz")
            fam[c] = f"a5-rxb_{c}-Rc0.1{V}"
    A += [WORK / f"chan/actions/{reg}_{tag}", WORK / f"chan/ctl/actions/{reg}_{tag}"]
    for rl in ("ABPRMg", "HYB2"):                         # frozen R0 rules (93 scenes, 4 sources)
        c = frozen_chunk(reg, tag, rl)
        if c["flag"].exists():
            J.append(c["json"])
            D.append(c["dump"])
            fam[rl] = f"a5-prm_{rl}-Rc0.1{V}"
    A.append(FRZ_WD / f"actions/{reg}_{tag}")
    variants = []
    for t in ("l", "r"):
        for rl in rules:
            c = variant_source(set_name, t, reg, tag, rl)
            name = f"{rl}_{t}{set_name}"
            if c is None:
                missing.append(f"{name} ({chunk_key(set_name, t, reg, tag, rl)})")
                continue
            suffix = f"{t}{set_name}"
            rj, rd = ren_dir / f"{set_name}{t}_{reg}_{tag}_{rl}.json", ren_dir / f"{set_name}{t}_{reg}_{tag}_{rl}.pkl.gz"
            ra = ren_dir / "actions" / f"{set_name}{t}_{reg}_{tag}_{rl}"
            if do_rename and not (rj.exists() and rd.exists() and rd.stat().st_mtime >= Path(c["dump"]).stat().st_mtime):
                rename(c["json"], c["dump"], c["actions"], rj, rd, ra, suffix, rl)
            J.append(rj)
            D.append(rd)
            A.append(ra)
            fam[name] = f"a5-prm_{rl}_{suffix}-Rc0.1{V}"
            variants.append(name)
    spec = dict(json=[str(x) for x in J], dumps=[str(x) for x in D], actions=[str(x) for x in A], fam=fam, variants=variants)
    spec["pairs"] = pairs_for(set_name, rules, fam)
    spec["recover"] = [x for x in ["ABPRMg", "HYB2", "SAB", "Sx", "SABx", "S0x"] + variants if x in fam]
    return spec, missing


def pairs_for(set_name, rules, fam):
    P = []
    ok = lambda *x: all(k in fam for k in x)  # noqa: E731
    for rl in rules:
        if ok(f"{rl}_l{set_name}", f"{rl}_r{set_name}"):
            P.append((f"{rl}_l{set_name}", f"{rl}_r{set_name}"))               # the matched contrast
    for t in "lr":
        for rl in rules:
            v = f"{rl}_{t}{set_name}"
            for b in ("SAB", "ABPRMg", "SABx", "S"):                              # frozen SAB / frozen ABPRMg, lossy SABx
                if ok(v, b):
                    P.append((v, b))
            P.append(("SC", v))
        if "AB2" in rules and "ABPRMg" in rules:
            P.append((f"ABPRMg_{t}{set_name}", f"AB2_{t}{set_name}"))
        if "HYB2" in rules and "ABPRMg" in rules:
            P.append((f"HYB2_{t}{set_name}", f"ABPRMg_{t}{set_name}"))
    P += [("ABPRMg", "SAB"), ("HYB2", "ABPRMg"), ("SABx", "SAB"), ("SABx", "Sx"), ("SC", "ABPRMg"), ("SC", "SAB")]
    return [f"{a}:{b}" for a, b in P if a in fam and b in fam]


def report(set_name, reg, tag, ack):
    import subprocess
    spec, missing = report_spec(set_name, reg, tag)
    if missing:
        print("MISSING", missing, flush=True)
        return 2
    PT = json.load(open(ROOT / f"runs/swarmwm/rxb/matched_{tag}.json"))["p_target"]
    out = RES / f"report_{set_name}_{reg}_{tag}{'_ack' if ack else ''}.json"
    cmd = [sys.executable, "-I", str(Path(__file__).resolve().parent / "chan_report.py"), f"matched{set_name}_{reg}_{tag}",
           str(out), ",".join(spec["json"]), ",".join(spec["dumps"]), "--p_target", str(PT), "--fam",
           ",".join(f"{k}={v}" for k, v in spec["fam"].items()), "--pairs", ",".join(spec["pairs"]), "--recover",
           ",".join(spec["recover"]), "--actions", ",".join(spec["actions"]), "--nboot", "1000", "--procs", "2"]
    if ack:
        cmd.append("--charge_ack")
    print(" ".join(cmd[:6]), "...", flush=True)
    return subprocess.call(cmd)


def best_variant(rep, variants, rate="0.09", metric="AP"):
    """variant with the highest level of `metric` at `rate` in a chan_report json (for the SC-minus-best contrast)."""
    lv = {v: rep["levels"][v][rate][metric] for v in variants if v in rep["levels"] and rate in rep["levels"][v]}
    lv = {k: x for k, x in lv.items() if x == x}
    return max(lv, key=lv.get) if lv else None


def summary():
    out = dict(reports={}, offline={})
    for p in sorted(glob.glob(str(RES / "report_*.json"))):
        rep = json.load(open(p))
        name = Path(p).stem
        s = name.split("_")[1]
        variants = [k for k in rep["families"] if re.search(rf"_[lr]{s}$", k)]
        rows = {}
        for r in rep["rates"]:
            rk = f"{r:.2f}"
            best = best_variant(rep, variants, rk)
            row = dict(best=best, matched={}, vs_SAB={}, vs_frozen_ABPRMg={}, sc_minus_best=None)
            for rl in RULES:
                c = rep["contrasts"].get(f"{rl}_l{s} - {rl}_r{s} @ {rk}")
                if c:
                    row["matched"][rl] = dict(AP=c["AP"], G4=c.get("G4_at_p"))
                for ref, key in (("SAB", "vs_SAB"), ("ABPRMg", "vs_frozen_ABPRMg")):
                    for t in "lr":
                        c = rep["contrasts"].get(f"{rl}_{t}{s} - {ref} @ {rk}")
                        if c:
                            row[key][f"{rl}_{t}{s}"] = c["AP"]
            if best:
                c = rep["contrasts"].get(f"SC - {best} @ {rk}")
                row["sc_minus_best"] = dict(best=best, AP=c["AP"] if c else None)
            rows[rk] = row
        out["reports"][name] = dict(scenes=rep["scenes"], rates=rows)
    for p in sorted(glob.glob(str(RES / "matched_offline_*.json"))):
        out["offline"][Path(p).stem] = json.load(open(p))
    json.dump(out, open(RES / "summary.json", "w"), indent=1)
    print(json.dumps({k: list(v) for k, v in out.items()}), flush=True)
    return out


def rules_ok():
    """the installed prm_policy serves the rules of RULES (design + action registry + model version guard)."""
    import prm_policy as PP
    ok = True
    for r in RULES:
        base = PP.base_rule(r) if hasattr(PP, "base_rule") else r
        try:
            PP.design(np.zeros((1, 2)), np.zeros((1, 2)), np.zeros((1, 2)), np.zeros((1, 2)), base)
            known = base in PP.RULES2 + getattr(PP, "RULES_X", ())
        except ValueError:
            known = False
        print("rule", r, "servable" if known else "NOT servable", flush=True)
        ok &= known
    return ok


def main(argv):
    st = argv[0]
    if st == "prep":
        prep()
    elif st == "audit":
        audit(argv[1], argv[2])
    elif st == "train":
        train(argv[1], argv[2], argv[3] if len(argv) > 3 else None)
    elif st == "repro":
        sys.exit(0 if repro(argv[1]) else 5)
    elif st == "offline":
        offline(argv[1], argv[2])
    elif st == "verify93":
        sys.exit(0 if verify_r0_93() else 7)
    elif st == "r0feats":
        sys.argv = ["prm_cf.py"] + argv[1:]
        r0feats()
    elif st == "labelcheck":
        r = labelcheck(argv[1], argv[2], argv[3], argv[4] if len(argv) > 4 else None)
        print(json.dumps(r), flush=True)
        sys.exit(0 if r["ok"] else 6)
    elif st == "rename":
        rename(*argv[1:7], argv[7])
    elif st == "report":
        sys.exit(report(argv[1], argv[2], argv[3], "--ack" in argv))
    elif st == "summary":
        summary()
    elif st == "rules_ok":
        sys.exit(0 if rules_ok() else 4)
    else:
        raise SystemExit(f"unknown stage {st}")


if __name__ == "__main__":
    main(sys.argv[1:])
