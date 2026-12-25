"""Lossy-regime PRM (predictive-receiver-model.md s9.5, first bullet). History, candidate, utility labels and PRM targets
of one regime share ONE channel: the inputs are the lossy PAIR labels of chan_labels.py (source behaviour, dU and the
candidate keys / logged actions generated under the regime) and the version-2 counterfactual targets of prm_cf.py run with
PRM_SRC=chl PRM_REG=<reg> (prm2_<scene>_<reg>.npz). Nothing here replays an R0 trajectory.

Rows: every row of the chl files of the label scenes (chl_scenes.json, 32 scenes x sources q3u, rand) that has the
sender-side OBJ-T forecast (p_arr input present, as prm_analyse2.build); S = sender-view features up to frames_rem,
AB = online belief features of the label file (F), G = geometry inputs of the 'pred' pose variant, Y = version-2 targets
of the PRM state (obs, fused coverage under SKIP, G+, G-; prm_analyse2.ZT), C = true receiver-state features
(diagnostic, privileged), U = lossy dU.

stages (python -I prm_lossy.py <stage> <reg> ...):
  check   <reg>...   scene disjointness (32 label scenes vs the 47 closed-loop scenes, row-1 offsets 0, 3, 6, 9), join
                     of every chl row to its prm2 row, version / regime / target-name checks of the npz files
  offline <reg>      scene-grouped K-fold cross-validation over the label scenes (PRML_FOLDS, default 4; fold = rank of
                     the scene in the sorted list modulo K). Arms of prm_analyse2.ARMS (S, S+AB, S+PRMg, S+AB+PRMg, S+PRM,
                     S+AB+PRM, S+AB+PRMg+PRM, diagnostics S+C, S+Z, S+AB+PRMg+Z) trained on lossy rows of the training
                     scenes; the same arms with suffix @R0 trained on R0 rows of the same training scenes (pair5_full
                     labels; arms with AB / G / z need the R0 prm2 files of PRML_R0, written by prm_cf.py with
                     PRM_SRC=pair5_full; S@R0 needs only the labels = chan_train's S0x) and tested on the SAME lossy
                     test rows. Estimator, fixed hyperparameters, rates and metrics as prm_analyse2.offline; PRML_TUNE=1
                     adds the tuned-grid variant. Output PRML_RES/offline_<reg>.json
  train   <reg>      deployment models of the regime on all label scenes (stage A cross-fitted on two scene halves,
                     stage B rules PRMg, ABPRMg, PRM2, ABPRM2, HYB2, thresholds per prm_policy.RATES): written by
                     prm_policy.fit_job to PRM_MODELS (stage_a.pkl with train_ch = <reg>, version 2) and PRM_THR. The
                     closed-loop rules are served by prm_policy.action as it is (env PRM_MODELS, PRM_PARR_CH).
Environment: PRM_OUT (dir of the prm2 chl files, as prm_cf), CHL_OUT (chl label files), PRML_SCENES, PRML_R0, PRML_PAIR,
PRML_RES, PRM_JOBS, PRM_MODELS, PRM_THR.
"""
import contextlib
import gzip
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a5_analyse as AA  # noqa: E402
import prm_analyse2 as P2A  # noqa: E402
import prm_cf as PC  # noqa: E402
import prm_data as PD  # noqa: E402
import rxb_analyse as RA  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
WORK = Path("/home/uservutl/work/swarmwm")
RES = Path(os.environ.get("PRML_RES", str(ROOT / "runs/swarmwm/prm/lossy")))
CHL = Path(os.environ.get("CHL_OUT", str(WORK / "chan/labels")))
SCENES = Path(os.environ.get("PRML_SCENES", str(ROOT / "runs/swarmwm/chan/ctl/chl_scenes.json")))
R0DIR = Path(os.environ.get("PRML_R0", str(WORK / "prm/feats_r0chl")))
PAIRF = Path(os.environ.get("PRML_PAIR", str(WORK / "a5/pair5_full")))
SRCS = ("q3u", "rand")                          # index in this tuple = source index ai of prm_cf.load_sources
R0_FILES = ("q3u-T9.21-Rc0.1", "rand-P0.3-Rc0.1")
NF_FOLDS = int(os.environ.get("PRML_FOLDS", "4"))
ZT = P2A.ZT
R0_ARMS = ("S+AB", "S+AB+PRMg", "S+AB+PRM", "S+AB+PRMg+PRM")      # S@R0 needs the labels only
EXTRA_CONTRASTS = [(a, f"{a}@R0") for a in ("S",) + R0_ARMS] + \
                  [("S+AB+PRMg+PRM@R0", "S+AB+PRMg@R0"), ("S+AB+PRM@R0", "S+AB+PRMg@R0")]


def scene_list(path=None):
    return json.load(open(path or SCENES))["scenes"]


def scene_no(name):
    return int(name.split("_")[1])


def fold_of(scenes, nf=None):
    """scene number -> fold: rank in the sorted scene list modulo nf (deterministic, balanced, scenes never split)."""
    nf = nf or NF_FOLDS
    return {scene_no(n): i % nf for i, n in enumerate(sorted(scenes))}


def decision_ids(scene, arm, r, f):
    key = (np.asarray(scene, np.int64) * 10_000_000 + np.asarray(arm, np.int64) * 1_000_000
           + np.asarray(r, np.int64) * 10_000 + np.asarray(f, np.int64))
    return np.unique(key, return_inverse=True)[1].ravel()


def _check_npz(z, reg, path):
    if int(z["version"]) != PC.VERSION or [str(x) for x in z["targets"]] != PC.TARGETS or str(z["ch"]) != reg \
            or str(z["src"]) != "chl":
        raise ValueError(f"{path}: not a version-{PC.VERSION} chl target file of regime {reg}")


def _empty():
    return {k: [] for k in ("S", "AB", "C", "G", "Y", "U", "bits", "scene", "arm", "r", "f", "ex")}


def _clean(x, fill):
    return np.nan_to_num(np.asarray(x, np.float64), nan=fill, posinf=1e6, neginf=-1e6)


def load_regime(reg, scenes, chl_dir=None, prm_dir=None, strict=True):
    """rows of the regime joined to their version-2 targets. strict: every chl row must have its prm2 row and every
    scene its prm2 file (prm_cf covers all decisions with candidates)."""
    chl_dir, prm_dir = Path(chl_dir or CHL), Path(prm_dir or PC.OUT)
    parts, info = _empty(), dict(reg=reg, scenes=0, files=0, chl_rows=0, joined=0, no_forecast=0, missing_prm=[],
                                 missing_chl=[], unjoined=0)
    yj = [PC.TARGETS.index(t) for t in ZT]
    vi, pk = PD.VARIANTS.index("pred"), PD.IN_K.index("p_arr")
    for name in scenes:
        files = [(ai, chl_dir / f"chl_{reg}_{s}_{name}.pkl.gz") for ai, s in enumerate(SRCS)]
        files = [(ai, p) for ai, p in files if p.exists()]
        pz = prm_dir / f"prm2_{name}_{reg}.npz"
        if not files:
            info["missing_chl"].append(name)
            continue
        if not pz.exists():
            info["missing_prm"].append(name)
            continue
        z = np.load(pz)
        _check_npz(z, reg, pz)
        zidx = {(int(m[0]), int(m[3]), int(m[4]), int(m[2])): i for i, m in enumerate(z["meta"])}
        zx, zy = z["X"][:, vi], z["Y"][:, :, yj]
        info["scenes"] += 1
        for ai, p in files:
            c = pickle.load(gzip.open(p, "rb"))
            n = len(c["L"])
            info["files"] += 1
            info["chl_rows"] += n
            if not n:
                continue
            if "keys" not in c:
                raise ValueError(f"{p}: no candidate keys (written before 26/12)")
            feats = list(c["feats"])
            nS = feats.index("frames_rem") + 1
            rows = np.array([zidx.get((ai, int(r), int(f), int(ci)), -1) for r, f, ci in c["meta"][:, :3]])
            ok = rows >= 0
            info["unjoined"] += int((~ok).sum())
            info["joined"] += int(ok.sum())
            has = ok & ~np.isnan(zx[np.where(ok, rows, 0)][:, 0, pk])
            info["no_forecast"] += int((ok & ~has).sum())
            sel = np.nonzero(has)[0]
            zr = rows[sel]
            parts["S"].append(_clean(c["X"][sel][:, :nS], 0.0))
            parts["AB"].append(_clean(c["F"][sel], -1.0))
            parts["C"].append(_clean(c["C"][sel], 0.0))
            parts["G"].append(np.nan_to_num(zx[zr].reshape(len(sel), -1), nan=-1.0))
            parts["Y"].append(zy[zr])
            parts["U"].append(c["L"][sel, 2].astype(np.float64))
            parts["bits"].append(c["meta"][sel, 3].astype(np.float64))
            parts["scene"].append(np.full(len(sel), scene_no(name)))
            parts["arm"].append(np.full(len(sel), ai))
            parts["r"].append(c["meta"][sel, 0])
            parts["f"].append(c["meta"][sel, 1])
            parts["ex"].append(c["meta"][sel, 4])
    if strict and (info["missing_prm"] or info["missing_chl"] or info["unjoined"]):
        raise SystemExit(f"{reg}: incomplete input {json.dumps({k: v for k, v in info.items() if v})}")
    if not parts["U"]:
        raise SystemExit(f"{reg}: no rows")
    d = {k: np.concatenate(v) for k, v in parts.items()}
    d["Y"] = d["Y"].astype(np.float32)
    d["gid"] = decision_ids(d["scene"], d["arm"], d["r"], d["f"])
    return d, info


# ----------------------------------------------------------------------------- R0 control rows
def load_r0(scenes, pair_dir=None, prm_dir=None):
    """R0 rows of the same scenes (pair5_full labels of the two source arms). Returns (all-rows dict with S, U, bits,
    scene, gid; prm dict with S, AB, G, Y, U, bits, scene, gid for the rows that have an R0 prm2 file with AB, or None)."""
    import a5data as AD
    import rxbelief as RB
    pair_dir, prm_dir = Path(pair_dir or PAIRF), Path(prm_dir or R0DIR)
    s_op = float(np.load(os.environ.get("A5_CACHE", "/home/uservutl/work/swarmwm/a5/labels.npz"))["s_op"])
    ai_of = {a: RB.ARMS.index(a) for a in R0_FILES}
    A, B = _empty(), _empty()
    yj = [PC.TARGETS.index(t) for t in ZT]
    vi, pk = PD.VARIANTS.index("pred"), PD.IN_K.index("p_arr")
    for name in scenes:
        zp = prm_dir / f"prm2_{name}.npz"
        zx = zy = zab = zidx = None
        if zp.exists():
            z = np.load(zp)
            if int(z["version"]) != PC.VERSION or str(z["ch"]) != "R0" or "AB" not in z.files:
                raise ValueError(f"{zp}: not a version-2 R0 file with AB")
            zidx = {(int(m[0]), int(m[1]), int(m[2])): i for i, m in enumerate(z["meta"])}
            zx, zy, zab = z["X"][:, vi], z["Y"][:, :, yj], z["AB"]
        for a in R0_FILES:
            p = pair_dir / f"pair5_{a}_{name}.pkl.gz"
            if not p.exists():
                raise SystemExit(f"missing R0 label file {p}")
            _, _, _, L, X, M, feats = AA.labels_file((str(p), s_op))
            if not len(L):
                continue
            feats = [str(x) for x in feats]
            assert feats == list(AD.FEATS), p
            nS = feats.index("frames_rem") + 1
            S = _clean(X[:, :nS], 0.0)
            U = L[:, AA.LAB.index("dU")].astype(np.float64)
            kw = dict(U=U, bits=M[:, 4].astype(np.float64), scene=np.full(len(U), scene_no(name)),
                      arm=np.full(len(U), ai_of[a]), r=M[:, 1], f=M[:, 2], ex=M[:, 5])
            for k, v in dict(S=S, **kw).items():
                A[k].append(v)
            if zidx is not None:
                rows = np.array([zidx.get((ai_of[a], int(di), int(ci)), -1) for di, ci in M[:, [0, 3]]])
                ok = rows >= 0
                sel = np.nonzero(ok & ~np.isnan(zx[np.where(ok, rows, 0)][:, 0, pk]))[0]
                zr = rows[sel]
                for k, v in dict(S=S[sel], AB=_clean(zab[zr], -1.0), G=np.nan_to_num(zx[zr].reshape(len(sel), -1), nan=-1.0),
                                 Y=zy[zr], **{q: w[sel] for q, w in kw.items()}).items():
                    B[k].append(v)
    out = []
    for P in (A, B):
        if not P["U"]:
            out.append(None)
            continue
        P = {k: np.concatenate(v) for k, v in P.items() if v}
        P["gid"] = decision_ids(P["scene"], P["arm"], P["r"], P["f"])
        out.append(P)
    return out[0], out[1]


# ----------------------------------------------------------------------------- engine (worker functions, fork pool)
_G = {}


def _tt(src, f):
    """(training indices in dataset `src`, test indices of the lossy dataset) of outer fold f."""
    te = np.nonzero(_G["lossy"]["fold"] == f)[0]
    return np.nonzero(_G[src]["fold"] != f)[0], te


def _xa(ds):
    return np.concatenate([ds["S"], ds["AB"], ds["G"]], 1)


def job_a(a):
    """stage A of target-horizon c, outer fold f, training source src: (test predictions on the lossy test rows,
    cross-fitted predictions on the training rows)."""
    src, c, f = a
    ds = _G[src]
    t, k = _G["cols"][c]
    y = ds["Y"][:, k, ZT.index(t)]
    ok = ~np.isnan(y)
    trs, te = _tt(src, f)
    XA, XT = _G["xa"][src], _G["xa"]["lossy"]
    fr = trs[ok[trs]]
    p_te = P2A.clf_proba(XA[fr], y[fr].astype(int), XT[te])
    h = P2A.halves(ds["scene"][trs], f)
    p_tr = np.zeros(len(trs))
    for a_, b_ in ((h, ~h), (~h, h)):
        fr = trs[a_ & ok[trs]]
        p_tr[b_] = P2A.clf_proba(XA[fr], y[fr].astype(int), XA[trs[b_]])
    return p_te, p_tr


def stage_a_all(src):
    cols, nf = _G["cols"], NF_FOLDS
    jobs = [(src, c, f) for c in range(len(cols)) for f in range(nf)]
    oof = np.zeros((len(_G["lossy"]["U"]), len(cols)), np.float32)
    inner = {f: np.zeros((len(_tt(src, f)[0]), len(cols)), np.float32) for f in range(nf)}
    for (_, c, f), (pte, ptr) in zip(jobs, P2A.pmap(job_a, jobs)):
        oof[_tt(src, f)[1], c] = pte
        inner[f][:, c] = ptr
    return oof, inner


def mats(src, arm, f):
    """(training matrix of dataset src, matrix of the lossy test rows) of `arm` for outer fold f."""
    ds, lo = _G[src], _G["lossy"]
    trs, te = _tt(src, f)
    A, B = [], []
    for p in P2A.ARMS[arm.split("@")[0]].split():
        if p == "z":
            A.append(_G["inner"][src][f]), B.append(_G["oof"][src][te])
        elif p == "Z":
            A.append(_G["Zt"][trs]), B.append(_G["Zt"][te])
        else:
            A.append(ds[p][trs]), B.append(lo[p][te])
    return np.concatenate(A, 1), np.concatenate(B, 1)


def job_b(a):
    arm, src, f, tune = a
    ds = _G[src]
    trs, _ = _tt(src, f)
    Xtr, Xte = mats(src, arm, f)
    Utr, gid_tr, scene_tr = ds["U"][trs], ds["gid"][trs], ds["scene"][trs]
    best = 0
    if tune:
        h = P2A.halves(scene_tr, 100 + f)
        sc = []
        for cfg in P2A.GRID:
            p = np.zeros(len(Utr))
            for a_, b_ in ((h, ~h), (~h, h)):
                p[b_] = P2A.reg(cfg).fit(Xtr[a_], Utr[a_]).predict(Xtr[b_])
            sc.append(P2A.mean_util(p, Utr, gid_tr, scene_tr))
        best = int(np.argmax(sc))
    g = P2A.reg(P2A.GRID[best]).fit(Xtr, Utr)
    return g.predict(Xte), g.predict(Xtr), best


@contextlib.contextmanager
def _fold_ids():
    """prm_analyse2.pred_metrics looks folds up as AA.FOLDS offsets: express our scene folds that way (local, restored)."""
    old = AA.FOLDS
    AA.FOLDS = [(i,) for i in range(NF_FOLDS)]
    try:
        yield
    finally:
        AA.FOLDS = old


def contrasts(curves, pairs):
    den = curves["S"][1]
    out = {}
    for a, b in pairs:
        if a in curves and b in curves:
            e, lo, hi = RA.cluster_boot((curves[a][0] - curves[b][0], den))
            out[f"{a} - {b}"] = {str(q): [float(e[j]), float(lo[j]), float(hi[j])] for j, q in enumerate(RA.QS)}
    return out


def add_fold(d, folds):
    d["fold"] = np.array([folds[int(s)] for s in d["scene"]])
    d["off"] = d["fold"]
    return d


def offline(reg, scenes=None, tune=None, r0=True):
    scenes = scenes or scene_list()
    tune = bool(int(os.environ.get("PRML_TUNE", "0"))) if tune is None else tune
    d, info = load_regime(reg, scenes)
    folds = fold_of(scenes)
    add_fold(d, folds)
    cols = [(t, k) for t in ZT for k in range(len(PD.K))]
    print(f"{reg}: rows {len(d['U'])} decisions {len(np.unique(d['gid']))} scenes {len(np.unique(d['scene']))} "
          f"folds {NF_FOLDS} joined {info['joined']}/{info['chl_rows']} no-forecast {info['no_forecast']} "
          f"mean dU {d['U'].mean():.4f}", flush=True)
    sets = {"lossy": d}
    a0, p0 = load_r0(scenes) if r0 else (None, None)
    if a0 is not None:
        sets["r0all"] = add_fold(a0, folds)
        print(f"R0 control: all rows {len(a0['U'])}", flush=True)
    if p0 is not None:
        sets["r0"] = add_fold(p0, folds)
        print(f"R0 control: rows with prm2 + AB {len(p0['U'])}", flush=True)
    RES.mkdir(parents=True, exist_ok=True)
    _G.clear()
    P2A._G.clear()
    _G.update(sets)
    _G.update(cols=cols, xa={k: _xa(v) for k, v in sets.items() if "AB" in v},
              Zt=np.nan_to_num(np.stack([d["Y"][:, k, ZT.index(t)] for t, k in cols], 1), nan=-1.0))
    _G["oof"], _G["inner"] = {}, {}
    for src in ("lossy", "r0"):
        if src in sets:
            _G["oof"][src], _G["inner"][src] = stage_a_all(src)
    with _fold_ids():
        pm = P2A.pred_metrics(cols, _G["oof"]["lossy"], d, list(ZT))
    out = dict(version=PC.VERSION, ch=reg, n_rows=int(len(d["U"])), n_dec=int(len(np.unique(d["gid"]))),
               n_scenes=int(len(np.unique(d["scene"]))), folds=NF_FOLDS, fold_of={str(k): v for k, v in folds.items()},
               qs=list(RA.QS), K=list(PD.K), z_targets=list(ZT), arms=P2A.ARMS, grid=P2A.GRID, join=info,
               r0=dict(rows_all=int(len(a0["U"])) if a0 else 0, rows_prm=int(len(p0["U"])) if p0 else 0,
                       mean_dU_all=float(a0["U"].mean()) if a0 else None),
               prediction=pm)
    json.dump(out, open(RES / f"offline_{reg}.json", "w"), indent=1)
    arms = [(a, "lossy") for a in P2A.ARMS]
    if "r0all" in sets:
        arms.append(("S@R0", "r0all"))
    if "r0" in sets:
        arms += [(f"{a}@R0", "r0") for a in R0_ARMS]
    keep = {}
    U, gid, scene = d["U"], d["gid"], d["scene"]
    for mode in ("fixed", "tuned") if tune else ("fixed",):
        jobs = [(a, s, f, mode == "tuned") for a, s in arms for f in range(NF_FOLDS)]
        pred = {a: np.zeros(len(U)) for a, _ in arms}
        thr, chosen = {a: [] for a, _ in arms}, {a: [] for a, _ in arms}
        for (a, s, f, _), (pte, ptr, best) in zip(jobs, P2A.pmap(job_b, jobs)):
            trs, te = _tt(s, f)
            pred[a][te] = pte
            t = AA.fit_thr(ptr, sets[s]["U"][trs], sets[s]["gid"][trs])
            thr[a].append(AA.decision_eval(pte, U[te], gid[te], t)[0])
            chosen[a].append(best)
        curves = {a: RA.per_scene_curve(p, U, gid, scene, RA.QS) for a, p in pred.items()}
        curves["oracle"] = RA.per_scene_curve(U, U, gid, scene, RA.QS)
        r, _ = P2A.curves_report(curves)
        con = contrasts(curves, P2A.CONTRASTS + EXTRA_CONTRASTS)
        out[mode] = dict(curves=r, contrasts=con, grid_choice=chosen,
                         at_thr={a: {k: float(np.mean([x[k] for x in v])) for k in v[0]} for a, v in thr.items()})
        keep |= {f"{mode}|{a}": v[0] for a, v in curves.items()} | {f"{mode}|den": curves["S"][1]}
        print(mode, json.dumps(con, indent=0), flush=True)
        json.dump(out, open(RES / f"offline_{reg}.json", "w"), indent=1)
    Path(PC.OUT).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(Path(PC.OUT) / f"offline_curves_{reg}.npz", **keep)
    return out


# ----------------------------------------------------------------------------- deployment models
def train(reg, scenes=None):
    import prm_policy as PP
    scenes = scenes or scene_list()
    d, info = load_regime(reg, scenes)
    us = np.unique(d["scene"])
    half = set(np.random.default_rng(0).permutation(us)[:len(us) // 2].tolist())
    cols = [(t, j) for t in ZT for j in range(len(PD.K))]
    S, AB, G = d["S"], d["AB"], d["G"]
    PP._T.clear()
    PP._T.update(S=S, AB=AB, G=G, XA=np.c_[S, AB, G], Y=d["Y"], U=d["U"], names=list(ZT), cols=cols,
                 h=np.array([int(x) in half for x in d["scene"]]), mb=float(d["bits"].mean()), gid=d["gid"])
    PP.MODELS.mkdir(parents=True, exist_ok=True)
    P2A._G.clear()
    ra = P2A.pmap(PP.fit_job, [("a", c) for c in range(len(cols))])
    pickle.dump(dict(cols=cols, models={c: m for c, (m, _) in zip(cols, ra)}, variant=PP.VARIANT, nS=S.shape[1],
                     n_ab=AB.shape[1], n_g=G.shape[1], train_ch=reg, version=PC.VERSION),
                open(PP.MODELS / "stage_a.pkl", "wb"))
    PP._T["Z"] = np.column_stack([z for _, z in ra])
    thr = {"_mean_bits": PP._T["mb"]}
    for rule, (g, row) in zip(PP.RULES2, P2A.pmap(PP.fit_job, [("b", r) for r in PP.RULES2])):
        pickle.dump(dict(rule=rule, model=g, version=PC.VERSION), open(PP.MODELS / f"{rule}.pkl", "wb"))
        thr[rule] = row
        print(reg, rule, row, flush=True)
    PP.THR.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(design="predictive-receiver-model.md s9.5 (lossy regime)", regime=reg, version=PC.VERSION,
                   rates_kbit_s=PP.RATES, thresholds=thr, n_rows=int(len(S)), n_scenes=int(len(us)),
                   n_decisions=int(len(np.unique(d["gid"]))), join=info), open(PP.THR, "w"), indent=1)
    return thr


# ----------------------------------------------------------------------------- checks
def closed_loop_scenes(timebase, gt_npz):
    """scene names of the closed-loop evaluation: coverage2.main's selection (sorted names present in the gt file and
    the timebase, COV2_SCENE_STRIDE 12, offset 0 = design, offsets 3, 6, 9 = oof)."""
    tb = json.load(open(timebase))
    ids = np.unique(np.load(gt_npz)["a"][:, 0])               # coverage2: gt[name] for every scene id of the array
    names = [n for n in sorted(f"scene_{int(i):04d}" for i in ids) if n in tb]

    def sel(offs):
        return sorted(set().union(*[names[o::12] for o in offs]))
    return sel([0]), sel([3, 6, 9])


def check_disjoint(label_scenes, design, oof):
    ev = set(design) | set(oof)
    ov = sorted(set(label_scenes) & ev)
    return dict(n_label=len(label_scenes), n_design=len(design), n_oof=len(oof), n_closed=len(ev), overlap=ov,
                disjoint=not ov)


def check(regs):
    scenes = scene_list()
    tb = os.environ.get("PRML_TIMEBASE", str(ROOT / "runs/swarmwm/data_audit/timebase_trainval.json"))
    gt = os.environ.get("PRML_GT", str(WORK / "gt/gt_tracks_train.npz"))
    des, oof = closed_loop_scenes(tb, gt)
    out = dict(disjoint=check_disjoint(scenes, des, oof), regimes={})
    print(json.dumps(out["disjoint"]), flush=True)
    for reg in regs:
        d, info = load_regime(reg, scenes, strict=False)
        out["regimes"][reg] = dict(info, rows=int(len(d["U"])), mean_dU=float(d["U"].mean()),
                                   executed_rows=int(d["ex"].sum()))
        print(reg, json.dumps(out["regimes"][reg]), flush=True)
    RES.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(RES / "check.json", "w"), indent=1)
    if not out["disjoint"]["disjoint"]:
        raise SystemExit("label scenes overlap the closed-loop scenes")
    for reg, i in out["regimes"].items():            # documented contract: every chl row joined, every scene present
        if i["unjoined"] or i["missing_prm"] or i["missing_chl"]:
            raise SystemExit(f"{reg}: incomplete join {json.dumps({k: i[k] for k in ('unjoined', 'missing_prm', 'missing_chl')})}")
    return out


if __name__ == "__main__":
    st = sys.argv[1]
    if st == "check":
        check(sys.argv[2:] or ["Li30", "Lb30"])
    elif st == "offline":
        offline(sys.argv[2])
    elif st == "train":
        train(sys.argv[2])
    else:
        raise SystemExit(f"unknown stage {st}")
