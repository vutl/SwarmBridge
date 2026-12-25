"""PRM label scaling (predictive-receiver-model.md s9.5, second bullet; label-scaling.md s8 design, same splits).

Question: does the predicted receiver state z (stage A, version-2 counterfactual targets) add anything to the matched-input
direct utility scorer S+AB+PRMg when the number of counterfactual-label scenes grows, and does it transfer across rows and
towns? Training scenes only. The 47 closed-loop evaluation scenes (row-1 offsets 0, 3, 6, 9 of the 140 official train
scenes: 12 design + 35 OOF) are removed from every split (training AND test), so no model ever sees them. Val and test
are never read.

Stages (python -I prm_scale.py <stage> ...):
  scenes    print the scene sets (pool, closed-loop exclusion, extraction list); `tb` writes the timebase subset for the
            version-2 extraction of the full-pool scenes (prm_cf.py PRM_SRC=pair5_full), see runs/swarmwm/scripts/prm2_scale.sh
  cache     join, for every pool scene, the utility labels (a5 scale label cache), the sender features S / C, the belief
            features AB (stored rxb features for the 93 December scenes, the AB block of the pair5_full extraction for the
            others), the PRM inputs G (variant "pred") and the version-2 targets Z (obs, fused SKIP coverage, G+, G-, six
            horizons) into memory-mapped .npy files, with a completeness check (exit 3).
  fit       resumable jobs, one process per job (Pool, maxtasksperchild=1):
              A (split, target-horizon): stage A classifier on [S, AB, G] with the FIXED hyper-parameters of
                prm_analyse2, test predictions from the model trained on the split's training scenes, cross-fitted
                predictions on the training scenes (two scene halves, as prm_analyse2.job_a);
              B (split, arm): utility GBDT (dU, FIXED) of S+AB, S+AB+PRMg [S,AB,G], S+AB+PRM [S,AB,z],
                S+AB+PRMg+PRM [S,AB,G,z], S+C [S,C] (privileged); the training z is the cross-fitted one, the test z the
                prediction of the split's own stage A. The decision threshold is fitted on the training decisions.
  offline   scaling curve on E, contrasts of the predicted-z arms against S+AB+PRMg per size, leave-one-row-out and
            leave-one-town-out against random CV, scene-cluster bootstrap (paired).
  status    jobs done per split.
Environment: PRMS_WORK (cache / predictions), PRMS_V2_DEC / PRMS_V2_FULL / PRMS_RXB / PRMS_LABELS (inputs), PRMS_RES.
"""
import argparse
import collections
import json
import os
import sys
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a5_analyse as AA  # noqa: E402
import a5scale as AS  # noqa: E402
import prm_analyse2 as P2  # noqa: E402
import prm_cf as PC  # noqa: E402
import prm_data as PD  # noqa: E402
import rxb_analyse as RA  # noqa: E402
import rxbelief as RB  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402,F401  (imported before the fork of the job pools)

ROOT = Path(__file__).resolve().parents[4]
W = "/home/uservutl/work/swarmwm"
WORK = Path(os.environ.get("PRMS_WORK", f"{W}/prm/scale"))
CACHE = WORK / "cache"
PRED = WORK / "pred"
V2_DEC = Path(os.environ.get("PRMS_V2_DEC", f"{W}/prm/feats_v2"))
V2_FULL = Path(os.environ.get("PRMS_V2_FULL", f"{W}/prm/feats_v2full"))
RXB = Path(os.environ.get("PRMS_RXB", f"{W}/rxb/feats"))
LABELS = Path(os.environ.get("PRMS_LABELS", f"{W}/a5/scale/cache"))
RES = Path(os.environ.get("PRMS_RES", str(ROOT / "runs/swarmwm/prm/v2/scale")))
MANIFEST = ROOT / "runs/swarmwm/uav3d_v1_manifest.json"
SEED = AS.SEED
MIN_HAS = 0.98                                          # a scene needs at least this share of usable rows (AB and p_arr present)
ZT = P2.ZT                                              # ("obs", "fcov0", "fgp", "fgn")
ZCOLS = [(t, k) for t in ZT for k in range(len(PD.K))]  # stage-A target c = (target, horizon index)
ARMS = {"S+AB": "S AB", "S+AB+PRMg": "S AB G", "S+AB+PRM": "S AB z", "S+AB+PRMg+PRM": "S AB G z", "S+C": "S C"}
EXTRA_ARMS = {"S": "S"}
REF = "S+AB+PRMg"
Z_ARMS = ("S+AB+PRM", "S+AB+PRMg+PRM")
CONTRAST_ARMS = [("S+AB+PRM", REF), ("S+AB+PRMg+PRM", REF), ("S+AB+PRMg+PRM", "S+AB+PRM"), (REF, "S+AB"),
                 ("S+AB+PRM", "S+AB"), ("S+AB+PRMg+PRM", "S+AB"), ("S+C", REF)]
GROUPS = {"scale": ["n93", "s300", "s500", "e686_f0", "e686_f1", "e686_f2", "e686_f3", "e686_f4"],
          "loro": [f"loro_row{r}" for r in range(1, 6)],
          "loto": None,                                    # filled from the splits (town names)
          "rcv": [f"rcv_f{i}" for i in range(5)]}
SCALE_LEVELS = {"n93": ["n93"], "s300": ["s300"], "s500": ["s500"], "686cv": [f"e686_f{i}" for i in range(5)]}


def sname(n):
    return f"scene_{int(n):04d}"


# ----------------------------------------------------------------------------- scene sets
def closed_loop_scenes(manifest=None):
    """row-1 train scenes of the closed-loop evaluation: offsets 0 (design, 12), 3, 6, 9 (OOF, 35) of the sorted official
    train scenes at stride 12 (coverage2 selection rule)."""
    man = json.load(open(manifest or MANIFEST))
    names = sorted(man["train"])
    st = 12
    out = sorted({int(n.split("_")[-1]) for o in (0, 3, 6, 9) for n in names[o::st]})
    return out


def make_splits(exclude=None, sets=None):
    """label-scaling.md s8 splits with the closed-loop scenes removed from training and test. Returns
    (splits {name: (train, test)}, aliases {name: same-as name}, info). Splits whose training set equals an earlier one
    (s140 once the 47 scenes are removed) are aliases and not fitted."""
    exclude = set(closed_loop_scenes() if exclude is None else exclude)
    sp = AS.splits() if sets is None else sets
    out, alias, info = {}, {}, dict(excluded=sorted(exclude), removed={})
    seen = {}
    for n, (tr, te) in sp.items():
        tr2, te2 = [s for s in tr if s not in exclude], [s for s in te if s not in exclude]
        info["removed"][n] = dict(train=len(tr) - len(tr2), test=len(te) - len(te2))
        key = (tuple(tr2), tuple(te2))
        if key in seen:
            alias[n] = seen[key]
            continue
        seen[key] = n
        out[n] = (tr2, te2)
    return out, alias, info


def group_splits(sp):
    g = {k: [s for s in v if s in sp] for k, v in GROUPS.items() if v is not None}
    g["loto"] = sorted(s for s in sp if s.startswith("loto_"))
    return g


def pool_scenes(sp):
    return sorted({s for tr, te in sp.values() for s in list(tr) + list(te)})


# ----------------------------------------------------------------------------- cache
def _scene_files(s, dec_scenes):
    nm = sname(s)
    return (V2_DEC if s in dec_scenes else V2_FULL) / f"prm2_{nm}.npz", RXB / f"rxb_{nm}.npz"


def build_cache(scenes, dec_scenes, out=None, labels=None, v2_dec=None, v2_full=None, rxb=None):
    """memory-mapped cache of the pool rows (label cache rows of `scenes`, ordered by scene). Raises SystemExit(3) when a
    scene has no version-2 file or a label row has no version-2 row."""
    global V2_DEC, V2_FULL, RXB
    out, labels = Path(out or CACHE), Path(labels or LABELS)
    V2_DEC, V2_FULL, RXB = Path(v2_dec or V2_DEC), Path(v2_full or V2_FULL), Path(rxb or RXB)
    meta = json.load(open(labels / "meta.json"))
    feats, labs = meta["feats"], meta["labs"]
    nS = feats.index("frames_rem") + 1
    Ccols = [feats.index(c) for c in RA.AA_FEAT_C()]
    scene = np.load(labels / "scene.npy")
    arm = np.load(labels / "arm.npy")
    M = np.load(labels / "M.npy", mmap_mode="r")
    di_all, ci_all, ex_all = np.asarray(M[:, 0]), np.asarray(M[:, 3]), np.asarray(M[:, 5])
    rows = np.nonzero(np.isin(scene, list(scenes)))[0]
    rows = rows[np.argsort(scene[rows], kind="stable")]
    N = len(rows)
    out.mkdir(parents=True, exist_ok=True)
    Lm = np.load(labels / "L.npy", mmap_mode="r")
    Xm = np.load(labels / "X.npy", mmap_mode="r")
    mm = lambda n, shp, dt: np.lib.format.open_memmap(out / f"{n}.npy", "w+", dt, shp)  # noqa: E731
    nAB, nG, nZ = len(RB.F_BELIEF), len(PD.K) * len(PD.IN_K), len(ZCOLS)
    A = dict(S=mm("S", (N, nS), np.float32), C=mm("C", (N, len(Ccols)), np.float32), AB=mm("AB", (N, nAB), np.float32),
             G=mm("G", (N, nG), np.float32), Z=mm("Z", (N, nZ), np.int8), U=mm("U", (N,), np.float32),
             pm=mm("pm", (N, 3), np.int32))
    A["Z"][:] = -1
    has = np.zeros(N, bool)
    sc_p = scene[rows].astype(np.int32)
    arm_p = arm[rows].astype(np.int8)
    gid = np.unique(sc_p.astype(np.int64) * 10_000_000 + arm_p.astype(np.int64) * 100_000 + di_all[rows],
                    return_inverse=True)[1].ravel().astype(np.int32)
    np.save(out / "scene.npy", sc_p)
    np.save(out / "arm.npy", arm_p)
    np.save(out / "gid.npy", gid)
    np.save(out / "rows.npy", rows.astype(np.int64))
    A["U"][:] = np.asarray(Lm[rows, labs.index("dU")], np.float32)
    start = np.r_[0, np.nonzero(np.diff(sc_p))[0] + 1, N] if N else np.array([0])
    per, missing, bad_exec = {}, [], 0
    pi = PD.VARIANTS.index("pred")
    parr = PD.IN_K.index("p_arr")
    ti = [PC.TARGETS.index(t) for t in ZT]
    fi = {n: i for i, n in enumerate(RB.FEATS)}
    abcols = [fi[n] for n in RB.F_BELIEF]
    for a, b in zip(start[:-1], start[1:]):
        s = int(sc_p[a])
        pv2, prxb = _scene_files(s, dec_scenes)
        n = b - a
        rr = rows[a:b]
        A["S"][a:b] = np.asarray(Xm[rr][:, :nS], np.float32)
        A["C"][a:b] = np.asarray(Xm[rr][:, Ccols], np.float32)
        if not pv2.exists():
            missing.append(sname(s))
            per[s] = dict(labels=int(n), v2=0, ab=0, has=0, v2_file=False)
            continue
        z = np.load(pv2)
        if int(z["version"]) != PC.VERSION or [str(x) for x in z["targets"]] != PC.TARGETS or str(z["ch"]) != "R0":
            raise ValueError(f"{pv2}: not a version-{PC.VERSION} R0 target file")
        key = {(int(x), int(d), int(c)): i for i, (x, d, c) in enumerate(zip(arm_p[a:b], di_all[rr], ci_all[rr]))}
        zx, zy, zm = z["X"], z["Y"], z["meta"]
        hit = np.zeros(n, bool)
        for row, m in enumerate(zm):
            i = key.get((int(m[0]), int(m[1]), int(m[2])))
            if i is None:
                continue
            hit[i] = True
            x = zx[row, pi]
            A["G"][a + i] = np.nan_to_num(x.reshape(-1), nan=-1.0)
            A["pm"][a + i] = (m[5], m[6], m[7])
            for c, (t, k) in enumerate(ZCOLS):
                v = zy[row, k, ti[ZT.index(t)]]
                A["Z"][a + i, c] = -1 if np.isnan(v) else int(v)
            if int(m[7]) != int(ex_all[rr[i]]):
                bad_exec += 1
            if np.isnan(x[0, parr]):
                hit[i] = False
        ab_ok = np.zeros(n, bool)
        if "AB" in z.files:                                     # pair5_full extraction: AB stored per version-2 row
            ab = z["AB"]
            if len(ab) == len(zm):
                for row, m in enumerate(zm):
                    i = key.get((int(m[0]), int(m[1]), int(m[2])))
                    if i is not None:
                        A["AB"][a + i] = np.nan_to_num(ab[row], nan=-1.0, posinf=1e6, neginf=-1e6)
                        ab_ok[i] = True
        elif prxb.exists():                                     # December: stored rxb belief features
            zr = np.load(prxb)
            assert [str(x) for x in zr["feats"]] == RB.FEATS
            for row, m in zip(zr["F"], zr["meta"]):
                i = key.get((int(m[0]), int(m[1]), int(m[2])))
                if i is not None and not np.isnan(row[0]):
                    A["AB"][a + i] = np.nan_to_num(row[abcols], nan=-1.0, posinf=1e6, neginf=-1e6)
                    ab_ok[i] = True
        v2_hit = np.zeros(n, bool)
        for row, m in enumerate(zm):
            i = key.get((int(m[0]), int(m[1]), int(m[2])))
            if i is not None:
                v2_hit[i] = True
        has[a:b] = hit & ab_ok
        per[s] = dict(labels=int(n), v2=int(v2_hit.sum()), ab=int(ab_ok.sum()), has=int(has[a:b].sum()), v2_file=True)
    for v in A.values():
        v.flush()
    np.save(out / "has.npy", has)
    short = {sname(s): v for s, v in per.items() if v["v2_file"] and v["v2"] < v["labels"]}
    low = {sname(s): v for s, v in per.items() if v["v2_file"] and v["has"] < MIN_HAS * v["labels"]}
    rep = dict(n_rows=int(N), n_scenes=int(len(per)), n_has=int(has.sum()), missing_v2_files=missing,
               scenes_with_unjoined_label_rows=short, scenes_below_min_has=low, min_has=MIN_HAS, executed_flag_mismatch=int(bad_exec),
               rows_without_p_arr_or_ab=int(sum(v["v2"] - v["has"] for v in per.values())),
               S=feats[:nS], C=RA.AA_FEAT_C(), AB=list(RB.F_BELIEF),
               G=[f"{v}_k{k}" for k in PD.K for v in PD.IN_K], Z=[f"{t}@{PD.K[k]}" for t, k in ZCOLS],
               per_scene={sname(s): v for s, v in per.items()})
    ok = not missing and not short and bad_exec == 0 and not low and has.sum() >= MIN_HAS * max(N, 1)
    rep["complete"] = bool(ok)
    json.dump(rep, open(out / "meta.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != "per_scene"}, indent=1)[:3000], flush=True)
    if not ok:
        print("INCOMPLETE cache", flush=True)
        sys.exit(3)
    return rep


_D = {}


def data(cache=None):
    c = Path(cache or CACHE)
    if _D.get("_path") != str(c):
        _D.clear()
        rep = json.load(open(c / "meta.json"))
        if not rep.get("complete"):
            raise RuntimeError("cache incomplete")
        for k in ("S", "C", "AB", "G", "Z", "U", "pm", "scene", "arm", "gid", "has"):
            _D[k] = np.load(c / f"{k}.npy", mmap_mode="r")
        _D["_path"] = str(c)
        _D["meta"] = rep
    return _D


# ----------------------------------------------------------------------------- fit
SPLITS = {}


def split_seed(split):
    return zlib.crc32(split.encode()) & 0xFFFF


def rows_of(D, scenes):
    return np.nonzero(np.asarray(D["has"]) & np.isin(np.asarray(D["scene"]), list(scenes)))[0]


def xa(D, idx):
    return np.concatenate([np.asarray(D["S"][idx]), np.asarray(D["AB"][idx]), np.asarray(D["G"][idx])], 1)


def clf(y, Xtr, Xte):
    if len(np.unique(y)) < 2:
        return np.full(len(Xte), float(y.mean()) if len(y) else 0.0)
    return HistGradientBoostingClassifier(random_state=0, **P2.FIXED).fit(Xtr, y).predict_proba(Xte)[:, 1]


def job_a(args):
    split, c = args
    out = PRED / f"A__{split}__{c:02d}.npz"
    if out.exists():
        return split, f"A{c}", "exists"
    D = data()
    tr_s, te_s = SPLITS[split]
    tr, te = rows_of(D, tr_s), rows_of(D, te_s)
    Xtr, Xte = xa(D, tr), xa(D, te)
    y = np.asarray(D["Z"][:, c][tr]).astype(np.int8)
    ok = y >= 0
    p_te = clf(y[ok].astype(int), Xtr[ok], Xte)
    h = P2.halves(np.asarray(D["scene"][tr]), split_seed(split))
    p_tr = np.zeros(len(tr), np.float32)
    for a_, b_ in ((h, ~h), (~h, h)):
        f = a_ & ok
        p_tr[b_] = clf(y[f].astype(int), Xtr[f], Xtr[b_])
    PRED.mkdir(parents=True, exist_ok=True)
    tmp = PRED / f"A__{split}__{c:02d}.tmp{os.getpid()}.npz"
    np.savez(tmp, tr=tr.astype(np.int64), p_tr=p_tr, te=te.astype(np.int64), p_te=p_te.astype(np.float32))
    os.replace(tmp, out)
    return split, f"A{c}", "done"


def z_mats(split, n_tr_expected=None):
    """cross-fitted training z (n_tr, 24), test z (n_te, 24) of a split from its stage-A files, plus tr / te row indices."""
    tr = te = None
    ztr = zte = None
    for c in range(len(ZCOLS)):
        z = np.load(PRED / f"A__{split}__{c:02d}.npz")
        if tr is None:
            tr, te = z["tr"], z["te"]
            ztr = np.zeros((len(tr), len(ZCOLS)), np.float32)
            zte = np.zeros((len(te), len(ZCOLS)), np.float32)
        assert np.array_equal(tr, z["tr"]) and np.array_equal(te, z["te"]), (split, c)
        ztr[:, c], zte[:, c] = z["p_tr"], z["p_te"]
    return tr, te, ztr, zte


def job_b(args):
    split, arm = args
    out = PRED / f"B__{split}__{arm}.npz"
    if out.exists():
        return split, arm, "exists"
    D = data()
    parts = {**ARMS, **EXTRA_ARMS}[arm].split()
    tr_s, te_s = SPLITS[split]
    if "z" in parts:
        tr, te, ztr, zte = z_mats(split)
        assert np.array_equal(tr, rows_of(D, tr_s)) and np.array_equal(te, rows_of(D, te_s))
    else:
        tr, te, ztr, zte = rows_of(D, tr_s), rows_of(D, te_s), None, None
    A, B = [], []
    for p in parts:
        if p == "z":
            A.append(ztr), B.append(zte)
        else:
            A.append(np.asarray(D[p][tr])), B.append(np.asarray(D[p][te]))
    Xtr, Xte = np.concatenate(A, 1), np.concatenate(B, 1)
    U = np.asarray(D["U"], np.float64)
    gid = np.asarray(D["gid"])
    g = P2.reg(P2.FIXED).fit(Xtr, U[tr])
    s_te, s_tr = g.predict(Xte), g.predict(Xtr)
    thr = AA.fit_thr(s_tr, U[tr], gid[tr])
    PRED.mkdir(parents=True, exist_ok=True)
    tmp = PRED / f"B__{split}__{arm}.tmp{os.getpid()}.npz"
    np.savez(tmp, idx=te.astype(np.int64), score=s_te.astype(np.float64), thr=float(thr), n_train=len(tr),
             n_train_scenes=len(tr_s), n_features=Xtr.shape[1])
    os.replace(tmp, out)
    return split, arm, "done"


def run_fit(procs, groups, only=None, arms=None):
    sp, alias, _ = make_splits()
    SPLITS.update(sp)
    gs = group_splits(sp)
    names = [s for g in groups for s in gs[g] if only is None or s in only]
    arms = arms or list(ARMS)
    size = lambda s: len(sp[s][0])  # noqa: E731
    names.sort(key=lambda s: (groups.index(next(g for g in groups if s in gs[g])), size(s)))
    ja = [(s, c) for s in names for c in range(len(ZCOLS)) if not (PRED / f"A__{s}__{c:02d}.npz").exists()]
    jb0 = [(s, a) for s in names for a in arms if "z" not in {**ARMS, **EXTRA_ARMS}[a].split()]
    print(f"fit: splits {names}; stage A jobs to do {len(ja)}, B (no z) {len(jb0)}", flush=True)
    for phase, jobs, fn in (("A", ja, job_a), ("B0", [j for j in jb0 if not (PRED / f"B__{j[0]}__{j[1]}.npz").exists()],
                                           job_b)):
        with Pool(procs, maxtasksperchild=1) as pool:
            for r in pool.imap_unordered(fn, jobs):
                print("fit", phase, *r, flush=True)
    jbz = [(s, a) for s in names for a in arms if "z" in {**ARMS, **EXTRA_ARMS}[a].split()
           and not (PRED / f"B__{s}__{a}.npz").exists()]
    miss = [s for s, _ in jbz if any(not (PRED / f"A__{s}__{c:02d}.npz").exists() for c in range(len(ZCOLS)))]
    if miss:
        print("INCOMPLETE stage A:", sorted(set(miss)), flush=True)
        sys.exit(3)
    with Pool(procs, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(job_b, jbz):
            print("fit B", *r, flush=True)
    todo = [(s, a) for s in names for a in arms if not (PRED / f"B__{s}__{a}.npz").exists()]
    if todo:
        print("INCOMPLETE fit:", todo[:5], len(todo), flush=True)
        sys.exit(3)
    print("fit complete", flush=True)


# ----------------------------------------------------------------------------- offline
def assemble(split_names, arm):
    idx, sc, thr = [], [], []
    for n in split_names:
        z = np.load(PRED / f"B__{n}__{arm}.npz")
        idx.append(z["idx"])
        sc.append(z["score"])
        thr.append(np.full(len(z["idx"]), float(z["thr"])))
    idx = np.concatenate(idx)
    assert len(np.unique(idx)) == len(idx), "test sets overlap"
    o = np.argsort(idx)
    return idx[o], np.concatenate(sc)[o], np.concatenate(thr)[o]


def level_sums(D, idx, score, thr, uniq):
    """per-scene sums of the decision metrics at the training-fitted threshold (score - thr) and of the matched-rate
    curve (global top-q fraction of decisions by their raw best score, q in RA.QS)."""
    U = np.asarray(D["U"], np.float64)[idx]
    gid = np.asarray(D["gid"])[idx]
    scene = np.asarray(D["scene"])[idx]
    d = AS.dec_arrays(score - thr, U, gid, scene, 0.0)
    S = AS.scene_sums(d, uniq, {})
    d2 = AS.dec_arrays(score, U, gid, scene, -np.inf)
    qthr = {q: float(np.quantile(d2["top_score"], 1 - q)) for q in RA.QS}
    S2 = AS.scene_sums(d2, uniq, qthr)
    S.update({k: v for k, v in S2.items() if k.startswith("u_q")})
    return S


def boot_weights(n_scenes, nboot, seed=0):
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, n_scenes, n_scenes), minlength=n_scenes) for _ in range(nboot)]).astype(float)


def ci(est, bs):
    return [float(est), float(np.nanquantile(bs, 0.025)), float(np.nanquantile(bs, 0.975))]


def eval_group(D, groups, nboot, ref_rows=None, seed=0):
    """groups {label: {arm: [split names]}}; every (label, arm) must cover the SAME rows. Returns per-label/arm metrics,
    arm contrasts within each label and the sums for pairing with other groups."""
    sums, ref = {}, None
    for lab, arms in groups.items():
        for arm, names in arms.items():
            idx, score, thr = assemble(names, arm)
            if ref_rows is not None:
                keep = np.isin(idx, ref_rows)
                idx, score, thr = idx[keep], score[keep], thr[keep]
            if ref is None:
                ref = idx
            assert np.array_equal(idx, ref), (lab, arm)
            sums[(lab, arm)] = (idx, score, thr)
    scene = np.asarray(D["scene"])[ref]
    uniq = np.unique(scene)
    Wb = boot_weights(len(uniq), nboot, seed)
    S = {k: level_sums(D, *v, uniq) for k, v in sums.items()}
    est = {k: AS.metrics_from(s) for k, s in S.items()}
    bs = {k: AS.metrics_from(s, Wb) for k, s in S.items()}
    res = {}
    for (lab, arm), e in est.items():
        res.setdefault(lab, {})[arm] = {m: ci(e[m], bs[(lab, arm)][m]) for m in e}
    con = {}
    for lab in groups:
        for a, b in CONTRAST_ARMS:
            if (lab, a) in est and (lab, b) in est:
                con.setdefault(lab, {})[f"{a} - {b}"] = {m: ci(est[(lab, a)][m] - est[(lab, b)][m],
                                                               bs[(lab, a)][m] - bs[(lab, b)][m]) for m in est[(lab, a)]}
    return dict(n_scenes=int(len(uniq)), n_rows=int(len(ref)), levels=res, arm_contrasts=con), (est, bs, ref)


def cross_contrasts(est, bs, pairs, arms):
    """contrasts between levels of the SAME rows (e.g. size 300 - size 93), per arm."""
    out = {}
    for arm in arms:
        for a, b in pairs:
            if (a, arm) in est and (b, arm) in est:
                out.setdefault(arm, {})[f"{a} - {b}"] = {m: ci(est[(a, arm)][m] - est[(b, arm)][m],
                                                               bs[(a, arm)][m] - bs[(b, arm)][m]) for m in est[(a, arm)]}
    return out


def avail(names, arm):
    return all((PRED / f"B__{n}__{arm}.npz").exists() for n in names)


def run_offline(nboot, arms=None):
    sp, alias, info = make_splits()
    SPLITS.update(sp)
    D = data()
    arms = arms or list(ARMS)
    out = dict(design="predictive-receiver-model.md s9.5 / label-scaling.md s8, version-2 targets", arms=arms,
               aliases=alias, exclusion=info, splits={k: dict(n_train_scenes=len(v[0]), n_test_scenes=len(v[1]))
                                                      for k, v in sp.items()}, qs=list(RA.QS), nboot=nboot,
               n_pool_scenes=len(pool_scenes(sp)))
    # 8a: scaling curve on E (alias s140 = n93 after the exclusion, reported as such)
    levels = {k: v for k, v in SCALE_LEVELS.items() if all(n in sp for n in v)}
    ok = {k: v for k, v in levels.items() if all(avail(v, a) for a in arms)}
    out["scaling_levels_missing"] = sorted(set(levels) - set(ok))
    if ok:
        res, (est, bs, ref) = eval_group(D, {k: {a: v for a in arms} for k, v in ok.items()}, nboot)
        res = dict(res)
        res["size_contrasts"] = cross_contrasts(est, bs, [("s300", "n93"), ("s500", "s300"), ("686cv", "s500"),
                                                          ("686cv", "n93")], arms)
        res["train_scenes"] = {k: [len(sp[n][0]) for n in v] for k, v in ok.items()}
        out["scaling_E"] = res
        print("scaling", {l: {a: round(res["levels"][l][a]["U_per_dec"][0], 4) for a in arms} for l in res["levels"]},
              flush=True)
    # 8b: transfer vs random CV
    rcv = GROUPS["rcv"]
    out["transfer"] = {}
    if all(n in sp for n in rcv):
        gs = group_splits(sp)
        for kind, names in (("loro", gs["loro"]), ("loto", gs["loto"])):
            if not names or not all(avail(names, a) and avail(rcv, a) for a in arms):
                out["transfer"][kind] = "missing predictions"
                continue
            t = {}
            allrows = np.concatenate([np.load(PRED / f"B__{n}__{arms[0]}.npz")["idx"] for n in names])
            # held-out group vs the random-CV prediction of the same rows; pooled and per held-out group
            res, (e1, b1, ref1) = eval_group(D, {"held": {a: names for a in arms}}, nboot, ref_rows=allrows)
            res2, (e2, b2, ref2) = eval_group(D, {"rcv": {a: rcv for a in arms}}, nboot, ref_rows=allrows)
            assert np.array_equal(ref1, ref2)
            t["pooled"] = dict(held=res["levels"]["held"], rcv=res2["levels"]["rcv"], held_arm_contrasts=res["arm_contrasts"].get("held"),
                               rcv_arm_contrasts=res2["arm_contrasts"].get("rcv"),
                               gap={a: {m: ci(e1[("held", a)][m] - e2[("rcv", a)][m], b1[("held", a)][m] - b2[("rcv", a)][m])
                                        for m in e1[("held", a)]} for a in arms})
            for n in names:
                rows_n = np.load(PRED / f"B__{n}__{arms[0]}.npz")["idx"]
                r1, (f1, c1, _) = eval_group(D, {"held": {a: [n] for a in arms}}, nboot)
                r2, (f2, c2, _) = eval_group(D, {"rcv": {a: rcv for a in arms}}, nboot, ref_rows=rows_n)
                t[n] = dict(n_scenes=r1["n_scenes"], held=r1["levels"]["held"], rcv=r2["levels"]["rcv"],
                            held_arm_contrasts=r1["arm_contrasts"].get("held"),
                            gap={a: {m: ci(f1[("held", a)][m] - f2[("rcv", a)][m], c1[("held", a)][m] - c2[("rcv", a)][m])
                                     for m in f1[("held", a)]} for a in arms})
            out["transfer"][kind] = t
            print("transfer", kind, {a: round(t["pooled"]["gap"][a]["U_per_dec"][0], 4) for a in arms}, flush=True)
    RES.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(RES / "offline_scale.json", "w"), indent=1)
    print("wrote", RES / "offline_scale.json", flush=True)


# ----------------------------------------------------------------------------- scene lists, status
def extraction_scenes():
    """full-pool scenes whose version-2 files are needed: the 686 pool minus the 93 December scenes minus the 47
    closed-loop scenes."""
    sub, cell, dec, E = AS.scene_sets()
    excl = set(closed_loop_scenes())
    full = sorted(set(sub["686"]) - set(dec) - excl)
    return full, sorted(dec), sorted(excl)


def cmd_scenes(a):
    full, dec, excl = extraction_scenes()
    sp, alias, info = make_splits()
    sub, cell, _, E = AS.scene_sets()
    print(json.dumps(dict(pool=len(pool_scenes(sp)), december=len(dec), extract=len(full), closed_loop_excluded=len(excl),
                          excluded_in_subset140=len(set(excl) & set(sub["140"])), aliases=alias, removed=info["removed"],
                          splits={k: [len(v[0]), len(v[1])] for k, v in sp.items()},
                          groups=group_splits(sp)), indent=1))
    if a.tb:
        tb = json.load(open(ROOT / "runs/swarmwm/data_audit/timebase_trainval_full.json"))
        names = [sname(s) for s in full]
        if a.only_missing:
            names = [n for n in names if not (V2_FULL / f"prm2_{n}.npz").exists()]
        if a.chunk:
            names = names[a.chunk_i * a.chunk:(a.chunk_i + 1) * a.chunk]
        miss = [n for n in names if n not in tb]
        assert not miss, ("scenes missing from the full timebase", miss[:5])
        json.dump({n: tb[n] for n in names}, open(a.tb, "w"))
        print(f"timebase subset {a.tb}: {len(names)} scenes", flush=True)


def cmd_status(a):
    sp, alias, _ = make_splits()
    for g, names in group_splits(sp).items():
        for s in names:
            na = len(list(PRED.glob(f"A__{s}__*.npz"))) if PRED.exists() else 0
            nb = len([x for x in ARMS if (PRED / f"B__{s}__{x}.npz").exists()])
            print(f"{g:6s} {s:12s} train {len(sp[s][0]):4d} test {len(sp[s][1]):4d}  A {na}/{len(ZCOLS)}  B {nb}/{len(ARMS)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["scenes", "cache", "fit", "offline", "status"])
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--groups", default="scale,loro,loto,rcv")
    ap.add_argument("--only", default=None)
    ap.add_argument("--nboot", type=int, default=1000)
    ap.add_argument("--tb", default=None, help="scenes: write the timebase subset of the extraction list")
    ap.add_argument("--only_missing", action="store_true")
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--chunk_i", type=int, default=0)
    a = ap.parse_args()
    if a.stage == "scenes":
        cmd_scenes(a)
    elif a.stage == "status":
        cmd_status(a)
    elif a.stage == "cache":
        sp, _, _ = make_splits()
        _, dec, _ = extraction_scenes()
        build_cache(pool_scenes(sp), set(dec))
    elif a.stage == "fit":
        run_fit(a.procs, a.groups.split(","), set(a.only.split(",")) if a.only else None)
    else:
        run_offline(a.nboot)


if __name__ == "__main__":
    main()
