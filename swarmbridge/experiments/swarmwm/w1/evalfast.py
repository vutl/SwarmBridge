"""G-W2 fast evaluator: a re-implementation of the official UAV3D / nuScenes tracking evaluation (TrackingEval with
projects/ loaders, tracking_nips_2019, class 'car', center distance < 2 m) with per-(scene, UAV) accumulators, so
pooled AMOTA can be recomputed on scene-bootstrap resamples.

What is replicated (validated against the official code in official.py, see the G-W2 report):
  * GT: exported from the official loaders (official.py export), incl. their range filter and interpolation;
  * predictions: ego_dist < 150 m from the UAV0 bottom camera (filter_eval_boxes as modified by UAV3D), score
    replaced by the track's mean score (create_tracks), then the devkit's gap interpolation (interpolate_tracks,
    incl. its right_ratio convention) on sample timestamps;
  * per frame, py-motmetrics 1.1.3 MOTAccumulator.update: carry forward previous (GT, track) pairs if still within
    2 m, then Hungarian (scipy, NaN pairs replaced by 2 max + 1) on the rest; MATCH / SWITCH / MISS / FP events;
  * thresholds: TP (MATCH) scores pooled over all accumulators -> 40 recall levels 0.1..1 (compute_thresholds);
    per threshold MOTAR, MOTA (clipped), MOTP (sum D / (TP + IDS)), recall ((TP + IDS) / GT), IDS, FRAG
    (num_fragmentations_custom), FP, FN; AMOTA = mean MOTAR (unachieved -> 0), AMOTP = mean MOTP (-> 2 m); the
    traditional metrics are taken at the best-MOTA threshold (nanargmax).
Counts are additive over accumulators at a fixed score threshold, and an accumulator's counts change only at its own
track scores, so per accumulator we store the counts at each of its unique track scores (exact step function).
"""
import bisect
import collections
import pickle

import numpy as np
from scipy.optimize import linear_sum_assignment

NTHR, MIN_RECALL, DIST_TH = 40, 0.1, 2.0
# count vector: gt, match, switch, fp, miss, dsum, frag
CG, CM, CS, CF, CN, CD, CR = range(7)


def load_gt(p):
    return pickle.load(open(p, "rb"))["scenes"]


def prep_unit(frames, sc):
    """frames[f] = list of (tid:int, x, y, score, flag) with flag 0 = detected, 1 = coasting.
    Returns per frame (tids int array, xy (m, 2), avg score, flag (2 = evaluator interpolation)), as the evaluator sees them."""
    ts, cam = sc["timestamps"], sc["cam0"]
    kept = []
    for f, boxes in enumerate(frames):
        cx, cy = cam[f]
        kept.append([b for b in boxes if np.hypot(b[1] - cx, b[2] - cy) < 150])
    ssum, scnt = collections.defaultdict(float), collections.defaultdict(int)
    for boxes in kept:
        for b in boxes:
            ssum[b[0]] += b[3]
            scnt[b[0]] += 1
    avg = {k: ssum[k] / scnt[k] for k in ssum}
    # devkit interpolate_tracks (ids in first-appearance order, timestamps ascending)
    byid, tsid = collections.OrderedDict(), collections.defaultdict(list)
    for f, boxes in enumerate(kept):
        for b in boxes:
            byid.setdefault(b[0], []).append(b)
            tsid[b[0]].append(ts[f])
    extra = [[] for _ in kept]
    for f, t in enumerate(ts):
        for k, tr in byid.items():
            tl = tsid[k]
            if tl[0] <= t <= tl[-1] and t not in tl:
                ri = bisect.bisect(tl, t)
                li = ri - 1
                rr = float(tl[ri] - t) / (tl[ri] - tl[li])
                lb, rb = tr[li], tr[ri]
                extra[f].append((k, (1 - rr) * lb[1] + rr * rb[1], (1 - rr) * lb[2] + rr * rb[2], avg[k], 2))
    out = []
    for f in range(len(kept)):
        bx = kept[f] + extra[f]
        out.append((np.array([b[0] for b in bx], int), np.array([[b[1], b[2]] for b in bx], float).reshape(-1, 2),
                    np.array([avg[b[0]] for b in bx], float), np.array([b[4] for b in bx], int)))
    return out


class Unit:
    """One accumulator (scene, UAV) of one arm."""

    def __init__(self, pred, sc):
        self.frames = []
        gid = {}
        for f, (ids, xy) in enumerate(sc["gt"]):
            g = np.array([gid.setdefault(i, len(gid)) for i in ids], int)
            gxy = np.array(xy, float).reshape(-1, 2)
            p, pxy, ps, pf = pred[f]
            if len(g) and len(p):
                D = np.sqrt(((gxy[:, None, :] - pxy[None]) ** 2).sum(-1))
                D[D >= DIST_TH] = np.nan
            else:
                D = np.zeros((len(g), len(p)))
            self.frames.append((g, p, ps, pf, D))
        self.ngt_obj = len(gid)
        self.ntid = int(max([p.max() for _, p, _, _, _ in self.frames if len(p)], default=-1)) + 1
        self.gt_total = sum(len(fr[0]) for fr in self.frames)
        allsc = np.concatenate([fr[2] for fr in self.frames]) if self.frames else np.zeros(0)
        self.v = np.unique(allsc)

    def counts(self, thr=None, diag=False):
        """official accumulate_threshold for this accumulator; returns (count vector, TP scores, diag)."""
        prev = -np.ones(self.ngt_obj, int)
        seen = np.zeros(self.ngt_obj, bool)
        pend = np.zeros(self.ngt_obj, bool)
        c = np.zeros(7)
        tps = []
        dg = np.zeros((3, 3))                 # rows flag 0/1/2: n boxes, n matched (MATCH+SWITCH), sum D
        pos = -np.ones(max(self.ntid, 1), int)
        for g, p, ps, pf, D in self.frames:
            if thr is not None:
                keep = ps >= thr
                p, ps, pf, D = p[keep], ps[keep], pf[keep], D[:, keep]
            n, m = len(g), len(p)
            if n == 0 and m == 0:
                continue
            c[CG] += n
            omask = np.zeros(n, bool)
            hmask = np.zeros(m, bool)
            typ = np.zeros(n, int)            # 0 miss, 1 match, 2 switch
            hit_d = np.full(n, np.nan)
            hit_h = -np.ones(n, int)
            if n and m:
                # 1. carry forward previous correspondences (first finite row claims a column)
                pos[p] = np.arange(m)
                cand = prev[g]
                col = np.where(cand >= 0, pos[np.maximum(cand, 0)], -1)
                col[(cand >= 0) & (p[np.maximum(col, 0)] != cand)] = -1
                ok = col >= 0
                ok[ok] = np.isfinite(D[np.where(ok)[0], col[ok]])
                rows = np.where(ok)[0]
                if len(rows):
                    _, first = np.unique(col[rows], return_index=True)
                    rows = rows[np.sort(first)]
                    cols = col[rows]
                    omask[rows] = True
                    hmask[cols] = True
                    typ[rows] = 1
                    hit_d[rows] = D[rows, cols]
                    hit_h[rows] = cols
                pos[p] = -1
                # 2. Hungarian on the rest (scipy with NaN -> 2 max + 1, as motmetrics.lap.lsa_solve_scipy)
                Dm = D.copy()
                Dm[omask, :] = np.nan
                Dm[:, hmask] = np.nan
                fin = np.isfinite(Dm)
                if fin.any():
                    rr = np.where(fin.any(1))[0]
                    cc = np.where(fin.any(0))[0]
                    sub = Dm[np.ix_(rr, cc)]
                    inv = 2 * sub[np.isfinite(sub)].max() + 1
                    ri, ci = linear_sum_assignment(np.where(np.isfinite(sub), sub, inv))
                    for a, b in zip(ri, ci):
                        if not np.isfinite(sub[a, b]):
                            continue
                        i, j = rr[a], cc[b]
                        o = g[i]
                        h = p[j]
                        typ[i] = 2 if (prev[o] >= 0 and prev[o] != h) else 1
                        omask[i] = True
                        hmask[j] = True
                        hit_d[i] = sub[a, b]
                        hit_h[i] = j
                        prev[o] = h
                # carried-forward pairs keep their mapping
                r1 = np.where(typ == 1)[0]
                prev[g[r1]] = p[hit_h[r1]]
            hit = typ > 0
            c[CM] += (typ == 1).sum()
            c[CS] += (typ == 2).sum()
            c[CN] += (~hit).sum()
            c[CF] += m - hit.sum()
            c[CD] += np.nansum(hit_d[hit])
            gh, gm = g[hit], g[~hit]
            c[CR] += pend[gh].sum()
            pend[gh] = False
            seen[gh] = True
            pend[gm[seen[gm]]] = True
            if thr is None:
                tps.extend(ps[hit_h[typ == 1]].tolist())
            if diag:
                for fl in range(3):
                    dg[fl, 0] += (pf == fl).sum()
                hj = hit_h[hit]
                for fl in range(3):
                    sel = pf[hj] == fl
                    dg[fl, 1] += sel.sum()
                    dg[fl, 2] += hit_d[hit][sel].sum()
        return c, np.array(tps), dg

    def step_table(self):
        """counts at every unique track score (threshold = v_i, tracks with score >= v_i pass) + 'none pass'."""
        rows = [self.counts(t)[0] for t in self.v]
        none = np.zeros(7)
        none[CG], none[CN] = self.gt_total, self.gt_total
        rows.append(none)
        return np.array(rows)


def thresholds(scores, gt):
    if len(scores) == 0:
        return np.full(NTHR, np.nan)
    s = np.sort(scores)[::-1]
    rec = np.arange(1, len(s) + 1) / gt
    ri = np.linspace(MIN_RECALL, 1, NTHR).round(12)
    th = np.interp(ri, rec, s, right=0)
    th[ri > rec.max()] = np.nan
    return th[::-1]


def summarize(C, th):
    """C: (NTHR, 7) pooled counts at each threshold (rows for nan thresholds ignored)."""
    res = {k: np.full(NTHR, np.nan) for k in ("motar", "mota", "motp", "recall", "ids", "frag", "fp", "fn", "tp", "gt")}
    for k in range(NTHR):
        if np.isnan(th[k]):
            continue
        g, tp, sw, fp, fn, ds, fr = C[k]
        rec = tp / g
        den = rec * g
        res["motar"][k] = np.nan if den == 0 else max(0.0, 1 - ((fn + sw + fp) - (1 - rec) * g) / den)
        res["mota"][k] = max(0.0, 1 - (fn + sw + fp) / g)
        res["motp"][k] = np.nan if tp + sw == 0 else ds / (tp + sw)
        res["recall"][k] = (tp + sw) / g
        res["ids"][k], res["frag"][k], res["fp"][k], res["fn"][k], res["tp"][k], res["gt"][k] = sw, fr, fp, fn, tp, g
    out = {}
    mo = res["motar"].copy()
    out["amota"] = float(np.mean(np.where(np.isnan(mo), 0.0, mo)))
    mp = res["motp"].copy()
    out["amotp"] = float(np.mean(np.where(np.isnan(mp), 2.0, mp)))
    if np.all(np.isnan(res["mota"])):
        bi = None
    else:
        bi = int(np.nanargmax(res["mota"]))
        for k in ("mota", "motp", "recall", "ids", "frag", "fp", "fn", "tp", "gt"):
            out[k] = float(res[k][bi])
    out["best_thr_idx"] = bi
    return out, res


class ArmEval:
    """All accumulators of one arm: units[(scene, uav)] -> step table, TP scores, gt total, diagnostics."""

    def __init__(self):
        self.units = {}

    def add(self, key, frames, sc, diag=True):
        u = Unit(prep_unit(frames, sc), sc)
        c0, tps, dg = u.counts(None, diag=diag)
        self.units[key] = dict(v=u.v, tab=u.step_table(), tps=tps, gt=u.gt_total, c0=c0, diag=dg)

    def pooled(self, keys, weights=None):
        if weights is None:
            weights = np.ones(len(keys))
        sel = [(k, w) for k, w in zip(keys, weights) if w > 0]
        scores = np.concatenate([np.repeat(self.units[k]["tps"], int(w)) for k, w in sel])
        gt = sum(self.units[k]["gt"] * w for k, w in sel)
        th = thresholds(scores, gt)
        C = np.zeros((NTHR, 7))
        ok = ~np.isnan(th)
        for k, w in sel:
            u = self.units[k]
            idx = np.searchsorted(u["v"], th[ok], side="left")
            C[ok] += w * u["tab"][idx]
        return summarize(C, th)

    def diag(self, keys):
        d = sum(self.units[k]["diag"] for k in keys)
        names = ["detected", "coasting", "eval_interp"]
        return {names[i]: {"n": float(d[i, 0]), "tp_frac": float(d[i, 1] / d[i, 0]) if d[i, 0] else None,
                           "loc_err_m": float(d[i, 2] / d[i, 1]) if d[i, 1] else None} for i in range(3)}


def boot_pooled(arms, scenes, uavs, nboot=1000, seed=0, base=None):
    """scene bootstrap: resample scenes; every UAV of a drawn scene enters with the scene's multiplicity.
    Returns per arm the bootstrap distribution of AMOTA (and recall/IDS at best MOTA), and differences vs `base`."""
    rng = np.random.default_rng(seed)
    draws = {a: collections.defaultdict(list) for a in arms}
    for _ in range(nboot):
        cnt = np.bincount(rng.integers(0, len(scenes), len(scenes)), minlength=len(scenes))
        keys, w = [], []
        for s, c in zip(scenes, cnt):
            if c:
                for j in uavs:
                    keys.append((s, j))
                    w.append(c)
        for a, ev in arms.items():
            o, _ = ev.pooled(keys, w)
            for k in ("amota", "amotp", "recall", "ids", "frag", "mota", "motp"):
                draws[a][k].append(o.get(k, np.nan))
    return {a: {k: np.array(v) for k, v in d.items()} for a, d in draws.items()}
