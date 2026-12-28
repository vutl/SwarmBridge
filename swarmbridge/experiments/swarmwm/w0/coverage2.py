"""W0-Coverage v2 (review of 6abd9bb4): real message codec, association-based CI fusion, OOSM handling under random
delay, the 2x2 sender-content x receiver-memory factorial, PR-based evaluation (recall at matched precision, AP,
micro-F1) and censored (Kaplan-Meier) discovery / reacquisition curves. UAV3D val only.

Reuses the tracker, groups and OBJ-T machinery of coverage.py (Scene, scene_groups).

Codec (actual bit packing, decoded at the receiver; the receiver only ever sees decoded values):
  packet header : sender id 3 b, sender timestamp 16 b (ms mod 65.536 s; the receiver resolves the wrap with its own
                  clock), item count 8 b                                                      -> 27 b
  update item   : type 1 b, local track id 9 b (mod 512; live-id collisions are counted), position 2 x 15 b
                  (0.05 m over +-819.2 m around the shared map origin), velocity 2 x 9 b (0.1 m/s over +-25.6 m/s),
                  uncertainty 2 x 4 b (per-axis std, log2 grid from 0.05 m in half-octaves)   -> 66 b
  delete item   : type 1 b, track id 9 b                                                     -> 10 b
Content CV   : sender KF (p, v, std).  Content OBJT : (p, v) LS fit of the sender's OBJ-T prediction over the next 0-1 s,
               std = learned Laplace scale (sqrt(2) b) at the send time.
Receiver memory (own coasting/deleted tracks): CV (KF extrapolation) or OBJT (OBJ-T from the last detected snapshot).
Received tracks are extrapolated linearly from their decoded (p, v, timestamp) in every arm (the receiver has no
history of a teammate's track), kept up to 5 s after the last update.
Fusion: own estimates first; received estimates are associated to own ones by Hungarian assignment on Mahalanobis
distance with an added per-axis registration variance REG_VAR for inter-UAV bias (gate chi2_2 99% and <= 4 m), sender by
sender against the set fused so far (one sender's tracks are distinct objects), fused by covariance intersection;
unmatched received estimates are appended. ('nn' = v1 rule: nearest within 2.5 m.)
Delay: d0 / d1 / d2 frames fixed, or 'rd' = uniform random {0, 1, 2} frames per packet (out-of-order arrivals).
  OOSM-aware receiver keeps, per sender track, the update with the newest sender timestamp; 'naive' overwrites with
  whatever arrived last.
Scoring for PR curves: score = -log(var_x + var_y) of each estimate; per frame, estimates are matched greedily in
score order to the nearest unmatched GT car within 2 m (detection-AP convention).
Usage: python -I coverage2.py <det root> <timebase> <gt npz> <v1.0 root> <train npz> <objt .pt> <out json>
       [--max_scenes N] [--procs 3] [--arms ...]
"""
import argparse
import collections
import json
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import coverage as C  # noqa: E402

NF = C.NF
MEM_S = C.MEM_S
CHI2_99 = 9.21
REG_VAR = float(os.environ.get("COV2_REG", "0.5"))    # per-axis registration (inter-UAV bias) variance in the gate

# ---------------------------------------------------------------- codec
P_STEP, P_BITS = 0.05, 15
V_STEP, V_BITS = 0.1, 9
U_BITS, ID_BITS, TS_BITS = 4, 9, 16
HDR_BITS = 3 + TS_BITS + 8


class BitWriter:
    def __init__(self):
        self.bits = []

    def put(self, value, n):
        value = int(value)
        assert 0 <= value < (1 << n), (value, n)
        self.bits.extend((value >> k) & 1 for k in range(n - 1, -1, -1))

    def bytes(self):
        b = self.bits + [0] * (-len(self.bits) % 8)
        return bytes(int("".join(map(str, b[i:i + 8])), 2) for i in range(0, len(b), 8)), len(self.bits)


class BitReader:
    def __init__(self, data, nbits):
        self.b = "".join(f"{x:08b}" for x in data)[:nbits]
        self.i = 0

    def get(self, n):
        v = int(self.b[self.i:self.i + n], 2)
        self.i += n
        return v


def q_uniform(x, step, bits):
    half = 1 << (bits - 1)
    return int(np.clip(round(x / step), -half, half - 1)) + half


def dq_uniform(k, step, bits):
    return (k - (1 << (bits - 1))) * step


def q_std(s):
    return int(np.clip(round(2 * math.log2(max(s, 1e-6) / 0.05)), 0, (1 << U_BITS) - 1))


def dq_std(k):
    return 0.05 * 2 ** (k / 2)


def encode(sender, t_ms, items):
    """items: ('upd', tid, p, v, std) or ('del', tid). Returns (bytes, nbits)."""
    w = BitWriter()
    w.put(sender, 3)
    w.put(t_ms % (1 << TS_BITS), TS_BITS)
    w.put(len(items), 8)
    for it in items:
        if it[0] == "del":
            w.put(1, 1)
            w.put(it[1] % (1 << ID_BITS), ID_BITS)
        else:
            _, tid, p, v, std = it
            w.put(0, 1)
            w.put(tid % (1 << ID_BITS), ID_BITS)
            for x in p:
                w.put(q_uniform(x, P_STEP, P_BITS), P_BITS)
            for x in v:
                w.put(q_uniform(x, V_STEP, V_BITS), V_BITS)
            for x in std:
                w.put(q_std(x), U_BITS)
    return w.bytes()


def decode(data, nbits, rx_ms):
    r = BitReader(data, nbits)
    sender = r.get(3)
    ts = r.get(TS_BITS)
    t_ms = rx_ms - ((rx_ms - ts) % (1 << TS_BITS))          # newest time <= rx time with these low bits
    n = r.get(8)
    items = []
    for _ in range(n):
        if r.get(1) == 1:
            items.append(("del", r.get(ID_BITS)))
        else:
            tid = r.get(ID_BITS)
            p = np.array([dq_uniform(r.get(P_BITS), P_STEP, P_BITS) for _ in range(2)])
            v = np.array([dq_uniform(r.get(V_BITS), V_STEP, V_BITS) for _ in range(2)])
            std = np.array([dq_std(r.get(U_BITS)) for _ in range(2)])
            items.append(("upd", tid, p, v, std))
    return sender, t_ms / 1000.0, items


# ---------------------------------------------------------------- fusion
def fuse_sets(own, recv, mode):
    """own: list of (pos, var); recv: list of (pos, var[, sender]). Returns fused list of (pos, var).
    assoc: sender by sender (tracks of one sender are distinct objects), Hungarian assignment of that sender's tracks
    to the current fused set (own + earlier senders) on Mahalanobis distance; matched -> CI, unmatched -> appended."""
    est = list(own)
    if not recv:
        return est
    if mode == "nn":
        for r in recv:
            x, xv = r[0], r[1]
            if est:
                P_ = np.array([e[0] for e in est])
                d = np.linalg.norm(P_ - x, axis=1)
                k = int(np.argmin(d))
                if d[k] < C.FUSE_M:
                    est[k] = C.ci_fuse(est[k][0], est[k][1], x, xv)
                    continue
            est.append((x, xv))
        return est
    groups = collections.defaultdict(list)
    for n, r in enumerate(recv):
        groups[r[2] if len(r) > 2 else ("_", n)].append((r[0], r[1]))
    for g in groups.values():
        if not est:
            est = list(g)
            continue
        A = np.array([e[0] for e in est])
        Av = np.array([e[1] for e in est])
        R = np.array([r[0] for r in g])
        Rv = np.array([r[1] for r in g])
        d2 = ((A[:, None] - R[None]) ** 2 / (Av[:, None] + Rv[None] + 2 * REG_VAR)).sum(-1)
        eu = np.linalg.norm(A[:, None] - R[None], axis=2)
        cost = np.where((d2 < CHI2_99) & (eu <= 4.0), d2, 1e6)
        ri, ci = linear_sum_assignment(cost)
        used = set()
        for a, b in zip(ri, ci):
            if cost[a, b] < 1e6:
                est[a] = C.ci_fuse(est[a][0], est[a][1], g[b][0], g[b][1])
                used.add(b)
        est += [g[b] for b in range(len(g)) if b not in used]
    return est


# ---------------------------------------------------------------- arms
def parse(arm):
    """O-<mem>  |  S-<content>-<mem>-<policy>-<delay>[-loss30][-naive][-nn]"""
    p = arm.split("-")
    if p[0] == "O":
        return dict(share=False, mem=p[1])
    return dict(share=True, content=p[1], mem=p[2], thr=0.0 if p[3] == "full" else float(p[3][2:]),
                delay=p[4], loss=0.3 if "loss30" in p else 0.0, naive="naive" in p, fusion="nn" if "nn" in p else "assoc")


def own_set(S, i, f, mem):
    if mem == "KF":
        return S.own_estimates(i, f, "cv", False)
    return S.own_estimates(i, f, "cv" if mem == "CV" else "learned", True)


def run_arm(S, arm, seed):
    cfg = parse(arm)
    T = S.T
    out = {"frames": [], "bits": 0, "id_collisions": 0, "n_pkts": 0}
    sent = collections.defaultdict(dict)
    table = collections.defaultdict(dict)
    inflight = collections.defaultdict(list)
    for f in range(NF):
        if cfg["share"]:
            for j in range(5):
                live = S.live(j, f)
                ids = [tid % (1 << ID_BITS) for tid, sn in live.items() if sn["hits"] >= 2]
                out["id_collisions"] += len(ids) - len(set(ids))
                for i in range(5):
                    if i == j:
                        continue
                    st = sent[(j, i)]
                    items = []
                    for tid in list(st):
                        if tid not in live:
                            items.append(("del", tid))
                            del st[tid]
                    for tid, sn in live.items():
                        if sn["hits"] < 2:
                            continue
                        if cfg["content"] == "CV":
                            p, v = sn["m"][:2], sn["m"][2:4]
                            std = np.sqrt([sn["P"][0, 0], sn["P"][1, 1]])
                        else:
                            msg = S.objt_msg(j, tid, f)
                            if msg is None:
                                continue
                            p, v, var = msg
                            std = np.sqrt(var)
                        # what the receiver would decode
                        pq = np.array([dq_uniform(q_uniform(x, P_STEP, P_BITS), P_STEP, P_BITS) for x in p])
                        vq = np.array([dq_uniform(q_uniform(x, V_STEP, V_BITS), V_STEP, V_BITS) for x in v])
                        if cfg["thr"] > 0 and tid in st:
                            p0, v0, t0 = st[tid]
                            if np.linalg.norm(p0 + v0 * (T[f] - t0) - pq) <= cfg["thr"]:
                                continue
                        st[tid] = (pq, vq, T[f])
                        items.append(("upd", tid, p, v, std))
                    if not items:
                        continue
                    for k in range(0, len(items), 255):
                        data, nb = encode(j, int(round(T[f] * 1000)), items[k:k + 255])
                        out["bits"] += nb
                        out["n_pkts"] += 1
                        rng = np.random.default_rng((seed, f, j, i, k))
                        if rng.random() < cfg["loss"]:
                            continue
                        D = int(rng.integers(0, 3)) if cfg["delay"] == "rd" else int(cfg["delay"][1:])
                        if f + D < NF:
                            inflight[f + D].append((i, data, nb))
            for i, data, nb in inflight.pop(f, []):
                sender, t_s, items = decode(data, nb, int(round(T[f] * 1000)))
                tb = table[(i, sender)]
                for it in items:
                    if it[0] == "del":
                        tb.pop(it[1], None)
                    else:
                        _, tid, p, v, std = it
                        if not cfg["naive"] and tid in tb and tb[tid][3] > t_s:
                            continue                           # OOSM-aware: keep the newest sender time
                        tb[tid] = (p, v, std ** 2, t_s)
        for i in range(5):
            own = own_set(S, i, f, cfg["mem"])
            recv = []
            if cfg["share"]:
                for j in range(5):
                    if j == i:
                        continue
                    tb = table[(i, j)]
                    for tid in list(tb):
                        p, v, var, t0 = tb[tid]
                        dt = T[f] - t0
                        if dt > MEM_S:
                            del tb[tid]
                            continue
                        recv.append((p + v * dt, var + (1.5 ** 2) * dt ** 4 / 4 + (0.5 * dt) ** 2, j))
            est = fuse_sets(own, recv, cfg.get("fusion", "assoc"))
            out["frames"].append((i, f, est))
    return out


# ---------------------------------------------------------------- evaluation
def greedy_eval(est, xy):
    """greedy score-order matching (2 m). Returns per-estimate (score, matched gt index or -1, err)."""
    if not est:
        return []
    E = np.array([e[0] for e in est])
    sc = np.array([-math.log(max(e[1][0] + e[1][1], 1e-6)) for e in est])
    order = np.argsort(-sc)
    free = np.ones(len(xy), bool)
    res = []
    D = np.linalg.norm(E[:, None] - xy[None], axis=2) if len(xy) else np.zeros((len(E), 0))
    for k in order:
        if len(xy):
            d = np.where(free, D[k], np.inf)
            g = int(np.argmin(d))
            if d[g] <= 2.0:
                free[g] = False
                res.append((sc[k], g, d[g]))
                continue
        res.append((sc[k], -1, np.nan))
    return res


def scene_job(args):
    (name, T, dets, gt_f, bad_ids, arms, model_path, train_norm, si) = args
    import torch
    torch.set_num_threads(1)
    net = C.W.make("objt", len(train_norm[0]))
    net.load_state_dict(torch.load(model_path, map_location="cpu"))
    net.eval()
    S = C.Scene(name, T, dets, gt_f, net, train_norm, 1.5, 0.8)
    groups, first_det = C.scene_groups(S, gt_f, bad_ids)
    gidx = {}
    for f in range(NF):
        ids, xy = gt_f[f]
        keep = np.array([g not in bad_ids for g in ids], bool)
        gidx[f] = (ids[keep], xy[keep])
    # G3 entry frames per (i, gid): first frame classified G3 after having been G1/G2
    res = {}
    for arm in arms:
        o = run_arm(S, arm, si)
        recs = []                                       # (score, tp, group, err)
        n_gt = collections.Counter()
        known = collections.defaultdict(list)
        g3_entry = {}
        for (i, f, est) in o["frames"]:
            ids, xy = gidx[f]
            grp = groups[(i, f)]
            for gg in grp:
                n_gt[int(gg)] += 1
            for (sc, g, err) in greedy_eval(est, xy):
                if g >= 0:
                    recs.append((sc, 1, int(grp[g]), err))
                    known[(i, int(ids[g]))].append(f)
                else:
                    recs.append((sc, 0, 0, np.nan))
            for k, gid in enumerate(ids):
                if grp[k] == 3 and (i, int(gid)) not in g3_entry:
                    g3_entry[(i, int(gid))] = f
        # discovery events (teammate detected before receiver) and reacquisition events (entry into G3)
        disc, reacq = [], []
        for i in range(5):
            for gid in set().union(*[first_det[j].keys() for j in range(5) if j != i]):
                if gid in bad_ids:
                    continue
                ft = min(first_det[j][gid] for j in range(5) if j != i and gid in first_det[j])
                if ft >= first_det[i].get(gid, NF):
                    continue
                fk = [x for x in known.get((i, gid), []) if x >= ft]
                disc.append((T[min(fk)] - T[ft], 1) if fk else (T[NF - 1] - T[ft], 0))
        for (i, gid), f3 in g3_entry.items():
            fk = [x for x in known.get((i, gid), []) if x >= f3]
            reacq.append((T[min(fk)] - T[f3], 1) if fk else (T[NF - 1] - T[f3], 0))
        res[arm] = dict(recs=np.array(recs, float).reshape(-1, 4), n_gt=dict(n_gt), bits=o["bits"], n_pkts=o["n_pkts"],
                        id_collisions=o["id_collisions"], disc=np.array(disc, float).reshape(-1, 2),
                        reacq=np.array(reacq, float).reshape(-1, 2), rx_time=5 * (T[NF - 1] - T[0]), frames=5 * NF)
        if o.get("log") is not None:
            res[arm]["log"] = o["log"]
    return si, res


def km(events, grid):
    """Kaplan-Meier: P(event by t) for t in grid. events (n, 2): time, observed flag."""
    if not len(events):
        return [None] * len(grid)
    t, e = events[:, 0], events[:, 1]
    times = np.unique(t[e == 1])
    S, surv = 1.0, []
    for u in times:
        at_risk = (t >= u).sum()
        d = ((t == u) & (e == 1)).sum()
        S *= 1 - d / at_risk
        surv.append((u, S))
    out = []
    for g in grid:
        s = 1.0
        for u, v in surv:
            if u <= g:
                s = v
        out.append(1 - s)
    return out


def pr_summary(recs, n_gt, p_target):
    """recs pooled (score, tp, group, err). Returns AP, micro P/R/F1 at full set, max F1, recall per group at the
    first threshold where precision >= p_target (scanning from the full set towards higher scores)."""
    n_all = sum(v for k, v in n_gt.items() if k != 5) + n_gt.get(5, 0)
    order = np.argsort(-recs[:, 0])
    tp = recs[order, 1]
    ctp = np.cumsum(tp)
    prec = ctp / np.arange(1, len(tp) + 1)
    rec = ctp / max(n_all, 1)
    ap = float(np.sum(np.diff(np.r_[0, rec]) * np.maximum.accumulate(prec[::-1])[::-1]))
    P, R = float(prec[-1]), float(rec[-1])
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    ok = np.where(prec >= p_target)[0]
    cut = ok.max() + 1 if len(ok) else 0
    sel = order[:cut]
    by_g = {}
    for g in (1, 2, 3, 4):
        n = n_gt.get(g, 0)
        by_g[f"G{g}"] = float(((recs[sel, 1] == 1) & (recs[sel, 2] == g)).sum() / max(n, 1))
    full_g = {f"G{g}": float(((recs[:, 1] == 1) & (recs[:, 2] == g)).sum() / max(n_gt.get(g, 0), 1)) for g in (1, 2, 3, 4)}
    loc = float(np.nanmean(recs[recs[:, 1] == 1, 3])) if (recs[:, 1] == 1).any() else None
    return dict(AP=ap, precision=P, recall=R, F1=2 * P * R / max(P + R, 1e-9), maxF1=float(f1.max()),
                recall_full_by_group=full_g, recall_at_p_by_group=by_g, recall_at_p=float(rec[cut - 1]) if cut else 0.0,
                p_target=p_target, loc_err=loc, n_est=int(len(recs)))


def default_arms():
    arms = ["O-KF", "O-CV", "O-OBJT"]
    for pol in ("full", "et1", "et3"):
        for d in ("d0", "d1", "d2"):
            for c in ("CV", "OBJT"):
                for m in ("CV", "OBJT"):
                    arms.append(f"S-{c}-{m}-{pol}-{d}")
    arms += ["S-OBJT-OBJT-full-rd", "S-OBJT-OBJT-full-rd-naive", "S-OBJT-OBJT-full-d1-nn",
             "S-OBJT-OBJT-full-d1-loss30", "S-OBJT-OBJT-et1-d1-loss30", "S-CV-CV-full-d1-nn"]
    return arms


DEFAULT_ARMS = default_arms
EXTRA_CONTRASTS = []          # set by importing modules (e.g. iswm.py)
POST_HOOK = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("det_root"); ap.add_argument("timebase"); ap.add_argument("gt_npz"); ap.add_argument("v1root")
    ap.add_argument("train_npz"); ap.add_argument("model"); ap.add_argument("out")
    ap.add_argument("--max_scenes", type=int, default=0); ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--arms", nargs="+", default=None)
    ap.add_argument("--nboot", type=int, default=150)
    ap.add_argument("--dump", default=None, help="pickle.gz of per-scene results (outside git)")
    ap.add_argument("--load", default=None, help="reuse a --dump instead of simulating")
    a = ap.parse_args()
    arms = a.arms or DEFAULT_ARMS()
    tb = json.load(open(a.timebase))
    scenes = {s["token"]: s for s in json.load(open(f"{a.v1root}/v1.0-trainval/scene.json"))}
    samples = {s["token"]: s for s in json.load(open(f"{a.v1root}/v1.0-trainval/sample.json"))}
    tok2sf = {}
    for sc in scenes.values():
        if sc["name"] not in tb:
            continue
        t, k = sc["first_sample_token"], 0
        while t:
            tok2sf[t] = (sc["name"], k)
            t, k = samples[t]["next"], k + 1
    g = np.load(a.gt_npz)["a"]
    gt = collections.defaultdict(dict)
    for sid in np.unique(g[:, 0]):
        gs = g[g[:, 0] == sid]
        name = f"scene_{int(sid):04d}"
        for f in range(NF):
            m = gs[:, 2] == f
            gt[name][f] = (gs[m, 1].astype(int), gs[m, 3:5])
    gtpos = collections.defaultdict(dict)
    for row in g:
        gtpos[(f"scene_{int(row[0]):04d}", int(row[1]))][int(row[2])] = row[3:5]
    bad = collections.defaultdict(set)
    for (name, inst), fr in gtpos.items():
        if name not in tb:
            continue
        T = tb[name]
        for f in fr:
            if f + 1 in fr and np.linalg.norm(fr[f + 1] - fr[f]) / (T[f + 1] - T[f]) > 30.0:
                bad[name].add(inst)
                break
    import objt_norm
    norm = objt_norm.load(a.model, a.train_npz)      # statistics stored with the model (28/12)
    names = [n for n in sorted(gt) if n in tb]
    st_ = int(os.environ.get("COV2_SCENE_STRIDE", "1"))
    if os.environ.get("COV2_SCENE_OFFSETS"):            # union of several offsets (e.g. "3,6,9"), sorted by name
        names = sorted(set().union(*[names[int(o)::st_] for o in os.environ["COV2_SCENE_OFFSETS"].split(",")]))
    else:
        names = names[int(os.environ.get("COV2_SCENE_OFFSET", "0"))::st_]   # stride spreads scenes over towns; offset picks a disjoint subset
    if a.max_scenes:
        names = names[:a.max_scenes]
    D = [C.load_dets(a.det_root, j, 0.3, tok2sf) for j in range(5)]
    jobs = [(n, tb[n], [D[j][n] for j in range(5)], gt[n], bad[n], arms, a.model, norm, si) for si, n in enumerate(names)]
    if os.environ.get("COV2_SCENE_KEEP"):               # run only these scenes, keeping their seed si = position in names
        keep_ = set(os.environ["COV2_SCENE_KEEP"].split(","))
        jobs = [j for j in jobs if j[0] in keep_]
        names = [n for n in names if n in keep_]
    del D
    t0 = time.time()
    per = {}
    if a.load:
        import gzip, pickle
        for path in a.load.split(","):                  # several dumps of the same scenes: later ones override arms
            part = pickle.load(gzip.open(path, "rb"))
            if per and set(part) != set(per):
                raise ValueError(f"{path}: scene set differs from earlier dumps")
            for si_, r_ in part.items():
                per.setdefault(si_, {}).update(r_)
        arms = [x for x in arms if x in per[next(iter(per))]]
        jobs = []
    if jobs:
        with Pool(a.procs) as pool:
            for si, r in pool.imap_unordered(scene_job, jobs):
                per[si] = r
                print(f"scene {len(per)}/{len(names)} {time.time() - t0:.0f}s", flush=True)
    if os.environ.get("COV2_LOG_OUT"):                  # candidate feature logs (iswm ISWM_LOG_FRAC) -> npz, not json
        la, lr = [], []
        for s_ in sorted(per):
            for k_, arm_ in enumerate(arms):
                L_ = per[s_].get(arm_, {}).pop("log", None)
                if L_:
                    lr.append(np.asarray(L_, np.float32))
                    la.append(np.full(len(L_), k_, np.int16))
        if lr:
            np.savez_compressed(os.environ["COV2_LOG_OUT"], rows=np.concatenate(lr), arm=np.concatenate(la),
                                arms=np.array(arms))
            print(f"log rows {sum(len(x) for x in lr)} -> {os.environ['COV2_LOG_OUT']}", flush=True)
    if a.dump:
        import gzip, pickle
        pickle.dump(per, gzip.open(a.dump, "wb"))
    order = sorted(per)
    # matched precision target: precision of the own-view OBJ-T memory arm at its full estimate set
    def pooled(arm, idx):
        recs = np.concatenate([per[s][arm]["recs"] for s in idx])
        n_gt = collections.Counter()
        for s in idx:
            n_gt.update(per[s][arm]["n_gt"])
        return recs, n_gt
    ref = "O-OBJT" if "O-OBJT" in arms else arms[0]
    r_ref, n_ref = pooled(ref, order)
    p_target = float(r_ref[:, 1].mean())
    grid = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0]
    res = {"scenes": len(names), "p_target": p_target, "p_target_from": ref, "km_grid_s": grid, "arms": {}}
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, len(order), len(order)) for _ in range(max(a.nboot, 1))]
    summ_cache = {}
    for arm in arms:
        recs, n_gt = pooled(arm, order)
        s = pr_summary(recs, n_gt, p_target)
        bits = sum(per[x][arm]["bits"] for x in order)
        rx_time = sum(per[x][arm]["rx_time"] for x in order)
        frames = sum(per[x][arm]["frames"] for x in order)
        disc = np.concatenate([per[x][arm]["disc"] for x in order])
        reacq = np.concatenate([per[x][arm]["reacq"] for x in order])
        s.update(kbit_per_rx_s=bits / rx_time / 1000.0, bits_per_rx_frame=bits / frames,
                 id_collisions=int(sum(per[x][arm]["id_collisions"] for x in order)),
                 discovery_km=km(disc, grid), discovery_n=int(len(disc)), discovery_censored_frac=float((disc[:, 1] == 0).mean()) if len(disc) else None,
                 reacq_km=km(reacq, grid), reacq_n=int(len(reacq)), reacq_censored_frac=float((reacq[:, 1] == 0).mean()) if len(reacq) else None)
        res["arms"][arm] = s
        summ_cache[arm] = s
        print(f"{arm:30s} kbit/s {s['kbit_per_rx_s']:5.1f} AP {s['AP']:.3f} P {s['precision']:.3f} R {s['recall']:.3f} F1 {s['F1']:.3f} | "
              f"R@P G2-4 " + " ".join(f"{s['recall_at_p_by_group'][g]:.3f}" for g in ('G2', 'G3', 'G4')) +
              f" | full G2-4 " + " ".join(f"{s['recall_full_by_group'][g]:.3f}" for g in ('G2', 'G3', 'G4')) +
              f" | disc@1s {s['discovery_km'][2]} reacq@1s {s['reacq_km'][2]}", flush=True)
    # scene-bootstrap CIs for key contrasts: AP, F1, G4/G3 recall at matched precision
    stat_memo = {}

    def stat(arm, idx):
        key = (arm, tuple(idx))
        if key in stat_memo:
            return stat_memo[key]
        stat_memo[key] = _stat(arm, idx)
        return stat_memo[key]

    def _stat(arm, idx):
        recs, n_gt = pooled(arm, idx)
        s = pr_summary(recs, n_gt, p_target)
        return np.array([s["AP"], s["F1"], s["recall_at_p_by_group"]["G3"], s["recall_at_p_by_group"]["G4"]])
    contrasts = [("O-OBJT", "O-CV"), ("O-CV", "O-KF")]
    for pol in ("full", "et1", "et3"):
        for d in ("d0", "d1", "d2"):
            b = f"S-CV-CV-{pol}-{d}"
            contrasts += [(f"S-OBJT-CV-{pol}-{d}", b), (f"S-CV-OBJT-{pol}-{d}", b), (f"S-OBJT-OBJT-{pol}-{d}", b),
                          (f"S-OBJT-OBJT-{pol}-{d}", "O-OBJT")]
    contrasts += EXTRA_CONTRASTS
    contrasts += [("S-OBJT-OBJT-full-rd", "S-OBJT-OBJT-full-rd-naive"), ("S-OBJT-OBJT-full-d1", "S-OBJT-OBJT-full-d1-nn"),
                  ("S-OBJT-OBJT-et1-d1", "S-OBJT-OBJT-full-d1"), ("S-OBJT-OBJT-et3-d1", "S-OBJT-OBJT-full-d1")]
    res["contrasts"] = {}
    for a1, a2 in contrasts:
        if a1 not in arms or a2 not in arms:
            continue
        est = stat(a1, order) - stat(a2, order)
        bs = np.array([stat(a1, [order[k] for k in b]) - stat(a2, [order[k] for k in b]) for b in boots])
        res["contrasts"][f"{a1} - {a2}"] = {k: [float(est[n]), float(np.quantile(bs[:, n], .025)), float(np.quantile(bs[:, n], .975))]
                                           for n, k in enumerate(("AP", "F1", "G3_at_p", "G4_at_p"))}
    # interaction (factorial) on G3/G4 recall at matched precision and AP
    res["factorial"] = {}
    res["factorial_boot"] = {}
    for pol in ("full", "et1", "et3"):
        for d in ("d0", "d1", "d2"):
            k = {c + m: summ_cache.get(f"S-{c}-{m}-{pol}-{d}") for c in ("CV", "OBJT") for m in ("CV", "OBJT")}
            if any(v is None for v in k.values()):
                continue
            # direct scene bootstrap of main effects and interaction (AP, F1, G3@p, G4@p)
            nm = {c + m: f"S-{c}-{m}-{pol}-{d}" for c in ("CV", "OBJT") for m in ("CV", "OBJT")}

            def eff(idx):
                v = {c: stat(nm[c], idx) for c in nm}
                return np.array([0.5 * (v["OBJTCV"] - v["CVCV"] + v["OBJTOBJT"] - v["CVOBJT"]),
                                 0.5 * (v["CVOBJT"] - v["CVCV"] + v["OBJTOBJT"] - v["OBJTCV"]),
                                 v["OBJTOBJT"] - v["OBJTCV"] - v["CVOBJT"] + v["CVCV"]])
            e0 = eff(order)
            eb = np.array([eff([order[q] for q in b]) for b in boots])
            res["factorial_boot"][f"{pol}-{d}"] = {
                term: {met: [float(e0[ti, mi]), float(np.quantile(eb[:, ti, mi], .025)), float(np.quantile(eb[:, ti, mi], .975))]
                       for mi, met in enumerate(("AP", "F1", "G3_at_p", "G4_at_p"))}
                for ti, term in enumerate(("sender", "receiver", "interaction"))}
            def g(s, key):
                return s["AP"] if key == "AP" else s["recall_at_p_by_group"][key]
            res["factorial"][f"{pol}-{d}"] = {
                key: {"sender": 0.5 * (g(k["OBJTCV"], key) - g(k["CVCV"], key) + g(k["OBJTOBJT"], key) - g(k["CVOBJT"], key)),
                      "receiver": 0.5 * (g(k["CVOBJT"], key) - g(k["CVCV"], key) + g(k["OBJTOBJT"], key) - g(k["OBJTCV"], key)),
                      "interaction": g(k["OBJTOBJT"], key) - g(k["OBJTCV"], key) - g(k["CVOBJT"], key) + g(k["CVCV"], key),
                      "kbit_s": {c: k[c]["kbit_per_rx_s"] for c in k}}
                for key in ("AP", "G2", "G3", "G4")}
    if POST_HOOK is not None:
        POST_HOOK(res=res, arms=arms, order=order, boots=boots, stat=stat, summ=summ_cache)
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    print("done", flush=True)


if __name__ == "__main__":
    main()
