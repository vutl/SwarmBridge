"""Sender-side receiver-state belief for A5 (workplan-2026-12-16 s2b, workplan-2026-12-21 s3; design in
reports/phases/2026-12-15_cisdm/receiver-belief.md).

The A5 scheduler for receiver r scores candidate messages (sender s, track tid). The S features are sender-local; the C
features read r's table and fused set (privileged at a sender). This module computes what a sender can know about r's
state causally, factored as declared:

  held      (L + H) packets to r that s sent (ACKed or not) or overheard from other senders on the broadcast medium,
            and P(r holds a valid copy of this object) from them;
  validity  (V)     expected age / std / validity of the freshest copy r holds;
  in-flight (I)     expected copies still in flight and time to the next arrival;
  channel   (CH)    s's observed delay statistics to r (ACK timing) and its unACKed share;
  geometry  (GEO)   a self-view prior: horizontal distance of the object to r's UAV (broadcast pose, declared shared
                    state; from the v1.0 calibrated_sensor of CAMERA_BOTTOM_id_r), r's altitude, distance s-r.
  feedback  (FB)    a delayed digest of r's fused set, broadcast by r every T_fb frames with delay D_FB, positions
                    quantised; C-like features are computed against the digest. Digest bits are charged to the rate.

Channel model of the harness (planning2.delay_actual): every packet arrives, after 0, 1 or 2 frames (uniform); the
sender learns its own packet's arrival from an ACK one frame after arrival (a5data.ledger_feats). Overhearing: a packet
from sender o to r is heard by s after delay_actual(seed, sent_f, o, s) frames (same model as delivery, declared).
The due frame of another sender's packet AT r is privileged and never read here.

Offline (feature-only) mode: `python -I rxbelief.py feats <coverage2 args>` recomputes the belief features for every
non-SKIP candidate of the existing PAIR5 decisions (4 source arms, 93 train scenes) from the logged action jsons and the
scene state, with no rollouts. Output: RXB_OUT/rxb_<scene>.npz (outside git).
`python -I rxbelief.py poses` builds the per-frame UAV positions (metadata only) once.
"""
import gzip
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

NO_ACK = 6.0
MEM_S = None          # set lazily from coverage2 (avoids importing the heavy stack in tests)
V1 = os.environ.get("RXB_V1", "/home/uservutl/data/uav3d/v1.0/v1.0-trainval")
WORK = Path(os.environ.get("RXB_WORK", "/home/uservutl/work/swarmwm/rxb"))
POSES = WORK / "uav_xyz.json"
OUT = Path(os.environ.get("RXB_OUT", str(WORK / "feats")))
PAIR = os.environ.get("A5_OUT", "/home/uservutl/work/swarmwm/a5/pair5")
SRC = os.environ.get("A5_SRC", "/mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/a5/actions")
ARMS = ["greedy-objt-L0-Rc0.1-Osn7", "q3u-T9.21-Rc0.1", "rand-P0.3-Rc0.1", "a5-mlp_SC-T0.17633-Rc0.1"]
D_FB = int(os.environ.get("RXB_D_FB", "1"))         # feedback digest delay (frames), declared
FB_GRID = [(1, "coarse"), (2, "coarse"), (4, "coarse"), (1, "fine"), (2, "fine"), (4, "fine")]
FB_Q = {"coarse": (1.0, 28), "fine": (0.25, 36)}    # position grid (m), bits per estimate (pos 2x10|2x12 + u + var)
FB_HEADER = 32

F_L = ["ov_n2", "ov_n4", "ov_age", "ov_d", "ov_ld2"]
F_H = ["ab_pv", "ab_pv_own"]
F_V = ["ab_age", "ab_std", "ab_u"]
F_I = ["ab_infl", "ab_eta"]
F_CH = ["ch_dmean", "ch_unack"]
F_GEO = ["geo_dr", "geo_dz", "geo_dsr"]
F_FB1 = ["ld2", "eu", "u", "sc", "own", "n2", "n4", "age"]
F_FB = [f"fb{t}{b[0]}_{n}" for t, b in FB_GRID for n in F_FB1]
F_BELIEF = F_L + F_H + F_V + F_I + F_CH + F_GEO
FEATS = F_BELIEF + F_FB
FACTORS = {"held": F_L + F_H, "validity": F_V, "inflight": F_I, "channel": F_CH, "geometry": F_GEO}


def growth(dt):
    return 1.5 ** 2 * dt ** 4 / 4 + (0.5 * dt) ** 2


def delay(seed, frame, sender, receiver):
    """= planning2.delay_actual (kept local so that the tests do not import the simulator)."""
    return int(np.random.default_rng((seed, frame, sender, receiver, 913)).integers(0, 3))


# ----------------------------------------------------------------------------- known packets (causal)
def known_packets(sent_log, s, f, seed):
    """packets to r known to sender s at decision frame f. sent_log: [(sent_f, sender, tid, due, ts)] of sends to r
    executed before f. Returns [(sent_f, sender, tid, ts, own, p_arr, d_min, revealed_delay)]:
      own packet, ACKed (due + 1 <= f): p_arr = 1;
      own packet, not ACKed: due >= f, so it arrives at f iff delay == f - sent_f: p_arr = 1 / (3 - d_min);
      overheard packet (heard if sent_f + delay(seed, sent_f, sender, s) <= f): its delay to r is unknown,
        p_arr = P(delay <= f - sent_f) = min(1, (f - sent_f + 1) / 3).  `due` of other senders is never read."""
    out = []
    for x in sent_log:
        sf, snd, tid, due, ts = int(x[0]), int(x[1]), int(x[2]), x[3], x[4]
        if sf >= f:
            continue
        dm = f - sf
        if snd == s:
            if due + 1 <= f:
                out.append((sf, snd, tid, ts, True, 1.0, dm, float(due - sf)))   # ACK reveals the delay
            else:
                out.append((sf, snd, tid, ts, True, 1.0 / (3 - dm) if 0 <= dm <= 2 else 0.0, dm, np.nan))
        elif sf + delay(seed, sf, snd, s) <= f:
            out.append((sf, snd, tid, ts, False, min(1.0, (dm + 1) / 3.0), dm, np.nan))
    return out


def belief_feats(key, p, v, var, f, T, known, content, pose, validity, mem_s):
    """belief features (F_BELIEF order) of candidate key = (s, tid) with message state (p, v, var) at frame f.
    known = known_packets(...); content[(sender, tid, sent_f)] = (p, v, var, ts) of that packet (the sender knows
    the content of its own and of overheard packets); pose = (xyz[r], xyz[s]) or None; validity = planning3.validity."""
    s, tid = key
    t = float(T[f])
    rows = []
    for sf, snd, tj, ts, own, pa, dm, _ in known:
        pj, vj, varj, tsj = content[(snd, tj, sf)]
        age = t - float(tsj)
        if not (0.0 <= age <= mem_s):
            continue
        xj = pj + vj * age
        d = float(np.linalg.norm(xj - p))
        d2 = float(((xj - p) ** 2 / (var + varj + 1e-6)).sum())
        rows.append(dict(sf=sf, own=own, pa=pa, dm=dm, age=age, d=d, d2=d2, key=(snd == s and tj == tid),
                         std=float(np.sqrt(np.sum(varj + growth(age)))), sp=float(np.linalg.norm(vj)),
                         s0=float(np.sqrt(np.sum(varj)))))
    # L: overheard packets (other senders) about this object, last 4 frames
    ov = [x for x in rows if not x["own"] and x["sf"] >= f - 4]
    near2 = [x for x in ov if x["d"] <= 2.0]
    L = [float(len(near2)), float(sum(1 for x in ov if x["d"] <= 4.0)),
         float(min(x["age"] for x in near2)) if near2 else NO_ACK,
         float(min(min(x["d"] for x in ov), 99.0)) if ov else 99.0,
         float(np.log1p(min(min(x["d2"] for x in ov), 1e6))) if ov else float(np.log1p(1e6))]
    # matching copies (own key, or any known packet within 2 m)
    m = [x for x in rows if x["key"] or x["d"] <= 2.0]
    pv = 1.0 - float(np.prod([1.0 - x["pa"] for x in m])) if m else 0.0
    mo = [x for x in m if x["key"]]
    pv_own = 1.0 - float(np.prod([1.0 - x["pa"] for x in mo])) if mo else 0.0
    # freshest arrived copy
    rest, e_age, e_std, e_u = 1.0, 0.0, 0.0, 0.0
    for x in sorted(m, key=lambda z: z["age"]):
        w = rest * x["pa"]
        e_age += w * x["age"]
        e_std += w * x["std"]
        e_u += w * validity("rx", x["age"], x["sp"], x["s0"])
        rest *= 1.0 - x["pa"]
    e_age += rest * NO_ACK
    infl = float(sum(1.0 - x["pa"] for x in m))
    eta = min([(2 - x["dm"] + 1) / 2.0 for x in m if x["pa"] < 1.0 and x["dm"] <= 2], default=3.0)
    own_recent = [x for x in known if x[4] and x[0] >= f - 4]
    acked = [x for x in known if x[4] and not np.isnan(x[7]) and x[0] >= f - 6]
    ch = [float(np.mean([x[7] for x in acked])) if acked else 1.0,
          float(np.mean([np.isnan(x[7]) for x in own_recent])) if own_recent else 0.0]
    if pose is not None:
        pr, ps = pose
        geo = [float(np.hypot(p[0] - pr[0], p[1] - pr[1])), float(pr[2]), float(np.hypot(ps[0] - pr[0], ps[1] - pr[1]))]
    else:
        geo = [np.nan, np.nan, np.nan]
    return L + [pv, pv_own] + [e_age, e_std, e_u] + [infl, eta] + ch + geo


# ----------------------------------------------------------------------------- charged feedback digest
def digest_frame(f, T_fb, d_fb=D_FB):
    """frame of the newest digest available at f: the largest multiple of T_fb that is <= f - d_fb (None if none)."""
    g = f - d_fb
    return None if g < 0 else (g // T_fb) * T_fb


def digest(fused, n_own, q):
    """quantised digest of r's fused set: [(pos, var, u, own)] with positions on a q-metre grid."""
    return [(np.round(np.asarray(e[0], float) / q) * q, np.asarray(e[1], float), float(e[2]), float(k < n_own))
            for k, e in enumerate(fused)]


def digest_bits(n_est, b):
    return FB_HEADER + n_est * b


def fb_feats(p, var, dig, f, fd, score_fn):
    """C-like features of candidate state (p, var) against digest dig made at frame fd (F_FB1 order)."""
    if fd is None or not dig:
        return [float(np.log1p(1e6)), 99.0, 0.0, 0.0, 0.0, 0.0, 0.0, float(f - fd) if fd is not None else 9.0]
    B = np.array([e[0] for e in dig]).reshape(-1, 2)
    Bv = np.array([e[1] for e in dig]).reshape(-1, 2)
    d2 = ((p - B) ** 2 / (var + Bv + 1e-6)).sum(1)
    eu = np.linalg.norm(B - p, axis=1)
    k = int(np.argmin(d2))
    return [float(np.log1p(min(float(d2[k]), 1e6))), float(min(eu.min(), 99.0)), float(dig[k][2]),
            float(score_fn(dig[k])), float(dig[k][3]), float((eu <= 2).sum()), float((eu <= 4).sum()), float(f - fd)]


# ----------------------------------------------------------------------------- poses (metadata only)
def build_poses():
    """per scene, per frame (sample order), per UAV i: translation of CAMERA_BOTTOM_id_i (x, y, z)."""
    t0 = time.time()
    sensors = {x["token"]: x["channel"] for x in json.load(open(f"{V1}/sensor.json"))}
    bottom = {tok: int(ch.split("_id_")[1]) for tok, ch in sensors.items() if ch.startswith("CAMERA_BOTTOM_id_")}
    scenes = json.load(open(f"{V1}/scene.json"))
    samples = {x["token"]: x for x in json.load(open(f"{V1}/sample.json"))}

    def val(line):
        return line.split(":", 1)[1].strip().rstrip(",").strip('"')

    cs = {}                                   # streamed line by line (the files are 0.3-0.4 GB of indented JSON)
    tok = stok = None
    with open(f"{V1}/calibrated_sensor.json") as fh:
        for line in fh:
            ls = line.strip()
            if ls.startswith('"token"'):
                tok, stok = val(ls), None
            elif ls.startswith('"sensor_token"'):
                stok = val(ls)
            elif ls.startswith('"translation"') and stok in bottom:
                tr = [float(next(fh).strip().rstrip(",")) for _ in range(3)]
                cs[tok] = (bottom[stok], tr)
    print(f"calibrated_sensor: {len(cs)} bottom entries {time.time() - t0:.0f}s", flush=True)
    sd_by_sample = {}
    smp = key = None
    with open(f"{V1}/sample_data.json") as fh:
        for line in fh:
            ls = line.strip()
            if ls.startswith('"sample_token"'):
                smp = val(ls)
            elif ls.startswith('"calibrated_sensor_token"'):
                ct = val(ls)
                if ct in cs:
                    sd_by_sample.setdefault(smp, []).append(ct)
            elif ls.startswith('"is_key_frame"') and ls.startswith('"is_key_frame": false'):
                key = smp
    print(f"sample_data streamed {time.time() - t0:.0f}s (non-key seen: {key is not None})", flush=True)
    out = {}
    for sc in scenes:
        tok, frames = sc["first_sample_token"], []
        while tok:
            xyz = [None] * 5
            for ct in sd_by_sample.get(tok, []):
                if ct in cs:
                    i, tr = cs[ct]
                    if i < 5:
                        xyz[i] = [float(tr[0]), float(tr[1]), float(tr[2])]
            frames.append(xyz)
            tok = samples[tok]["next"]
        out[sc["name"]] = frames
    WORK.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(POSES, "w"))
    n_ok = sum(all(all(v is not None for v in fr) for fr in fs) for fs in out.values())
    print(f"poses: {len(out)} scenes, {n_ok} complete -> {POSES} ({time.time() - t0:.0f}s)", flush=True)


# ----------------------------------------------------------------------------- offline feature job
def scene_job(args):
    name, T, dets, gt, bad, arms, model, norm, si = args
    import torch
    import coverage2 as C2
    import a5data as AD
    import planning as P1
    import planning3 as P3
    torch.set_num_threads(1)
    C = C2.C
    net = C.W.make("objt", len(norm[0]))
    net.load_state_dict(torch.load(model, map_location="cpu"))
    net.eval()
    scene = C.Scene(name, T, dets, gt, net, norm, 1.5, 0.8)
    groups, _ = C.scene_groups(scene, gt, bad)
    poses = json.load(open(POSES))[name]
    t0 = time.time()
    rx = AD.RX
    msg_cache = {}

    def content(snd, tid, sf):
        k = (snd, tid, sf)
        if k not in msg_cache:
            p_, v_, var_ = scene.objt_msg(snd, tid, sf)
            pk, _ = P1.decoded_packet(snd, tid, p_, v_, var_, scene.T[sf])
            msg_cache[k] = (np.asarray(pk[2], float), np.asarray(pk[3], float), np.asarray(pk[4], float), pk[5])
        return msg_cache[k]

    fc_cache, sims = {}, {}
    rows, meta, fbbits = [], [], []
    done = (OUT / f"rxb_{name}.npz").exists()
    for ai, arm in enumerate([] if done else ARMS):
        pf = Path(PAIR) / f"pair5_{arm}_{name}.pkl.gz"
        if not pf.exists():
            continue
        dec = pickle.load(gzip.open(pf, "rb"))["decisions"]
        actions = json.load(open(Path(SRC) / f"{name}_{arm}.json"))["actions"]
        act = {}
        for r_, f_, snd, tid in actions:
            act.setdefault(int(r_), {})[int(f_)] = (int(snd), int(tid))
        seed = si
        logs, fused_hist = {}, {}
        for r in range(5):                               # replay the logged trajectory of r: sent_log and fused sets
            if r not in sims:
                sims[r] = AD.Sim(scene, gt, bad, groups, r, seed)
            sim = sims[r]
            table, pending, log, fh = {}, [], [], []
            logs[r] = []
            for f in range(AD.NF):
                logs[r].append(list(log))
                a = act.get(r, {}).get(f)
                if a is not None:
                    p_, v_, var_ = scene.objt_msg(a[0], a[1], f)
                    pk, _ = P1.decoded_packet(a[0], a[1], p_, v_, var_, scene.T[f])
                    log.append((f, a[0], a[1], f + AD.P2.delay_actual(seed, f, a[0], r), pk[5]))
                table, pending, fused = sim.step(f, table, pending, a)
                fh.append((fused, len(sim.own[f])))
            fused_hist[r] = fh
        for di, d in enumerate(dec):
            r, f = d["r"], d["f"]
            if (r, f) not in fc_cache:
                fc = P3.Forecast(scene, f, 1, "objt", r, rx)
                fc_cache[(r, f)] = {(m[0][0], m[0][1]): m for m in fc.cands[0]}
            byid = fc_cache[(r, f)]
            log0 = logs[r][f]
            digs = {}
            for T_fb, b in FB_GRID:
                fd = digest_frame(f, T_fb)
                if fd is None:
                    digs[(T_fb, b)] = (None, [])
                else:
                    fu, no = fused_hist[r][fd]
                    digs[(T_fb, b)] = (fd, digest(fu, no, FB_Q[b][0]))
            for ci, key in enumerate(d["keys"]):
                if key is None:
                    continue
                m = byid.get(tuple(key))
                if m is None:
                    vals = [np.nan] * len(FEATS)
                else:
                    pkt = m[0]
                    s, tid, p, v, var = pkt[0], pkt[1], np.asarray(pkt[2], float), np.asarray(pkt[3], float), \
                        np.asarray(pkt[4], float)
                    kn = known_packets(log0, s, f, seed)
                    cont = {(x[1], x[2], x[0]): content(x[1], x[2], x[0]) for x in kn}
                    pose = (poses[f][r], poses[f][s]) if poses[f][r] is not None and poses[f][s] is not None else None
                    vals = belief_feats((s, tid), p, v, var, f, scene.T, kn, cont, pose, P3.validity, C2.MEM_S)
                    for T_fb, b in FB_GRID:
                        fd, dg = digs[(T_fb, b)]
                        vals += fb_feats(p, var, dg, f, fd, lambda e: P3.score((e[0], e[1], e[2]), rx))
                rows.append(vals)
                meta.append([ai, di, ci, r, f])
        for r in range(5):                                 # feedback bits per receiver per frame for each grid point
            for T_fb, b in FB_GRID:
                tot = sum(digest_bits(fused_hist[r][f][0].__len__(), FB_Q[b][1])
                          for f in range(0, AD.NF, T_fb))
                fbbits.append([ai, r, T_fb, FB_Q[b][1], tot])
    OUT.mkdir(parents=True, exist_ok=True)
    if not done:
        np.savez_compressed(OUT / f"rxb_{name}.npz", F=np.asarray(rows, np.float32).reshape(-1, len(FEATS)),
                            meta=np.asarray(meta, np.int32).reshape(-1, 5), fbbits=np.asarray(fbbits, np.float64),
                            feats=np.array(FEATS), scene=int(name.split("_")[1]), dur=float(T[-1] - T[0]))
    print(f"FINISHED {name} RXB rows={len(rows)} done_before={done} {time.time() - t0:.0f}s", flush=True)
    import collections
    recs, counts = [], collections.Counter()
    for r in range(5):
        for f in range(AD.NF):
            ids, xy = gt[f]
            keep = np.array([int(g) not in bad for g in ids], bool)
            grp = groups[(r, f)]
            counts.update(map(int, grp))
            for score, k, err in C2.greedy_eval(C2.own_set(scene, r, f, "OBJT"), xy[keep]):
                recs.append((score, int(k >= 0), int(grp[k]) if k >= 0 else 0, err))
    results = {arms[0]: dict(recs=np.asarray(recs).reshape(-1, 4), n_gt=dict(counts), bits=0,
                             rx_time=5 * (T[-1] - T[0]), frames=5 * AD.NF, n_pkts=0, id_collisions=0,
                             disc=np.empty((0, 2)), reacq=np.empty((0, 2)))}
    return si, results


if __name__ == "__main__":
    if sys.argv[1] == "poses":
        build_poses()
    elif sys.argv[1] == "feats":
        sys.argv.pop(1)
        import coverage2 as C2
        C2.scene_job = scene_job
        C2.main()
