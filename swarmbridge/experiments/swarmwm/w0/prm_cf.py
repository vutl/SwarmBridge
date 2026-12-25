"""PRM data, version 2: counterfactual receiver targets (predictive-receiver-model.md s9, correction of 26/12).

Version 1 (prm_data.scene_job) read held / cov / gain from the factual replay, which contains the action executed at the
decision frame f. For the executed candidate the "SKIP" coverage therefore contained the very message whose gain was
being labelled (gain = 0 after arrival), and for the other candidates it contained a different message sent at f.
Version 2 builds, for every decision (r, f), from the receiver state BEFORE the action at f:
  SKIP     one rollout per decision: no message at f, the same logged actions after f;
  SEND(c)  one rollout per candidate: c at f, the same logged actions after f.
Both branches use the same channel object (chan_labels.ChSim: chan.packet of ONE regime for the history, for the
candidate and for all later messages) and the same memory rules as the PAIR5 utility labels.

Targets per candidate and horizon k (NaN if the track is false or its object is absent at f + k):
  obs, own            r detects the object / r's own set covers it (action-independent)
  held0, held1        a received copy covers it (2 m) under SKIP / SEND(c)
  cov0, cov1          own-or-held proxy under SKIP / SEND(c)
  fcov0, fcov1        r's FUSED output set covers it (2 m): the receiver's actual information; used for the PRM z
  mcov0, mcov1        the object is a matched true positive at the operating score s_op (planning3.greedy_eval), i.e.
                      the event counted by the utility labels
  fgp, fgn            coverage gain  G+ = fcov1 and not fcov0,  coverage loss  G- = fcov0 and not fcov1
  pgp, pgn, mgp, mgn  the same for the proxy (cov) and for the matched coverage (mcov)
  send                the copy sent at f has arrived, is within memory and within 2 m
  heldL, covL, gainL  version-1 definitions on the factual replay (gainL = send and not covL): kept only to quantify the
                      label error; never used for training
Checks inside every job (raise on failure): the executed candidate's SEND branch equals the factual replay; for pair5
sources the evaluated outputs of both branches equal the evals stored in the PAIR5 file frame by frame; for lossy
sources dU recomputed to the scene end equals the stored label on CHECK_N decisions.

Sources (env PRM_SRC):
  pair5       R0; the 93 December scenes (RB.PAIR / RB.SRC, seed = file si); rows keyed (ai, di, ci) as rxbelief
  pair5_full  R0; the full-pool PAIR5 files (PRM_PAIR, PRM_ACT dirs); also stores the online belief features AB
  chl         lossy PAIR labels (chan_labels.py output with keys / act; env PRM_REG, CHL_OUT): source behaviour, utility
              labels and PRM targets share the regime channel
Output PRM_OUT/prm2_<scene>[_<reg>].npz: X (inputs, prm_data.input_row), Y, meta [src, di, ci, r, f, gid, delay (-1
lost), executed], version. A gid >= 0 may be an excluded (bad) instance: validity is given by the NaN targets only. usage: python -I prm_cf.py <coverage2 args>
"""
import collections
import gzip
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prm_data as PD  # noqa: E402

VERSION = 2
K = PD.K
TARGETS = ["obs", "own", "held0", "held1", "cov0", "cov1", "fcov0", "fcov1", "mcov0", "mcov1", "fgp", "fgn", "pgp",
           "pgn", "mgp", "mgn", "send", "heldL", "covL", "gainL"]
SRC = os.environ.get("PRM_SRC", "pair5")
OUT = Path(os.environ.get("PRM_OUT", "/home/uservutl/work/swarmwm/prm/feats_v2"))
CHECK_N = int(os.environ.get("PRM_CHECK_N", "4"))


# ----------------------------------------------------------------------------- counterfactual core (tested)
def rollout(step, state, act, f, action, kmax, nf):
    """receiver states after frames f .. f + kmax when `action` (None = SKIP) replaces the logged action at f and the
    logged actions act {frame: action} are kept afterwards. step(f, state, action) -> (state, fused); state[0] = table."""
    out = []
    for f2 in range(f, min(nf, f + kmax + 1)):
        state, fused = step(f2, state, action if f2 == f else act.get(f2))
        out.append((state[0], fused))
    return out


def snapshots(step, act, nf, state0):
    """(states before the action of every frame, factual states after every frame)."""
    st, snaps, fact = state0, [], []
    for f in range(nf):
        snaps.append(st)
        st, fused = step(f, st, act.get(f))
        fact.append((st[0], fused))
    return snaps, fact


def frame_cov(own, held_pos, fused_pos, ev, g, gi, s_op):
    """(held, own-or-held proxy, fused, matched at s_op) coverage of the object g (index gi of the evaluation GT)."""
    held = PD.covers(held_pos, g)
    m = bool(np.any((ev[:, 1] == gi) & (ev[:, 0] >= s_op))) if ev is not None and len(ev) and gi is not None else False
    return held, bool(own or held), PD.covers(fused_pos, g), m


def gains(c0, c1):
    """(G+, G-) = (covered only under SEND, covered only under SKIP)."""
    return bool(c1 and not c0), bool(c0 and not c1)


def target_row(obs, own, b0, b1, bL, send):
    """b = frame_cov tuples of SKIP, SEND(c) and the factual (logged) replay."""
    fg, pg, mg = gains(b0[2], b1[2]), gains(b0[1], b1[1]), gains(b0[3], b1[3])
    return [obs, own, b0[0], b1[0], b0[1], b1[1], b0[2], b1[2], b0[3], b1[3], *fg, *pg, *mg, send, bL[0], bL[1],
            bool(send and not bL[1])]


# ----------------------------------------------------------------------------- receiver wrapper
class Rx:
    """receiver r under one regime: step function on states (table, pending, sent) plus cached per-frame views."""

    def __init__(self, scene, gt, bad, groups, r, seed, reg):
        import a5data as AD
        import chan_labels as CL
        import planning3 as P3
        self.P3, self.AD = P3, AD
        self.sim = CL.ChSim(scene, gt, bad, groups, r, seed, reg=reg)
        self.scene, self.r = scene, r
        self.gidx = []                                             # frame -> {gid: index in the evaluation GT}
        for f in range(AD.NF):
            ids = [int(g) for g in gt[f][0] if int(g) not in bad]
            self.gidx.append({g: i for i, g in enumerate(ids)})
        self.own_pos = [[e[0] for e in self.sim.own[f]] for f in range(AD.NF)]

    def step(self, f, state, action):
        t, p, s, fused = self.sim.cstep(f, *state, action)
        return (t, p, s), fused

    def views(self, states, f, with_eval=True):
        """per state (frame f + n): (received positions, fused positions, evaluation array)."""
        out = []
        for n, (table, fused) in enumerate(states):
            fk = f + n
            out.append(([e[0] for e in self.P3.received(table, self.scene.T[fk], self.AD.RX)], [e[0] for e in fused],
                        self.sim.evaluate(fused, fk) if with_eval else None))
        return out


def same_eval(a, b):
    return a.shape == b.shape and np.array_equal(np.nan_to_num(a), np.nan_to_num(b))


def decision_targets(rx, snap, act, factv, f, keys, gids, gpos, s_op, ref_evals=None):
    """targets (len(keys), len(K), len(TARGETS)) of the candidates `keys` (sender, tid) of the decision (rx.r, f).
    snap: state before the action at f; act: logged actions; factv: factual views (one per frame)."""
    import coverage2 as C2
    kmax, nf = max(K), rx.AD.NF
    T = rx.scene.T
    labels = rx.scene.labels[rx.r]
    v0 = rx.views(rollout(rx.step, snap, act, f, None, kmax, nf), f)
    if ref_evals is not None:
        for n, v in enumerate(v0):
            if not same_eval(v[2], ref_evals[0][n]):
                raise AssertionError(f"SKIP branch differs from PAIR5 evals: r={rx.r} f={f} k={n}")
    out = np.full((len(keys), len(K), len(TARGETS)), np.nan, np.float32)
    delays = []
    for ci, key in enumerate(keys):
        s, tid = int(key[0]), int(key[1])
        v1 = rx.views(rollout(rx.step, snap, act, f, (s, tid), kmax, nf), f)
        if ref_evals is not None:
            for n, v in enumerate(v1):
                if not same_eval(v[2], ref_evals[1 + ci][n]):
                    raise AssertionError(f"SEND branch differs from PAIR5 evals: r={rx.r} f={f} c={key} k={n}")
        if act.get(f) is not None and tuple(act[f]) == (s, tid):
            for n, v in enumerate(v1):
                if not same_eval(v[2], factv[f + n][2]):
                    raise AssertionError(f"executed SEND branch differs from the factual replay: r={rx.r} f={f} k={n}")
        pk, _ = rx.sim.packet(s, tid, f)
        copy = (np.asarray(pk[2], float), np.asarray(pk[3], float), pk[5])
        import chan as CHM
        lo, due, _ = CHM.packet(rx.sim.reg, rx.sim.seed, f, s, rx.r)
        delays.append(-1 if lo else due - f)
        gid = gids[ci]
        for j, k in enumerate(K):
            fk = f + k
            if gid < 0 or fk >= nf or gid not in gpos[fk]:
                continue
            g, gi = gpos[fk][gid], rx.gidx[fk].get(gid)
            obs = gid in set(int(x) for x in labels[fk] if x >= 0)
            own = PD.covers(rx.own_pos[fk], g)
            b = [frame_cov(own, v[0], v[1], v[2], g, gi, s_op) for v in (v0[k], v1[k], factv[fk])]
            snd = PD.send_covers(copy, None if lo else due, fk, T, g, C2.MEM_S)
            out[ci, j] = np.array(target_row(obs, own, *b, snd), float)
    return out, delays


# ----------------------------------------------------------------------------- sources
def load_sources(name):
    """[(source index, seed, act {r: {f: (s, tid)}}, decisions [dict(di, r, f, keys, cis, evals or None, dU or None)])]"""
    import chan_labels as CL
    out = []
    if SRC in ("pair5", "pair5_full"):
        import rxbelief as RB
        pair = Path(os.environ.get("PRM_PAIR", RB.PAIR))
        adir = Path(os.environ.get("PRM_ACT", RB.SRC))
        for ai, arm in enumerate(RB.ARMS):
            pf, sf = pair / f"pair5_{arm}_{name}.pkl.gz", adir / f"{name}_{arm}.json"
            if not pf.exists() or not sf.exists():
                continue
            d = pickle.load(gzip.open(pf, "rb"))
            act = collections.defaultdict(dict)
            for r_, f_, snd, tid in json.load(open(sf))["actions"]:
                act[int(r_)][int(f_)] = (int(snd), int(tid))
            dec = []
            for di, x in enumerate(d["decisions"]):
                assert x["keys"][0] is None and all(c is not None for c in x["keys"][1:])
                dec.append(dict(di=di, r=x["r"], f=x["f"], keys=x["keys"][1:], cis=list(range(1, len(x["keys"]))),
                                evals=x["evals"], dU=None))
            out.append((ai, int(d["si"]), act, dec))
        return out, "R0"
    reg = os.environ["PRM_REG"]
    for ai, src in enumerate(("q3u", "rand")):
        p = CL.OUT / f"chl_{reg}_{src}_{name}.pkl.gz"
        if not p.exists():
            continue
        d = pickle.load(gzip.open(p, "rb"))
        if "keys" not in d:
            raise ValueError(f"{p} has no candidate keys (written before 26/12)")
        act = collections.defaultdict(dict)
        for r_, f_, snd, tid in d["act"]:
            act[int(r_)][int(f_)] = (int(snd), int(tid))
        dec, last = [], None
        for n, (r, f, ci) in enumerate(d["meta"][:, :3]):
            if (int(r), int(f)) != last:
                last = (int(r), int(f))
                dec.append(dict(di=len(dec), r=last[0], f=last[1], keys=[], cis=[], evals=None, dU=[]))
            dec[-1]["keys"].append(tuple(int(x) for x in d["keys"][n]))
            dec[-1]["cis"].append(int(ci))
            dec[-1]["dU"].append(float(d["L"][n, 2]))
        out.append((ai, int(d["seed"]), act, dec))
    return out, reg


def check_dU(rx, snap, act, f, keys, dU, s_op):
    """recompute dU over the scene remainder in this module's channel and compare with the stored lossy label."""
    import chan_labels as CL
    tot = []
    for a in [None] + list(keys):
        st = rollout(rx.step, snap, act, f, a, rx.AD.NF, rx.AD.NF)
        c = np.sum([CL.counts(rx.sim.evaluate(fu, f + n), s_op) for n, (_, fu) in enumerate(st)], axis=0)
        tot.append(c[0] - c[1])
    got = np.array(tot[1:]) - tot[0]
    if not np.allclose(got, dU):
        raise AssertionError(f"dU mismatch r={rx.r} f={f}: {got} vs {dU}")


def belief_rows(scene, rx_sim, act, r, f, keys, seed, reg):
    """online belief features (rxbelief F_BELIEF) of the candidates from the sender-side log before f (R0 only)."""
    from types import SimpleNamespace
    import a5data as AD
    import chan_policy as CPOL
    log = []
    for f2 in sorted(x for x in act if x < f):
        s, tid = act[f2]
        pk, _ = rx_sim.packet(s, tid, f2)
        log.append((f2, s, tid, f2 + AD.P2.delay_actual(seed, f2, s, r), pk[5]))
    cands = [[tuple(rx_sim.packet(int(k[0]), int(k[1]), f)[0])] for k in keys]
    return CPOL._belief(scene, SimpleNamespace(cands=[cands]), log, r, f, seed, reg, "online")[:, CPOL.B_COLS]


def scene_rows(scene, gt, bad, groups, poses, sources, ch, s_op, with_ab=False):
    import a5data as AD
    import chan as CHM
    reg = CHM.regime(ch)
    gpos = []                                                      # frame -> {gid: xy} (bad ids excluded)
    for f in range(AD.NF):
        ids, xy = gt[f]
        gpos.append({int(g): np.asarray(xy[n], float) for n, g in enumerate(ids) if int(g) not in bad})
    X, Y, meta, AB, rxs = [], [], [], [], {}
    for ai, seed, act_all, dec in sources:
        views = {}
        g = np.random.default_rng((seed, ai, 77))
        chk = set(g.permutation(len(dec))[:CHECK_N].tolist()) if dec and dec[0]["dU"] is not None else set()
        for r in range(5):
            if (r, seed) not in rxs:
                rxs[(r, seed)] = Rx(scene, gt, bad, groups, r, seed, reg)
            rx = rxs[(r, seed)]
            snaps, fact = snapshots(rx.step, act_all[r], AD.NF, ({}, [], []))
            views[r] = (snaps, rx.views(fact, 0))
        for n, d in enumerate(dec):
            r, f, keys = d["r"], d["f"], d["keys"]
            if not keys:
                continue
            rx, (snaps, factv), act = rxs[(r, seed)], views[r], act_all[r]
            gids = []
            for s, tid in keys:
                sn = scene.live(int(s), f).get(int(tid))
                gids.append(int(sn["gt"]) if sn is not None and sn.get("gt") is not None else -1)
            tg, dl = decision_targets(rx, snaps[f], act, factv, f, keys, gids, gpos, s_op, d["evals"])
            if n in chk:
                check_dU(rx, snaps[f], act, f, keys, d["dU"], s_op)
            interval = float(np.median(np.diff(scene.T[:f + 1]))) if f else 0.5
            for m, (s, tid) in enumerate(keys):
                X.append(PD.input_row(scene, poses, int(s), int(tid), r, f, ch, interval))
                Y.append(tg[m])
                meta.append([ai, d["di"], d["cis"][m], r, f, gids[m], dl[m],
                             int(act.get(f) is not None and tuple(act[f]) == (int(s), int(tid)))])
            if with_ab:
                AB.append(belief_rows(scene, rx.sim, act, r, f, keys, seed, reg))
    res = dict(X=np.asarray(X, np.float32).reshape(-1, len(PD.VARIANTS), len(K), len(PD.IN_K)),
               Y=np.asarray(Y, np.float32).reshape(-1, len(K), len(TARGETS)),
               meta=np.asarray(meta, np.int32).reshape(-1, 8))
    if with_ab:
        res["AB"] = np.concatenate(AB).astype(np.float32) if AB else np.zeros((0, 0), np.float32)
    return res


def scene_job(args):
    name, T, dets, gt, bad, arms, model, norm, si = args
    import a5data as AD
    import chan_labels as CL
    import rxbelief as RB
    t0 = time.time()
    suf = "" if SRC != "chl" else "_" + os.environ["PRM_REG"]
    outp = OUT / f"prm2_{name}{suf}.npz"
    n = -1
    if not outp.exists():
        sources, ch = load_sources(name)
        if sources:
            import torch
            torch.set_num_threads(1)
            net = AD.C.W.make("objt", len(norm[0]))
            net.load_state_dict(torch.load(model, map_location="cpu"))
            net.eval()
            scene = AD.C.Scene(name, T, dets, gt, net, norm, 1.5, 0.8)
            groups, _ = AD.C.scene_groups(scene, gt, bad)
            poses = json.load(open(RB.POSES))[name]
            t1 = time.time()
            res = scene_rows(scene, gt, bad, groups, poses, sources, ch, CL.s_op(), with_ab=SRC == "pair5_full")
            n = len(res["Y"])
            OUT.mkdir(parents=True, exist_ok=True)
            tmp = outp.with_name(outp.name + f".tmp{os.getpid()}.npz")
            np.savez_compressed(tmp, **res, K=np.array(K), variants=np.array(PD.VARIANTS), in_k=np.array(PD.IN_K),
                                targets=np.array(TARGETS), scene=int(name.split("_")[1]), ch=ch, src=SRC,
                                version=VERSION, s_op=CL.s_op())
            os.replace(tmp, outp)
            print(f"FINISHED {name} PRM2 {ch} rows={n} build={t1 - t0:.0f}s targets={time.time() - t1:.0f}s", flush=True)
        else:
            print(f"SKIPPED {name}: no source files", flush=True)
    else:
        print(f"FINISHED {name} PRM2 done before", flush=True)
    recs, counts = [(1.0, 1, 1, 0.5)], collections.Counter([1])      # placeholder summary so coverage2.main finishes
    return si, {arms[0]: dict(recs=np.asarray(recs).reshape(-1, 4), n_gt=dict(counts), bits=0,
                              rx_time=5 * (T[-1] - T[0]), frames=5 * AD.NF, n_pkts=0, id_collisions=0,
                              disc=np.empty((0, 2)), reacq=np.empty((0, 2)))}


if __name__ == "__main__":
    import coverage2 as C2
    C2.scene_job = scene_job
    C2.main()
