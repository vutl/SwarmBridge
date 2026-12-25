"""Lossy-regime counterfactual PAIR labels (channel-regimes-design.md s8.4). Same candidate and label definitions as
a5data.pair5_scene (SKIP, executed, planner shortlist, NRAND random; rollouts to the end of the scene with the logged
actions replayed after the decision frame; dU = dTP - dFP at the R0 operating score s_op), with three differences:
  - delivery follows the regime channel (chan.packet, common random numbers; scene seed = scene number);
  - the source behaviour is simulated inline under that channel (q3u-T9.21 with the ACK view, rand-P0.3), so the
    source trajectory and the rollouts share the channel realisations;
  - features: FEATS from the sender view (ACK-only table, in-flight and ledger), the online belief F_BELIEF
    (chan.known_packets 'online', exact pose) and true C (diagnostic only); the shortlist uses the sender view.
Output CHL_OUT/chl_<regime>_<src>_<scene>.pkl.gz: dict(meta [r, f, ci, bits, exec, short, rand], X (FEATS), F (F_BELIEF),
C (FEAT_C, true), L [dTP, dFP, dU, dG4], s_op, feats, keys [sender, tid] per row, act [r, f, sender, tid] of the source
trajectory (26/12: both let prm_data rebuild the same trajectory and channel)). Written atomically; existing files are
skipped (resumable).
Environment: CHL_REGS (default Li30,Lb30), CHL_SRC (default q3u,rand), CHL_OUT, A5_CACHE (s_op), PLAN_VALID, A5_RX.
Command line: the coverage2 command line (timebase file listing only the selected scenes).
"""
import collections
import gzip
import os
import pickle
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a5data as AD  # noqa: E402
import chan as CH  # noqa: E402
import coverage2 as C2  # noqa: E402
import planning as P1  # noqa: E402
import planning3 as P3  # noqa: E402

REGS = [x for x in os.environ.get("CHL_REGS", "Li30,Lb30").split(",") if x]
SRCS = [x for x in os.environ.get("CHL_SRC", "q3u,rand").split(",") if x]
OUT = Path(os.environ.get("CHL_OUT", "/home/uservutl/work/swarmwm/chan/labels"))
NF = AD.NF
_SOP = {}


def s_op():
    if "v" not in _SOP:
        _SOP["v"] = float(np.load(os.environ.get("A5_CACHE", "/home/uservutl/work/swarmwm/a5/labels.npz"))["s_op"])
    return _SOP["v"]


def counts(ev, sop):
    m = ev[:, 0] >= sop
    tp = m & (ev[:, 1] >= 0)
    return int(tp.sum()), int((m & (ev[:, 1] < 0)).sum()), int((tp & (ev[:, 2].astype(int) == 4)).sum())


class ChSim(AD.Sim):
    def __init__(self, *a, reg=None, **k):
        super().__init__(*a, **k)
        self.reg = reg
        self._pk = {}

    def packet(self, sender, tid, f):
        key = (sender, tid, f)
        if key not in self._pk:
            p, v, var = self.s.objt_msg(sender, tid, f)
            self._pk[key] = P1.decoded_packet(sender, tid, p, v, var, self.s.T[f])
        return self._pk[key]

    def cstep(self, f, table, pending, sent, action, fuse=True):
        if action is not None:
            sender, tid = action
            pkt, _ = self.packet(sender, tid, f)
            lo, due, ack = CH.packet(self.reg, self.seed, f, sender, self.r)
            if not lo:
                pending = pending + [(due, f, pkt)]
            sent = sent + [(f, int(sender), int(tid), due, ack, pkt)]
        q = [(due, pkt) for due, sf, pkt in pending]
        table, _ = P3.arrive(table, q, f)
        pending = [x for x in pending if x[0] > f]
        fused = P3.fuse(self.own[f], P3.received(table, self.s.T[f], AD.RX)) if fuse else None
        return table, pending, sent, fused


def label_scene(scene, gt, bad, groups, seed, reg, src):
    import chan_policy as CPOL
    import chan_sim  # noqa: F401  (planning2 import order)
    sop = s_op()
    rows = dict(meta=[], X=[], F=[], C=[], L=[], keys=[], act=[])
    ci_c = [AD.FEATS.index(c) for c in AD.FEAT_C]
    for r in range(5):
        sim = ChSim(scene, gt, bad, groups, r, seed, reg=reg)
        table, pending, sent, snaps, act = {}, [], [], [], {}
        for f in range(NF):                                 # source trajectory under the channel
            snaps.append((dict(table), list(pending), list(sent)))
            vlog, vinfl, vtab = CH.sender_view(sent, f, reg, "ack")
            fc = P3.Forecast(scene, f, 1, "objt", r, AD.RX)
            if src == "q3u":
                import chan_sim as CS
                a = CS.q3u(fc, vtab, vinfl, 9.21, False, AD.RX, reg.dmax)
            else:
                a = P3.rand_action(fc, seed, f, r, 0.3)
            if a is not None:
                act[f] = (int(a[0][0]), int(a[0][1]))
            table, pending, sent, _ = sim.cstep(f, table, pending, sent, act.get(f), fuse=False)
        rows["act"] += [[r, f, *act[f]] for f in sorted(act)]
        for f in range(NF):
            table0, pending0, sent0 = snaps[f]
            vlog, vinfl, vtab = CH.sender_view(sent0, f, reg, "ack")
            fc = P3.Forecast(scene, f, 1, "objt", r, AD.RX)
            byid = {(m[0][0], m[0][1]): m for m in fc.cands[0]}
            if not byid:
                continue
            pl = P3.Planner(fc, vtab, vinfl, seed, 0.0, AD.RX, AD.OBJ, "thr")
            short = [(m[0][0], m[0][1]) for _, m in pl.shortlist(0, pl.root)]
            executed = act.get(f)
            keys, flags = [None], [{"skip"}]
            for k_, fl in [(executed, "exec")] + [(k, "short") for k in short]:
                if k_ is None:
                    continue
                if k_ in keys:
                    flags[keys.index(k_)].add(fl)
                else:
                    keys.append(k_)
                    flags.append({fl})
            rest = sorted(k for k in byid if k not in keys)
            g = np.random.default_rng((int(seed), int(f), int(r), 4242))
            for i in g.permutation(len(rest))[:AD.NRAND]:
                keys.append(rest[int(i)])
                flags.append({"rand"})
            kf = [(k, fl) for k, fl in zip(keys[1:], flags[1:]) if k in byid]
            keys, flags = [None] + [k for k, _ in kf], [flags[0]] + [fl for _, fl in kf]
            msgs = [byid[k] for k in keys[1:]]
            if not msgs:
                continue
            c0 = pl.skip_cost(pl.root, None)
            gd = {k: pl.skip_cost(pl.root, m) - c0 for k, m in zip(keys[1:], msgs)}
            X = AD.features(sim, f, vtab, vinfl, msgs, vlog, gd)
            true_infl = [(sf, pkt) for due, sf, pkt in pending0]
            Ct = AD.features(sim, f, table0, true_infl, msgs, vlog, gd)[:, ci_c]
            F = CPOL._belief(scene, SimpleNamespace(cands=[msgs]), vlog, r, f, seed, reg, "online")[:, CPOL.B_COLS]
            evs = []
            for c in keys:                                  # rollouts (SKIP first)
                tb, pd, sn = dict(table0), list(pending0), list(sent0)
                tot = np.zeros(3)
                for f2 in range(f, NF):
                    a = c if f2 == f else act.get(f2)
                    tb, pd, sn, fused = sim.cstep(f2, tb, pd, sn, a)
                    tot += counts(sim.evaluate(fused, f2), sop)
                evs.append(tot)
            b0 = evs[0]
            for ci, (k, e) in enumerate(zip(keys[1:], evs[1:]), start=1):
                pkt, nb = sim.packet(k[0], k[1], f)
                fl = flags[ci]
                rows["keys"].append([int(k[0]), int(k[1])])
                rows["meta"].append([r, f, ci, nb, int(k == executed), int("short" in fl), int("rand" in fl)])
                rows["L"].append([e[0] - b0[0], e[1] - b0[1], (e[0] - b0[0]) - (e[1] - b0[1]), e[2] - b0[2]])
            rows["X"].append(np.asarray(X, np.float32))
            rows["F"].append(np.asarray(F, np.float32))
            rows["C"].append(np.asarray(Ct, np.float32))
    cat = lambda v, w: np.concatenate(v).astype(np.float32) if v else np.zeros((0, w), np.float32)  # noqa: E731
    return dict(meta=np.asarray(rows["meta"], np.int32).reshape(-1, 7), X=cat(rows["X"], len(AD.FEATS)),
                F=cat(rows["F"], len(CPOL.B_COLS)), C=cat(rows["C"], len(AD.FEAT_C)),
                L=np.asarray(rows["L"], np.float32).reshape(-1, 4), s_op=sop, feats=AD.FEATS,
                keys=np.asarray(rows["keys"], np.int64).reshape(-1, 2),
                act=np.asarray(rows["act"], np.int64).reshape(-1, 4))


def scene_job(args):
    import a5fast
    name, T, dets, gt, bad, arms, model, norm, _ = args
    seed = a5fast.stable_seed(name)
    todo = [(rg, s) for rg in REGS for s in SRCS if not (OUT / f"chl_{rg}_{s}_{name}.pkl.gz").exists()]
    if todo:
        import torch
        torch.set_num_threads(1)
        t0 = time.time()
        net = AD.C.W.make("objt", len(norm[0]))
        net.load_state_dict(torch.load(model, map_location="cpu"))
        net.eval()
        scene = AD.C.Scene(name, T, dets, gt, net, norm, 1.5, 0.8)
        groups, _ = AD.C.scene_groups(scene, gt, bad)
        OUT.mkdir(parents=True, exist_ok=True)
        for rg, s in todo:
            t1 = time.time()
            d = label_scene(scene, gt, bad, groups, seed, CH.regime(rg), s)
            d.update(scene=name, seed=seed, regime=rg, src=s)
            out = OUT / f"chl_{rg}_{s}_{name}.pkl.gz"
            tmp = out.with_name(out.name + f".tmp{os.getpid()}")
            with gzip.open(tmp, "wb") as fh:
                pickle.dump(d, fh)
            os.replace(tmp, out)
            print(f"FINISHED {name} {rg} {s} rows={len(d['L'])} build={t1 - t0:.0f}s label={time.time() - t1:.0f}s",
                  flush=True)
    recs, counts_ = [(1.0, 1, 1, 0.5)], collections.Counter([1])    # placeholder summary for coverage2.main
    return 0, {arms[0]: dict(recs=np.asarray(recs).reshape(-1, 4), n_gt=dict(counts_), bits=0,
                             rx_time=5 * (T[-1] - T[0]), frames=5 * NF, n_pkts=0, id_collisions=0,
                             disc=np.empty((0, 2)), reacq=np.empty((0, 2)))}


if __name__ == "__main__":
    C2.scene_job = scene_job
    C2.main()
