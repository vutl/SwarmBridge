"""Exact fast path for the A5 PAIR5 labels (a5data.pair5_scene); same inputs, same outputs.

Profile-driven changes (reports/phases/2026-12-15_cisdm/label-scaling.md), none of which changes a result:
  1. Packet cache. The logged actions after the decision frame are re-encoded in every candidate rollout
     (objt_msg least squares + encode/decode). (sender, tid, f) -> (packet, bits) is a pure function: cached.
  2. Rollout reuse. A candidate equal to the executed action (or SKIP where nothing was executed) reproduces the
     logged trajectory (asserted by a5data.check_scene). Its evaluations are copied from the logged run, and its
     message trace is read from the logged post-step tables.
  3. Convergence cut-off. After the candidate's step at f2, its receiver state is compared with the logged state at
     the same point. Pending queues and tables must be identical, including the table key order (see converged()).
     Later arrivals are identical in both runs, so from then on every fused set, and therefore every evaluation,
     equals the logged one. The remaining frames only advance the candidate table through `arrive` (needed for the message trace);
     the expensive fuse/evaluate is replaced by the logged evaluation.
  4. Shortlist (the measured hot spot, ~66-72% of pair5 time): FastPlanner fuses each scenario's projected receiver
     set once per shortlist call instead of once per (message, scenario); priorities are bit-identical
     (A5_FAST_CHECK=1 asserts this against planning3.Planner.shortlist at every decision).
  5. Per-scene memo of pure functions (objt_msg, delay_actual, delay_scen) for the duration of pair5_scene.
Equivalence is tested by test_a5fast.py against a5data.pair5_scene (identical keys, flags, bits, X, evals, traces,
gids, base, base_gospa).
"""
import collections
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a5data as AD  # noqa: E402
import coverage2 as C2  # noqa: E402
import planning as P1  # noqa: E402
import planning2 as P2  # noqa: E402
import planning3 as P3  # noqa: E402

NF = AD.NF
STATS = collections.Counter()
CHECK = bool(os.environ.get("A5_FAST_CHECK"))


class FastSim(AD.Sim):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._pk = {}

    def packet(self, sender, tid, f):
        key = (sender, tid, f)
        v = self._pk.get(key)
        if v is None:
            p, vv, var = self.s.objt_msg(sender, tid, f)
            v = P1.decoded_packet(sender, tid, p, vv, var, self.s.T[f])
            self._pk[key] = v
        else:
            STATS["pkt_hit"] += 1
        return v

    def advance(self, f, table, pending, action):
        """the receiver-state part of step() (no fuse)."""
        if action is not None:
            sender, tid = action
            pkt, bits = self.packet(sender, tid, f)
            pending = pending + [(f + P2.delay_actual(self.seed, f, sender, self.r), f, pkt)]
        q = [(due, pkt) for due, sent, pkt in pending]
        table, _ = P3.arrive(table, q, f)
        pending = [x for x in pending if x[0] > f]
        return table, pending

    def step(self, f, table, pending, action):
        table, pending = self.advance(f, table, pending, action)
        fused = P3.fuse(self.own[f], P3.received(table, self.s.T[f], AD.RX))
        return table, pending, fused


def stable_seed(name):
    """scene seed of the full-pool label runs (a5srclog.py, a5labels.py): the scene number."""
    return int(name.split("_")[-1])


class FastPlanner(P3.Planner):
    """planning3.Planner with an exact shortlist: the projected receiver set of each delivery scenario does not
    depend on the message being scored, so it is fused once per shortlist call (instead of once per message and
    scenario), and the min Mahalanobis term is evaluated on stacked arrays. The vectorised row sums can differ from
    the per-row ndarray.sum by rounding, so the minimum is re-evaluated with the original per-row expression on every
    row within a relative 1e-9 of the vectorised minimum: the returned priorities are bit-identical."""

    def shortlist(self, k, states):
        fc = self.fc
        if k >= fc.decisions or not fc.cands[k]:
            return []
        if P3.os.environ.get("PLAN_PRIO_S0"):
            states = states[:1]
        pre = []
        for tab, q in states:
            projected, _ = P3.arrive(tab, list(q), fc.frame + k + P3.TAIL)
            base = self.fused(k, projected, fc.times[k])
            if not base:
                pre.append(None)
            else:
                pre.append((base, np.array([x[0] for x in base]), np.array([x[1] for x in base])))
        sc = []
        for m in fc.cands[k]:
            p, var = m[0][2], m[0][4]
            vals = []
            for item in pre:
                if item is None:
                    vals.append(1e3 * m[2])
                    continue
                d2 = min_d2(p, var, *item)
                vals.append(m[2] * P3.math.log1p(min(d2, 1e4)))
            sc.append((float(np.mean(vals)), m))
            STATS["prio"] += 1
        sc.sort(key=lambda x: (-x[0], x[1][0][0], x[1][0][1]))
        return sc[:P2.SHORT]


def min_d2(p, var, base, B, BV):
    """min over base of float(((p - x[0]) ** 2 / (var + x[1] + 1e-6)).sum()), bit-identical to planning3._priority:
    vectorised screen, then the original per-row expression on every row within 1e-9 (relative) of the screened min;
    any NaN falls back to the original expression over all rows (same order, same Python min semantics)."""
    s = ((p - B) ** 2 / (var + BV + 1e-6)).sum(axis=1)
    lo = float(s.min())
    cand = np.nonzero(s <= lo + abs(lo) * 1e-9 + 1e-300)[0]
    if not len(cand):
        cand = range(len(base))
    return min(float(((p - base[i][0]) ** 2 / (var + base[i][1] + 1e-6)).sum()) for i in cand)


def _same_entry(a, b):
    if a is b:
        return True
    if a is None or b is None:
        return False
    if a[3] != b[3] or len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x is y:
            continue
        if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
            if not np.array_equal(x, y):
                return False
        elif x != y:
            return False
    return True


def _same_pending(pa, pb):
    if len(pa) != len(pb):
        return False
    for (d1, s1, k1), (d2, s2, k2) in zip(pa, pb):
        if d1 != d2 or s1 != s2 or len(k1) != len(k2):
            return False
        if k1 is k2:
            continue
        for x, y in zip(k1, k2):
            if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
                if not np.array_equal(x, y):
                    return False
            elif x != y:
                return False
    return True


def converged(tc, pc, tb, pb, t):
    """candidate state (tc, pc) is output-equivalent to the logged state (tb, pb) from time t on: identical pending
    queues and identical tables, including the key order. The order matters: received() follows the table's insertion
    order, and fuse() associates sender groups and entries in that order (assignment ties and the CI-fusion order),
    so equal contents in a different order can give different fused sets. An earlier version accepted entries that
    were expired in both tables and ignored the order; the equivalence test caught the resulting differences (47 of
    6,750 evaluations on scene_0002) and the rule was made strict. `t` is kept for the call signature."""
    if not _same_pending(pc, pb):
        return False
    if list(tc) != list(tb):
        return False
    return all(_same_entry(tc[k], tb[k]) for k in tc)


def pair5_scene(scene, gt, bad, groups, seed, actions):
    """same contract as a5data.pair5_scene. Pure per-scene functions are memoised for the duration of the call:
    scene.objt_msg (least-squares message content; the scene is read-only after its build, results are returned as
    fresh copies so callers cannot alias the cache) and planning2.delay_actual / delay_scen (seeded integer draws)."""
    memo, dmemo, smemo = {}, {}, {}
    orig_msg, orig_da, orig_ds = scene.__dict__.get("objt_msg"), P2.delay_actual, P2.delay_scen
    bound = scene.objt_msg

    def objt_msg(j, tid, f):
        key = (j, tid, f)
        if key not in memo:
            memo[key] = bound(j, tid, f)
        else:
            STATS["msg_hit"] += 1
        v = memo[key]
        return None if v is None else tuple(x.copy() if isinstance(x, np.ndarray) else x for x in v)

    def delay_actual(seed_, frame, sender, receiver):
        key = (seed_, frame, sender, receiver)
        if key not in dmemo:
            dmemo[key] = orig_da(seed_, frame, sender, receiver)
        return dmemo[key]

    def delay_scen(seed_, frame, sender, receiver, s, at_least=0):
        key = (seed_, frame, sender, receiver, s, at_least)
        if key not in smemo:
            smemo[key] = orig_ds(seed_, frame, sender, receiver, s, at_least)
        return smemo[key]

    scene.objt_msg, P2.delay_actual, P2.delay_scen = objt_msg, delay_actual, delay_scen
    try:
        return _pair5_scene(scene, gt, bad, groups, seed, actions)
    finally:
        P2.delay_actual, P2.delay_scen = orig_da, orig_ds
        if orig_msg is None:
            del scene.objt_msg
        else:
            scene.objt_msg = orig_msg


def _pair5_scene(scene, gt, bad, groups, seed, actions):
    gpos = {}
    for f in range(NF):
        ids, xy = gt[f]
        for g, x in zip(ids, xy):
            if int(g) not in bad:
                gpos[(f, int(g))] = np.asarray(x, float)
    act = collections.defaultdict(dict)
    for r, f, snd, tid in actions:
        act[int(r)][int(f)] = (int(snd), int(tid))
    base, decisions, n_gt, base_gospa = {}, [], {}, []
    for r in range(5):
        sim = FastSim(scene, gt, bad, groups, r, seed)
        table, pending, snaps, sent_log = {}, [], [], []
        after = []                                   # logged (table, pending) after the step at f
        for f in range(NF):
            snaps.append((dict(table), list(pending), list(sent_log)))
            a = act[r].get(f)
            if a is not None:
                pk, _ = sim.packet(a[0], a[1], f)
                sent_log.append((f, a[0], a[1], f + P2.delay_actual(seed, f, a[0], r), pk[5]))
            table, pending, fused = sim.step(f, table, pending, a)
            after.append((table, pending))
            base[(r, f)] = sim.evaluate(fused, f)
            xy_, g_ = sim.xy[f], sim.grp[f]
            base_gospa.append(P2.gospa_parts([(e[0], e[1]) for e in fused], xy_[g_ <= 4], xy_))
            n_gt[(r, f)] = np.bincount(sim.grp[f], minlength=6)[1:6].astype(np.int32)
        for f in range(NF):
            t0 = time.perf_counter()
            table0, pending0, log0 = snaps[f]
            inflight = [(sent, pkt) for due, sent, pkt in pending0]
            fc = P3.Forecast(scene, f, 1, "objt", r, AD.RX)
            byid = {(m[0][0], m[0][1]): m for m in fc.cands[0]}
            pl = FastPlanner(fc, table0, inflight, seed, 0.0, AD.RX, AD.OBJ, "thr")
            sl = pl.shortlist(0, pl.root)
            if CHECK:                                # test mode: priorities bit-identical to planning3.Planner
                ref = P3.Planner.shortlist(pl, 0, pl.root)
                assert [(v, m[0][0], m[0][1]) for v, m in sl] == [(v, m[0][0], m[0][1]) for v, m in ref], (r, f)
                STATS["short_checked"] += 1
            short = [(m[0][0], m[0][1]) for _, m in sl]
            executed = act[r].get(f)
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
            msgs = [byid.get(k) for k in keys[1:]]
            c0 = pl.skip_cost(pl.root, None)
            gd = {k: pl.skip_cost(pl.root, m) - c0 for k, m in zip(keys[1:], msgs) if m is not None}
            ok = [m is not None for m in msgs]
            X = np.full((len(keys), len(AD.FEATS)), np.nan, np.float32)
            if any(ok):
                X[1:][np.array(ok)] = AD.features(sim, f, table0, inflight, [m for m in msgs if m is not None], log0, gd)
            evals, traces, gids, bits = [], [], [], []
            for c, m in zip(keys, [None] + msgs):
                ev, tr = [], []
                gid, ts = -1, None
                if c is not None:
                    sn = scene.live(c[0], f).get(c[1])
                    gl = sn.get("gt", -1) if sn is not None else -1
                    gid = int(gl) if gl is not None and int(gl) >= 0 and int(gl) not in bad else -1
                    pk, nb = sim.packet(c[0], c[1], f)
                    ts = pk[5]
                    bits.append(nb)
                else:
                    bits.append(0)
                if c == executed:                    # reproduces the logged trajectory (a5data.check_scene)
                    STATS["reuse_exec"] += 1
                    for f2 in range(f, NF):
                        ev.append(base[(r, f2)].copy())
                        if c is not None:
                            tr.append(sim.trace(after[f2][0], c, ts, f2, gpos.get((f2, gid)) if gid >= 0 else None))
                else:
                    table, pending = dict(table0), list(pending0)
                    conv = False
                    for f2 in range(f, NF):
                        a = c if f2 == f else act[r].get(f2)
                        if conv:
                            table, pending = sim.advance(f2, table, pending, a)
                            ev.append(base[(r, f2)].copy())
                            STATS["frames_cut"] += 1
                        else:
                            table, pending, fused = sim.step(f2, table, pending, a)
                            ev.append(sim.evaluate(fused, f2))
                            STATS["frames_sim"] += 1
                            conv = converged(table, pending, after[f2][0], after[f2][1], float(scene.T[f2]))
                        if c is not None:
                            tr.append(sim.trace(table, c, ts, f2, gpos.get((f2, gid)) if gid >= 0 else None))
                evals.append(ev)
                traces.append(np.asarray(tr, np.float32).reshape(-1, 4))
                gids.append(gid)
            decisions.append(dict(r=r, f=f, executed=executed, keys=keys, flags=[sorted(x) for x in flags],
                                  bits=np.asarray(bits, np.int32), X=X, evals=evals, traces=traces, gids=gids,
                                  wall=time.perf_counter() - t0))
    return base, decisions, n_gt, base_gospa
