"""A5 O-closed oracle (prereg 2026-12-15_cisdm/a5-prereg.md section 5): closed-loop replay with GT-scored candidates.

DIAGNOSTIC ONLY. It reads GT at decision time.

At every decision (receiver r, frame f) of the realised closed-loop trajectory, the candidates are:
- SKIP;
- the planner-v3 shortlist (A2 greedy, objective sn7; top 4, as PAIR5);
- the q3u-T9.21 choice;
- 2 uniformly random sendable messages (stream (seed, f, r, 4243)).

Each candidate is executed at f and the receiver is simulated to the scene end. The continuation is q3u-T9.21,
recomputed on the candidate's own rollout state at every later frame. A candidate's value is
U = sum over f2 >= f of (TP - FP) at the operating threshold s_op (A5_SOP, from a5_analyse; the same counting as
the PAIR5 labels).

The oracle executes argmax_c U_c - lam * bits_c / 100, with SKIP at bits 0; ties go to the earlier candidate,
SKIP first. Arm syntax: ocl-L<lam>-R<rx>, where lam is the penalty in U per 100 bits (the rate knob).

Everything else (delays, memory, the receiver, evaluation and output files) is planning3's: scene_job is
planning3.scene_job with run / parse swapped in.
"""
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

NF = C2.C.NF
SOP = float(os.environ.get("A5_SOP", "nan"))
Q3U_T = 9.21
NRAND = 2
_PARSE = P3.parse
_CTX = {}


def parse(arm):
    if not arm.startswith("ocl-"):
        return _PARSE(arm)
    p = arm.split("-")
    lam = float(p[1][1:].replace("n", "-"))
    rx = P3.parse_rx(p[2][1:])
    return dict(mode="ocl", lam=lam, rx=rx, h=1, kind="objt")


def value(a, s_op):
    m = a[:, 0] >= s_op
    return int((m & (a[:, 1] >= 0)).sum()) - int((m & (a[:, 1] < 0)).sum())


def rollout(sim, fcs, f, table, pending, c, rx):
    """U of executing c (key or None) at f, then q3u to the end, on copies of the state."""
    table, pending = dict(table), list(pending)
    u = 0
    for f2 in range(f, NF):
        if f2 == f:
            a = c
        else:
            inflight = [(sent, pkt) for due, sent, pkt in pending]
            m = P3.q3u(fcs[f2], table, inflight, Q3U_T, False, rx)
            a = (m[0][0], m[0][1]) if m is not None else None
        table, pending, fused = sim.step(f2, table, pending, a)
        u += value(sim.evaluate(fused, f2), SOP)
    return u


def run(scene, arm, seed):
    cfg = parse(arm)
    if cfg["mode"] != "ocl":
        raise ValueError(arm)
    rx = cfg["rx"]
    assert not rx["meta"], "O-closed: metadata receivers not supported"
    assert np.isfinite(SOP), "set A5_SOP"
    AD.RX = rx
    gt, bad = _CTX["gt"], _CTX["bad"]
    groups, _ = C2.C.scene_groups(scene, gt, bad)
    frames, diag = [], dict(bits=0, actions=[], planner_s=[], evals=0, rhat=[], oracle=[])
    if os.environ.get("A5_OCL_CHECK"):
        check(scene, gt, bad, groups, seed, rx, arm.split("-")[2][1:])
    for r_ in range(5):
        sim = AD.Sim(scene, gt, bad, groups, r_, seed)
        fcs = [P3.Forecast(scene, f, 1, "objt", r_, rx) for f in range(NF)]
        table, pending = {}, []
        for f in range(NF):
            t0 = time.perf_counter()
            fc = fcs[f]
            inflight = [(sent, pkt) for due, sent, pkt in pending]
            byid = {(m[0][0], m[0][1]): m for m in fc.cands[0]}
            pl = P3.Planner(fc, table, inflight, seed, 0.0, rx, AD.OBJ, "thr")
            keys = [None]
            for k in [(m[0][0], m[0][1]) for _, m in pl.shortlist(0, pl.root)]:
                if k not in keys:
                    keys.append(k)
            mq = P3.q3u(fc, table, inflight, Q3U_T, False, rx)
            if mq is not None and (mq[0][0], mq[0][1]) not in keys:
                keys.append((mq[0][0], mq[0][1]))
            rest = sorted(k for k in byid if k not in keys)
            g = np.random.default_rng((int(seed), int(f), int(r_), 4243))
            for i in g.permutation(len(rest))[:NRAND]:
                keys.append(rest[int(i)])
            us, bits = [], []
            for k in keys:
                us.append(rollout(sim, fcs, f, table, pending, k, rx))
                if k is None:
                    bits.append(0)
                else:
                    p, v, var = scene.objt_msg(k[0], k[1], f)
                    bits.append(P1.decoded_packet(k[0], k[1], p, v, var, scene.T[f])[1])
            obj = np.asarray(us, float) - cfg["lam"] * np.asarray(bits, float) / 100.0
            j = int(np.argmax(obj))
            a = keys[j]
            diag["oracle"].append([r_, f, len(keys), j, int(us[j] - us[0]), int(max(us) - us[0])])
            diag["evals"] += len(keys)
            if a is not None:
                sender, tid = a
                p, v, var = scene.objt_msg(sender, tid, f)
                pkt, nb = P1.decoded_packet(sender, tid, p, v, var, scene.T[f])
                diag["bits"] += nb
                diag["actions"].append([r_, f, int(sender), int(tid)])
            table, pending, fused = sim.step(f, table, pending, a)
            frames.append((r_, f, fused))
            diag["planner_s"].append(time.perf_counter() - t0)
    return frames, diag


def check(scene, gt, bad, groups, seed, rx, code):
    """rollout from f = 0 with q3u's own first choice must equal U of planning3.run(q3u-T9.21) per receiver."""
    frames, _ = _P3RUN(scene, f"q3u-T{Q3U_T}-R{code}", seed)
    for r_ in range(5):
        sim = AD.Sim(scene, gt, bad, groups, r_, seed)
        fcs = [P3.Forecast(scene, f, 1, "objt", r_, rx) for f in range(NF)]
        m = P3.q3u(fcs[0], {}, [], Q3U_T, False, rx)
        u = rollout(sim, fcs, 0, {}, [], (m[0][0], m[0][1]) if m is not None else None, rx)
        ref = sum(value(sim.evaluate(est, f), SOP) for rr, f, est in frames if rr == r_)
        assert u == ref, (r_, u, ref)
    print("OCL CHECK OK", flush=True)


_P3RUN = P3.run


def scene_job(args):
    _CTX.update(gt=args[3], bad=args[4])
    return P3.scene_job(args)


if __name__ == "__main__":
    P3.parse = parse
    P3.run = run
    C2.scene_job = scene_job
    C2.main()
