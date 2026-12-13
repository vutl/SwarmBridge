"""Receiver-variant tuning by replay on FIT scenes (disjoint from the evaluation scenes).

Arms are 'REPLAY:<source arm>:R<rx code>'. The source arm's logged actions (planning2 actions json in RX_SRC) are
replayed unchanged under receiver variant rx (planning3 receiver: gates, validity-scored output, metadata), with the
same delay stream as the logged run. The receiver change could alter a planner's later actions; replay ignores that
(declared approximation, used for tuning only). Summary (AP, F1, G4@p) via coverage2.main.
"""
import collections
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import coverage2 as C2  # noqa: E402
import planning as P1  # noqa: E402
import planning2 as P2  # noqa: E402
import planning3 as P  # noqa: E402

C = C2.C
NF = C.NF
SRC = os.environ.get("RX_SRC", "")


def replay(scene, actions, rx, seed):
    act = collections.defaultdict(dict)
    for r_, f, s, tid in actions:
        act[int(r_)][int(f)] = (int(s), int(tid))
    frames, bits = [], 0
    for r_ in range(5):
        table, pending = {}, []
        for f in range(NF):
            a = act[r_].get(f)
            if a is not None:
                p, v, var = scene.objt_msg(a[0], a[1], f)
                pkt, nb = P1.decoded_packet(a[0], a[1], p, v, var, scene.T[f])
                if rx["meta"]:
                    sn = scene.live(a[0], f)[a[1]]
                    pkt = pkt + (P.quant_r(P2.exist_prob(sn, var)),)
                    nb += P.META_BITS
                pending.append((f + P2.delay_actual(seed, f, a[0], r_), f, pkt))
                bits += nb
            q = [(due, pkt) for due, sent, pkt in pending]
            table, q = P.arrive(table, q, f)
            pending = [(due, sent, pkt) for due, sent, pkt in pending if due > f]
            frames.append((r_, f, P.fuse(P.own_set(scene, r_, f, rx), P.received(table, scene.T[f], rx))))
    return frames, bits, sum(len(v) for v in act.values())


def scene_job(args):
    name, T, dets, gt, bad, arms, model, norm, si = args
    import torch
    torch.set_num_threads(1)
    net = C.W.make("objt", len(norm[0]))
    net.load_state_dict(torch.load(model, map_location="cpu"))
    net.eval()
    scene = C.Scene(name, T, dets, gt, net, norm, 1.5, 0.8)
    groups, first = C.scene_groups(scene, gt, bad)
    results = {}
    for arm in arms:
        _, src, rxc = arm.split(":")
        rx = P.parse_rx(rxc[1:])
        actions = [] if src == "O-OBJT" else json.load(open(Path(SRC) / f"{name}_{src}.json"))["actions"]
        frames, bits, npk = replay(scene, actions, rx, si)
        recs, counts = [], collections.Counter()
        for r_, f, est in frames:
            ids, xy = gt[f]
            keep = np.array([int(g) not in bad for g in ids], bool)
            grp = groups[(r_, f)]
            counts.update(map(int, grp))
            for sc, k, err in P.greedy_eval(est, xy[keep], rx):
                recs.append((sc, int(k >= 0), int(grp[k]) if k >= 0 else 0, err))
        results[arm] = dict(recs=np.asarray(recs).reshape(-1, 4), n_gt=dict(counts), bits=bits,
                            rx_time=5 * (T[-1] - T[0]), frames=5 * NF, n_pkts=npk, id_collisions=0,
                            disc=np.empty((0, 2)), reacq=np.empty((0, 2)))
    print(f"FINISHED {name}", flush=True)
    return si, results


def post_hook(res, arms, order, boots, stat, summ):
    """every receiver variant vs R0 of the same source arm: AP, F1, G3@p, G4@p with scene-bootstrap 95% CI."""
    res["vs_R0"] = {}
    for arm in arms:
        _, src, rxc = arm.split(":")
        ref = f"REPLAY:{src}:R0"
        if rxc == "R0" or ref not in arms:
            continue
        est = stat(arm, order) - stat(ref, order)
        bs = np.array([stat(arm, [order[k] for k in b]) - stat(ref, [order[k] for k in b]) for b in boots])
        res["vs_R0"][arm] = {k: [float(est[n]), float(np.quantile(bs[:, n], .025)), float(np.quantile(bs[:, n], .975))]
                             for n, k in enumerate(("AP", "F1", "G3_at_p", "G4_at_p"))}
        print(f"{arm:40s} dAP {est[0]:+.5f} [{np.quantile(bs[:, 0], .025):+.5f},{np.quantile(bs[:, 0], .975):+.5f}] "
              f"dF1 {est[1]:+.4f} dG4@p {est[3]:+.4f}", flush=True)


C2.POST_HOOK = post_hook

if __name__ == "__main__":
    C2.scene_job = scene_job
    C2.main()
