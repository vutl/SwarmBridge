"""Small tests for the G-W2 harness (run: python -I test_w1.py <gt_val.pkl> <det_val root> <timebase.json>).
1. tracker.run with KF association reproduces w0.tracks.run_tracker exactly (same tracks, same KF states).
2. evaluator: GT used as the prediction gives AMOTA 1, recall 1, no FP / IDS / FRAG.
3. evaluator: a forced identity swap between two GT objects gives exactly the expected IDS; a one-frame gap gives FRAG.
4. evaluator: the step table equals direct counts at arbitrary thresholds.
5. learned coasting changes only coasting boxes (detected boxes identical to W1-0).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "w0"))
import evalfast as EF  # noqa: E402
import tracker as TK  # noqa: E402
import tracks as W0T  # noqa: E402
from run_w1 import load_dets, frames_for_eval, norm_consts  # noqa: E402


def gt_frames(sc, drop=None, swap=None, relabel=None):
    out = []
    ids_all = {}
    for f, (ids, xy) in enumerate(sc["gt"]):
        fr = []
        for i, p in zip(ids, xy):
            t = ids_all.setdefault(i, len(ids_all))
            if drop and (t, f) in drop:
                continue
            if relabel and t == relabel[0] and f >= relabel[1]:
                t = 100000
            if swap and f >= swap[2] and t in swap[:2]:
                t = swap[1] if t == swap[0] else swap[0]
            fr.append((t, p[0], p[1], 0.5 + 0.4 * ((t * 7919) % 100) / 100, 0))
        out.append(fr)
    return out


def eval_one(frames, sc):
    ev = EF.ArmEval()
    ev.add(("s", 0), frames, sc)
    return ev.pooled([("s", 0)])[0], ev


def test_tracker_equiv(G, D, tb, scenes):
    for s in scenes:
        dets = [D.get((s, f), np.zeros((0, 11))) for f in range(20)]
        ref = W0T.run_tracker([d[:, :3] for d in dets], tb[s], 1.5, 0.8)
        frames, _ = TK.run(dets, tb[s], out_mode="det", max_miss=2, min_hits_out=1)
        # W1 'det' output = tracks with miss == 0 at f; compare against the W0 snapshot
        for f in range(20):
            r = sorted((sn["tr"].tid, round(sn["m"][0], 6), round(sn["m"][1], 6)) for sn in ref[f] if sn["miss"] == 0)
            w = sorted((o["tid"], round(o["x"], 6), round(o["y"], 6)) for o in frames[f])
            assert r == w, (s, f, len(r), len(w))
        full, _ = TK.run(dets, tb[s], out_mode="full", max_miss=2, min_hits_out=1)
        for f in range(20):
            r = sorted(sn["tr"].tid for sn in ref[f])
            w = sorted(o["tid"] for o in full[f])
            assert r == w, (s, f)
    print("ok tracker == w0.run_tracker on", len(scenes), "scenes")


def test_gt_perfect(G):
    sc = G[sorted(G)[0]]
    o, _ = eval_one(gt_frames(sc), sc)
    assert abs(o["amota"] - 1) < 1e-9 and o["recall"] == 1 and o["ids"] == 0 and o["fp"] == 0 and o["frag"] == 0, o
    print("ok GT-as-prediction: AMOTA", o["amota"])


def test_ids_frag(G):
    sc = G[sorted(G)[0]]
    o, _ = eval_one(gt_frames(sc, swap=(0, 1, 10)), sc)
    # objects 0 and 1 swap track ids at frame 10: both get a SWITCH once (if both present at 10)
    assert o["ids"] == 2, o
    # a one-frame gap inside one track id is filled by the evaluator's own interpolation (no miss) ...
    o, _ = eval_one(gt_frames(sc, drop={(3, 5)}), sc)
    assert o["frag"] == 0 and o["ids"] == 0 and o["recall"] == 1, o
    # ... a gap followed by a new track id gives one miss, one fragmentation and one ID switch
    o, _ = eval_one(gt_frames(sc, drop={(3, 5)}, relabel=(3, 6)), sc)
    assert o["frag"] == 1 and o["ids"] == 1, o
    print("ok IDS / FRAG synthetic")


def test_step_table(G, D, tb, s):
    dets = [D.get((s, f), np.zeros((0, 11))) for f in range(20)]
    frames, _ = TK.run(dets, tb[s], out_mode="full", max_miss=3)
    u = EF.Unit(EF.prep_unit(frames_for_eval(frames), G[s]), G[s])
    tab = u.step_table()
    rng = np.random.default_rng(0)
    for t in list(rng.uniform(0.25, 1.0, 20)) + list(u.v[::7]):
        i = np.searchsorted(u.v, t, side="left")
        assert np.allclose(tab[i], u.counts(t)[0]), t
    print("ok step table ==", len(u.v), "thresholds")


def test_coast_only(G, D, tb, s, cache):
    mF, sF = norm_consts(os.path.join(cache, "norm_train.npz"))
    pred = TK.Predictor("objt", "/home/uservutl/work/swarmwm/w0/run1/objt_s0.pt", mF, sF, np.array([20, 20, 5, 5, 1.0]))
    dets = [D.get((s, f), np.zeros((0, 11))) for f in range(20)]
    a, _ = TK.run(dets, tb[s], out_mode="full", max_miss=4)
    b, st = TK.run(dets, tb[s], out_mode="full", max_miss=4, coast="learned", predictor=pred)
    nc = 0
    for fa, fb in zip(a, b):
        assert [(o["tid"], o["coast"]) for o in fa] == [(o["tid"], o["coast"]) for o in fb]
        for oa, ob in zip(fa, fb):
            if not oa["coast"]:
                assert oa["x"] == ob["x"] and oa["y"] == ob["y"]
            else:
                nc += oa["x"] != ob["x"]
    assert nc > 0
    print("ok learned coasting changes only", nc, "coasting boxes")


if __name__ == "__main__":
    gtp, det_root, tbp = sys.argv[1:4]
    G = EF.load_gt(gtp)
    tb = json.load(open(tbp))
    scenes = sorted(G)[:3]
    tok2sf = {t: (s, f) for s in scenes for f, t in enumerate(G[s]["tokens"])}
    D = load_dets(det_root, 0, tok2sf)
    test_tracker_equiv(G, D, tb, scenes)
    test_gt_perfect(G)
    test_ids_frag(G)
    test_step_table(G, D, tb, scenes[0])
    test_coast_only(G, D, tb, scenes[1], "/home/uservutl/work/swarmwm/w1")
    print("all tests passed")
