"""Tests for PRef step 0d (pref4.py: per-component hazards, LT / LTB / MYO, rollout arms). Plain runner:
    .venv\\Scripts\\python.exe swarmbridge\\experiments\\swarmwm\\a1\\test_pref4.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pref2 as P2  # noqa: E402
import pref3 as P3  # noqa: E402
import pref4 as P  # noqa: E402

ROLL_SMALL = dict(base=("RFB", 0.5), M=32)


# ------------------------------------------------------------------ reproduction of pref3 at h_x = h_y
def test_data_reproduces_pref3():
    for reg, eps in (("R5b4", 0.0), ("R3", 0.2)):
        d3 = P3.make_data(np.arange(200), 0.06, reg, eps)
        d4 = P.make_data(np.arange(200), 0.06, 0.06, reg, eps)
        for k in ("pos0", "sw", "gv", "nu", "na", "ok_ch", "bad_ch"):
            assert np.array_equal(d3[k], d4[k]), (reg, k)
        assert d3["V"] == d4["V"]


def test_symmetric_reproduces_pref3():
    """Same J / sends / receipts per episode as pref3 for every shared arm (incl. RFB-J at fixed theta)."""
    for reg, eps, h in (("R5b4", 0.0, 0.06), ("R3", 0.2, 0.10), ("R5b4", 0.0, 0.15)):
        d3 = P3.make_data(np.arange(300), h, reg, eps)
        d4 = P.make_data(np.arange(300), h, h, reg, eps)
        for arm, prm, joint in [("nocomm", None, False), ("REFC", None, False), ("EoCR", 4, False),
                                ("RF", 0.2, False), ("RF", 0.2, True), ("RFB", 0.3, False), ("RFB", 0.5, True),
                                ("RFB", 0.05, True), ("REFK", 0.1, False), ("REFKL", 0.1, False)]:
            a = P3.simulate(d3, arm, prm, K=4, joint=joint)
            b = P.simulate(d4, arm, prm, K=4, joint=joint)
            for k in ("J", "sends", "receipts"):
                assert np.array_equal(a[k], b[k]), (reg, arm, prm, joint, k)


def test_move_table_matches_move_lik():
    rng = np.random.default_rng(0)
    E, V = 50, 9
    prev = rng.integers(0, P.DIM, (E, 3, 2, 2))
    step = P.ACT[rng.integers(0, 5, (E, 3, 2))]
    new = np.clip(prev + step, 0, P.DIM - 1)
    gvr = rng.integers(0, P.DIM, (E, 3, 2, V))
    for eps in (0.0, 0.2):
        a = P2.move_lik(prev, new, gvr, P.K_IDX, eps)
        b = P.move_lik_tab(prev, new, gvr, eps)
        assert np.array_equal(a, b), eps


# ------------------------------------------------------------------ filter with asymmetric hazards
def test_filter_calibrated_asymmetric():
    """RF+B filter P(stale) vs the true stale bit, per fact, at asymmetric hazards (w uses the other hazard)."""
    for hx, hy, eps in ((0.24, 0.06, 0.0), (0.03, 0.12, 0.2)):
        d = P.make_data(np.arange(1500), hx, hy, "R5b4", eps)
        r = P.simulate(d, "RFB", 0.3, K=4, record_cal=True)["cal"]
        for k in range(2):
            p, y = r["p_stale"][..., k].ravel(), r["true_stale"][..., k].ravel()
            for lo, hi in [(0.02, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 0.98)]:
                sel = (p >= lo) & (p < hi)
                if sel.sum() > 1500:
                    assert abs(p[sel].mean() - y[sel].mean()) < 0.02, (hx, hy, eps, k, lo, p[sel].mean(),
                                                                         y[sel].mean())


def test_w_model_uses_other_hazard():
    """Default w-switching hazard of channel k is the OTHER component's hazard h_{1-k} (as declared): identical to
    passing (h_y, h_x) explicitly, different from the swapped (h_x, h_y). Direction check on channel 0 (whose other
    component, y, is slow): the declared hazard scores the receiver's true held w better than the swapped one.
    (Channel 1 is a declared approximation: its held x changes only on budget-limited deliveries, slower than h_x;
    reported in the design doc, not asserted.)"""
    hx, hy = 0.24, 0.03
    d = P.make_data(np.arange(800), hx, hy, "R5b4")
    a = P.simulate(d, "RFB", 0.3, K=4, record_sends=True)
    b = P.simulate(d, "RFB", 0.3, K=4, record_sends=True, w_hz=(hy, hx))
    c = P.simulate(d, "RFB", 0.3, K=4, record_sends=True, w_hz=(hx, hy))
    assert np.array_equal(a["send_log"], b["send_log"]) and np.array_equal(a["J"], b["J"])
    assert not np.array_equal(a["send_log"], c["send_log"])
    ls = {}
    for name, wh in (("declared", None), ("swapped", (hx, hy))):
        r = P.simulate(d, "RFB", 0.3, K=4, record_cal=True, w_hz=wh)["cal"]
        ls[name] = np.log(np.maximum(r["p_w_true"][1:], 1e-12)).mean((0, 1, 2))      # per channel k
    assert ls["declared"][0] > ls["swapped"][0] + 0.05, ls


# ------------------------------------------------------------------ LT / MYO relations
def test_lifetime():
    for h in (0.0, 0.03, 0.24):
        for H in (0, 1, 5, 39):
            assert abs(P.lifetime(h, H) - sum((1 - h) ** n for n in range(1, H + 1))) < 1e-12


def test_lt_symmetric_equals_rfbj():
    d = P.make_data(np.arange(300), 0.06, 0.06, "R5b4")
    for th in (0.1, 0.5):
        for H in (5, P.H_REM):
            a = P.simulate(d, "RFB", th, K=4, record_sends=True)
            b = P.simulate(d, "LT", (th, H), K=4, record_sends=True)
            assert np.array_equal(a["J"], b["J"]), (th, H)
            assert np.array_equal(a["send_log"][..., :-1], b["send_log"][..., :-1]), (th, H)


def test_lt_H1_ranks_as_myo():
    """LT with H = 1: score S_k (1 - h_k) / (1 - hbar), so LT(theta, 1) = MYO(theta (1 - hbar)) (t < T - 1)."""
    hx, hy = 0.24, 0.06
    d = P.make_data(np.arange(300), hx, hy, "R5b4")
    hbar = (hx + hy) / 2
    for th in (0.2, 0.5, 0.9):
        a = P.simulate(d, "MYO", th * (1 - hbar), K=4, record_sends=True)
        b = P.simulate(d, "LT", (th, 1), K=4, record_sends=True)
        assert np.array_equal(a["send_log"][..., :-1], b["send_log"][..., :-1]), th
        assert np.array_equal(a["J"], b["J"]), th


# ------------------------------------------------------------------ causality
def _perturb_future(d, donor, t0, seed=7):
    """Trace and receiver noise from slot t0 on, and switches (with fresh values) from t0 + 1 on, are replaced."""
    out = dict(d)
    for k in ("bad_ch", "ok_ch", "nu", "na"):
        x = d[k].copy()
        x[..., t0:] = donor[k][..., t0:]
        out[k] = x
    sw = d["sw"].copy()
    sw[..., t0 + 1:] = donor["sw"][..., t0 + 1:]
    rng = np.random.default_rng(seed)
    E = d["E"]
    vals = np.zeros((E, P.N, 2, P.T + 1), np.int64)
    nver = np.zeros((E, P.N, 2), np.int64)
    for e in range(E):
        for r in range(P.N):
            for k in range(2):
                c0 = int(d["sw"][e, r, k, :t0 + 1].sum())
                lst = list(d["gv"][e, r, k, :c0 + 1])
                for _ in range(int(sw[e, r, k, t0 + 1:].sum())):
                    cc = int(rng.integers(0, P.DIM - 1))
                    lst.append(cc + (cc >= lst[-1]))
                vals[e, r, k, :len(lst)] = lst
                vals[e, r, k, len(lst):] = lst[-1]
                nver[e, r, k] = len(lst)
    V = max(int(nver.max()), d["V"])
    out["gv"] = vals[..., :V]
    out["V"] = V
    out["sw"] = sw
    base = dict(d)                                     # same V for both (identical float summation order)
    base["gv"] = np.concatenate([d["gv"], np.repeat(d["gv"][..., -1:], V - d["V"], -1)], -1)
    base["V"] = V
    return base, out


def test_decisions_are_causal():
    d = P.make_data(np.arange(60), 0.24, 0.06, "R5b4")
    donor = P.make_data(10 ** 6 + np.arange(60), 0.24, 0.06, "R5b4")
    arms = [("RFB", 0.3), ("RF", 0.2), ("MYO", 0.3), ("LT", (0.5, 10)), ("LTB", (0.5, P.H_REM)),
            ("ROLL1", ROLL_SMALL), ("ROLL1", dict(ROLL_SMALL, base=("LTB", (0.5, 10)), proxy="fresh"))]
    for t0 in (4, 15, 28):
        d, dp = _perturb_future(d, donor, t0)
        # the future really differs (switch values / trace), and the past does not
        assert not np.array_equal(d["sw"][..., t0 + 1:], dp["sw"][..., t0 + 1:])
        for arm, prm in arms:
            a = P.simulate(d, arm, prm, K=6, record_sends=True)["send_log"]
            b = P.simulate(dp, arm, prm, K=6, record_sends=True)["send_log"]
            assert np.array_equal(a[..., :t0 + 1], b[..., :t0 + 1]), (arm, t0)
    d2 = P.make_data(np.arange(24), 0.24, 0.06, "R5b4")
    donor2 = P.make_data(10 ** 6 + np.arange(24), 0.24, 0.06, "R5b4")
    d2, dp = _perturb_future(d2, donor2, 12)
    a = P.simulate(d2, "ROLL2", ROLL_SMALL, K=4, record_sends=True)["send_log"]
    b = P.simulate(dp, "ROLL2", ROLL_SMALL, K=4, record_sends=True)["send_log"]
    assert np.array_equal(a[..., :13], b[..., :13])


def test_rollout_stream_is_own():
    """The rollout stream depends only on the chunk's first seed, its length, t and a sub-batch id."""
    a = P.rollout_rng(np.array([5, 6, 7]), 3, 0).random(4)
    b = P.rollout_rng(np.array([5, 9, 9]), 3, 0).random(4)
    c = P.rollout_rng(np.array([5, 6, 7]), 4, 0).random(4)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


# ------------------------------------------------------------------ rollout sanity / explicit check
def _one_row(F_good=True, held=(2, 4), cur=(5, 4), w=(1, 3), pos=((0, 0), (3, 3)), V=3, regime="R5b4"):
    """Belief for one sender row with a known state: channel c holds version held_ver[c] of current cur_ver."""
    e_l, TM, pi = P.link_model(regime)
    bel = np.zeros((1, 2, 2, V, P.DIM))
    gvk = -np.ones((1, 2, V), np.int64)
    cver = np.zeros((1, 2), np.int64)
    for c in range(2):
        if held[c] == cur[c]:
            gvk[0, c, 0] = cur[c]
            vh = 0
        else:
            gvk[0, c, 0], gvk[0, c, 1] = held[c], cur[c]
            cver[0, c] = 1
            vh = 0
        f = 0 if F_good else 1
        bel[0, c, f, vh, w[c]] = 1.0
    posr = np.array([pos], np.int64)
    return bel, gvk, cver, posr, e_l, TM


def test_rollout_sanity():
    # (a) budget 0: no rollout rows, never sends
    d = P.make_data(np.arange(100), 0.24, 0.06, "R5b4")
    o = P.simulate(d, "ROLL1", ROLL_SMALL, K=0, timing=(tm := {}))
    assert o["sends"].max() == 0 and tm["n_roll"] == 0
    # (b) no switches and fresh receivers: S = 0 everywhere, never sends; direct Q: send == skip
    d0 = P.make_data(np.arange(100), 0.0, 0.0, "R5b4")
    o = P.simulate(d0, "ROLL1", ROLL_SMALL, K=4)
    assert o["sends"].max() == 0
    bel, gvk, cver, posr, e_l, TM = _one_row(held=(2, 4), cur=(2, 4))
    Q = P.rollout_q(bel, gvk, cver, posr, np.array([2]), 5, (0.0, 0.0), e_l, TM, 0.0, ("RFB", 0.5), 4,
                    np.array([[0, 1, 2]]), np.random.default_rng(1), M=256)
    assert Q[0, 1] == Q[0, 0] and Q[0, 2] == Q[0, 0]
    # (c) fact 0 certainly stale (held 2, current 5), forward link certainly Good: sending now beats waiting
    bel, gvk, cver, posr, e_l, TM = _one_row(held=(2, 4), cur=(5, 4))
    for base in (("RFB", 0.5), ("LT", (0.5, P.H_REM)), ("RFB", 2.0)):
        Q = P.rollout_q(bel, gvk, cver, posr, np.array([1]), 5, (0.03, 0.03), e_l, TM, 0.0, base, 4,
                        np.array([[0, 1]]), np.random.default_rng(2), M=4000)
        assert Q[0, 1] > Q[0, 0] + 0.5, (base, Q)
    # (d) two-step version agrees on the sign
    Q2 = P.rollout_q(bel, gvk, cver, posr, np.array([1]), 5, (0.03, 0.03), e_l, TM, 0.0, ("RFB", 0.5), 4,
                     np.array([[0, 1]]), np.random.default_rng(3), M=2000, steps=2)
    assert Q2[0, 1] > Q2[0, 0]


def test_rollout_matches_explicit():
    """No switches, i.i.d. link (e 0.3), budget 1, continuation never sends: Q(send f0) - Q(SKIP) =
    0.7 x (steps tau = t+1..T-1 with the receiver on the new target), computed by an explicit deterministic walk."""
    t = 6
    held, cur, w = (2, 4), (5, 4), (1, 3)
    pos = ((0, 0), (3, 3))
    bel, gvk, cver, posr, e_l, TM = _one_row(held=held, cur=cur, w=w, pos=pos, regime="R3")
    Q = P.rollout_q(bel, gvk, cver, posr, np.array([1]), t, (0.0, 0.0), e_l, TM, 0.0, ("RFB", 2.0), 1,
                    np.array([[0, 1, 2]]), np.random.default_rng(4), M=100000)
    # explicit: channel 0 (x component) receiver at pos[0], moves at t toward (held x, w), then toward (cur x, w)
    p = np.array(pos[0])
    p = P.greedy(p, np.array([held[0], w[0]]))                     # move at t (old value either way)
    on = 0
    for _tau in range(t + 1, P.T):
        p = P.greedy(p, np.array([cur[0], w[0]]))
        on += int((p == np.array([cur[0], w[0]])).all())
    expect = 0.7 * on
    se = on * np.sqrt(0.21 / 100000)
    assert abs((Q[0, 1] - Q[0, 0]) - expect) < 5 * se + 1e-9, (Q, expect)
    assert Q[0, 2] == Q[0, 0]                                       # fresh fact 1: sending it changes nothing


# ------------------------------------------------------------------ bookkeeping
def test_budget_and_stats():
    d = P.make_data(np.arange(150), 0.12, 0.03, "R5b4")
    for arm, prm in (("RFB", 0.02), ("LTB", (0.02, 10)), ("ROLL1", ROLL_SMALL), ("EoCR", 1)):
        o = P.simulate(d, arm, prm, K=4, record=True, record_sends=True)
        per_sender = o["send_log"].sum((2, 3))
        assert per_sender.max() <= 4, arm
        assert (o["send_log"].sum(2) <= 1).all(), arm                 # one packet per step
        assert np.allclose(o["sends_k"].sum(1), o["sends"]), arm
        assert np.allclose(o["sends_q"].sum(1), 3 * o["sends"]), arm
        used10 = o["send_log"][..., :10].sum((2, 3)).mean(1)
        assert np.allclose(o["left_t"][:, 0], 4 - used10), arm
        assert np.allclose(o["stale_k"], o["stale_steps_k"] / (3 * P.T)), arm
        assert (o["stale_runs_k"] <= o["stale_steps_k"]).all(), arm


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted((k, v) for k, v in globals().items() if k.startswith("test_") and callable(v)):
        try:
            fn()
            print("PASS", name, flush=True)
        except Exception as ex:  # noqa: BLE001
            fails += 1
            import traceback
            traceback.print_exc()
            print("FAIL", name, repr(ex), flush=True)
    print(f"{fails} failed")
    sys.exit(1 if fails else 0)
