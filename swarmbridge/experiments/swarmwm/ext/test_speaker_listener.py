"""Tests for ext/speaker_listener.py. Plain runner (or pytest):
    python -I swarmbridge/experiments/swarmwm/ext/test_speaker_listener.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import speaker_listener as S  # noqa: E402

SEEDS = np.arange(23_000_000, 23_000_000 + 64)


def scalar_reference(seed, T=25):
    """Independent per-episode MPE-style loop (scalar python), always-send speaker, greedy listener."""
    lm, lp, goal, _, _ = S._episode_draws(seed, T)
    p = [float(lp[0]), float(lp[1])]; v = [0.0, 0.0]
    comm = -1; tot = 0.0
    for t in range(T):
        held = comm
        if held < 0:
            mv = 0
        else:
            tg = lm[held]
            dx = tg[0] - (p[0] + v[0] * 0.1 / 0.25); dy = tg[1] - (p[1] + v[1] * 0.1 / 0.25)
            if max(abs(dx), abs(dy)) < 0.1:
                mv = 0
            elif abs(dx) >= abs(dy):
                mv = 1 if dx < 0 else 2
            else:
                mv = 3 if dy < 0 else 4
        u = [0.0, 0.0]
        if mv == 1: u[0] = -1
        if mv == 2: u[0] = 1
        if mv == 3: u[1] = -1
        if mv == 4: u[1] = 1
        for k in range(2):                       # PettingZoo order: position first, then velocity
            p[k] += v[k] * 0.1
            v[k] = v[k] * (1 - 0.25) + u[k] * 5.0 / 1.0 * 0.1
        comm = goal                              # speaker symbol visible next step
        tot += -((p[0] - lm[goal][0]) ** 2 + (p[1] - lm[goal][1]) ** 2)
    return tot


def test_physics_values():
    p, v = S.physics(np.zeros((1, 2)), np.zeros((1, 2)), np.array([2]))
    assert np.allclose(p, 0) and np.allclose(v, [[0.5, 0]])
    p, v = S.physics(p, v, np.array([0]))
    assert np.allclose(p, [[0.05, 0]]) and np.allclose(v, [[0.375, 0]])


def test_original_task_reproduction():
    ref = np.array([scalar_reference(s) for s in SEEDS])
    nochan = S.rollout(S.Always(), S.Cfg(use_channel=False), SEEDS)["ret"]
    chan = S.rollout(S.Always(), S.Cfg(B=np.inf, loss="R1", delay=0, h=0.0), SEEDS)["ret"]
    assert np.allclose(ref, nochan, atol=1e-12)
    assert np.allclose(ref, chan, atol=1e-12)
    r = S.rollout(S.Always(), S.Cfg(), SEEDS)
    assert (r["sends"] == 25).all() and (r["bits"] == 25 * (S.BITS_PAYLOAD + S.HEADER_BITS)).all()


def test_header_constant():
    assert S.HEADER_BITS == S.CH.header_bits(2)


def test_causality():
    for pol in (S.MyopicVoI(0.3, 0.3, 1), S.SendOnChange(3), S.Periodic(3)):
        cfg = S.Cfg(loss="R3", delay=1, h=0.1, B=6)
        base = S.rollout(pol, cfg, SEEDS)
        for t0 in (3, 8, 15):
            okf, okr = base["ok_f"].copy(), base["ok_r"].copy()
            rng = np.random.default_rng(t0)
            okf[:, t0:] = rng.random(okf[:, t0:].shape) < 0.5
            okr[:, t0:] = rng.random(okr[:, t0:].shape) < 0.5
            alt = S.rollout(pol, cfg, SEEDS, ok_override=(okf, okr))
            assert np.array_equal(base["spk_actions"][:, :t0 + 1], alt["spk_actions"][:, :t0 + 1]), (pol.name, t0)
        # sanity: the override actually changes later behaviour for a feedback policy
    cfg = S.Cfg(loss="R3", delay=0, h=0.1)
    pol = S.SendOnChange(3)
    base = S.rollout(pol, cfg, SEEDS)
    okr = base["ok_r"].copy(); okr[:] = False
    alt = S.rollout(pol, cfg, SEEDS, ok_override=(base["ok_f"], okr))
    assert not np.array_equal(base["spk_actions"], alt["spk_actions"])


def test_budget():
    for B in (0, 1, 2, 4):
        for loss in ("R1", "R3", "R5b4"):
            for pol in (S.Always(), S.Periodic(2), S.SendOnChange(1), S.MyopicVoI(0.01, 0.3, 0)):
                r = S.rollout(pol, S.Cfg(B=B, loss=loss, h=0.1), SEEDS)
                assert (r["sends"] <= B).all()
    r = S.rollout(S.Always(), S.Cfg(B=4), SEEDS)
    assert (r["sends"] == 4).all()


def test_delay_semantics():
    class Once:
        def __call__(self, o): return o["goal"] if o["t"] == 0 else np.full(len(o["goal"]), S.SKIP)
    never = S.rollout(S.Never(), S.Cfg(), SEEDS)["rews"]
    for d in (0, 1, 2):
        r = S.rollout(Once(), S.Cfg(delay=d), SEEDS)
        assert (r["arr"][:, 0] == 1 + d).all()
        # listener starts moving at step 1+d, reward first differs at step 2+d (velocity 0 -> position changes next step)
        assert np.allclose(r["rews"][:, :2 + d], never[:, :2 + d])
        assert (np.abs(r["rews"][:, 2 + d] - never[:, 2 + d]) > 1e-9).mean() > 0.9
    r = S.rollout(Once(), S.Cfg(delay="u"), SEEDS)
    d_seen = r["arr"][:, 0] - 1
    assert set(np.unique(d_seen)) == {0, 1, 2}


def test_ack_semantics():
    cfg = S.Cfg(loss="R3", delay=2)
    r = S.rollout(S.Always(), cfg, SEEDS)
    INF = 10 ** 6
    acked = r["ack_arr"] < INF
    assert (r["arr"][acked] < INF).all()                     # only delivered packets are acked
    assert (r["ack_arr"][acked] == r["arr"][acked] + 1).all()  # one step after arrival
    lost = r["arr"] >= INF
    assert (r["ack_arr"][lost] >= INF).all()
    assert acked.any() and (r["arr"] < INF).sum() > acked.sum()  # reverse link also loses acks
    # speaker only sees ack when due
    seen = []
    class Spy:
        def __call__(self, o):
            seen.append((o["t"], o["acked"].copy())); return o["goal"]
    r = S.rollout(Spy(), cfg, SEEDS)
    for t, a in seen:
        assert (r["ack_arr"][a] <= t).all()


def test_loss_rates():
    seeds = np.arange(23_100_000, 23_100_000 + 1500)
    for loss, target in (("R3", 0.3), ("R5b4", 0.3), (0.3, 0.3), ("R1", 0.0)):
        r = S.rollout(S.Never(), S.Cfg(loss=loss), seeds)
        for k in ("ok_f", "ok_r"):
            rate = 1 - r[k][:, :25].mean()
            assert abs(rate - target) < 0.02, (loss, k, rate)
    # GE is bursty: P(loss at t+1 | loss at t) well above the marginal
    ok = S.rollout(S.Never(), S.Cfg(loss="R5b4"), seeds)["ok_f"][:, :25]
    l = ~ok
    assert (l[:, 1:] & l[:, :-1]).sum() / l[:, :-1].sum() > 0.6
    # forward and reverse links independent
    r = S.rollout(S.Never(), S.Cfg(loss="R3"), seeds)
    c = np.corrcoef((~r["ok_f"][:, :25]).ravel(), (~r["ok_r"][:, :25]).ravel())[0, 1]
    assert abs(c) < 0.03


def test_dynamic_goal():
    r0 = S.rollout(S.Always(), S.Cfg(h=0.0), SEEDS)
    assert (r0["goals"] == r0["goals"][:, :1]).all()
    st = S.rollout(S.Always(), S.Cfg(), SEEDS)
    assert np.array_equal(r0["ret"], st["ret"])
    seeds = np.arange(23_200_000, 23_200_000 + 800)
    g = S.rollout(S.Never(), S.Cfg(h=0.1), seeds)["goals"]
    ch = (g[:, 1:] != g[:, :-1]).mean()
    assert abs(ch - 0.1 * 2 / 3) < 0.01
    # first goal does not depend on h
    assert np.array_equal(g[:, 0], S.rollout(S.Never(), S.Cfg(h=0.0), seeds)["goals"][:, 0])


def test_baselines_sane():
    never = S.evaluate(S.Never(), S.Cfg(), SEEDS)["mean_return"]
    always = S.evaluate(S.Always(), S.Cfg(), SEEDS)["mean_return"]
    orc = S.evaluate(S.Never(), S.Cfg(), SEEDS, listener="oracle")["mean_return"]
    assert never < always <= orc + 1e-9 or never < always
    assert always > never + 5 and orc >= always - 0.5
    # lossless static: VoI and on-change send exactly once; periodic(5) five times
    cfg = S.Cfg()
    assert (S.rollout(S.MyopicVoI(0.3, 0.0, 0), cfg, SEEDS)["sends"] == 1).all()
    assert (S.rollout(S.SendOnChange(3), cfg, SEEDS)["sends"] == 1).all()
    assert (S.rollout(S.Periodic(5), cfg, SEEDS)["sends"] == 5).all()
    # under loss, feedback policies send fewer than always but more than 1 on average
    cfg = S.Cfg(loss="R3", delay=1)
    s = S.rollout(S.SendOnChange(3), cfg, SEEDS)["sends"].mean()
    assert 1 < s < 25


if __name__ == "__main__":
    fails = 0
    for k, f in sorted(globals().items()):
        if k.startswith("test_"):
            try:
                f(); print("PASS", k)
            except Exception as e:  # noqa: BLE001
                fails += 1; print("FAIL", k, repr(e))
    print("failures:", fails)
    sys.exit(1 if fails else 0)
