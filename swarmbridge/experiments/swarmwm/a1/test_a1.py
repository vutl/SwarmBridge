"""Tests for the A1-0 screen (env, channel, agents). pytest is not installed in the venv; run as a script:
    .venv\\Scripts\\python.exe swarmbridge\\experiments\\swarmwm\\a1\\test_a1.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from predprey import PredPrey, STEP_PENALTY  # noqa: E402
from channel import (REGIMES, draw_trace, draw_traces, schedule, reference_events, ledger,  # noqa: E402
                     header_bits)
from agents import Agent, rollout, obs_to_bits, bits_to_obs, episode_metrics  # noqa: E402


# ------------------------------------------------------------------ environment
def test_env_reset_distinct_and_crn():
    env = PredPrey(64)
    o1 = env.reset(np.arange(64))
    cells = np.concatenate([env.pos, env.prey[:, None]], 1)
    lin = cells[..., 0] * 5 + cells[..., 1]
    assert all(len(set(r)) == 4 for r in lin)
    assert not env.on_prey().any()
    env2 = PredPrey(64)
    o2 = env2.reset(np.arange(64))
    assert np.array_equal(o1, o2) and np.array_equal(env.prey, env2.prey)


def test_env_obs_is_own_cell_only():
    env = PredPrey(1)
    env.reset([5])
    o = env.obs()
    assert o.shape == (1, 3, 27)
    for i in range(3):
        r, c = env.pos[0, i]
        assert o[0, i, r * 5 + c] == 1 and o[0, i, :25].sum() == 1
    # prey position does not enter any agent's observation unless the agent stands on it
    env2 = PredPrey(1)
    env2.reset([5])
    env2.prey[0] = (env.prey[0] + 1) % 5 if not np.any(np.all(env.pos[0] == (env.prey[0] + 1) % 5, -1)) else env.prey[0]
    assert np.array_equal(env2.obs(), o)


def test_env_reward_freeze_termination():
    env = PredPrey(1)
    env.reset([0])
    env.pos[0] = [[0, 0], [4, 4], [0, 4]]
    env.prey[0] = [0, 1]
    o, r, alive = env.step(np.array([[1, 4, 4]]))       # agent 0 moves right onto the prey
    assert env.reached[0].tolist() == [True, False, False]
    assert np.allclose(r[0], [0.0, STEP_PENALTY, STEP_PENALTY]) and o[0, 0, 25] == 1
    env.step(np.array([[2, 4, 4]]))                    # frozen: agent 0 must not move
    assert env.pos[0, 0].tolist() == [0, 1]
    env.pos[0, 1] = [0, 2]
    env.pos[0, 2] = [1, 1]
    o, r, alive = env.step(np.array([[4, 3, 0]]))
    assert env.done[0] and env.ep_len[0] == 3 and np.allclose(r[0], 0)
    o, r, alive = env.step(np.array([[0, 0, 0]]))
    assert not alive[0] and np.allclose(r[0], 0)


def test_env_time_limit():
    env = PredPrey(4, max_steps=20)
    env.reset(np.arange(4))
    for _ in range(20):
        env.step(np.full((4, 3), 4))                   # stay forever
    assert env.done.all() and (env.ep_len == 20).all()


# ------------------------------------------------------------------ moving prey (A1-1a)
def test_moving_prey_p0_equals_static():
    a, b = PredPrey(32), PredPrey(32, p_move=0.0)
    a.reset(np.arange(32)); b.reset(np.arange(32))
    rng = np.random.default_rng(0)
    for _ in range(20):
        act = rng.integers(0, 5, (32, 3))
        oa, ra, _ = a.step(act); ob, rb, _ = b.step(act)
        assert np.array_equal(oa, ob) and np.array_equal(ra, rb) and np.array_equal(a.prey, b.prey)


def test_moving_prey_rate_bounds_crn():
    for pm in (0.5, 1.0):
        env = PredPrey(400, p_move=pm)
        env.reset(np.arange(400))
        moves = []
        for t in range(20):
            before = env.prey.copy()
            alive = ~env.done
            env.step(np.full((400, 3), 4))
            assert (env.prey >= 0).all() and (env.prey <= 4).all()
            step = np.abs(env.prey - before).sum(1)
            assert (step <= 1).all()
            moves.append(env.prey_moves[alive, t] != 4)
        frac = np.concatenate(moves).mean()
        assert abs(frac - pm) < 0.02, (pm, frac)
        env2 = PredPrey(400, p_move=pm)
        env2.reset(np.arange(400))
        assert np.array_equal(env.prey_moves, env2.prey_moves)


def test_moving_prey_capture_by_prey_move():
    env = PredPrey(1, p_move=1.0)
    env.reset([0])
    env.pos[0] = [[2, 2], [4, 4], [4, 0]]
    env.prey[0] = [2, 3]
    env.prey_moves[0, 0] = 3                            # prey moves left onto agent 0, which stays
    o, r, _ = env.step(np.array([[4, 4, 4]]))
    assert env.reached[0].tolist() == [True, False, False] and r[0, 0] == 0 and o[0, 0, 25] == 1
    env.prey_moves[0, 1] = 1                            # prey moves away; agent 0 stays frozen, latched
    o, r, _ = env.step(np.array([[1, 4, 4]]))
    assert env.pos[0, 0].tolist() == [2, 2] and env.reached[0, 0] and r[0, 0] == 0 and o[0, 0, 25] == 0


def test_reflstate_inputs_are_current_ge_state():
    torch.manual_seed(3)
    a = Agent("obsshare", 3, 27, linkstate=True)
    ro = rollout(a, "R5b4", np.arange(8), p_move=1.0)
    ok, bad = draw_traces(REGIMES["R5b4"], np.arange(8), 20, 3)
    assert np.array_equal(ro["bad"], bad)
    o = torch.from_numpy(ro["obs"])
    f = a.inbox(5, o[:, 5], [o[:, k] for k in range(5)], torch.from_numpy(ro["held"]),
                torch.from_numpy(ro["conf"]), torch.from_numpy(bad.astype(np.float32)))
    f = f.reshape(8, 3, 2, -1)
    # receiver 0, first slot = teammate 1: incoming 1->0, outgoing 0->1
    assert np.allclose(f[:, 0, 0, -2].numpy(), bad[:, 5, 1, 0]) and np.allclose(f[:, 0, 0, -1].numpy(), bad[:, 5, 0, 1])
    lg, v = a.unroll(o, torch.from_numpy(ro["act"]), torch.from_numpy(ro["held"]), torch.from_numpy(ro["conf"]),
                     torch.from_numpy(bad.astype(np.float32)))
    lp = torch.distributions.Categorical(logits=lg).log_prob(torch.from_numpy(ro["act"])).detach().numpy()
    assert np.allclose(lp, ro["logp"], atol=1e-5)


# ------------------------------------------------------------------ channel statistics
def _loss_stats(reg, n=4000, T=20, N=3):
    ok, bad = draw_traces(reg, np.arange(n), T, N)
    off = ~np.eye(N, dtype=bool)
    loss = 1 - ok[:, :, off]                           # (n, T, pairs)
    runs = []
    for seq in loss.transpose(0, 2, 1).reshape(-1, T)[:3000]:
        k = 0
        for x in seq:
            if x:
                k += 1
            elif k:
                runs.append(k)
                k = 0
    lag1 = np.corrcoef(loss[:, :-1].ravel(), loss[:, 1:].ravel())[0, 1]
    return loss.mean(), np.mean(runs), lag1, bad


def test_iid_loss_rate():
    m, run, lag1, _ = _loss_stats(REGIMES["R3"])
    assert abs(m - 0.3) < 0.01, m
    assert abs(lag1) < 0.02, lag1
    assert abs(run - 1 / 0.7) < 0.05, run


def test_ge_loss_and_burst():
    for name, burst in [("R5b4", 4.0), ("R5b1", 1.0), ("R5b16", 16.0)]:
        reg = REGIMES[name]
        m, run, lag1, bad = _loss_stats(reg)
        pi_b, p_gb, p_bg = reg.ge_params()
        assert abs(m - 0.3) < (0.015 if burst < 10 else 0.04), (name, m)
        assert abs(bad.mean() - pi_b) < (0.015 if burst < 10 else 0.04), (name, bad.mean())
        # mean Bad sojourn = burst, measured on one long trace (20-step episodes censor long bursts)
        _, badL = draw_trace(reg, 7, 40000, 3)
        soj = []
        for seq in [badL[:, 0, 1], badL[:, 2, 0]]:
            k = 0
            for x in list(seq) + [False]:
                if x:
                    k += 1
                elif k:
                    soj.append(k)
                    k = 0
        assert abs(np.mean(soj) - burst) / burst < 0.08, (name, np.mean(soj))
        expected_rho = 1 - p_gb - p_bg                  # autocorrelation of the state chain
        assert np.sign(lag1) == np.sign(expected_rho) or abs(expected_rho) < 0.05, (name, lag1, expected_rho)


def test_ideal_and_none():
    ok, _ = draw_trace(REGIMES["R1"], 3, 20, 3)
    assert ok.all()
    ok, _ = draw_trace(REGIMES["R0"], 3, 20, 3)
    assert not ok[:, ~np.eye(3, dtype=bool)].any()


# ------------------------------------------------------------------ causality and CRN
def test_no_delivery_before_creation_plus_lag():
    ok, _ = draw_traces(REGIMES["R5b4"], np.arange(200), 20, 3)
    held, conf = schedule(ok)
    t = np.arange(20)[None, :, None, None]
    assert ((held < 0) | (held <= t - 1)).all()
    assert ((conf < 0) | (conf <= t - 2)).all()        # a receipt needs a round trip: >= 2 steps
    assert (held[:, 0] == -1).all()


def test_schedule_matches_event_reference():
    for name in ["R1", "R3", "R5b4", "R5b1", "R0"]:
        for W in (1, 2):
            ok, _ = draw_traces(REGIMES[name], np.arange(40), 20, 3)
            held, conf = schedule(ok, W=W)
            for e in range(40):
                h2, c2 = reference_events(ok[e], W=W)
                assert np.array_equal(held[e], h2), (name, e)
                assert np.array_equal(conf[e], c2), (name, W, e)


def test_receipt_causality_future_perturbation():
    """Receiver state at t must not change if any link outcome of packets created at s >= t is flipped."""
    rng = np.random.default_rng(0)
    ok, _ = draw_traces(REGIMES["R3"], np.arange(50), 20, 3)
    held, conf = schedule(ok)
    for t in range(1, 20):
        ok2 = ok.copy()
        flip = rng.random(ok2[:, t:].shape) < 0.5
        ok2[:, t:] ^= flip
        ok2[:, :, np.arange(3), np.arange(3)] = True
        h2, c2 = schedule(ok2)
        assert np.array_equal(held[:, :t + 1], h2[:, :t + 1])
        assert np.array_equal(conf[:, :t + 1], c2[:, :t + 1])


def test_receipt_only_through_teammate_packets():
    """i learns that j received i's packet only if a later packet from j reached i."""
    ok, _ = draw_traces(REGIMES["R5b4"], np.arange(100), 20, 3)
    # cut every j->i link for j=1, i=0 -> 0 can never confirm anything about 1
    ok[:, :, 1, 0] = False
    held, conf = schedule(ok)
    assert (conf[:, :, 0, 1] == -1).all() and (held[:, :, 0, 1] == -1).all()
    # if j got nothing from i, j's packets never confirm i
    ok2, _ = draw_traces(REGIMES["R1"], np.arange(5), 20, 3)
    ok2[:, :, 0, 2] = False
    _, conf2 = schedule(ok2)
    assert (conf2[:, :, 0, 2] == -1).all()
    assert (conf2[:, 3:, 0, 1] >= 0).all()


def test_crn_identical_across_methods_and_regimes():
    seeds = np.arange(20000, 20064)
    ok_a, _ = draw_traces(REGIMES["R3"], seeds, 20, 3)
    ok_b, _ = draw_traces(REGIMES["R3"], seeds, 20, 3)
    assert np.array_equal(ok_a, ok_b)
    torch.manual_seed(0)
    a1, a2 = Agent("obsshare", 3, 27), Agent("learned", 3, 27)
    r1 = rollout(a1, "R3", seeds)
    r2 = rollout(a2, "R3", seeds)
    assert np.array_equal(r1["ok"], r2["ok"]) and np.array_equal(r1["held"], r2["held"])
    assert np.array_equal(r1["obs"][:, 0], r2["obs"][:, 0])           # same initial positions
    # regimes share the loss uniforms: every R3 loss with u >= 0.5 ... R5 burst-1 uses the same u_loss stream
    u = np.random.default_rng([20000, 2]).random((20, 3, 3))
    assert np.array_equal(draw_trace(REGIMES["R3"], 20000, 20, 3)[0][:, 0, 1], (u >= 0.3)[:, 0, 1])


# ------------------------------------------------------------------ bit ledger
def test_header_bits():
    assert header_bits(3, 1) == 8 and header_bits(5, 1) == 11 and header_bits(5, 2) == 15


def test_bit_ledger_identity():
    ok, _ = draw_traces(REGIMES["R5b4"], np.arange(30), 20, 3)
    ep_len = np.random.default_rng(1).integers(1, 21, 30)
    L = ledger(ok, ep_len, payload_bits=7)
    assert L.packets_sent == ep_len.sum() * 3
    assert L.total_bits == L.payload_bits + L.header_bits == L.packets_sent * (7 + 8)
    assert L.bits_delivered == L.pairs_delivered * 15
    assert L.pairs_delivered <= np.clip(ep_len - 1, 0, None).sum() * 6
    L1 = ledger(np.ones_like(ok), ep_len, payload_bits=7)
    assert L1.pairs_delivered == np.clip(ep_len - 1, 0, None).sum() * 6
    L0 = ledger(ok, ep_len, 7, comm=False)
    assert L0.total_bits == 0


def test_obs_bits_roundtrip():
    env = PredPrey(32)
    o = env.reset(np.arange(32))
    b = obs_to_bits(o)
    assert b.shape[-1] == 7 and set(np.unique(b)) <= {0, 1}
    assert np.array_equal(bits_to_obs(b), o)


# ------------------------------------------------------------------ agents
def test_learned_message_is_exactly_B_bits():
    a = Agent("learned", 3, 27, B=7)
    h = torch.zeros(4, 3, 64)
    o = torch.zeros(4, 3, 27)
    _, _, _, m = a.step(h, o, None, a.inbox(0, o, [], torch.full((4, 20, 3, 3), -1), torch.full((4, 20, 3, 3), -1)))
    assert m.shape == (4, 3, 7) and set(torch.unique(m).tolist()) <= {-1.0, 1.0}


def test_behavioural_causality_link_off():
    """With the link off (R0) a comm agent's actions must not depend on teammates' private state."""
    torch.manual_seed(1)
    a = Agent("learned", 3, 27)
    seeds = np.arange(16)
    ro = rollout(a, "R0", seeds, greedy=True)
    obs = torch.from_numpy(ro["obs"])
    acts = torch.from_numpy(ro["act"])
    held, conf = torch.from_numpy(ro["held"]), torch.from_numpy(ro["conf"])
    lg1, _ = a.unroll(obs, acts, held, conf)
    obs2 = obs.clone()
    obs2[:, :, 1:] = torch.rand_like(obs2[:, :, 1:])  # perturb agents 1, 2 private observations
    acts2 = acts.clone()
    acts2[:, :, 1:] = torch.randint(0, 5, acts2[:, :, 1:].shape)
    lg2, _ = a.unroll(obs2, acts2, held, conf)
    assert torch.allclose(lg1[:, :, 0], lg2[:, :, 0])
    # with the ideal link, agent 0 does depend on teammates (sanity: the test can fail)
    ro1 = rollout(a, "R1", seeds, greedy=True)
    h1, c1 = torch.from_numpy(ro1["held"]), torch.from_numpy(ro1["conf"])
    l1, _ = a.unroll(obs, acts, h1, c1)
    l2, _ = a.unroll(obs2, acts2, h1, c1)
    assert not torch.allclose(l1[:, 2:, 0], l2[:, 2:, 0])


def test_unroll_matches_rollout_logp():
    torch.manual_seed(2)
    for m in ["nocomm", "obsshare", "learned", "refc"]:
        a = Agent(m, 3, 27)
        ro = rollout(a, "R5b4", np.arange(8))
        lg, v = a.unroll(torch.from_numpy(ro["obs"]), torch.from_numpy(ro["act"]),
                         torch.from_numpy(ro["held"]), torch.from_numpy(ro["conf"]))
        lp = torch.distributions.Categorical(logits=lg).log_prob(torch.from_numpy(ro["act"])).detach().numpy()
        assert np.allclose(lp, ro["logp"], atol=1e-5), m
        assert np.allclose(v.detach().numpy(), ro["val"], atol=1e-5), m


def test_metrics_bits():
    a = Agent("obsshare", 3, 27)
    ro = rollout(a, "R1", np.arange(8))
    m = episode_metrics(ro, a)
    assert abs(m["bits_total_per_agent_step"] - 15.0) < 1e-9
    assert abs(m["delivered_frac"] - 1.0) < 1e-9


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted((k, v) for k, v in globals().items() if k.startswith("test_") and callable(v)):
        try:
            fn()
            print("PASS", name)
        except Exception as ex:  # noqa: BLE001
            fails += 1
            import traceback
            traceback.print_exc()
            print("FAIL", name, repr(ex))
    print(f"{fails} failed")
    sys.exit(1 if fails else 0)
