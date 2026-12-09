"""Tests for Discovery-lite (A1-1b). Plain runner (pytest is not installed):
    .venv\\Scripts\\python.exe swarmbridge\\experiments\\swarmwm\\a1\\test_disc.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from discovery import DiscoveryLite  # noqa: E402
from agents import Agent, rollout, disc_quantise, episode_metrics  # noqa: E402


def _env(E=1, **kw):
    env = DiscoveryLite(E, **kw)
    env.reset(np.arange(E))
    return env


def test_reset_spacing_bounds_crn():
    env = _env(64)
    allp = np.concatenate([env.tgt, env.pos], 1)
    d = np.linalg.norm(allp[:, :, None] - allp[:, None], axis=-1)
    d[:, np.arange(12), np.arange(12)] = 9
    assert d.min() >= 0.2 and np.abs(allp).max() <= 1
    env2 = _env(64)
    assert np.array_equal(env.pos, env2.pos) and np.array_equal(env.tgt, env2.tgt)
    assert env.obs().shape == (64, 5, 19)


def _isolate(env):
    env.tgt[0] = np.array([[0.9, 0.9 - 0.25 * m] for m in range(7)])
    env.pos[0] = np.array([[-0.8 + 0.3 * i, -0.8] for i in range(5)])
    env.vel[:] = 0


def test_free_motion_drag_and_integration():
    env = _env()
    _isolate(env)
    p0 = env.pos[0, 0].copy()
    env.step(np.array([[2, 0, 0, 0, 0]]))                 # +x, force 1
    assert np.allclose(env.vel[0, 0], [0.1, 0.0])           # 0.05 per substep, 2 substeps
    assert np.allclose(env.pos[0, 0] - p0, [0.0075, 0.0])   # 0.05*0.05 + 0.1*0.05
    env.step(np.array([[0, 0, 0, 0, 0]]))
    assert np.allclose(env.vel[0, 0], [0.075, 0.0])         # drag 0.25 once per step


def test_clamp_to_arena():
    env = _env()
    _isolate(env)
    env.pos[0, 0] = [-0.99, -0.8]
    for _ in range(30):
        env.step(np.array([[1, 0, 0, 0, 0]]))
    assert env.pos[0, 0, 0] >= -1.0 and np.isclose(env.pos[0, 0, 0], -1.0)


def test_collisions_push_apart_and_targets_block():
    env = _env()
    _isolate(env)
    env.pos[0, 0] = [0.0, 0.0]
    env.pos[0, 1] = [0.09, 0.0]                             # overlap (d_min = 0.1)
    env.step(np.array([[0, 0, 0, 0, 0]]))
    assert np.linalg.norm(env.pos[0, 0] - env.pos[0, 1]) > 0.09
    env = _env()
    _isolate(env)
    env.tgt[0, 0] = [0.3, -0.2]
    env.pos[0, 0] = [0.0, -0.2]
    for _ in range(40):
        env.step(np.array([[2, 0, 0, 0, 0]]))               # push into the immovable target
    assert env.pos[0, 0, 0] < 0.3 - 0.09                     # never passes through
    assert np.allclose(env.tgt[0, 0], [0.3, -0.2])


def test_lidar_geometry():
    env = _env()
    _isolate(env)
    env.pos[0, 0] = [0.0, 0.0]
    env.tgt[0, 0] = [0.2, 0.0]                              # on ray 0 (+x)
    lid = env.lidar()[0, 0]
    assert np.isclose(lid[0], 0.15, atol=1e-6)
    env.tgt[0, 0] = [-0.2, 0.0]                             # angle pi is not one of the 15 rays -> nearest rays miss
    lid = env.lidar()[0, 0]
    assert np.isclose(lid[0], 0.35)
    env.tgt[0, 0] = [0.5, 0.0]                              # beyond range
    assert np.isclose(env.lidar()[0, 0, 0], 0.35)
    ang = 2 * np.pi * 3 / 15
    env.tgt[0, 0] = [0.3 * np.cos(ang), 0.3 * np.sin(ang)]
    assert np.isclose(env.lidar()[0, 0, 3], 0.25, atol=1e-6)


def test_covering_reward_and_respawn():
    for shared in (False, True):
        env = _env(shared_reward=shared)
        _isolate(env)
        env.tgt[0, 0] = [0.0, 0.0]
        env.pos[0, 0] = [-0.15, 0.0]
        env.pos[0, 1] = [0.15, 0.0]
        old = env.tgt[0, 0].copy()
        _, r, _ = env.step(np.zeros((1, 5), np.int64))
        exp = [1, 1, 0, 0, 0] if not shared else [1, 1, 1, 1, 1]   # shared: (1 + 1) / 2 to everyone
        assert np.allclose(r[0], exp), (shared, r)
        assert not np.allclose(env.tgt[0, 0], old)
        occ = np.vstack([env.pos[0], np.delete(env.tgt[0], 0, 0)])
        assert np.linalg.norm(occ - env.tgt[0, 0], axis=1).min() >= 0.2
        assert env.covered_count[0] == 1
    env = _env()
    _isolate(env)
    env.tgt[0, 0] = [0.0, 0.0]
    env.pos[0, 0] = [-0.15, 0.0]                            # one agent only: not covered
    _, r, _ = env.step(np.zeros((1, 5), np.int64))
    assert np.allclose(r, 0) and np.allclose(env.tgt[0, 0], [0, 0])


def test_episode_length():
    env = _env(4)
    for _ in range(100):
        env.step(np.zeros((4, 5), np.int64))
    assert env.done.all()


def test_quantiser_error_and_bits():
    x = torch.rand(1000, 19)
    x[:, :2] = x[:, :2] * 2 - 1
    x[:, 4:] *= 0.35
    q = disc_quantise(x)
    assert q.shape == (1000, 17)
    assert (q[:, :2] - x[:, :2]).abs().max() <= 1 / 256 + 1e-6
    assert (q[:, 2:] - x[:, 4:] / 0.35).abs().max() <= 1 / 32 + 1e-6
    a = Agent("obsshare", 5, 19, B=76, env="disc")
    assert a.payload_bits == 76


def test_disc_rollout_unroll_consistency_and_metrics():
    torch.manual_seed(0)
    for m in ["nocomm", "obsshare", "learned", "refc"]:
        a = Agent(m, 5, 19, B=76, env="disc")
        ro = rollout(a, "R5b4", np.arange(6), env_name="disc")
        assert ro["obs"].shape == (6, 100, 5, 19)
        lg, v = a.unroll(torch.from_numpy(ro["obs"]), torch.from_numpy(ro["act"]), torch.from_numpy(ro["held"]),
                         torch.from_numpy(ro["conf"]), torch.from_numpy(ro["bad"].astype(np.float32)))
        lp = torch.distributions.Categorical(logits=lg).log_prob(torch.from_numpy(ro["act"])).detach().numpy()
        assert np.allclose(lp, ro["logp"], atol=1e-4), m
        mt = episode_metrics(ro, a)
        if a.uses_link:
            assert abs(mt["bits_total_per_agent_step"] - (76 + 11)) < 1e-9   # header 4 + 3 + 4 at N = 5


def test_disc_behavioural_causality_link_off():
    torch.manual_seed(1)
    a = Agent("learned", 5, 19, B=76, env="disc")
    ro = rollout(a, "R0", np.arange(4), env_name="disc")
    obs, acts = torch.from_numpy(ro["obs"]), torch.from_numpy(ro["act"])
    h, c = torch.from_numpy(ro["held"]), torch.from_numpy(ro["conf"])
    l1, _ = a.unroll(obs, acts, h, c)
    obs2 = obs.clone()
    obs2[:, :, 1:] += torch.randn_like(obs2[:, :, 1:])
    l2, _ = a.unroll(obs2, acts, h, c)
    assert torch.allclose(l1[:, :, 0], l2[:, :, 0])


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
