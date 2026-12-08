"""Unit tests for Exp C0. Run with pytest, or as a plain script:
    .venv\\Scripts\\python.exe swarmbridge\\experiments\\swarmwm\\c0\\test_sim.py
"""
from __future__ import annotations

import dataclasses
import os
import sys
from dataclasses import replace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sim import (Params, Sim, Episode, Observation, PrivilegedObservation, OBS_FIELDS, los_clear,
                 p_link, run_episode)  # noqa: E402
from policies import make, comm_greedy  # noqa: E402

P_SMALL = Params(T=40)
CAUSAL = ["hover", "random", "patrol", "percep", "joint"]


# ---------------------------------------------------------------- causal information
def test_observation_api_has_no_future():
    sim = Sim(P_SMALL, 3)
    ob = sim.observation()
    assert isinstance(ob, Observation)
    assert tuple(f.name for f in dataclasses.fields(Observation)) == OBS_FIELDS
    Nu, Nt = P_SMALL.n_uav, P_SMALL.n_tgt
    shapes = {"uav_pos": (Nu, 2), "loc_m": (Nu, Nt, 4), "loc_P": (Nu, Nt, 4, 4), "loc_has": (Nu, Nt),
              "rx_m": (Nt, 4), "rx_P": (Nt, 4, 4), "rx_has": (Nt,), "det": (Nu, Nt)}
    for k, s in shapes.items():
        assert getattr(ob, k).shape == s, k          # no time axis, no target-truth field
    # the observation is a copy: mutating it cannot reach the simulator
    ob.uav_pos[:] = -1
    assert not np.allclose(sim.uav, -1)
    pob = sim.privileged_observation()
    assert isinstance(pob, PrivilegedObservation) and pob.future_tgt.shape == (P_SMALL.T + 1, Nt, 2)


class _TypeGuard:
    """Wraps a causal policy and fails if it is ever handed privileged information."""

    def __init__(self, inner):
        self.inner = inner
        self.privileged = False

    def reset(self, st):
        self.inner.reset(st)

    def act(self, ob):
        assert type(ob) is Observation
        return self.inner.act(ob)


def test_causal_policies_never_receive_privileged_obs():
    for name in CAUSAL:
        pol = make(name)
        assert not getattr(pol, "privileged", False), name
        run_episode(replace(P_SMALL, T=8), 5, _TypeGuard(pol))
    assert make("priv").privileged


def _actions(name, seed, t0, perturb):
    p = P_SMALL
    sim = Sim(p, seed)
    if perturb:  # different future after t0, identical past
        sim.ep._traj[t0 + 1:] = np.clip(sim.ep._traj[t0 + 1:] * 0.3 + 600.0, 0, p.L)
    pol = make(name)
    pol.reset(sim.static)
    acts = []
    for _ in range(t0 + 1):
        ob = sim.privileged_observation() if pol.privileged else sim.observation()
        v, m = pol.act(ob)
        acts.append((np.round(v, 9), list(m)))
        sim.step(v, m)
    return acts


def test_causal_policies_ignore_future_targets():
    t0 = 25
    for name in CAUSAL:
        a = _actions(name, 11, t0, False)
        b = _actions(name, 11, t0, True)
        for t in range(t0 + 1):
            assert np.array_equal(a[t][0], b[t][0]) and a[t][1] == b[t][1], (name, t)
    # sensitivity check: the privileged planner does react to the changed future
    a = _actions("priv", 11, t0, False)
    b = _actions("priv", 11, t0, True)
    assert any(not np.array_equal(a[t][0], b[t][0]) for t in range(t0 + 1))


# ------------------------------------------------------------------------ occlusion
def test_occlusion_geometry():
    c = np.array([[5.0, 0.0]])
    r = np.array([1.0])
    assert not los_clear([0, 0], [10, 0], c, r)          # through the centre
    assert not los_clear([0, 0.9], [10, 0.9], c, r)      # chord inside the disc
    assert los_clear([0, 1.1], [10, 1.1], c, r)          # passes just outside
    assert los_clear([0, 0], [3.9, 0], c, r)             # stops before the disc
    assert los_clear([6.1, 0], [10, 0], c, r)            # starts after the disc
    assert los_clear([0, 0], [0, 10], c, r)              # perpendicular, far away
    assert los_clear([0, 0], [10, 0], np.zeros((0, 2)), np.zeros(0))
    P = np.zeros((3, 1, 2))
    Q = np.array([[[10, 0], [10, 5], [0, 10]]], float)
    out = los_clear(P, Q, c, r)
    assert out.shape == (3, 3) and np.array_equal(out[0], [False, True, True])
    # two obstacles: blocked if any blocks
    c2 = np.array([[5.0, 0.0], [5.0, 5.0]])
    r2 = np.array([1.0, 1.0])
    assert not los_clear([0, 5], [10, 5], c2, r2) and los_clear([0, 2.5], [10, 2.5], c2, r2)


def test_occlusion_blocks_detection():
    p = replace(P_SMALL, n_obs=0, fov=500.0, pd_max=1.0, pd_alpha=0.0)
    sim = Sim(p, 1)
    sim.ep.obs_c = np.array([[500.0, 500.0]])
    sim.ep.obs_r = np.array([50.0])
    sim.uav[:] = [400.0, 500.0]
    sim.ep._traj[0, :] = [650.0, 500.0]                  # behind the disc
    sim.ep._traj[0, 0] = [400.0, 650.0]                  # visible
    sim.loc_has[:] = False
    sim._detect()
    assert sim.det[:, 0].all() and not sim.det[:, 1:].any()


# ------------------------------------------------------------------------- link CRN
def test_link_crn_determinism():
    e1, e2 = Episode(P_SMALL, 42), Episode(P_SMALL, 42)
    for k in ("U_link", "U_det", "Z", "_traj", "obs_c", "uav0"):
        assert np.array_equal(getattr(e1, k), getattr(e2, k)), k
    assert not np.array_equal(Episode(P_SMALL, 43).U_link, e1.U_link)
    # draws do not depend on the policy that runs
    _, s1 = run_episode(P_SMALL, 42, make("hover"))
    _, s2 = run_episode(P_SMALL, 42, make("patrol"))
    assert np.array_equal(s1.ep.U_link, s2.ep.U_link) and np.array_equal(s1.ep._traj, s2.ep._traj)
    # same policy twice -> identical trajectory of outcomes
    r1, a1 = run_episode(P_SMALL, 42, make("joint"))
    r2, a2 = run_episode(P_SMALL, 42, make("joint"))
    assert a1.log == a2.log and np.array_equal(a1.uav, a2.uav)


def test_link_outcome_uses_crn_uniform():
    p = replace(P_SMALL, link_d50=300.0, link_w=50.0)
    sim = Sim(p, 9)
    sim.loc_has[:] = True                                # pretend every UAV tracks every target
    sim.loc_P[:] = np.eye(4)
    sim.uav[:] = [[100, 100], [300, 50], [500, 500], [50, 400]]
    pl = p_link(p, sim.uav)
    msgs = [(i, j) for i in range(p.n_uav) for j in range(p.k_msg)]
    sim.step(np.zeros((p.n_uav, 2)), msgs)
    expect = sum(int(sim.ep.U_link[0, i, k] < pl[i]) for i in range(p.n_uav) for k in range(p.k_msg))
    assert sim.log["n_deliv"][0] == expect
    assert sim.log["n_msg"][0] == p.n_uav * p.k_msg


def test_message_cap_and_track_required():
    sim = Sim(P_SMALL, 2)
    sim.loc_has[:] = True
    try:
        sim.step(np.zeros((P_SMALL.n_uav, 2)), [(0, j) for j in range(P_SMALL.k_msg + 1)])
        raise AssertionError("cap not enforced")
    except ValueError:
        pass
    sim = Sim(P_SMALL, 2)
    sim.loc_has[:] = False
    try:
        sim.step(np.zeros((P_SMALL.n_uav, 2)), [(0, 0)])
        raise AssertionError("track requirement not enforced")
    except ValueError:
        pass


# ---------------------------------------------------------------- reward accounting
def test_reward_accounting():
    p = P_SMALL
    sim = Sim(p, 4)
    pol = make("patrol")
    pol.reset(sim.static)
    for t in range(p.T):
        ob = sim.observation()
        v, m = pol.act(ob)
        err = sim.receiver_error()
        ct = np.mean(np.minimum(err, p.e_cap)) / p.e_cap   # manual, before comm
        sim.step(v, m)
        L = sim.log
        assert abs(L["reward"][t] - (-L["c_track"][t] - p.lam_E * L["energy"][t] - p.lam_C * L["n_msg"][t])) < 1e-12
        assert 0.0 <= L["c_track"][t] <= 1.0
        if L["n_deliv"][t] == 0:                          # no delivery -> receiver unchanged
            assert abs(L["c_track"][t] - ct) < 1e-12
        sp = np.minimum(np.linalg.norm(v, axis=1), p.v_max)
        assert abs(L["energy"][t] - np.mean((sp / p.v_max) ** 2)) < 1e-12
        assert L["n_msg"][t] == len(m) and 0 <= L["n_deliv"][t] <= len(m)
    res, _ = run_episode(p, 4, make("patrol"))
    assert abs(res["reward"] - np.mean(sim.log["reward"])) < 1e-12


def test_no_estimate_costs_cap_and_omni_control_equalises_tracking():
    p = replace(P_SMALL, fov=1e4, pd_max=1.0, pd_alpha=0.0, sig1=0.0, n_obs=0, link_perfect=True, k_msg=12)
    sim = Sim(p, 1)
    assert np.all(np.isinf(sim.receiver_error()))
    logs = {n: run_episode(p, 1, make(n))[1].log["c_track"] for n in ("hover", "patrol", "joint")}
    assert np.allclose(logs["hover"], logs["patrol"]) and np.allclose(logs["hover"], logs["joint"])


def test_comm_greedy_respects_cap():
    sim = Sim(P_SMALL, 6)
    for _ in range(10):
        sim.step(np.zeros((P_SMALL.n_uav, 2)), [])
    sim.loc_has[:] = True
    msgs = comm_greedy(sim.observation(), P_SMALL)
    cnt = np.bincount([i for i, _ in msgs], minlength=P_SMALL.n_uav)
    assert cnt.max() <= P_SMALL.k_msg and len(set(msgs)) == len(msgs)


# ------------------------------------------------------------------ C1 predictors
def test_ou_mean_matches_monte_carlo():
    from sim import target_step
    from predictors import ou_mean_positions, ou_mean_velocity
    p = replace(P_SMALL, L=1e7, tgt_speed=5.0, tgt_rho=0.95)
    N, K = 20000, 44
    rng = np.random.default_rng(0)
    pos = np.tile([5e6, 5e6], (N, 1)).astype(float)
    v0 = np.array([3.0, -2.0])
    vel = np.tile(v0, (N, 1))
    ks = np.array([1, 3, 5, 8, 11, 15, 20, 26, 34, 44])
    mc_pos, mc_vel = {}, {}
    for t in range(1, K + 1):
        pos, vel = target_step(pos, vel, rng.standard_normal((N, 2)), p, np.zeros((0, 2)), np.zeros(0))
        if t in ks:
            mc_pos[t], mc_vel[t] = pos.copy(), vel.copy()
    mean_pos = ou_mean_positions(np.array([5e6, 5e6]), v0, p.tgt_rho, p.dt, ks)
    mean_vel = ou_mean_velocity(v0, p.tgt_rho, ks)
    for h, k in enumerate(ks):
        se = mc_pos[k].std(0) / np.sqrt(N)
        assert np.all(np.abs(mc_pos[k].mean(0) - mean_pos[h]) < 4.5 * se + 1e-9), (k, mc_pos[k].mean(0), mean_pos[h])
        sev = mc_vel[k].std(0) / np.sqrt(N)
        assert np.all(np.abs(mc_vel[k].mean(0) - mean_vel[h]) < 4.5 * sev + 1e-9)
    # CV would be off by far more than the Monte Carlo error at 44 s
    cv = np.array([5e6, 5e6]) + 44 * v0
    assert np.linalg.norm(cv - mc_pos[44].mean(0)) > 20 * np.linalg.norm(mc_pos[44].std(0) / np.sqrt(N))
    assert np.allclose(ou_mean_positions(np.zeros(2), v0, 1.0, 1.0, ks), ks[:, None] * v0)


def _priv_obs_run(p, seed, t0, perturb_mask=None):
    from policies import Planner
    from predictors import PrivObservedPredictor
    sim = Sim(p, seed)
    if perturb_mask is not None:  # change the future (t > t0) of the masked targets only
        sim.ep._traj[t0 + 1:, perturb_mask] = p.L - sim.ep._traj[t0 + 1:, perturb_mask] * 0.5
    pol = Planner("joint", pred=PrivObservedPredictor())
    assert pol.privileged
    pol.reset(sim.static)
    acts = []
    for _ in range(t0 + 1):
        v, m = pol.act(sim.privileged_observation())
        acts.append((np.round(v, 9), list(m)))
        sim.step(v, m)
    return acts, pol.pred.seen.copy()


def test_priv_observed_never_uses_unobserved_futures():
    p = replace(P_SMALL, n_tgt=20, T=40)
    t0 = 20
    base, seen = _priv_obs_run(p, 13, t0)
    assert (~seen).any() and seen.any(), "need both seen and never-seen targets by t0"
    alt, seen2 = _priv_obs_run(p, 13, t0, perturb_mask=~seen)
    assert np.array_equal(seen, seen2)
    for t in range(t0 + 1):
        assert np.array_equal(base[t][0], alt[t][0]) and base[t][1] == alt[t][1], t
    # sensitivity: the futures of observed targets are used
    alt2, _ = _priv_obs_run(p, 13, t0, perturb_mask=seen)
    assert any(not np.array_equal(base[t][0], alt2[t][0]) for t in range(t0 + 1))


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print(f"{len(fns)} tests passed")
