"""Regression checks for causal rollouts and the persistent receiver table."""
from types import SimpleNamespace

import numpy as np

import planning as P


def test_packet_arrival_oosm_and_expiry():
    msg, bits = P.decoded_packet(1, 7, np.array([1., 2.]), np.array([1., 0.]), np.ones(2), 1.)
    assert bits == 96
    table, pending = P.arrive({}, [(3, msg)], 2)
    assert not table and len(pending) == 1
    table, pending = P.arrive(table, pending, 3)
    assert len(table) == 1 and not pending
    assert len(P.fuse([], table, 2.)) == 1
    assert len(P.fuse([], table, 6.01)) == 0
    old, _ = P.decoded_packet(1, 7, np.zeros(2), np.zeros(2), np.ones(2), 0.5)
    after, _ = P.arrive(table, [(4, old)], 4)
    assert after[(1, 7)][3] == 1.
    np.testing.assert_array_equal(after[(1, 7)][0], table[(1, 7)][0])
    assert table is not after


def make_scene():
    times = np.arange(20) * .5
    scene = SimpleNamespace(T=times, lastdet=[{} for _ in range(5)], kfstate={}, key_idx={})
    offsets, scales = [], []
    for sender in range(5):
        for frame in range(20):
            key = (sender, sender, frame)
            scene.lastdet[sender][frame] = {sender: key}
            scene.kfstate[key] = (np.array([10. * sender + frame, 0., 2., 0.]), np.eye(4), 3)
            scene.key_idx[key] = len(offsets)
            offsets.append(np.c_[P.C.GRID * 2, np.zeros(len(P.C.GRID))])
            scales.append(np.ones((len(P.C.GRID), 2)))
    scene.off, scene.sc = np.array(offsets), np.array(scales)
    scene.live = lambda sender, frame: {sender: {"hits": 3}}
    scene.own_estimates = lambda sender, frame, mode, mem: [
        (scene.kfstate[(sender, sender, frame)][0][:2], np.ones(2))]
    return scene


def test_future_observations_do_not_change_causal_actions():
    scene = make_scene()
    f = 2
    before = P.Forecast(scene, f, 5, "objt")
    privileged = P.Forecast(scene, f, 5, "future_obs")
    for key, (m, cov, hits) in list(scene.kfstate.items()):
        if key[2] > f:
            scene.kfstate[key] = (m + 1000, cov, hits)
    scene.T[f + 1:] += 50
    after = P.Forecast(scene, f, 5, "objt")
    np.testing.assert_array_equal(before.times, after.times)
    for a, b in zip(before.candidates, after.candidates):
        for (pa, ba), (pb, bb) in zip(a, b):
            assert ba == bb
            np.testing.assert_array_equal(pa[2], pb[2])
    a, n = P.choose(before, {}, [], 0)
    b, m = P.choose(after, {}, [], 0)
    assert n == m and (a is None) == (b is None)
    if a is not None:
        assert a[0][:2] == b[0][:2]
    changed = P.Forecast(scene, f, 5, "future_obs")
    assert not np.array_equal(privileged.times, changed.times)


def test_delivery_planning_stream_is_separate_and_deterministic():
    actual = [P.delay(0, f, 1) for f in range(20)]
    planned = [P.delay(0, f, 1, 0) for f in range(20)]
    assert actual != planned and actual == [P.delay(0, f, 1) for f in range(20)]


def test_one_step_planner_includes_delayed_delivery_tail():
    forecast = P.Forecast(make_scene(), 2, 1, "cv")
    assert forecast.decisions == 1 and forecast.steps == 3
    action, expansions = P.choose(forecast, {}, [], 0)
    assert expansions > 0
    assert action is not None


if __name__ == "__main__":
    test_packet_arrival_oosm_and_expiry()
    test_future_observations_do_not_change_causal_actions()
    test_delivery_planning_stream_is_separate_and_deterministic()
    test_one_step_planner_includes_delayed_delivery_tail()
    print("planning regression checks passed")
