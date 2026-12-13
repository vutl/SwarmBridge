"""Checks for planner v3: v2 reproduction with R0/Ov2, receiver variants, validity-weighted risk, terminal value."""
from types import SimpleNamespace

import numpy as np

import coverage2 as C2
import planning as P1
import planning2 as P2
import planning3 as P

TOY = {"rx": dict(cols=[0], mu=[0.0], sd=[1.0], coef=[-1.0], intercept=1.0),
       "rx_meta": dict(cols=[0, 5], mu=[0.0, 0.0], sd=[1.0, 1.0], coef=[-1.0, 1.0], intercept=1.0)}


def rand_sets(rng, n_own=4, n_rx=6):
    own = [(rng.uniform(0, 20, 2), rng.uniform(.05, 2, 2)) for _ in range(n_own)]
    table = {}
    for k in range(n_rx):
        pkt, _ = P1.decoded_packet(int(rng.integers(1, 5)), k, rng.uniform(0, 20, 2), rng.uniform(-3, 3, 2),
                                   rng.uniform(.05, 1, 2), 0.0)
        table[(pkt[0], pkt[1])] = pkt[2:6]
    return own, table


def test_r0_receiver_and_risk_reproduce_v2():
    rng = np.random.default_rng(0)
    rx = P.parse_rx("0")
    for _ in range(20):
        own, table = rand_sets(rng)
        t = float(rng.uniform(0, 4))
        v2 = P1.fuse(own, table, t)
        tab3 = {k: v + (None,) for k, v in table.items()}
        v3 = P.fuse([(p, v, 1.0) for p, v in own], P.received(tab3, t, rx))
        assert len(v2) == len(v3)
        for a, b in zip(v2, v3):
            assert np.allclose(a[0], b[0]) and np.allclose(a[1], b[1])
        tg = [(rng.uniform(0, 20, 2), np.ones(2), float(rng.uniform(.1, 1))) for _ in range(5)]
        assert abs(P2.risk(v2, tg) - P.risk(v3, tg, weighted=False)) < 1e-12
        assert abs(P.risk(v3, tg, weighted=True) - P.risk(v3, tg, weighted=False)) < 1e-12   # u = 1


def test_validity_weighted_risk_discounts_old_far_estimates():
    tg = [(np.array([0., 0.]), np.ones(2), 1.0)]
    good = [(np.array([0.2, 0.]), np.full(2, .01), 1.0)]
    far_new = good + [(np.array([30., 0.]), np.full(2, .01), 1.0)]
    far_old = good + [(np.array([30., 0.]), np.full(2, .01), 0.2)]
    assert P.risk(far_old, tg, True) < P.risk(far_new, tg, True)
    assert abs(P.risk(far_old, tg, False) - P.risk(far_new, tg, False)) < 1e-12
    # a low-validity estimate on the target helps less than a valid one
    weak = [(np.array([0.2, 0.]), np.full(2, .01), 0.3)]
    assert P.risk(good, tg, True) < P.risk(weak, tg, True) < P.risk([], tg, True)


def test_receiver_gates_and_meta(monkeypatch):
    monkeypatch.setattr(P, "VALID", TOY)
    pkt, _ = P1.decoded_packet(2, 9, np.array([5., 0.]), np.zeros(2), np.full(2, .04), 0.0)
    tab = {(2, 9): pkt[2:6] + (None,)}
    assert len(P.received(tab, 1.0, P.parse_rx("g2"))) == 1
    assert len(P.received(tab, 3.0, P.parse_rx("g2"))) == 0
    # toy validity u = sigmoid(1 - age): 0.73 at age 0, 0.27 at age 2
    assert len(P.received(tab, 0.0, P.parse_rx("u0.5"))) == 1
    assert len(P.received(tab, 2.0, P.parse_rx("u0.5"))) == 0
    e = P.received(tab, 2.0, P.parse_rx("c0.1"))[0]
    assert abs(e[2] - 1 / (1 + np.exp(1.0))) < 1e-9
    # confidence score orders by validity first
    rx = P.parse_rx("c0.0")
    assert P.score((0, np.ones(2), 0.9), rx) > P.score((0, np.full(2, 1e-3), 0.5), rx)
    # meta: +3 bits, quantised r travels with the packet
    pl = SimpleNamespace(rx=P.parse_rx("m"))
    msg = (pkt, 100, 0.93)
    assert P.Planner.bits(pl, msg) == 103 and P.Planner.packet(pl, msg)[6] == P.quant_r(0.93)


def stub(decisions, steps, kind="objt"):
    pkt, bits = P1.decoded_packet(1, 5, np.array([0., 0.]), np.zeros(2), np.full(2, .04), 0.)
    return SimpleNamespace(frame=0, rx=0, kind=kind, decisions=decisions, steps=steps, times=np.arange(steps) * .5,
                           own=[[] for _ in range(steps)],
                           targets=[[(np.array([0., 0.]), np.full(2, .04), 1.0)] for _ in range(steps)],
                           cands=[[(pkt, bits, 1.0)] for _ in range(steps)])


def test_planner_v3_matches_v2_with_r0(monkeypatch):
    monkeypatch.setenv("PLAN_PRIO_S0", "1")
    monkeypatch.setattr(P2, "delay_scen", lambda *a, **k: 1)
    key = lambda a: None if a is None else (a[0][0], a[0][1])
    for mode in ("roll", "ex"):
        for lam in (0.0, 1.0):
            a2 = P2.Planner(stub(2, 4), {}, [], 0, lam).choose(mode)
            a3 = P.Planner(stub(2, 4), {}, [], 0, lam, P.parse_rx("0"), P.parse_obj("v2")).choose(mode)
            assert key(a2) == key(a3), (mode, lam)
    # costs equal too
    f2, f3 = stub(2, 4), stub(2, 4)
    p2 = P2.Planner(f2, {}, [], 0, 0.0)
    p3 = P.Planner(f3, {}, [], 0, 0.0, P.parse_rx("0"), P.parse_obj("v2"))
    m = f2.cands[0][0]
    assert abs(p2.rollout_cost(p2.root, m) - p3.rollout_cost(p3.root, m)) < 1e-12


def test_greedy_uses_full_window_and_tail_is_beyond_it(monkeypatch):
    monkeypatch.setattr(P2, "delay_scen", lambda *a, **k: 1)
    fc = stub(3, 5)
    pl = P.Planner(fc, {}, [], 0, 0.0, P.parse_rx("0"), P.parse_obj("v2"))
    pl.evals = 0
    pl.skip_cost(pl.root, fc.cands[0][0])
    assert pl.evals == 5 * P2.K_SCEN                          # every window step evaluated, no tail
    pl2 = P.Planner(stub(3, 5), {}, [], 0, 0.0, P.parse_rx("0"), P.parse_obj("t0.5"))
    pl2.evals = 0
    c_tail = pl2.skip_cost(pl2.root, fc.cands[0][0])
    assert pl2.evals == (5 + P.NT_TAIL) * P2.K_SCEN
    c_no = P.Planner(stub(3, 5), {}, [], 0, 0.0, P.parse_rx("0"), P.parse_obj("v2")).skip_cost(pl.root, fc.cands[0][0])
    assert c_tail >= c_no - 1e-12                              # tail adds non-negative risk
    assert P.Planner(stub(3, 5), {}, [], 0, 0.0, P.parse_rx("0"), P.parse_obj("t0")).tail(pl.root) == 0.0


def test_lambda_aware_base_respects_price(monkeypatch):
    monkeypatch.setattr(P2, "delay_scen", lambda *a, **k: 0)
    fc = stub(3, 5)
    cheap = P.Planner(fc, {}, [], 0, 0.0, P.parse_rx("0"), P.parse_obj("v2"), base="lam")
    assert cheap.base_action(1, cheap.root) is not None
    dear = P.Planner(stub(3, 5), {}, [], 0, 10.0, P.parse_rx("0"), P.parse_obj("v2"), base="lam")
    assert dear.base_action(1, dear.root) is None


def test_parse_arms():
    c = P.parse("roll-objt-H3-L0.0001-Rg2.5_c0.1-Owt0.8-Blam")
    assert c["mode"] == "roll" and c["h"] == 3 and c["rx"]["gate_age"] == 2.5 and c["rx"]["conf"] == 0.1
    assert c["obj"] == dict(weighted=True, tail=0.8, s0=None) and c["base"] == "lam"
    c = P.parse("O-OBJT-Rg3")
    assert c["mode"] == "O" and c["rx"]["gate_age"] == 3.0
    c = P.parse("q3uc-T25-Rc0.1_m")
    assert c["thr"] == 25.0 and c["rx"]["meta"]


def test_score_weighted_objective():
    c = P.parse_obj("w_sn7_t0.8")
    assert c == dict(weighted=True, tail=0.8, s0=-7.0)
    assert P.parse_obj("wt0.7") == dict(weighted=True, tail=0.7, s0=None)
    rng = np.random.default_rng(1)
    est = [(rng.uniform(0, 9, 2), rng.uniform(.01, 3, 2), float(rng.uniform(.1, 1))) for _ in range(6)]
    tg = [(rng.uniform(0, 9, 2), np.ones(2), float(rng.uniform(.1, 1))) for _ in range(4)]
    # weight 1 and no validity = v2
    assert abs(P.risk(est, tg, False, lambda e: 1.0) - P2.risk([(e[0], e[1]) for e in est], tg)) < 1e-12
    # a far false estimate with a low output score (large variance) costs less than one with a high score
    rx = P.parse_rx("0")
    wf = lambda e: P.report_weight(e, rx, -1.0)
    good = [(np.array([0., 0.]), np.full(2, .01), 1.0)]
    t1 = [(np.array([0., 0.]), np.ones(2), 1.0)]
    lo = good + [(np.array([30., 0.]), np.full(2, 50.0), 1.0)]
    hi = good + [(np.array([30., 0.]), np.full(2, .01), 1.0)]
    assert P.risk(lo, t1, False, wf) < P.risk(hi, t1, False, wf)


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
