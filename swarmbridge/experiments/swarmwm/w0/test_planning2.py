"""Regression checks for planner v2 (risk, causal in-flight belief, delayed benefits, search modes)."""
from types import SimpleNamespace

import numpy as np

import planning as P1
import planning2 as P


def test_risk_penalises_false_and_duplicate_estimates():
    tgt = [(np.array([0., 0.]), np.ones(2), 1.0)]
    good = [(np.array([0.2, 0.]), np.full(2, .01))]
    assert P.risk(good, tgt) < P.risk([], tgt)                       # covering a real target helps
    false = good + [(np.array([30., 0.]), np.full(2, .01))]
    dup = good + [(np.array([0.3, 0.]), np.full(2, .01))]
    assert P.risk(false, tgt) > P.risk(good, tgt)                    # unmatched false estimate costs c/2
    assert P.risk(dup, tgt) > P.risk(good, tgt)                      # duplicate estimate (one-to-one matching)
    unlikely = [(np.array([0., 0.]), np.ones(2), 0.05)]
    # delivering an estimate of a likely-false target does not reduce risk
    assert P.risk(good, unlikely) >= P.risk([], unlikely) - 1e-9


def test_cluster_noisy_or():
    items = [(np.array([0., 0.]), np.ones(2), .5), (np.array([.5, 0.]), np.ones(2), .5),
             (np.array([40., 0.]), np.ones(2), .3)]
    cl = P.cluster(items)
    assert len(cl) == 2
    rs = sorted(c[2] for c in cl)
    assert abs(rs[0] - .3) < 1e-9 and abs(rs[1] - .75) < 1e-9


def stub(decisions, steps, delay=1):
    pkt, bits = P1.decoded_packet(1, 5, np.array([0., 0.]), np.zeros(2), np.full(2, .04), 0.)
    fc = SimpleNamespace(frame=0, rx=0, decisions=decisions, steps=steps, times=np.arange(steps) * .5,
                         own=[[] for _ in range(steps)],
                         targets=[[(np.array([0., 0.]), np.full(2, .04), 1.0)] for _ in range(steps)],
                         cands=[[(pkt, bits, 1.0)] for _ in range(steps)])
    return fc


def test_delayed_benefit_is_not_pruned(monkeypatch):
    # every new packet takes exactly one frame: SEND and SKIP have the same step-0 risk
    monkeypatch.setattr(P, "delay_scen", lambda *a, **k: 1)
    for mode in ("greedy", "roll", "ex", "beam"):
        fc = stub(decisions=2, steps=4)
        a = P.Planner(fc, {}, [], 0, 0.0).choose(mode, width=1)
        assert a is not None, mode
    # a large rate price makes SKIP optimal (single decision: with more decisions the base policy, which ignores
    # lambda, would also send later and SEND-now can still win)
    fc = stub(decisions=1, steps=3)
    assert P.Planner(fc, {}, [], 0, 1.0).choose("roll") is None


def test_inflight_belief_ignores_realised_arrival(monkeypatch):
    """two simulator states that differ only in the hidden arrival frame of an unarrived packet give the same
    planner input and decision (the planner receives (sent frame, packet) only)."""
    pkt, _ = P1.decoded_packet(2, 9, np.array([5., 0.]), np.zeros(2), np.full(2, .04), 0.)
    pending_a = [(1, 0, pkt)]                     # (due, sent, packet): arrives at frame 1
    pending_b = [(2, 0, pkt)]                     # arrives at frame 2
    fa = stub(decisions=1, steps=3)
    fb = stub(decisions=1, steps=3)
    fa.frame = fb.frame = 1
    pa = P.Planner(fa, {}, [(s, p) for d, s, p in pending_a], 0, 0.0)
    pb = P.Planner(fb, {}, [(s, p) for d, s, p in pending_b], 0, 0.0)
    assert [q for _, q in pa.root] == [q for _, q in pb.root]
    key = lambda a: None if a is None else (a[0][0], a[0][1])
    assert key(pa.choose("roll")) == key(pb.choose("roll"))
    # remaining-delay samples respect non-arrival: sent at 0, still in flight at frame 1 -> delay >= 1
    assert all(due >= 1 for _, q in pa.root for due, _ in q)


def test_parse():
    c = P.parse("roll-cv-H3-L0.0003")
    assert c["mode"] == "roll" and c["kind"] == "cv" and c["h"] == 3 and abs(c["lam"] - 3e-4) < 1e-12
    assert P.parse("q3uc-T25")["thr"] == 25.0
    assert P.parse("beam-future_obs-H5-W2-L0")["w"] == 2
