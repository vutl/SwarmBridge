"""Tests for ext/policies.py (written before the comparison run). pytest or plain runner."""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import policies as P  # noqa: E402
import speaker_listener as S  # noqa: E402

SEEDS = np.arange(23_100_000, 23_100_000 + 300)


def test_first_sends_once():
    e = S.evaluate(P.NeverAfterFirst(), S.Cfg(B=4, loss="R3", h=0.1), SEEDS)
    assert np.all(e["raw"]["sends"] == 1)
    assert np.all(e["raw"]["spk_actions"][:, 1:] == S.SKIP)


def test_ideal_channel_bayes_and_rollout_match_always_send():
    """B = inf, no loss, d = 0, static goal: one send at t = 0 already gives the listener the goal from t = 1, so the
    return equals the original always-send task (a speaker may skip t = 0 only where sending has zero value, e.g.
    the listener already rests at the goal inside the deadband)."""
    cfg = S.Cfg(B=np.inf, loss="R1", delay=0, h=0.0)
    ra = S.evaluate(S.Always(), cfg, SEEDS)["returns"]
    for pol in (P.Bayes(0.0), P.Rollout(0.0, M=4)):
        e = S.evaluate(pol, cfg, SEEDS)
        assert (e["raw"]["spk_actions"][:, 0] >= 0).mean() > 0.97, pol.name
        assert np.allclose(e["returns"], ra), pol.name


class _Rec:
    """wraps a speaker and records (belief, held_true, fbad, filter) at every step."""
    def __init__(self, inner, cfg):
        self.inner, self.cfg, self.log = inner, cfg, []
    def __call__(self, o):
        self.log.append((P.held_belief(o, self.cfg), o["held_true"].copy(), o["fbad"].copy(),
                         P.forward_state_filter(o, self.cfg), (o["sent"][:, :o["t"]] >= 0).any(1)))
        return self.inner(o)


def test_belief_exact_on_ideal_channel():
    cfg = S.Cfg(B=np.inf, loss="R1", delay=1, h=0.1)
    rec = _Rec(S.SendOnChange(2), cfg)
    S.rollout(rec, cfg, SEEDS)
    for b, ht, *_ in rec.log:
        assert np.allclose(b.max(1), 1.0)
        assert np.all(np.argmax(b, 1) - 1 == ht)


def test_filter_prior_without_sends_and_calibration():
    cfg = S.Cfg(B=np.inf, loss="R5b4", delay=0, h=0.1)
    pi_b = cfg.regime().ge_params()[0]
    rec = _Rec(S.Never(), cfg)
    S.rollout(rec, cfg, SEEDS)
    for *_, f, _ in rec.log:
        assert np.allclose(f, pi_b)
    seeds = np.arange(23_200_000, 23_200_000 + 3000)
    rec = _Rec(S.SendOnChange(1), cfg)
    S.rollout(rec, cfg, seeds)
    pred = np.concatenate([x[3] for x in rec.log]); real = np.concatenate([x[2] for x in rec.log]).astype(float)
    assert abs(pred.mean() - real.mean()) < 0.02
    # discrimination; ACK evidence is >= 2 steps old, so P(Bad) stays within about [0.17, 0.53] under R5b4
    hi, lo = pred > 0.4, pred < 0.2
    assert hi.sum() > 100 and lo.sum() > 100
    assert real[hi].mean() > real[lo].mean() + 0.15


def test_privileged_channel_is_identity_on_iid():
    cfg = S.Cfg(B=4, loss="R3", h=0.1)
    for a, b in ((P.Bayes(0.2), P.Bayes(0.2, priv_chan=True)), (P.Rollout(0.2, M=4), P.Rollout(0.2, M=4, priv_chan=True))):
        ea, eb = S.evaluate(a, cfg, SEEDS), S.evaluate(b, cfg, SEEDS)
        assert np.array_equal(ea["raw"]["spk_actions"], eb["raw"]["spk_actions"])


def test_privileged_held_helps_bayes_in_expectation():
    cfg = S.Cfg(B=4, loss="R3", h=0.1)
    seeds = np.arange(23_300_000, 23_300_000 + 2000)
    a = S.evaluate(P.Bayes(0.2), cfg, seeds)["returns"]
    b = S.evaluate(P.Bayes(0.2, priv_held=True), cfg, seeds)["returns"]
    dlt = b - a
    assert dlt.mean() / (dlt.std(ddof=1) / np.sqrt(len(dlt))) > 2.0


def test_privileged_held_inflight_variant():
    """inflight=True is identical to the s8 _H variant at d = 0 (nothing is in flight at decision time) and, under
    delay, does not re-send packets that are still in flight: fewer sends and no lower return at B = 1."""
    seeds = np.arange(23_400_000, 23_400_000 + 1000)
    cfg0 = S.Cfg(B=2, loss="R3", h=0.05)
    a = S.rollout(P.Bayes(0.5, priv_held=True), cfg0, seeds)
    b = S.rollout(P.Bayes(0.5, priv_held=True, inflight=True), cfg0, seeds)
    assert np.array_equal(a["spk_actions"], b["spk_actions"])
    cfg = S.Cfg(B=1, loss="R1", h=0.05, delay="u")
    a = S.evaluate(P.Bayes(4, priv_held=True), cfg, seeds)
    b = S.evaluate(P.Bayes(4, priv_held=True, inflight=True), cfg, seeds)
    base = S.evaluate(P.Bayes(4), cfg, seeds)
    assert b["returns"].mean() >= a["returns"].mean()
    assert b["returns"].mean() >= base["returns"].mean() - 0.05
    assert b["raw"]["sends"].mean() <= a["raw"]["sends"].mean()


def test_ack_accounting_and_budget():
    for cfg in (S.Cfg(B=2, loss="R5b4", h=0.05, delay=1), S.Cfg(B=1, loss="R3", h=0.1, delay="u")):
        for pol in (P.Bayes(0.1), P.Rollout(0.1, M=4), P.NeverAfterFirst(), S.SendOnChange(3)):
            r = S.rollout(pol, cfg, SEEDS)
            assert np.all(r["sends"] <= cfg.B)
            assert np.all(r["acks"] == (r["arr"] < cfg.T).sum(1))
            fin = r["ack_arr"] < 10 ** 6
            assert np.all(r["ack_arr"][fin] == r["arr"][fin] + 1)


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
