"""Tests for PRef-mini (pref_mini.py). Plain runner:
    .venv\\Scripts\\python.exe swarmbridge\\experiments\\swarmwm\\a1\\test_pref_mini.py
The brute force below is an independent implementation: it propagates unnormalised hidden-state weights through
explicit random events (receipt arrival, delivery, link transition, switches) and groups them by the raw
observation, instead of using the belief update of pref_mini.step_outcomes.
"""
from __future__ import annotations

import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pref_mini as M  # noqa: E402


def _expand(m, parts, a):
    """parts: {(F, s1, s2): w}. Returns {obs: {(F, s1, s2): w}} after action a, obs = (receipt or None, switches)."""
    out = {}
    rho, (h1, h2), TM, e = m["rho"], m["h"], m["TM"], m["e"]
    for (f, s1, s2), w in parts.items():
        for arrive in (0, 1):
            pa = rho if arrive else 1 - rho
            if pa == 0:
                continue
            rec = (s1, s2) if arrive else None
            for dlv in (0, 1):
                pd = (1 - e[f]) if dlv else e[f]
                if a == 0:
                    pd = 1.0 if dlv == 0 else 0.0
                if pd == 0:
                    continue
                n1, n2 = s1, s2
                if dlv and a == 1:
                    n1 = 0
                if dlv and a == 2:
                    n2 = 0
                for g in (0, 1):
                    pg = TM[f][g]
                    if pg == 0:
                        continue
                    for w1, w2 in itertools.product((0, 1), (0, 1)):
                        ps = (h1 if w1 else 1 - h1) * (h2 if w2 else 1 - h2)
                        if ps == 0:
                            continue
                        st = (g, 1 if w1 else n1, 1 if w2 else n2)
                        grp = out.setdefault((rec, (w1, w2)), {})
                        grp[st] = grp.get(st, 0.0) + w * pa * pd * pg * ps
    return out


def _belief(parts):
    z = sum(parts.values())
    b = [0.0] * 8
    for (f, s1, s2), w in parts.items():
        b[f * 4 + s1 * 2 + s2] += w / z
    return M.key(b)


def brute(m, t, left, parts, policy=None):
    if t >= m["T"]:
        return 0.0
    acts = [0, 1, 2] if left >= 1 else [0]
    if policy is not None:
        acts = [policy(t, left, _belief(parts)) if left >= 1 else 0]
    best = -1.0
    for a in acts:
        v = 0.0
        for obs, grp in _expand(m, parts, a).items():
            v += sum(w * ((1 - s1) + (1 - s2)) for (f, s1, s2), w in grp.items())
            v += brute(m, t + 1, left - (a > 0), grp, policy)
        best = max(best, v)
    return best


def _root(m):
    return {(f, 0, 0): m["pi"][f] for f in range(2) if m["pi"][f] > 0}


def test_dp_matches_brute_force():
    for regime in ("GE", "IID"):
        for K in (1, 2):
            m = M.make_model(0.2, K, regime, T=4, rho=0.5)
            S = M.Solver(m)
            v_dp = S.opt()
            v_bf = brute(m, 0, K, _root(m))
            assert abs(v_dp - v_bf) < 1e-9, (regime, K, v_dp, v_bf)
            pol = M.thr_policy(m, 0.2, True)
            v_pe = S.evaluate(pol)[0]
            v_pb = brute(m, 0, K, _root(m), pol)
            assert abs(v_pe - v_pb) < 1e-9, (regime, K, v_pe, v_pb)
            assert v_pe <= v_dp + 1e-12


def test_orderings_and_rollout_improvement():
    m = M.make_model(0.15, 2, "GE", T=7, rho=0.25)
    S = M.Solver(m)
    opt = S.opt()
    thr = M.thr_policy(m, 0.2, True)
    v_thr, V_thr = S.evaluate(thr)
    v_roll = S.evaluate(M.lookahead_policy(S, 1, V_thr))[0]
    v_myo = S.evaluate(M.myo_policy(m))[0]
    v_no = S.evaluate(lambda t, l, b: 0)[0]
    assert v_no <= min(v_thr, v_myo) + 1e-12 and max(v_thr, v_myo, v_roll) <= opt + 1e-12
    assert v_roll >= v_thr - 1e-12                         # one-step rollout improves on its base policy
    ok = M.Solver(m, "K").opt()
    okl = M.Solver(m, "KL").opt()
    assert opt <= ok + 1e-12 <= okl + 2e-12


def test_no_budget_or_no_hazard():
    m = M.make_model(0.0, 2, "GE", T=5, rho=0.25)         # no switches: always fresh, nothing to gain
    S = M.Solver(m)
    assert abs(S.opt() - 2 * 5) < 1e-9
    m = M.make_model(0.2, 0, "GE", T=5, rho=0.25)
    S = M.Solver(m)
    assert abs(S.opt() - S.evaluate(lambda t, l, b: 0)[0]) < 1e-12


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
