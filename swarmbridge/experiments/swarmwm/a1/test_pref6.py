"""Tests for pref6 (draft pre-registration 2026-12-15_cisdm/pref6-prereg.md section 7). Smoke seeds only."""
import itertools

import numpy as np
import pytest

import pref4 as P4
import pref5 as P5
import pref6 as P6
import pref_mini as PM
from pref import link_model

SEEDS = 12_950_000 + np.arange(48)          # smoke range of 0d (never used for results)
ROLLP = dict(base=("LT", (0.5, 10)), M=32)
POL = [("periodic", dict(P=3)), ("ut", dict(var="F", lo=0.0, hi=1.0)), ("ut", dict(var="v", lo=0.0, hi=1.0)),
       ("evsi", {}), ("roll", {})]


def data(hz=(0.24, 0.06), reg="R5b4", eps=0.0, seeds=SEEDS):
    return P4.make_data(seeds, hz[0], hz[1], reg, eps)


def c0c(d, K=4):
    return P5.simulate5(d, "ROLL1", ROLLP, K=K, imag="obs", record=True)


def same(a, b, keys=("J", "sends", "stale", "receipts")):
    for k in keys:
        assert np.array_equal(a[k], b[k]), k
    assert np.array_equal(a["send_log"], b["send_log"])


# ------------------------------------------------------------------ reductions to C0c
@pytest.mark.parametrize("reg,eps", [("R5b4", 0.0), ("R3", 0.0), ("R5b4", 0.2)])
def test_never_reproduces_c0c(reg, eps):
    d = data(reg=reg, eps=eps)
    ref = c0c(d)
    o = P6.simulate6(d, ROLLP, K=4, policy="never", record=True)
    same(o, ref)
    assert o["probes"].sum() == 0
    o = P6.simulate6(d, ROLLP, K=4, policy="never", probe=dict(budget="dither"), record=True)
    same(o, ref)


@pytest.mark.parametrize("policy,sense", POL)
@pytest.mark.parametrize("budget", ["strict", "credit", "dither"])
def test_kappa_inf_reproduces_c0c(policy, sense, budget):
    d = data()
    ref = c0c(d)
    o = P6.simulate6(d, ROLLP, K=4, policy=policy, sense=sense, probe=dict(kp=1e9, budget=budget), record=True)
    same(o, ref)
    assert o["probes"].sum() == 0


def test_rollout6_send_roots_match_rollout5():
    """Adding probe roots does not change the values of SKIP / SEND roots (same particles and streams)."""
    d = data()
    E, V = d["E"], d["V"]
    rng = np.random.default_rng(5)
    bel6 = rng.random((E, 2, 2, 2, V, P4.DIM))
    bel6 /= bel6.sum((2, 3, 4, 5), keepdims=True)
    bel = bel6.sum(3)
    gvk = d["gv"][:, P4.R_IDX[0], P4.K_IDX[0]]
    cver = np.full((E, 2), V - 1)
    posr = d["pos0"][:, P4.R_IDX[0]]
    left = np.full(E, 3.0)
    psi = np.full((E, 2), 0.3)
    e_l, TM, _ = link_model("R5b4")
    roots = np.tile(np.array([0, 1, 2]), (E, 1))
    t = 5
    a = P5.rollout5(bel, gvk, cver, posr, left, t, d["hz"], e_l, TM, 0.0, ROLLP["base"], 4, roots,
                    np.random.default_rng(1), M=32, imag="obs", psi=psi, rng_obs=np.random.default_rng(2))
    for kind, delay in itertools.product("LKJ", (1, 2)):
        b = P6.rollout6(bel, bel6, gvk, cver, posr, left, t, d["hz"], e_l, TM, 0.0, ROLLP["base"], 4,
                        np.concatenate([roots, np.tile(np.array([3, 4]), (E, 1))], 1), np.random.default_rng(1),
                        M=32, psi=psi, rng_obs=np.random.default_rng(2), rng_probe=np.random.default_rng(3),
                        kind=kind, kp=1 / 16, dB=0.5, delay=delay)
        assert np.array_equal(a, b[:, :3]), (kind, delay)
        assert np.isfinite(b).all()


# ------------------------------------------------------------------ probe physics
@pytest.mark.parametrize("dB,dG", [(0.0, 0.0), (0.5, 0.0), (0.5, 0.3)])
def test_outcome_probabilities_match_closed_form(dB, dG):
    e_l, _, _ = link_model("R5b4")
    P = P6.outcome_probs(e_l, dB, dG)
    assert np.allclose(P.sum(0), 1.0)
    rng = np.random.default_rng(11)
    n = 400_000
    for F, R in itertools.product(range(2), range(2)):
        dec = rng.random(n) >= e_l[F]
        o, att = P6.probe_outcome(dec, np.full(n, F == 1), np.full(n, R == 1), rng.random(n), rng.random(n), e_l,
                                  dB, dG, np.ones(n, bool))
        for k in range(3):
            p = P[k, F, R]
            se = np.sqrt(max(p * (1 - p), 1e-12) / n)
            assert abs((o == k).mean() - p) < 5 * se + 1e-9, (F, R, k)
        if dB == 0.0 and F == 1 and e_l[1] == 1.0:
            assert not (o == P6.O_B).any()                   # e_bad = 1, d_B = 0: never a Bad report
        assert ((o != P6.O_N) <= att).all()                  # a reply needs an attempt


def test_no_reply_without_responder_budget():
    e_l, _, _ = link_model("R5b4")
    n = 1000
    o, att = P6.probe_outcome(np.ones(n, bool), np.zeros(n, bool), np.zeros(n, bool), np.zeros(n), np.ones(n), e_l,
                              0.5, 0.0, np.zeros(n, bool))
    assert (o == P6.O_N).all() and not att.any()


def _enum_lik(e_l, dB, dG, F, R, o):
    """P(o | F, R) by enumerating the physical events (decode, detect, reply)."""
    dF = dB if F else dG
    branches = []                                            # (prob, outcome)
    for rep in (0, 1):
        pr = (1 - e_l[R]) if rep else e_l[R]
        branches.append(((1 - e_l[F]) * pr, P6.O_G if rep else P6.O_N))          # decoded
        branches.append((e_l[F] * dF * pr, P6.O_B if rep else P6.O_N))           # detected, not decoded
    branches.append((e_l[F] * (1 - dF), P6.O_N))                                  # neither: nothing to answer
    return sum(p for p, oo in branches if oo == o)


@pytest.mark.parametrize("kind", ["L", "K", "J"])
def test_filter_posterior_matches_bayes_enumeration(kind):
    e_l, _, _ = link_model("R5b4")
    dB, dG = 0.5, 0.0
    V, W = 3, 2
    P = P6.outcome_probs(e_l, dB, dG)
    for F, R, o in itertools.product(range(2), range(2), range(3)):
        assert np.isclose(P[o, F, R], _enum_lik(e_l, dB, dG, F, R, o))
    rng = np.random.default_rng(3)
    prior = rng.random((2, 2, V, W))
    prior /= prior.sum()
    link, know = P6.KINDS[kind]
    for o, v_rep, w_rep in itertools.product(range(3), range(V), range(W)):
        L = P6.probe_likelihood(np.array([o]), kind, P, np.array([v_rep]), np.array([w_rep]), V, W)[0]
        post = prior * L
        post /= post.sum()
        enum = np.zeros_like(prior)
        for F, R, v, w in itertools.product(range(2), range(2), range(V), range(W)):
            lk = _enum_lik(e_l, dB, dG, F, R, o) if link else 1.0
            if know and o != P6.O_N:
                lk *= float(v == v_rep and w == w_rep)
            enum[F, R, v, w] = prior[F, R, v, w] * lk
        if enum.sum() == 0:
            continue
        assert np.allclose(post, enum / enum.sum())


def _f6(V=2, W=1, regime="R5b4", E=1):
    return P6.Filter6(E, V, regime, (0.1, 0.1), 0.0, W)


def _step(f, rows=None, lik=None, delay=1):
    E = f.b.shape[0]
    z = np.zeros((E, P6.N, 2), bool)
    zi = np.zeros((E, P6.N, 2), np.int64)
    pos = np.zeros((E, P6.N, 2), np.int64)
    now = f.observe(z, zi, pos, pos, None, rows, lik, delay)
    f.predict(z, zi)
    return now


def test_filter_sequence_matches_path_enumeration():
    """Filter6 over three probes on (F, R) with link likelihoods equals the posterior from enumerating all paths;
    delay 2 equals delay 1 one step later."""
    e_l, TM, pi = link_model("R5b4")
    P = P6.outcome_probs(e_l, 0.5, 0.0)
    obs = [P6.O_G, P6.O_N, P6.O_B]
    rows = np.zeros((1, P6.N, 2), bool)
    rows[0, 0, 0] = True
    f1, f2 = _f6(), _f6()
    hist1, hist2 = [], []
    for s in range(4):
        r, lk = (rows, P6.probe_likelihood(np.array([obs[s - 1]]), "L", P, np.zeros(1, int), np.zeros(1, int), 2, 1)) \
            if 1 <= s <= 3 else (None, None)
        _step(f1, r, lk, 1)
        _step(f2, r, lk, 2)
        hist1.append(f1.b[0, 0, 0].sum((2, 3)).copy())
        hist2.append(f2.b[0, 0, 0].sum((2, 3)).copy())
    _step(f2)
    hist2.append(f2.b[0, 0, 0].sum((2, 3)).copy())

    def enum(n_obs, steps):
        """Joint (F, R) after `steps` predicts with the first n_obs outcomes (outcome i about state i + 1)."""
        post = np.zeros((2, 2))
        for path in itertools.product(range(2), repeat=2 * (steps + 1)):
            Fs, Rs = path[0::2], path[1::2]
            p = pi[Fs[0]] * pi[Rs[0]]
            for i in range(steps):
                p *= TM[Fs[i], Fs[i + 1]] * TM[Rs[i], Rs[i + 1]]
            for i in range(n_obs):
                p *= P[obs[i], Fs[i + 1], Rs[i + 1]]
            post[Fs[steps], Rs[steps]] += p
        return post / post.sum()
    for s in range(4):
        assert np.allclose(hist1[s], enum(s, s + 1)), s
    for s in range(5):
        assert np.allclose(hist2[s], enum(max(min(s - 1, 3), 0), s + 1)), s


def test_knowledge_probe_perfect_links_degenerate():
    V, W = 5, P4.DIM
    P = P6.outcome_probs(np.array([0.0, 0.0]), 0.0, 0.0)
    assert P[P6.O_G].min() == 1.0
    rng = np.random.default_rng(2)
    for kind in ("K", "J"):
        prior = rng.random((1, 2, 2, V, W)) + 0.01
        prior /= prior.sum()
        L = P6.probe_likelihood(np.array([P6.O_G]), kind, P, np.array([3]), np.array([4]), V, W)
        post = prior * L
        post /= post.sum()
        assert np.isclose(post[0].sum((0, 1, 3))[3], 1.0) and np.isclose(post[0].sum((0, 1, 2))[4], 1.0)


def test_delay2_uses_report_at_t_plus_2_only():
    e_l, _, _ = link_model("R5b4")
    P = P6.outcome_probs(e_l, 0.5, 0.0)
    rows = np.zeros((1, P6.N, 2), bool)
    rows[0, 1, 1] = True
    lk = P6.probe_likelihood(np.array([P6.O_B]), "J", P, np.array([0]), np.array([0]), 2, 1)
    f0, f1, f2 = _f6(), _f6(), _f6()
    for f in (f0, f1, f2):
        _step(f)
    _step(f0)
    n1 = _step(f1, rows, lk, 1)
    n2 = _step(f2, rows, lk, 2)
    assert n1.sum() == 1 and n2.sum() == 0
    assert np.array_equal(f2.b, f0.b)                        # t + 1: not used yet
    _step(f0)
    _step(f1)
    n2 = _step(f2)
    assert n2.sum() == 1 and n2[0, 1, 1]
    assert np.allclose(f2.b, f1.b)                           # t + 2: used, exactly as delay 1 propagated
    assert not np.allclose(f2.b, f0.b)


# ------------------------------------------------------------------ simulator accounting
@pytest.mark.parametrize("policy,sense,budget", [("periodic", dict(P=2), "strict"),
                                                 ("ut", dict(var="F", lo=0.0, hi=1.0), "strict"),
                                                 ("roll", {}, "strict"), ("periodic", dict(P=2), "credit"),
                                                 ("roll", {}, "credit"), ("periodic", dict(P=2), "dither"),
                                                 ("roll", {}, "dither")])
def test_budget_accounting_exact(policy, sense, budget):
    d = data()
    kp, kr = 1 / 8, 1 / 16
    o = P6.simulate6(d, ROLLP, K=4, policy=policy, sense=sense, probe=dict(kp=kp, kr=kr, budget=budget),
                     record=True)
    assert np.allclose(o["left_final"], o["left0"] - o["sends_agent"] - kp * o["probes_agent"] - o["paid_r"],
                       atol=1e-12, rtol=0)
    if budget == "strict":
        assert np.array_equal(o["left_final"], 4.0 - o["sends_agent"] - kp * o["probes_agent"] - o["paid_r"])
    if budget == "dither":
        assert ((o["left0"] >= 4) & (o["left0"] < 5)).all()
    if budget in ("strict", "dither"):
        assert (o["left_final"] >= 0).all()
    else:                                                    # the last send may overdraw by less than one send
        assert (o["left_final"] > -1).all()
        assert (o["sends_agent"] <= 4).all()
    assert np.allclose(o["paid_r"] / kr, np.round(o["paid_r"] / kr))
    assert o["probes_agent"].sum() > 0 or policy == "roll"
    assert (o["out_N"] + o["out_G"] + o["out_B"] == o["probes_agent"].sum(1)).all()
    pl, sl = o["probe_log"], o["send_log"]
    assert not (pl.any(2) & sl.any(2)).any()                 # a probe never sends a fact in the same slot
    assert (pl.sum(2) <= 1).all() and (sl.sum(2) <= 1).all()


def test_responder_without_budget_never_answers():
    d = data()
    o = P6.simulate6(d, ROLLP, K=4, policy="periodic", sense=dict(P=2), probe=dict(kp=1 / 8, kr=10.0))
    assert o["paid_r"].sum() == 0 and o["out_G"].sum() == 0 and o["out_B"].sum() == 0
    assert o["probes"].sum() > 0


def _perturb_after(d, t0, seed=1):
    """As test_pref5: future channel draws and receiver noise re-drawn, future switches removed."""
    g = np.random.default_rng(seed)
    e = dict(d)
    for k in ("ok_ch", "bad_ch"):
        x = d[k].copy()
        x[..., t0 + 1:] = g.random(x[..., t0 + 1:].shape) < 0.5
        e[k] = x
    x = d["sw"].copy()
    x[..., t0 + 1:] = False
    e["sw"] = x
    nu = d["nu"].copy()
    nu[..., t0 + 1:] = g.random(nu[..., t0 + 1:].shape)
    e["nu"] = nu
    return e


@pytest.mark.parametrize("policy,kind,delay", [("roll", "J", 1), ("evsi", "J", 1), ("ut", "K", 2),
                                               ("periodic", "L", 1)])
def test_causality(policy, kind, delay):
    d = data()
    t0 = 12
    pu = P6.probe_uniforms(d["seeds"])
    pu2 = tuple(x.copy() for x in pu)
    for x in pu2:
        x[..., t0 + 1:] = np.random.default_rng(9).random(x[..., t0 + 1:].shape)
    sense = dict(P=3) if policy == "periodic" else dict(var="F", lo=0.0, hi=1.0)
    kw = dict(K=4, policy=policy, sense=sense, probe=dict(kind=kind, delay=delay, kp=1 / 16), record=True)
    a = P6.simulate6(d, ROLLP, pu=pu, **kw)
    b = P6.simulate6(_perturb_after(d, t0), ROLLP, pu=pu2, **kw)
    assert np.array_equal(a["send_log"][..., :t0 + 1], b["send_log"][..., :t0 + 1])
    assert np.array_equal(a["probe_log"][..., :t0 + 1], b["probe_log"][..., :t0 + 1])


def test_policies_run_and_record():
    d = data(seeds=SEEDS[:16])
    for policy, sense in POL:
        for kind in "LKJ":
            o = P6.simulate6(d, ROLLP, K=4, policy=policy, sense=sense, probe=dict(kind=kind, kp=1 / 16, dB=0.5))
            assert np.isfinite(o["J"]).all()


# ------------------------------------------------------------------ reduced exact DP (PRef-mini + PROBE)
PR = dict(kind="J", e_rev=0.3, dB=0.5)


@pytest.mark.parametrize("regime", ["GE", "IID"])
def test_mini_noprobe_equals_pref_mini_opt(regime):
    m = PM.make_model(0.1, 2, regime, T=6)
    v_ref = PM.Solver(m).opt()
    v0 = P6.MiniSolver6(m, PR, 1 / 8, allow_probe=False).opt()
    assert np.isclose(v0, v_ref, atol=1e-9)
    v0c = P6.MiniSolver6(m, PR, 1 / 8, allow_probe=False, credit=True).opt()
    assert np.isclose(v0c, v_ref, atol=1e-9)                 # integer budget: credit = strict without probes
    v0d = P6.MiniSolver6(m, PR, 1 / 8, allow_probe=False, u=0.6).opt()
    assert np.isclose(v0d, v_ref, atol=1e-9)                 # dithered budget = strict without probes


@pytest.mark.parametrize("kind", ["L", "K", "J"])
@pytest.mark.parametrize("credit", [False, True])
def test_mini_probe_bounds(kind, credit):
    pr = dict(PR, kind=kind)
    for regime in ("GE", "IID"):
        m = PM.make_model(0.1, 2, regime, T=6)
        v0 = P6.MiniSolver6(m, pr, 1 / 8, allow_probe=False, credit=credit).opt()
        v1 = P6.MiniSolver6(m, pr, 1 / 8, credit=credit).opt()
        vkl = PM.Solver(m, info="KL").opt()
        assert v1 >= v0 - 1e-9
        assert v1 <= vkl + 1e-9
        if regime == "IID" and kind == "L":
            assert np.isclose(v1, v0, atol=1e-9)             # link information has no value under i.i.d. loss


@pytest.mark.parametrize("credit", [False, True])
def test_mini_rules_below_opt(credit):
    m = PM.make_model(0.1, 2, "GE", T=6)
    r = P6.mini_policies(m, PR, 1 / 8, credit=credit)
    for k, v in r.items():
        assert v <= r["OPT_probe"] + 1e-9, k
    assert r["OPT_probe"] >= r["OPT_noprobe"] - 1e-9


def test_ut_cooldown():
    d = data(seeds=SEEDS[:24])
    for cd in (0, 2):
        o = P6.simulate6(d, ROLLP, K=4, policy="ut", sense=dict(var="F", lo=0.0, hi=1.0, cd=cd),
                         probe=dict(kp=1 / 32), record=True)
        pl = o["probe_log"]
        gaps = [np.diff(np.nonzero(pl[e, a, k])[0]) for e in range(pl.shape[0]) for a in range(P6.N)
                for k in range(2)]
        gaps = np.concatenate([g for g in gaps if len(g)]) if any(len(g) for g in gaps) else np.zeros(0)
        assert (gaps > cd).all()
        assert pl.sum() > 0


def test_k_kind_arrival_state_independent():
    e_l, TM, pi = link_model("R5b4")
    pk = P6.k_leg_prob(e_l, TM)
    assert np.isclose(pk, (pi * (1 - e_l)).sum())
    rng = np.random.default_rng(4)
    n = 400_000
    o, att = P6.probe_outcome_k(rng.random(n), rng.random(n), pk, np.ones(n, bool))
    assert abs((o == P6.O_G).mean() - pk * pk) < 5 * np.sqrt(pk * pk * (1 - pk * pk) / n)
    assert ((o == P6.O_G) <= att).all()


@pytest.mark.parametrize("credit", [False, True])
def test_mini_knowledge_probe_below_free_knowledge(credit):
    """A K-kind probe reveals a subset of what info 'K' (stale bits at every decision, free) reveals."""
    for regime in ("GE", "IID"):
        m = PM.make_model(0.1, 2, regime, T=6)
        v1 = P6.MiniSolver6(m, dict(PR, kind="K"), 1 / 16, credit=credit).opt()
        assert v1 <= PM.Solver(m, info="K").opt() + 1e-9


def test_checkpoint_truncated_line_and_completeness(tmp_path):
    import pytest
    import pref6_plan as PP
    out = tmp_path / "x.jsonl"
    out.write_bytes(b'{"point": "a", "arm": "C0c", "block": 0}\n{"point": "a", "arm": "C0c", "bl')
    key = lambda r: (r["point"], r["arm"], r["block"])  # noqa: E731
    assert PP._read_done(str(out), key) == {("a", "C0c", 0)}
    assert out.read_bytes().endswith(b"}\n")                       # partial line cut away
    PP._check_complete(str(out), key, [("a", "C0c", 0)], "t")      # complete -> returns
    with pytest.raises(SystemExit) as e:
        PP._check_complete(str(out), key, [("a", "C0c", 0), ("a", "C0c", 1)], "t")
    assert e.value.code == 3
