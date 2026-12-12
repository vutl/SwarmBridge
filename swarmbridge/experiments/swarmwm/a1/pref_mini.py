"""A1-2 PRef step 0c part 4: PRef-mini, exact finite-budget planning diagnostic (pre-declared in
a1-2-pref-design.md section 6d).

One sender, one receiver, 2 facts over one GE forward link. Fact k switches with hazard h_k (h_1 = h, h_2 = 2h);
the sender observes switches. Reward at the start of steps 1..T = number of facts the receiver holds fresh; a
delivered send of fact k at step t makes it fresh from t + 1 (until the next switch). Receipts arrive at each step
with probability rho (independent of the state) and carry both stale bits as of the start of the previous step.
Hidden: forward link state F and the stale bits. Belief b over (F, s1, s2), index F * 4 + s1 * 2 + s2, held one
step behind exactly as in pref2/pref3: decision belief b_t is over (F_t, s(t)) after the switches at t, before the
delivery at t.

All values are exact expectations (recursion over outcomes, memoised on (t, budget left, belief rounded to
1e-12)). Policies: THR-P / THR-J (tuned threshold), MYO, LA(H) (leaf 0), ROLL(H) (leaf = tuned THR-J), OPT
(exact DP), OPT-K / OPT-KL (privileged: stale bits / stale bits and F observed at each decision), OPT-noHaz /
OPT-iidLink (re-plan each step under a simplified model, evaluated under the true model).
"""
from __future__ import annotations

import argparse
import functools
import itertools
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
OUT = os.path.join(ROOT, "runs", "swarmwm", "a1", "pref")
STATES = [(f, s1, s2) for f in range(2) for s1 in range(2) for s2 in range(2)]
THETAS = [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
RND = 12


def make_model(h, K, regime, T=10, rho=0.25, mean_loss=0.3, burst=4.0, e_good=0.01, e_bad=1.0, h2_mult=2.0):
    if regime == "GE":
        pi_b = (mean_loss - e_good) / (e_bad - e_good)
        p_bg = 1.0 / burst
        p_gb = pi_b * p_bg / (1 - pi_b)
        TM = ((1 - p_gb, p_gb), (p_bg, 1 - p_bg))
        e = (e_good, e_bad)
        pi = (1 - pi_b, pi_b)
    elif regime == "IID":
        TM = ((1.0, 0.0), (1.0, 0.0))
        e = (mean_loss, mean_loss)
        pi = (1.0, 0.0)
    else:
        raise ValueError(regime)
    return dict(h=(h, h2_mult * h), K=K, T=T, rho=rho, TM=TM, e=e, pi=pi, regime=regime)


def key(b):
    return tuple(round(x, RND) + 0.0 for x in b)


def init_belief(m):
    b = [0.0] * 8
    for f in range(2):
        b[f * 4] = m["pi"][f]
    return key(b)


# ------------------------------------------------------------------ belief transition
def step_outcomes(m, b, a, info="causal"):
    """Outcomes after action a (0 = SKIP, 1 = fact 1, 2 = fact 2) at decision belief b.
    Returns list of (prob, next decision belief, expected reward at the next step).
    info: causal (receipts w.p. rho), K (stale bits revealed at each decision), KL (stale bits and F revealed)."""
    out = {}
    rho, (h1, h2), TM, e = m["rho"], m["h"], m["TM"], m["e"]
    # receipt outcomes (about s(t), pre-delivery): None w.p. 1 - rho, else the stale bits with their marginal
    rec = [(1 - rho, None)] if rho < 1 else []
    if rho > 0:
        for s1, s2 in itertools.product(range(2), range(2)):
            p = sum(b[f * 4 + s1 * 2 + s2] for f in range(2))
            if p > 0:
                rec.append((rho * p, (s1, s2)))
    for pr, r in rec:
        bb = list(b)
        if r is not None:
            bb = [x if (STATES[i][1], STATES[i][2]) == r else 0.0 for i, x in enumerate(bb)]
            z = sum(bb)
            bb = [x / z for x in bb]
        # own send at t, delivered w.p. 1 - e_F
        nb = [0.0] * 8
        for i, x in enumerate(bb):
            if x == 0:
                continue
            f, s1, s2 = STATES[i]
            if a == 0:
                nb[i] += x
            else:
                pd = 1 - e[f]
                s_new = (0, s2) if a == 1 else (s1, 0)
                nb[f * 4 + s_new[0] * 2 + s_new[1]] += x * pd
                nb[i] += x * (1 - pd)
        # GE transition
        tb = [0.0] * 8
        for i, x in enumerate(nb):
            if x == 0:
                continue
            f, s1, s2 = STATES[i]
            for g in range(2):
                tb[g * 4 + s1 * 2 + s2] += x * TM[f][g]
        # switches at t + 1 (observed)
        for w1, w2 in itertools.product(range(2), range(2)):
            ps = (h1 if w1 else 1 - h1) * (h2 if w2 else 1 - h2)
            if ps == 0:
                continue
            sb = [0.0] * 8
            for i, x in enumerate(tb):
                if x == 0:
                    continue
                f, s1, s2 = STATES[i]
                sb[f * 4 + (1 if w1 else s1) * 2 + (1 if w2 else s2)] += x
            branches = [(1.0, sb)]
            if info in ("K", "KL"):
                branches = []
                groups = {}
                for i, x in enumerate(sb):
                    if x == 0:
                        continue
                    g = STATES[i] if info == "KL" else STATES[i][1:]
                    groups.setdefault(g, [0.0] * 8)[i] = x
                for g, v in groups.items():
                    z = sum(v)
                    branches.append((z, [x / z for x in v]))
            for pb, sbb in branches:
                rew = sum(x * ((1 - STATES[i][1]) + (1 - STATES[i][2])) for i, x in enumerate(sbb))
                kb = key(sbb)
                p = pr * ps * pb
                if p <= 0:
                    continue
                if kb in out:
                    out[kb][0] += p
                else:
                    out[kb] = [p, rew]
    return [(p, kb, rw) for kb, (p, rw) in out.items()]


class Solver:
    def __init__(self, m, info="causal"):
        self.m, self.info = m, info
        self.cache = {}
        self.n_states = 0

    def outcomes(self, b, a):
        k = (b, a)
        if k not in self.cache:
            self.cache[k] = step_outcomes(self.m, b, a, self.info)
        return self.cache[k]

    def actions(self, left):
        return [0, 1, 2] if left >= 1 else [0]

    def q(self, t, left, b, a, vfun):
        return sum(p * (rw + (vfun(t + 1, left - (a > 0), nb) if t + 1 < self.m["T"] else 0.0))
                   for p, nb, rw in self.outcomes(b, a))

    def opt(self):
        @functools.lru_cache(maxsize=None)
        def V(t, left, b):
            self.n_states += 1
            return max(self.q(t, left, b, a, V) for a in self.actions(left))
        self.V_opt = V
        return V(0, self.m["K"], init_belief(self.m))

    def evaluate(self, policy):
        @functools.lru_cache(maxsize=None)
        def V(t, left, b):
            a = policy(t, left, b) if left >= 1 else 0
            return self.q(t, left, b, a, V)
        return V(0, self.m["K"], init_belief(self.m)), V


# ------------------------------------------------------------------ policies
def scores(m, b):
    e = m["e"]
    pf = [sum(b[f * 4 + i] for i in range(4)) for f in range(2)]
    pdel = sum(pf[f] * (1 - e[f]) for f in range(2))
    pst = [sum(b[i] for i in range(8) if STATES[i][1]), sum(b[i] for i in range(8) if STATES[i][2])]
    joint = [sum(b[i] * (1 - e[STATES[i][0]]) for i in range(8) if STATES[i][k + 1]) for k in range(2)]
    return pst, pdel, joint


def thr_policy(m, theta, joint):
    def pol(t, left, b):
        pst, pdel, jt = scores(m, b)
        sc = [round(x, RND) for x in (jt if joint else [p * pdel for p in pst])]
        k = int(np.argmax(sc))
        return k + 1 if sc[k] >= theta else 0
    return pol


def myo_policy(m):
    def pol(t, left, b):
        _, _, jt = scores(m, b)
        g = [round(jt[k] * (1 - m["h"][k]), RND) for k in range(2)]
        k = int(np.argmax(g))
        return k + 1 if g[k] > 0 else 0
    return pol


def lookahead_policy(solver, H, leaf):
    """H-step expectimax under the true model, leaf value = leaf(t, left, b) (0 or tuned THR-J value)."""
    T = solver.m["T"]

    @functools.lru_cache(maxsize=None)
    def Vh(t, left, b, d):
        if t >= T:
            return 0.0
        if d == 0:
            return leaf(t, left, b)
        return max(Qh(t, left, b, a, d) for a in solver.actions(left))

    def Qh(t, left, b, a, d):
        return sum(p * (rw + Vh(t + 1, left - (a > 0), nb, d - 1)) for p, nb, rw in solver.outcomes(b, a))

    def pol(t, left, b):
        qs = [round(Qh(t, left, b, a, H), RND) for a in solver.actions(left)]
        return int(np.argmax(qs))
    return pol


def replan_policy(m_true, m_plan):
    """Re-plan at each decision with an exact DP under m_plan from the current (true-filter) belief."""
    ps = Solver(m_plan)

    @functools.lru_cache(maxsize=None)
    def V(t, left, b):
        return max(ps.q(t, left, b, a, V) for a in ps.actions(left))

    def pol(t, left, b):
        qs = [round(ps.q(t, left, b, a, V), RND) for a in ps.actions(left)]
        return int(np.argmax(qs))
    return pol


# ------------------------------------------------------------------ one cell
def run_cell(h, K, regime, T=10, rho=0.25, h2_mult=2.0):
    t0 = time.time()
    m = make_model(h, K, regime, T, rho, h2_mult=h2_mult)
    S = Solver(m)
    res = dict(h=h, K=K, regime=regime, T=T, rho=rho, h2_mult=h2_mult)
    res["OPT"] = S.opt()
    res["n_belief_states_OPT"] = S.n_states
    res["NOSEND"] = S.evaluate(lambda t, l, b: 0)[0]
    best = {}
    for name, joint in (("THR-P", False), ("THR-J", True)):
        vals = [S.evaluate(thr_policy(m, th, joint))[0] for th in THETAS]
        k = int(np.argmax(vals))
        best[name] = THETAS[k]
        res[name] = vals[k]
        res[name + "_theta"] = THETAS[k]
        res[name + "_curve"] = vals
    res["MYO"] = S.evaluate(myo_policy(m))[0]
    _, V_thr = S.evaluate(thr_policy(m, best["THR-J"], True))
    for H in (2, 3):
        res[f"LA{H}"] = S.evaluate(lookahead_policy(S, H, lambda t, l, b: 0.0))[0]
    for H in (1, 2, 3):
        res[f"ROLL{H}"] = S.evaluate(lookahead_policy(S, H, V_thr))[0]
    m_nh = dict(m, h=(0.0, 0.0))
    res["OPT-noHaz"] = S.evaluate(replan_policy(m, m_nh))[0]
    if regime == "GE":
        pb = m["pi"][1]
        m_iid = dict(m, TM=((1 - pb, pb), (1 - pb, pb)))
        res["OPT-iidLink"] = S.evaluate(replan_policy(m, m_iid))[0]
    for info in ("K", "KL"):
        res[f"OPT-{info}"] = Solver(m, info).opt()
    norm = 2 * T
    span = res["OPT"] - res["NOSEND"]
    res["per_fact_step"] = {k: v / norm for k, v in res.items()
                            if k in ("OPT", "NOSEND", "THR-P", "THR-J", "MYO", "LA2", "LA3", "ROLL1", "ROLL2", "ROLL3",
                                     "OPT-noHaz", "OPT-iidLink", "OPT-K", "OPT-KL")}
    res["gap_frac_of_span"] = {k: (res["OPT"] - res[k]) / span if span > 0 else None
                               for k in ("THR-P", "THR-J", "MYO", "LA2", "LA3", "ROLL1", "ROLL2", "ROLL3", "OPT-noHaz",
                                         "OPT-iidLink") if k in res}
    res["wall_s"] = time.time() - t0
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=10)
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--h2-mult", type=float, default=2.0, help="2.0 = pre-declared; 1.0 = post-hoc symmetric check")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    cells = list(itertools.product([0.1, 0.25], [1, 2, 3], ["GE", "IID"]))
    from multiprocessing import Pool
    with Pool(args.procs) as pool:
        rows = pool.starmap(run_cell, [(h, K, r, args.T, 0.25, args.h2_mult) for h, K, r in cells])
    name = "step0c_p4.json" if args.h2_mult == 2.0 else f"step0c_p4_posthoc_h2x{args.h2_mult:g}.json"
    json.dump(dict(design="a1-2-pref-design.md section 6d" + ("" if args.h2_mult == 2.0 else " (POST-HOC variant)"),
                   T=args.T, h2_mult=args.h2_mult, cells=rows, wall_s=time.time() - t0),
              open(os.path.join(OUT, name), "w"), indent=1)
    for r in rows:
        pf, g = r["per_fact_step"], r["gap_frac_of_span"]
        print(f"h={r['h']:.2f} K={r['K']} {r['regime']:3s} OPT={pf['OPT']:.4f} NOSEND={pf['NOSEND']:.4f} "
              + " ".join(f"{k}={g[k]:+.3f}" for k in g) + f" | OPT-K={pf['OPT-K']:.4f} OPT-KL={pf['OPT-KL']:.4f} "
              f"nb={r['n_belief_states_OPT']} {r['wall_s']:.0f}s", flush=True)
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
