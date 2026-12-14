# A-D pre-registration: learned teammate-held information transition in PRef

Pre-registered 15/12/2026, before any code or data for this study.

**Sources:**
- the 7-page update (A-D section, implementation brief), which takes precedence;
- the 19-page report (WP-C, WP-F, interpretation rules).

**Simulator and frozen arms:** pref4.py, with the 0d pilot-tuned parameters (`runs/swarmwm/a1/pref/step0d_pilot.json`).
Design history: [../2026-12-07_swarmwm/a1-2-pref-design.md](../2026-12-07_swarmwm/a1-2-pref-design.md) §8–§8i.

**Role of PRef:** a mechanism laboratory, not the main benchmark.

## 0. Question

**Question.** ROLL1 beats every tuned classical rule under strong hazard asymmetry. It loses at slow symmetric hazards
with K ≥ 4 or R3, and at K 6 / R3 under moderate asymmetry. Three candidate causes were left unseparated in §8i:
- (i) the declared w-model approximation;
- (ii) the open-loop continuation belief;
- (iii) Monte Carlo noise.

This study attributes the losses, then asks whether a learned or structured transition model of the teammate-held
information recovers them without losing the strong-asymmetry gains.

**Evidence chain required for any claim:**

transition calibration → better imagined belief → lower decision regret → higher return.

If prediction improves but return does not, that is reported as "transition accuracy is not the bottleneck".

**Claim boundary.** "A learned teammate model inside a world model" is not new (Dreaming of Others; the
Roth–Simmons–Veloso joint-belief line; Spaan / Oliehoek communication planning). The only defensible novelty is
specific: an action-conditioned model of teammate **knowledge state**, under stochastic delivery and finite budgets,
used for communication planning. See [novelty-audit.md](novelty-audit.md).

## 1. The modelled quantity

Channel (a, k): sender a carries component k of receiver R = R_IDX[a, k].

- **w** = R's held value of its **other** component 1 − k. Another sender delivers it.
- The receiver moves greedily toward (held_k, w), so w decides whether a's fact is acted on correctly.
- **Truth:** w changes between t and t + 1 iff all three hold:
  - the other component has a version newer than R holds (it switched at hazard h_{1−k});
  - the other sender sends it at t (its own policy and budget);
  - the packet is delivered (its own link).
- **Current model (C0):** w switches to a uniform other value with hazard h_{1−k}, as if the other sender always sent
  and always delivered at once. This over-predicts changes, more so when budgets are small or links are bad.
- **Causal observations of sender a about w:**
  - R's moves (`move_lik_tab`);
  - a's own receipts (indirectly, through the joint filter);
  - known constants: K, h_x, h_y, the regime, ε.

  Sender a never sees the other sender's sends or budget.

## 2. Transition models

Each model gives ρ_t = P(w_{t+1} ≠ w_t | causal features). The destination is uniform over the other W − 1 values,
the same structure as the truth for a single delivery.

**Where ρ is used** (the primary configuration uses both):
- in the sender's filter, as the prediction step on w (replacing WT);
- in the rollout, as the w-switch probability.

A rollout-only variant is a sub-diagnostic at the subset points.

| code | model | inputs |
|---|---|---|
| C0 | hazard: ρ = h_{1−k} | constants |
| M1 | classical count model, Beta-smoothed (see below) | t (5-step bins), n̂, K, h_{1−k}, regime, ε |
| M2 | MLP probabilistic transition (2 × 64, SiLU, Bernoulli head) | M1's inputs as raw values plus four history features, frozen at decision time inside rollouts |
| M2-GRU | recurrent | only if M2's residuals show unexplained temporal structure (e.g. calibration by history length) in long-memory regimes |

**M1 details:**
- ρ̂ = empirical frequency of a true w change in the training data, per cell;
- prior Beta(α h̄, α (1 − h̄)), where h̄ = h_{1−k} · p̄_del and p̄_del = the stationary delivery probability of the
  regime; α = 20;
- n̂ = the number of changes of the filter's MAP w so far: a causal estimate of the teammate's delivered sends, hence
  of its remaining budget.

**M2's four extra history features:**
- steps since the last MAP-w change;
- steps the receiver has been stationary;
- a's own receipts so far;
- a's own budget left.

**Inside rollouts:**
- t and n̂ evolve along each particle path: n̂ increases with each sampled w change;
- the other history features stay at their decision-time values (declared approximation);
- M2 is evaluated as a lookup over the (t, n̂) grid per decision row, so its cost stays comparable.

**R3 rule.** Under R3 the loss is i.i.d.: there is no persistent channel state. No model may carry a latent channel
state. The regime enters only as a constant (p̄_del).

R3 audit: under R3, an M2 gain over M1 must not come from link features. Checked by ablating the regime inputs
under R3.

## 3. Data

**Generation.** pref4 `simulate` with a new recording option (`record_w`, no change to any arm's behaviour). For
every (episode, channel, t) it records:
- the causal features above;
- the true w_t and w_{t+1};
- the filter's belief on w;
- the true teammate send and delivery (for diagnostics only; never an input).

**Teammate policies** (all three senders use the same policy in an episode). In each family the parameters are the
0d pilot-tuned value at that point plus two values drawn from its 0d grid (seeded):
- **train families:** RFB-J, MYO, EoCR;
- **held-out families:** LT, LTB (lifetime-aware) and ROLL1 (planner; base and M as tuned in 0d).

**Points:** the 44 points of 0d (7 hazard pairs × K {2, 4, 6} × {R5b4, R3}, plus 2 ε 0.2 points).

**Held-out regimes:**
- **transition data:** R5b1 and R5b16 (GE, burst 1 and 16; same e_good / e_bad as R5b4) at hazards (0.06, 0.06),
  (0.24, 0.06), (0.12, 0.03), K {2, 4, 6};
- **regime combination:** (0.03, 0.12) at every K and both regimes, never in the M1 / M2 training data. This is the
  mirror of (0.12, 0.03).

**Seeds and sizes:**
- training data: seeds 15,000,000 + …; 200 episodes per (point, family, parameter);
- held-out evaluation data: seeds 16,000,000 + …; 200 episodes per (point, family, parameter), every family including
  the held-out ones.

**Fitting:**
- M1 counts and M2 weights are fit on train families × train points only;
- M2 early stopping uses a 10% episode-grouped split of the training seeds;
- M2 inputs are normalised on training data only.

## 4. Transition evaluation (no decisions yet)

Reported on three test sets: in-distribution (train families, seeds 16M); held-out families; held-out regimes and
regime combinations.

**One-step metrics:**
- ρ NLL;
- Brier score;
- ECE (10 bins);
- reliability plots.

**Teammate-held state:**
- the filter's belief mass on the true w after each update (`p_w_true`);
- −log b(w_true);
- n-step persistence: the predicted P(no change in the next n steps) vs realised, n = 1, 5, 10.

**Movement prediction.** The one-step predictive log-likelihood of R's observed move under each model's filter.

**Per point.** All metrics also per point, and for R3 separately with the link-feature ablation.

## 5. Planning factorial (WP-C / WP-F)

The same ROLL1 planner in every arm: 0d base continuation per point, M = 256, proxy 'move', identical rollout
random streams (`rollout_rng`, CRN across arms). Arms differ only in the w transition and the imagined belief update.

| arm | w at the decision | w transition | continuation belief | access |
|---|---|---|---|---|
| C0 (= 0d ROLL1, re-run on new seeds) | filter | hazard | open-loop | causal |
| TW | **true current w** (current only) | hazard | open-loop | privileged (current w) |
| M1o | filter (M1) | M1 | open-loop | causal |
| M2o | filter (M2) | M2 | open-loop | causal |
| M1c | filter (M1) | M1 | observation-aware | causal |
| M2c | filter (M2) | M2 | observation-aware | causal |
| C0c | filter | hazard | observation-aware | causal |
| PRIV | true current (F, v, w) | hazard | open-loop | privileged (current state) |

**"True current w" (TW) exposes only w at slot t:**
- the rollout's particles get w = the true held value at t;
- F and v still come from the filter;
- future w, deliveries and observations are never read. A test perturbs everything after t and checks that the
  decision is unchanged.
- A future-information oracle is not run. If it is ever run, it is a separate, labelled privileged arm.

**Observation-aware continuation belief** (C0c, M1c, M2c).
- Per particle and channel, a normalised q(F, stale) is kept.
- After a continuation send, the receipt outcome is **sampled inside the rollout** (the sampled delivery `dv`):
  - delivered: stale mass goes to 0 and q(F) is multiplied by (1 − e_F);
  - not delivered: q(F, ·) is multiplied by e_F;
  - renormalise.
- A sampled switch makes all mass stale; F propagates by TM.
- No realised future observation is ever replayed. Tested by perturbing the true trace after t.

**Points, seeds, statistics** (as 0d):
- all 44 points; 5 confirmatory blocks × 2,000 episodes, seeds 18,000,000 + 10,000 b + e;
- paired per-episode differences; 95% t interval over the block means (df 4);
- as % of ΔV = J(REFC) − J(nocomm).

**Comparisons:**
- the best classical rule per point (0d pilot choice, re-run on the new seeds);
- C0;
- PRIV.

**Held-out regime points** (R5b1, R5b16 at the §3 subset):
- the classical rules are re-tuned on pilot seeds 17,000,000 + … with the 0d procedure;
- ROLL1's base is chosen the same way;
- then the same arms run.

**MC variance:**
- at the 12 subset points of 0d (`SUB_HZ` × K, R5b4, ε 0), C0 and the best causal arm are re-run with a second
  rollout stream (stream id 32) and with M = 512;
- the J difference between streams measures the MC contribution to each contrast;
- the per-decision SE of Q(send) − Q(SKIP) over particles is logged at 1 / 100 of decisions for every arm.

**Compute.**
- Wall time per sender-decision is reported for every arm.
- M2 uses a grid lookup per decision row, so M and particle counts stay identical across arms.

## 6. Reported per point

- J of every arm.
- Contrasts: arm − C0, arm − best classical, PRIV − arm (gap to the privileged-current planner), each with its
  interval.
- Gap recovery: (J_arm − J_C0) / (J_PRIV − J_C0), where the denominator's interval excludes 0.
- Allocation: fast / slow sends, budget left at t = 10 / 20 / 30.
- Transition metrics (§4) of the filter in the same episodes.
- MC-variance terms.

**The key reading** is split by the 0d sign groups:
- (a) the strong-asymmetry wins;
- (b) the slow-symmetric and K ≥ 4 / R3 losses;
- (c) the moderate-asymmetry K 6 / R3 losses.

Does better transition modelling turn (b) and (c) into non-negative results without lowering (a)?

## 7. Interpretation rules (fixed now)

- TW ≫ C0 but M1o / M2o ≈ C0: the current-w estimate (the filter) is the bottleneck, not the transition.
- M1o / M2o > C0, and the calibration gains go with it: the transition approximation was a cause.
- M·c > M·o: the open-loop continuation belief was a cause.
- The contrasts are inside the MC-variance terms: MC noise is a sufficient explanation for that point.
- M2 ≈ M1 on calibration and on J: no neural claim. The structured classical model is the result.
- M2 calibrates better than M1 but J does not improve: transition accuracy is not the bottleneck.
- PRIV − best causal arm stays large: the remaining gap is current-state information, and that motivates the sensing
  study (§9 of the design file), not a bigger transition model.

## 8. Tests before any non-smoke run

- **record_w off:** every frozen arm reproduces 0d exactly (same J on a smoke seed block).
- **ρ = h:** C0 through the new ρ code path equals pref4 ROLL1 bit for bit.
- **Causality:** perturbing the true trace, the switches and the other senders' actions after t leaves the decision
  at t unchanged (for TW, M1, M2, c-arms).
- **M1:** with a ρ table equal to h everywhere, the filter equals the WT filter.
- **Count model:** on synthetic data with a known ρ, M1 recovers it.
- **Observation-aware update:** on a tiny case, it matches brute-force enumeration of the receipt outcomes.
- **R3:** the filter's F belief stays degenerate.

## 9. Order of work

1. `pref5.py`, which imports pref4 (pref4 unchanged): `record_w`, the ρ code path, M1, the M2 lookup, TW / PRIV, the
   observation-aware continuation. Tests.
2. Transition data (15M / 16M seeds) → M1 and M2 fits → §4 metrics.
3. Planning factorial at the 44 points (hidden launch, 8–10 processes, resumable as in 0d).
4. MC-variance runs, then the held-out regime points.
5. Report. M2-GRU only under the §2 condition.
