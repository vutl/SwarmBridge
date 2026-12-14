# PRef transition model: one-step and filter results (prereg §4)

Date: 2026-12-15. Prereg: `pref-transition-prereg.md`. Code: `swarmbridge/experiments/swarmwm/a1/pref5.py`,
`pref5_data.py`, `pref5_fit.py`. Outputs: `runs/swarmwm/a1/pref5/{m1.json, m2.npz, fit.json, transition_eval.json}`.

## Plain flow

The receiver holds a value w of the other component, which is never observed directly. C0 is the planner's
current transition model. It treats the per-step change probability of w as the world hazard h. M1 (a
smoothed count table) and M2 (an MLP over 13 causal features) learn P(w changes next step | features) from
recorded episodes. Training uses families RFB-J, MYO and EoCR on 15M seeds. Testing uses 16M seeds, split
into four test sets:
- in-distribution: train families at train points;
- held-out policies: LT, LTB and ROLL1;
- held-out mirror point (0.03, 0.12);
- held-out regimes R5b1 and R5b16.

The test is whether the learned models predict the true w transitions better than C0, and whether plugging
them into the sender's filter tracks w better.

## One-step prediction (16M test, all decisions)

| test set | model | NLL | Brier | ECE | mean p | empirical rate |
|---|---|---|---|---|---|---|
| in-distribution | C0 | 0.1585 | 0.0327 | 0.0671 | 0.0932 | 0.0261 |
| | M1 | 0.1095 | 0.0247 | 0.0017 | 0.0246 | |
| | M2 | **0.1064** | **0.0245** | **0.0013** | 0.0265 | |
| held-out policy | C0 | 0.1614 | 0.0334 | 0.0665 | 0.0932 | 0.0267 |
| | M1 | 0.1214 | 0.0256 | 0.0060 | 0.0247 | |
| | M2 | **0.1150** | **0.0255** | **0.0048** | 0.0260 | |
| held-out mirror | C0 | 0.1406 | 0.0287 | 0.0488 | 0.0750 | 0.0262 |
| | M1 | 0.1153 | 0.0252 | 0.0046 | 0.0256 | |
| | M2 | **0.1112** | **0.0251** | **0.0044** | 0.0286 | |
| held-out regime | C0 | 0.1638 | 0.0351 | 0.0670 | 0.0950 | 0.0280 |
| | M1 | 0.1190 | 0.0265 | **0.0040** | 0.0253 | |
| | M2 | **0.1167** | **0.0264** | 0.0045 | 0.0235 | |

Per test point (62 points), M2 has the lowest NLL at 58, M1 at 3 and C0 at 1. M2 beats M1 at 59 of 62.

**Main reading.**
- C0 predicts a mean change probability of 0.093, but held w changes at an empirical rate of about 0.027.
  C0 over-predicts by about 3.5×, because a world change only moves the receiver's held w when it is
  delivered and accepted.
- Most of the gain of M1 and M2 over C0 is this calibration correction: NLL falls 25–33%, and ECE falls from
  0.05–0.07 to ≤ 0.006.
- M2's additional gain over M1 is small: NLL is 0.003–0.006 lower.
- Both models transfer to the held-out policies, the mirror point and the held-out regimes with little
  degradation.

**R3 ablation** (prereg §2: regime features). Zeroing the regime features (setting them to the training mean)
moves NLL from 0.1107 to 0.1122 and ECE from 0.0039 to 0.0102. Most of the predictive information is
therefore not regime-specific.

## Sender filter (16M test, tuned policy per family; filter run with each model's ρ path)

| test set | model | mean log p(w_true) | mean p(w_true) | move log-lik |
|---|---|---|---|---|
| in-distribution | C0 | −0.3871 | 0.7961 | −0.3022 |
| | M1 | −0.3417 | **0.8615** | −0.2647 |
| | M2 | **−0.3392** | 0.8583 | **−0.2627** |
| held-out policy | C0 | −0.3886 | 0.7958 | −0.3050 |
| | M1 | −0.3463 | **0.8611** | −0.2702 |
| | M2 | **−0.3430** | 0.8579 | **−0.2674** |
| held-out mirror | C0 | −0.3586 | 0.8186 | −0.2617 |
| | M1 | −0.3391 | **0.8635** | −0.2443 |
| | M2 | **−0.3361** | 0.8585 | **−0.2415** |
| held-out regime | C0 | −0.3817 | 0.7988 | −0.2772 |
| | M1 | −0.3424 | 0.8624 | −0.2416 |
| | M2 | **−0.3420** | **0.8625** | **−0.2413** |

With either learned ρ path, the filter puts about 6 points more probability on the true held w than with C0.
M1 and M2 are within 0.005 of each other on every set.

## Caveats and deviations

1. **The held-out policy LT is weak as a held-out test.** At 33 of 62 test points, at least two tuned
   families produce identical trajectories in the filter evaluation. The common case is LT (θ 0.5, h 5)
   behaving exactly like RFB-J (θ 0.5).
   - The one-step test data also include 2 randomly drawn parameters per family, so held-out-policy rows are
     not all duplicates.
   - LTB and ROLL1 remain genuinely different policies.
   - This is a property of the tuned pref4 policies. The code is not at fault.
2. **Deviation from prereg §8.** The prereg says the "ρ = h path reproduces pref4 bit for bit". The actual
   result is weaker:
   - the default path (no ρ model) is bit-exact with pref4 for all 12 arms;
   - the constant-ρ path is identical in ≥ 97% of episodes, not all of them, because the different
     arithmetic order produces float-level differences that can flip ties;
   - the filter with ρ = h agrees with the pref4 filter to within 1e-14.
3. Better one-step prediction does not imply better planning. The planning factorial (prereg §5; arms M1o,
   M2o, M1c, M2c, TW, PRIV, C0c, C0) is running on 18M seeds and will decide whether the calibration gain
   changes J.
