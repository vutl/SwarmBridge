# Exp C1: learnable prediction headroom in the C0 simulator (direction C)

Status: DONE (08/12). The design and the decision rule (§2) were written before any C1 evaluation run; results in §3.

**Summary.**
- Replacing the planner's constant-velocity prediction with the known OU model (mean, samples, or samples with
  reflection) gains +0.003 to +0.023 reward vs C1-0. That closes 5–35% of the privileged gap G6 (+0.043 to +0.173)
  and 8–73% of the learnable gap G5 (+0.021 to +0.058).
- The learned MLP (C1-4) predicts better offline (44 s RMSE 149 m vs 161 m for the OU mean) but is no better in the
  closed loop. C1-4 minus the best known-model arm is between −0.012 and +0.004, with every CI including 0.
- Decision (pre-registered rule): a neural predictor is **not justified** in any of the 7 regimes. In H-link the
  known-model arms close 73% of G5. Elsewhere they close < 70%, but C1-4 does not beat them.
- Most of G5 is aleatoric. Knowing where an observed OU target will really be in 10–44 s is information about future
  noise: the noise-only prediction floor at 44 s is 137 m (s = 5) and 219 m (s = 8). No causal predictor can recover
  it.
- G6 − G5 (+0.02 to +0.12) comes from information about never-observed targets and the receiver's actual error. That
  part is not learnable at all.
- About half of the "privileged − CA-MPC" margin reported in C0 is therefore not prediction headroom.
- Code: `swarmbridge/experiments/swarmwm/c0/` (`predictors.py`, `run_c1.py`, `train_c1_mlp.py`, tests in `test_sim.py`).
- Outputs: `runs/swarmwm/c1/`.
- Reproduce: `train_c1_mlp.py`, then `run_c1.py --arms C1-2,C1-3,C1-1,C1-5` and `run_c1.py --arms C1-4`
  (`--analyse-only` re-runs the analysis).
- Tests: 13 pass. Two are new: the OU conditional mean matches a 20k-path Monte Carlo of `sim.target_step` at all
  10 look-ahead times; and C1-5 is bit-identical when the futures of never-observed targets change, while it reacts
  when observed targets' futures change.
- `sim.target_step` was factored out of `Episode`. The trajectory and link-draw hash is unchanged.

## 1. Question

C0 found a large privileged margin: knowing future target trajectories adds +0.04 to +0.17 reward over the causal
communication-aware flight MPC. Reviewer point (3) on bfb7ed97 noted that the causal planner extrapolates constant
velocity (CV) over a 44 s look-ahead, although targets follow an OU velocity with rho = 0.95, so
E[v_{t+k} | v_t] = rho^k v_t. C1 asks how much of the privileged margin comes from this mis-specified prediction, and
how much from information no causal predictor can have.

## 2. Design (fixed before running)

**Held fixed.**
- Controller: the C0 communication-aware flight MPC (`joint` in the code), with greedy communication.
- Communication rule, centralised observation access, message budget and energy/comm costs.
- Candidate set, horizon (10 macro-steps, 44 s), coordination and grid belief.
- The receiver-error model. Its stale-error growth uses the receiver's own CV-KF covariance. This mirrors what the
  receiver actually does: the receiver is a CV Kalman filter in the simulator.

**Changed.** Only the predicted future target positions used inside planning. These feed:
- detection geometry (range, FoV, line of sight) and therefore delivery probability;
- goal candidates;
- for C1-5 only, which targets count as located.

The causal planner never extrapolates the receiver mean. The only receiver-mean extrapolation in the code is in the
fully privileged planner, where it models the receiver's CV filter and is correct as such.

| Arm | Target prediction inside planning |
|---|---|
| C1-0 | CV extrapolation of the fleet-best track (the C0 planner; numbers reused from C0 after a bit-identity check) |
| C1-1 | Known OU conditional mean: x_t + dt·sum_{j=1..k} rho^j v̂_t, with border mirroring and obstacle push-out applied to the mean |
| C1-2 | OU stochastic rollouts: M = 8 samples, initial state drawn from the track covariance, true OU noise, positions clipped to the area (as in C1-0). Detection probability averaged over samples |
| C1-3 | As C1-2, but each rollout step uses the simulator's own `target_step` (border and obstacle reflection) |
| C1-4 | Small learned predictor (numpy-inference MLP, trained with torch on CPU) on track-history features only. Trained on simulator rollouts from seeds 5000+ (disjoint from evaluation seeds 1000–1029) |
| C1-5 | PRIVILEGED: true future positions for every target observed at least once so far (counted as located); never-observed targets use C1-1 |
| C1-6 | PRIVILEGED full best-found reference from C0 (`priv_best`): best per-episode outcome over the privileged MPC and all C0 controllers (same code and seeds) |

**Regimes.** M-bscenter, M-base, U5, H-link, H-dense, H-fleet3 and NC-perfect-link. 30 paired episodes each,
seeds 1000–1029, with common random numbers as in C0.

**Measures.**
- Reward difference vs C1-0, with 95% bootstrap CI over episodes (10k resamples).
- Fraction of the privileged gap closed, (arm − C1-0) / (C1-6 − C1-0), also reported relative to the learnable
  gap (C1-5 − C1-0).
- Controller time per step.

**Decision rule (pre-registered).**
- Let G5 = mean(C1-5 − C1-0) per regime: the gap reachable by perfect prediction of observed targets.
- If the best of C1-1..C1-3 closes >= 70% of G5 in a regime, a neural predictor is **not justified** in C0 for that
  regime: the known-model predictor already captures most of what prediction can buy.
- If C1-1..C1-3 close < 70% and C1-4 closes significantly more (paired CI vs the best of C1-1..C1-3 excludes 0), a
  learned predictor is justified for that regime.
- Regimes where G5 has a CI including 0 are reported as "no learnable prediction headroom".

## 3. Results

### 3.1 Offline prediction error (held-out seeds 5900–5909; written after training, before the closed-loop run)

**Learned predictor (C1-4).**
- Architecture: MLP 18 -> 128 -> 128 -> 20, predicting displacement at the 10 look-ahead times.
- Inputs: fleet-best velocity, 3 past velocity differences, position relative to the borders, nearest-obstacle
  direction and distance, track std, and the known regime constants s and rho.
- Training data: 321k located-track samples from patrol and random flight in the 7 C1 regimes, seeds 5000–5039.
- Early stopping on seeds 5900–5909 selected epoch 1. Validation MSE rises afterwards: the samples are highly
  correlated within episodes.
- Weights: `runs/swarmwm/c1/c1_mlp.npz`. Offline table: `c1_mlp_offline.json`.

RMSE of the predicted target position [m] at look-ahead 1 / 11 / 44 s, from the fleet-best track (82k samples):

| Data | CV (C1-0) | OU mean + mirror/push-out (C1-1) | MLP (C1-4) |
|---|---|---|---|
| all 7 regimes | 19.4 / 63.1 / 230.8 | 18.9 / 56.3 / 160.8 | 17.7 / 52.1 / 149.0 |
| M-bscenter | 19.2 / 55.3 / 202.2 | 18.9 / 49.7 / 140.3 | 17.3 / 45.7 / 133.9 |
| M-base (= H-link = NC-perfect-link offline: same targets and flight) | 17.8 / 53.7 / 198.3 | 17.4 / 48.4 / 144.1 | 16.4 / 45.4 / 136.0 |
| U5 | 18.5 / 54.3 / 193.3 | 17.9 / 48.3 / 133.6 | 16.7 / 44.8 / 126.7 |
| H-dense | 21.3 / 79.9 / 293.6 | 20.6 / 70.6 / 201.1 | 19.7 / 65.2 / 182.2 |
| H-fleet3 | 22.5 / 82.2 / 299.4 | 21.8 / 72.6 / 202.7 | 20.7 / 66.7 / 181.8 |

**Reading.**
- The OU mean cuts the 44 s error by about 30% vs CV.
- The MLP cuts it by a further 5–10%. Where this comes from (borders and obstacles, or smoothing the noisy velocity
  estimate) was not decomposed.
- All predictors stay far from the truth at long horizons: an OU target's position at 44 s is mostly unpredictable
  noise.

### 3.2 Closed-loop results (30 paired episodes per regime, seeds 1000–1029; 95% bootstrap CI over episodes)

- C1-0 = C0 `joint` and C1-6 = C0 `priv_best`, reused. The bit-identity of the CV path was checked at run start.
- Wall time: 4,207 s for C1-1/2/3/5 and 458 s for C1-4, on 6 processes. MLP training took 2 x ~4 min.
- Total about 83 min of compute.
- Files: `runs/swarmwm/c1/c1_summary.json`, `c1_contrasts.csv`, `c1_episodes_*.csv`.

**Reward difference vs C1-0** (C1-0 column = absolute reward):

| Regime | C1-0 | C1-1 OU mean | C1-2 OU samples | C1-3 OU + reflection | C1-4 MLP | C1-5 PRIV observed | C1-6 PRIV best-found |
|---|---|---|---|---|---|---|---|
| M-bscenter | −0.554 | +0.010 [−0.004, +0.025] | +0.010 [−0.008, +0.029] | +0.010 [−0.005, +0.025] | +0.005 [−0.010, +0.019] | +0.055 [+0.040, +0.069] | +0.173 [+0.155, +0.190] |
| M-base | −0.639 | +0.017 [+0.001, +0.034] | +0.023 [+0.005, +0.042] | +0.021 [+0.006, +0.037] | +0.017 [−0.000, +0.036] | +0.052 [+0.037, +0.069] | +0.089 [+0.072, +0.107] |
| U5 | −0.614 | +0.011 [−0.000, +0.022] | −0.001 [−0.017, +0.015] | +0.003 [−0.011, +0.015] | +0.008 [−0.005, +0.022] | +0.039 [+0.028, +0.051] | +0.079 [+0.069, +0.089] |
| H-link | −0.760 | +0.011 [+0.004, +0.018] | +0.015 [+0.009, +0.021] | +0.014 [+0.007, +0.021] | +0.009 [+0.002, +0.015] | +0.021 [+0.014, +0.027] | +0.043 [+0.035, +0.052] |
| H-dense | −0.770 | +0.005 [−0.004, +0.015] | +0.013 [+0.004, +0.023] | +0.005 [−0.005, +0.016] | +0.017 [+0.005, +0.028] | +0.056 [+0.045, +0.065] | +0.084 [+0.075, +0.093] |
| H-fleet3 | −0.833 | +0.004 [−0.005, +0.014] | +0.003 [−0.005, +0.010] | +0.004 [−0.005, +0.013] | +0.006 [−0.001, +0.012] | +0.034 [+0.027, +0.040] | +0.058 [+0.051, +0.064] |
| NC-perfect-link | −0.540 | +0.010 [−0.004, +0.025] | +0.015 [+0.002, +0.027] | +0.019 [+0.004, +0.034] | +0.007 [−0.010, +0.024] | +0.058 [+0.043, +0.074] | +0.122 [+0.109, +0.136] |

Tracking-cost differences mirror the reward rows: energy and message costs barely change across arms. For example,
C1-5 lowers c_track by 0.020–0.057.

**Gap closure and decision.**
- G6 = C1-6 − C1-0; G5 = C1-5 − C1-0.
- Each arm cell gives "% of G6 / % of G5".
- "Best known" is the best of C1-1..C1-3.

| Regime | G6 | G5 (G5/G6) | C1-1 | C1-2 | C1-3 | C1-4 | C1-4 − best known | Decision (pre-registered rule) |
|---|---|---|---|---|---|---|---|---|
| M-bscenter | +0.173 | +0.055 (32%) | 6 / 19% | 6 / 19% | 6 / 18% | 3 / 9% | −0.006 [−0.021, +0.009] | <70% closed; C1-4 not better: no neural predictor |
| M-base | +0.089 | +0.052 (59%) | 19 / 33% | 26 / 44% | 23 / 40% | 20 / 33% | −0.006 [−0.019, +0.008] | <70% closed; C1-4 not better: no neural predictor |
| U5 | +0.079 | +0.039 (50%) | 14 / 27% | −2 / −3% | 3 / 7% | 10 / 21% | −0.003 [−0.014, +0.008] | <70% closed; C1-4 not better: no neural predictor |
| H-link | +0.043 | +0.021 (48%) | 25 / 52% | 35 / 73% | 32 / 67% | 20 / 42% | −0.007 [−0.013, +0.001] | **>=70% closed (C1-2): neural predictor not justified** |
| H-dense | +0.084 | +0.056 (66%) | 6 / 9% | 16 / 23% | 6 / 10% | 20 / 30% | +0.004 [−0.007, +0.014] | <70% closed; C1-4 not better: no neural predictor |
| H-fleet3 | +0.058 | +0.034 (58%) | 8 / 13% | 5 / 8% | 6 / 11% | 10 / 17% | +0.001 [−0.006, +0.009] | <70% closed; C1-4 not better: no neural predictor |
| NC-perfect-link | +0.122 | +0.058 (48%) | 8 / 18% | 12 / 25% | 16 / 33% | 6 / 12% | −0.012 [−0.035, +0.011] | <70% closed; C1-4 not better: no neural predictor |

C1-6 does not include the C1 arms. A C1 arm beat C1-6 in at most 3 of 30 episodes per regime (C1-5 in H-link).

**Controller time per step [ms], mean (p95), from the C1 run:**

| Arm | M-base | U5 | H-dense | H-fleet3 |
|---|---|---|---|---|
| C1-1 OU mean | 46 (56) | 56 (69) | 69 (81) | 48 (56) |
| C1-2 OU samples | 133 (148) | 306 (337) | 327 (385) | 422 (504) |
| C1-3 OU + reflection | 142 (158) | 330 (365) | 361 (428) | 470 (563) |
| C1-4 MLP | 55 (63) | 80 (89) | 81 (90) | 63 (72) |
| C1-5 PRIV observed | 46 (56) | 56 (69) | 68 (80) | 48 (56) |

C1-0's C0 timings (88–134 ms) were measured under heavier machine load. C1-0 has the same per-step cost as C1-1,
so it should be compared with the C1-1 column, not with its C0 figure. The sample-based arms cost 3–9x more for at
most +0.008 over the OU mean.

### 3.3 Reading

1. **The CV mis-specification was real but small in the closed loop.**
   - The best known-model arm gains +0.013 to +0.023, with CI excluding 0, in M-base, H-link, H-dense and
     NC-perfect-link. It is not significant in M-bscenter, U5 or H-fleet3.
   - It never closes more than 35% of the privileged margin.
   - The C0 conclusions (strict contrast, privileged margin) are not artefacts of CV prediction. The privileged
     margin shrinks by at most about a third (35% in H-link, <= 26% elsewhere).
2. **Perfect prediction of observed targets (C1-5) is worth +0.021 to +0.058, 32–66% of G6.**
   - The rest of G6 needs knowledge no causal agent has: where never-observed targets are, and the receiver's actual
     (not expected) error.
3. **The learnable gap is mostly aleatoric.**
   - At the planner's look-ahead the OU mean is close to the noise floor. Its offline 44 s RMSE is 134–144 m in
     the s = 5 regimes, against a noise-only floor of 137 m given the exact current state. Values slightly below the
     floor come from border and obstacle reflections, which shrink the spread. In the s = 8 regimes it is 201–203 m,
     against a floor of 219 m.
   - The MLP's offline gain (5–10% RMSE) does not reach the closed loop.
   - C1-5's advantage comes from knowing the realised noise. Better models cannot provide that; only more frequent
     observation can, which is a sensing and flight question, not a prediction question.
4. **Decision.** A neural (or world-model) target predictor is not justified in the C0 simulator under the
   pre-registered rule.
   - Any value a learned world model could add in direction C would have to come from elsewhere: planning the
     communication action, decentralised execution, or richer target behaviour than OU. It cannot come from
     predicting OU targets.
   - This holds for this abstract simulator only. Real targets (UAV3D, road-constrained vehicles) are more
     predictable than OU noise from structure such as roads and lanes. That would have to be tested on recorded
     trajectories.

## 4. Limitations

- **Prediction only.** The receiver-error model (CV-KF covariance growth) and the planner structure are held fixed.
  A planner that used the predictor's bias against the receiver's CV extrapolation was not tested: it would know
  that the receiver overshoots turning targets.
- **C1-2/3 averaging.** Detection probability is averaged over the 8 samples (the marginal detection probability).
  The full planner objective is not averaged per sample: that would cost 8x the cost recursion. The goal candidates
  use the sample mean.
- **C1-4 training data.** Trained on patrol / random track histories, not on the closed-loop distribution under the
  MPC; the closed loop may produce different track ages. The model is selected on held-out training-side seeds.
  Data, targets and features are simulator-specific; nothing here transfers to UAV3D.
- **Centralised information access** as in C0 (`c0-headroom.md` §7). The privileged references are best-found
  references, not bounds.
- **C1-0 and C1-6 reuse C0 episodes.** This is valid because the predictor hook is bit-identical on the CV path
  (checked at run start on two regime/seed pairs, and `sim.target_step` was refactored with an identical trajectory
  hash). C1-6 is C0's best-found reference: it does not include the C1 arms, so a C1 arm can exceed it in single
  episodes (counted in the tables).
