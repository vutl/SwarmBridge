# Exp C0: embodied headroom in an abstract closed-loop simulator (direction C)

Started in parallel at reviewer R8's request (not conditional on B0/A0). CPU only, pure numpy.
- Code: `swarmbridge/experiments/swarmwm/c0/` (`sim.py`, `policies.py`, `run_c0.py`, `test_sim.py`).
- Outputs: `runs/swarmwm/c0/` (`c0_episodes.csv` per episode, `c0_contrasts.csv`, `c0_summary.json` with manifest
  and code hashes, `c0_run.log`).
- Reproduce: `.venv\Scripts\python.exe swarmbridge\experiments\swarmwm\c0\run_c0.py --episodes 30 --procs 6`;
  tests: `.venv\Scripts\python.exe swarmbridge\experiments\swarmwm\c0\test_sim.py` (pytest is not installed in the
  venv; the file also runs under pytest).

**Naming (corrected after review of bfb7ed97, see §7).**
- **CA-MPC** = communication-aware flight MPC with greedy communication (code label `joint`).
- **PA-MPC** = perception-aware flight MPC (code label `percep`).
- A joint flight-communication MPC is **not implemented**: every controller uses the same greedy communication rule.

**Summary.**
- 11 regimes × 30 paired episodes.
- The pre-registered G-C1 (CA-MPC − patrol) passes in 9/11 regimes, but also in two negative controls, so it is not
  diagnostic.
- The strict contrast (CA-MPC − PA-MPC) is 0 in all controls. In the five harder regimes it is +0.025 to +0.082
  (CI excluding 0), a 3.7–9.0% tracking-cost cut. That is below the pre-registered 10%, so G-C1-strict FAILS by rule,
  although the effect is consistent and grows with link and sensing difficulty.
- The strict contrast changes several mechanisms at once (§7), so it is not a clean measure of communication
  awareness.
- Privileged knowledge of future target motion adds +0.02 to +0.17 over CA-MPC. Exp C1
  (`c1-prediction-headroom.md`) tests how much of that margin a better causal predictor recovers.
- The custom abstract simulator was chosen over VMAS / OmniDrones / gym-pybullet-drones: none models links, budgets
  or receiver beliefs.

## 1. Simulator survey (docs / GitHub / papers only; nothing installed or run)

| | VMAS | OmniDrones | gym-pybullet-drones |
|---|---|---|---|
| Licence | GPL-3.0 (copyleft) | MIT | MIT |
| Multi-agent | Yes. Built for MARL benchmarking, cooperative and adversarial; all MPE scenarios ported; Gym / RLlib wrappers | Yes. Multi-agent tasks such as Formation and Over-Hover (4 agents) | Yes. Multi-drone "aviaries"; PettingZoo Parallel wrapper, one agent per drone; `env.state()` for centralised critics |
| Physics | Vectorised **2D** engine in PyTorch: holonomic, differential-drive, bicycle and drone-like dynamics; obstacles; LIDAR ray casting | Isaac Sim (PhysX), full quadrotor dynamics, 5 sensor modalities | PyBullet quadrotor dynamics; vision interface |
| Speed (claimed) | "30,000 parallel simulations in under 10 s", >100x faster than MPE | 115k–310k FPS (4-agent Over-Hover, 1024–4096 envs, RTX 4090) | No figure on README or abstract |
| Communication | Discrete or continuous inter-agent comm actions (MPE-style). No wireless link, no loss, no position-dependent rate | None documented | None (Betaflight SITL only) |
| Occlusion-aware target sensing | Not documented (ray casting exists for LIDAR) | Camera-level (heavy) | Camera-level |
| Install weight / platform | `pip install vmas` + PyTorch; light | Isaac Sim 4.1.0, Python 3.10, NVIDIA GPU, **no Windows support**; maintainer says the version is "hard to maintain" | PyBullet; above Python 3.10 pybullet has no wheel and must be built from source; tested on Ubuntu / macOS |

Sources: github.com/proroklab/VectorizedMultiAgentSimulator, arXiv 2207.03530; github.com/btx0424/OmniDrones,
arXiv 2309.12825 (Table III); github.com/utiasDSL/gym-pybullet-drones, arXiv 2103.02142.

**Conclusion.**
- None of the three models what C0 needs: pose-dependent stochastic links, per-step message budgets, a receiver
  belief, or occlusion-aware target detection. All of it would have to be written on top of any of them.
- Quadrotor dynamics (OmniDrones, gym-pybullet-drones) are irrelevant to a headroom question at 1 s decision steps.
  OmniDrones also does not run on this Windows machine.
- The custom abstract simulator is therefore the right first step.
- If direction C continues to learning (step 3, MBRL vs MAPPO at equal samples), the natural port target is VMAS:
  2D, vectorised, multi-agent wrappers. Its GPL-3.0 licence must be checked before any code is redistributed.

## 2. Simulator specification (`sim.py`)

**World.**
- Square area 1000 x 1000 m; ground BS (the receiver) at the corner (0, 0), except M-bscenter (500, 500).
- dt = 1 s; T = 200 steps per episode.
- Disc obstacles: radius U(40, 80) m, centres in [100, 900]^2, at least 30 m apart, at least 150 m + r from the BS.
  They block line of sight (segment-disc intersection) and are no-fly zones (positions are pushed out radially).

**UAVs.**
- 3–5 UAVs. Velocity action, |v| <= v_max = 15 m/s. Launch within 20–60 m of the BS.

**Targets.**
- 5–20 targets with Ornstein–Uhlenbeck velocity: v <- rho v + sqrt(1 - rho^2) (s / sqrt 2) N(0, I), rho = 0.95,
  RMS speed s.
- They reflect at the borders and at obstacles.

**Sensing (action-dependent).** UAV i detects target j at step t iff
1. d_ij <= FoV radius,
2. the line of sight is clear, and
3. U_det < p_d(d) = 0.9 (1 − 0.5 (d / FoV)^2).

The measurement is z = x + (1.5 + 0.02 d) N(0, I) m. Data association is known; there are no false alarms.

**Local tracks.**
- Each UAV runs a CV Kalman filter per target, fed by its own detections only.
- The CV-model process noise is matched to the OU acceleration, with a 0.05 m/s^2 floor.

**Communication action.**
- Each step, each UAV may send up to k_msg track messages. A message is the UAV's current local track (mean and
  covariance) for one target.
- Message k of UAV i at step t succeeds iff U_link[t, i, k] < p_link(d_i,BS) = 0.95 / (1 + exp((d − d50) / w)).
- "Perfect link" sets p = 1.

**Receiver.**
- The receiver runs a per-target CV Kalman filter.
- A delivered track replaces the receiver estimate if its position-covariance trace is smaller.
- The fleet knows the receiver belief exactly (ACK assumption).

**Reward per step (after communication at t).**
- r_t = −c_track − lam_E · energy − lam_C · n_msg, where:
  - c_track = mean_j min(e_j, 100 m) / 100 m;
  - e_j = ||receiver estimate − true position||, or 100 m if the receiver has no estimate;
  - energy = mean_i (|v_i| / v_max)^2, with lam_E = 0.01;
  - lam_C = 0.002 per attempted message.
- Also logged: miss rate (fraction of targets with e_j > 20 m), messages and deliveries per step, controller time.
- The episode score is the mean per-step reward.

**Common random numbers.**
- Obstacles, target trajectories, start poses, U_link (T x N x k), U_det and the noise normals are drawn from the
  episode seed only (`numpy` generators keyed `[seed, stream]`).
- Every policy therefore faces the same world and the same link and detection uniforms. The policy's own randomness
  (random baseline) uses a separate stream.

**Causality enforced by API.**
- Causal controllers receive `Observation` only: poses, local tracks, receiver belief and the current detections,
  all at t.
- True target states exist only in the private `Episode._traj`. They reach a controller only through
  `PrivilegedObservation`, which the runner hands only to controllers declaring `privileged = True`.

**Unit tests (`test_sim.py`, 11 tests, all pass).**
- API field whitelist.
- Causal controllers are never handed privileged observations (type guard).
- **Behavioural causality**: replacing all target states after t0 = 25 leaves every action of hover / random /
  patrol / percep / joint at t <= t0 bit-identical, while the privileged planner's actions change (sensitivity
  check).
- Segment-disc occlusion cases.
- Occluded targets are not detected.
- CRN determinism: same seed gives identical draws across policies, and repeated runs give identical logs.
- The delivery count equals the manual U_link comparison.
- The message cap and the "has track" requirement are enforced.
- Reward = −c_track − lam_E E − lam_C M at every step; c_track is unchanged when nothing is delivered.
- In the omniscient negative control, per-step tracking is identical across policies.

## 3. Policies (`policies.py`)

All policies use the **same** myopic communication rule, so the policy differences come from flight only.
- `comm_greedy`: value(i, j) = p_link_i · [f(receiver_j) − f(local_ij)]^+ · 5 / N_t, where f is the capped error std
  divided by 100 m.
- Selection is greedy over (UAV, target) pairs, with at most k_msg per UAV and residual (1 − p_link) for a repeated
  target. A message is sent only if its value exceeds lam_C.

| Label | Information | Flight |
|---|---|---|
| hover (d) | causal | Stay at the launch site near the BS |
| random (d) | causal | Random headings at v_max (10% switch per step), obstacle steering |
| **patrol (a)**, decoupled | causal; target-, link- and receiver-blind | Boustrophedon sweep of one vertical strip per UAV (lane spacing min(strip width, 1.5 FoV)) |
| **PA-MPC (a2)**: perception-aware flight MPC, code `percep` | causal, centralised (§7); link- and receiver-blind | Same MPC as CA-MPC, but p_link = 1 in planning and the objective uses the fleet's best estimate instead of the receiver belief |
| **CA-MPC (b)**: communication-aware flight MPC, greedy comm, code `joint` | causal, centralised (§7); current beliefs, known models, targets extrapolated at constant velocity | MPC described below; flight only, communication by `comm_greedy` |
| **priv (c)**, PRIVILEGED | true future target trajectories | Same MPC with true target positions, and stale error = actual error of the extrapolated receiver estimate |
| **priv_best (c\*)**, PRIVILEGED | per-episode outcomes | Best realised episode score over all six controllers (so priv_best >= CA-MPC per episode by construction) |

**Communication-aware flight MPC (b, code `joint`).** Re-planned every step. It optimises the flight only; messages are
then chosen by `comm_greedy`.
- Candidate actions per UAV: go-to goals at full and half speed (8 headings, hover), the 6 most valuable located
  targets' predicted positions, the grid-belief hotspot, the BS, and the previous goal. That is about 27 candidates.
- Look-ahead: 10 macro-steps of 1, 2, 2, 3, 3, 4, 5, 6, 8, 10 s (44 s), discount 0.98 per second.
- Expected receiver cost: for each target, a distribution over "macro-step of the last fresh delivery" is propagated.
  Delivery in a macro-step has probability
  1 − prod_i [1 − avail_ij · (1 − (1 − kcap_i · p_link_i)^len)], where:
  - avail_ij is the probability of detecting j (geometry, FoV, LoS, p_d) or of holding undelivered information
    (store-and-forward, value decaying with tau_hold, the age at which the fresh error reaches half the cap);
  - kcap_i = min(1, k_msg / expected detections).
- Error after a delivery follows the KF steady-state covariance growth. Without a delivery it follows the receiver's
  own predicted covariance.
- Targets whose best estimate has std >= 50 m are "unlocated". They are represented by an 80 m grid belief
  (negative information from the fleet's FoV, diffusion at target speed, 1% uniform mixing). Search value uses the
  same detection model and a delivery probability equal to the best remaining link along the rollout, plus a
  terminal "return to the d50 contour" term.
- Multi-UAV coordination: sequential best response, 2 passes, warm-started from the previous goals.

**Development note.**
- The planner was debugged on pilot seeds 9000–9002. Store-and-forward and the terminal return term were added
  after the pilot showed the immediate-delivery model under-valued exploration in NC-static.
- The main run uses fresh seeds 1000–1029; nothing was tuned on them.
- The simulator parameters were fixed before the pilot and were not changed afterwards.

## 4. Regimes (30 paired episodes each, seeds 1000–1029)

Base (M-base): N = 4 UAVs, 12 targets, s = 5 m/s, FoV 150 m, 8 obstacles, BS at the corner, d50 = 600 m,
w = 100 m, k_msg = 2.

| Regime | Change vs base | Role |
|---|---|---|
| NC-omni | FoV 10 km, p_d = 1 flat, noise flat, no obstacles, perfect link, k_msg = 12 | Negative control: flight cannot change tracking at all |
| NC-perfect-link | perfect link, k_msg = 12 | Negative control for **communication-aware** flight (CA-MPC vs PA-MPC) |
| NC-static | s = 0 (static targets) | Negative control for active tracking (only discovery matters) |
| NC-sense-free | FoV 2 km, p_d flat, noise flat, no obstacles (link unchanged) | Negative control for **active sensing**; only the link depends on pose |
| E-easy | 6 targets, s = 2, FoV 250, 4 obstacles, d50 = 900, k_msg = 3 | Easy |
| M-bscenter | BS at the centre, d50 = 400 | Medium, sensing–link conflict weaker |
| M-base | — | Medium |
| U5 | 5 UAVs, 15 targets, 10 obstacles | Medium, larger fleet |
| H-link | d50 = 400, w = 60 | Hard link |
| H-dense | 20 targets, s = 8, FoV 120, 12 obstacles | Hard sensing |
| H-fleet3 | 3 UAVs, 20 targets, s = 8, FoV 120, 12 obstacles, d50 = 450 | Hardest |

**Pre-registered gate (in `run_c0.py`, fixed before the main run).** G-C1 passes in a regime iff, for
d = reward(CA-MPC, code `joint`) − reward(patrol) per paired episode:
1. the 95% bootstrap CI (10k resamples over episodes) excludes 0;
2. mean(d) >= 0.02 (2 points of normalised capped error);
3. CA-MPC cuts patrol's tracking cost by >= 10% relative.

**G-C1-strict** applies the same rule to CA-MPC − PA-MPC (`joint` − `percep`). It was intended to isolate
communication-aware flight from active sensing; §7 lists the mechanisms it confounds.

## 5. Results (30 paired episodes per regime, reward = −normalised capped tracking cost − costs; 95% bootstrap CI over episodes)

Written by the main session from `runs/swarmwm/c0/c0_contrasts.csv` and `c0_summary.json`: the C0 agent stopped (usage
limit) after the run completed and before writing this section. Code hashes are in the summary manifest; the 11 unit
tests in `test_sim.py` pass. Wall time 2,464 s on 6 processes.

| Regime | CA-MPC − patrol (G-C1) | CA-MPC − PA-MPC (G-C1-strict) | rel. tracking-cost cut vs PA-MPC | privileged − CA-MPC |
|---|---|---|---|---|
| NC-omni | +0.010 [+0.010, +0.010] | +0.000 | 0.0% | +0.000 |
| NC-perfect-link | +0.121 [+0.100, +0.142] | −0.005 [−0.017, +0.005] | −1.1% | +0.122 [+0.109, +0.136] |
| NC-static | +0.034 [+0.017, +0.052] | +0.027 [+0.010, +0.046] | 7.1% | +0.039 [+0.029, +0.050] |
| NC-sense-free | +0.079 [+0.076, +0.083] | −0.000 | 0.0% | +0.000 |
| E-easy | +0.153 [+0.135, +0.175] | +0.003 [−0.005, +0.011] | 1.5% | +0.023 [+0.015, +0.032] |
| M-bscenter | +0.114 [+0.096, +0.133] | −0.003 [−0.016, +0.011] | −0.6% | +0.173 [+0.155, +0.190] |
| M-base | +0.134 [+0.113, +0.157] | +0.025 [+0.010, +0.041] | 3.7% | +0.089 [+0.072, +0.107] |
| U5 | +0.131 [+0.114, +0.147] | +0.046 [+0.031, +0.060] | 7.0% | +0.079 [+0.069, +0.089] |
| H-link | +0.142 [+0.123, +0.161] | +0.072 [+0.059, +0.085] | 8.7% | +0.043 [+0.035, +0.052] |
| H-dense | +0.107 [+0.094, +0.120] | +0.058 [+0.049, +0.068] | 7.1% | +0.084 [+0.075, +0.093] |
| H-fleet3 | +0.104 [+0.091, +0.117] | +0.082 [+0.069, +0.095] | 9.0% | +0.058 [+0.051, +0.064] |

"privileged − CA-MPC" uses the best of the privileged planner and all causal policies per episode (privileged chosen in
24–30 of 30 episodes outside the trivial controls). Controller time per step (H-fleet3): CA-MPC / PA-MPC ≈ 105 ms
mean (p95 122 ms), privileged ≈ 74 ms, heuristics < 1 ms.

**Reading.**
1. **The pre-registered G-C1 (CA-MPC − patrol) is not diagnostic.** It passes in 9 of 11 regimes, including two
   negative controls (NC-perfect-link, NC-sense-free). It measures active target-following against a blind patrol,
   not the coupling of flight and communication. Its pass is not used as evidence for direction C.
2. **G-C1-strict (CA-MPC − PA-MPC) targets communication-aware flight, with confounds (§7).** It is ≈ 0 in every
   control that should remove it (NC-omni, NC-perfect-link, NC-sense-free) and in the regimes where sensing and link do not conflict
   (E-easy, M-bscenter). It is positive with CIs excluding 0 in M-base (+0.025), U5 (+0.046), H-dense (+0.058),
   H-link (+0.072) and H-fleet3 (+0.082). The relative tracking-cost cut is 3.7–9.0%, below the pre-registered 10%,
   so **G-C1-strict fails by the pre-registered rule in every regime**, while showing a consistent effect that grows
   with link and sensing difficulty.
3. **Privileged headroom.** Knowing future target trajectories adds +0.02 to +0.17 over CA-MPC
   (largest when the BS is central, +0.17, and with a perfect link, +0.12). This is an upper reference for what better
   target prediction could buy; part of it (targets never yet observed) is not learnable by any causal model.
4. NC-static (static targets) shows +0.027 for CA-MPC − PA-MPC: with static targets the remaining value is discovery
   plus link-aware delivery, so this control removes active tracking, not communication awareness.

**G-C1 verdict (unchanged).**
- Loose gate: not informative (it fails its negative controls).
- Strict gate: FAIL by the pre-registered 10% threshold. The effect is +0.03 to +0.08 (4–9%) in the five harder
  regimes and 0 in the controls.
- Communication-aware flight MPC with greedy communication has a real but modest causal margin over perception-aware
  flight MPC in this abstract simulator. The privileged margin from target prediction is larger.
- Joint optimisation of flight and communication was not tested (§7).

## 6. Limitations

- Abstract 2D simulator; parameters are assumptions, not calibrated on UAV3D statistics yet.
- The causal planners are short-horizon MPC with the true dynamics model in expectation; a stronger causal planner
  could shrink both the strict and privileged gaps.
- 30 episodes per regime; one parameter set per regime; no learned world model or MARL arm yet.
- The privileged reference is a best-found reference, not a bound.

## 7. Interpretation corrections (review of bfb7ed97)

An external reviewer read the code. The three points below were verified against the code. They change the
interpretation, not the numbers. §5 numbers, the pre-registered gates and the 10% threshold are unchanged.

1. **No joint flight-communication optimisation.**
   - `Planner.act()` optimises flight only. Messages are then chosen by the shared myopic `comm_greedy` rule.
   - The policy called "joint" is therefore a **communication-aware flight MPC with greedy communication** (CA-MPC).
     Its flight objective anticipates delivery probability; its communication action is not planned.
   - A joint flight-communication MPC (planning message selection over the horizon together with flight) is **not
     implemented**. Every statement about "joint planning" in earlier drafts should read "communication-aware flight
     planning".
2. **Centralised information access.**
   - `Observation` gives every controller all UAVs' local tracks (`loc_m`, `loc_P`) and the exact receiver belief.
   - This is causal (nothing after t), but it is centralised: an ideal coordinator with a free coordination channel
     and perfect ACK knowledge.
   - The results are therefore centralised references. They do not show what decentralised execution, with each UAV
     seeing only its own tracks and a delayed or partial receiver state, would achieve.
   - PA-MPC and CA-MPC both use this access, so the strict contrast is not biased by it. Patrol does not use it.
3. **Constant-velocity extrapolation under OU targets.**
   - Targets follow an OU velocity (rho = 0.95, dt = 1 s), so E[v_{t+k} | v_t] = rho^k v_t.
   - The causal planners extrapolate the fleet-best track at constant velocity over the 44 s look-ahead
     (`policies.py`, `tgt = ...` in the causal branch).
   - The CV extrapolation of the receiver mean in the privileged branch models the receiver's own CV Kalman filter,
     which is what the simulator's receiver does. It is a model of the receiver estimate, not a target prediction.
   - The causal planner therefore uses a mis-specified target predictor, and part of the "privileged − CA-MPC"
     margin may be a prediction artefact. Exp C1 (`c1-prediction-headroom.md`) quantifies this.
   - C1 result: the known OU model gains only +0.003 to +0.023 (5–35% of the privileged margin), and a learned
     predictor does no better. The C0 numbers are not a CV artefact.

**Mechanisms confounded in G-C1-strict (CA-MPC − PA-MPC).** Relative to PA-MPC, CA-MPC changes four things at once:
1. the link probability used in planning (p_link(pose) vs 1);
2. the objective's reference belief (receiver belief vs fleet-best estimate);
3. store-and-forward of held information (enabled vs disabled);
4. the terminal "return to the d50 contour" term for newly found targets (enabled vs disabled).

The strict contrast is therefore the combined value of these four mechanisms. It cannot be attributed to any single
one of them without an ablation.
