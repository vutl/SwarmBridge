# A1-1 screen: Predator-Prey with moving prey (A1-1a) and Discovery-lite (A1-1b)

Date 08–09/12. Protocol: `a1-benchmark-protocol.md` (Revision 1). Previous screen: `a1-0-screen.md`.
Code: `swarmbridge/experiments/swarmwm/a1/` (all ours, numpy + torch; nothing third-party installed or executed).
Results: `runs/swarmwm/a1/`. CPU only, Windows venv python, at most 6 processes (5 workers + light checks), WSL not
used. Long runs are launched detached via WMI, with the power-throttling watcher `runs/swarmwm/a1/scripts/no_throttle.ps1`.

**Interruptions.** All runs were killed twice and restarted by the queue (`launch_queue.py`) from their last
checkpoint (`ckpt/`, saved every 60 s; no learning-rate schedule). At most 60 s of steps per run were redone, and
evaluation curves are restored from the checkpoint. Restarted runs use the restored torch/numpy RNG state, so they
are not bit-identical to an uninterrupted run.
- 09/12 about 05:00: machine shut down. Relaunched 12:46. Affected: the Discovery pilot (20M → 40M extension) and
  the remaining mp05 runs.
- 09/12 20:16 (machine clock): the console windows of the WMI launches were closed. Relaunched hidden 20:18.
  Affected: disc_{learned, obsshare}_R1_s2, disc_{nocomm, refc}_R0_s2, disc_learned_R5b4_s0.
- From then on, all jobs are launched with `runs/swarmwm/scripts/launch_hidden.ps1` (ShowWindow = 0).

## 0. Pre-declared design (written before any A1-1b run; A1-1a was pre-declared in `a1-0-screen.md` §8)

### 0a. Discovery-lite (our reimplementation of VMAS "discovery")

Source read as text only: `github.com/proroklab/VectorizedMultiAgentSimulator` at commit 9658bc56 (2026-05-19),
and the BenchMARL task config `benchmarl/conf/task/vmas/discovery.yaml` at 65d649d8. VMAS was not installed or
run. The name "Discovery-lite (ours)" is used everywhere. It is called "VMAS Discovery" only after a fidelity
check against VMAS itself, which this sprint cannot run.

| Parameter | Value used | Source (file:line) |
|---|---|---|
| Agents / targets | 5 / 7 | `scenarios/discovery.py:25-26` (defaults); BenchMARL yaml |
| Arena | [−1, 1]², positions clamped | `discovery.py:27-28` (x/y_semidim 1); `simulator/core.py:2882-2893` (clamp) |
| Spawn | uniform, min distance 0.2 between all entities; targets first, then agents | `discovery.py:29, 127-143`; `simulator/utils.py:241-310` |
| Agent / target radius | 0.05 / 0.05 | `discovery.py:48-49` |
| Lidar (targets only) | 15 rays, angles linspace(0, 2π, 16)[:15], range 0.35, distance to first sphere hit in front, else 0.35 | `discovery.py:30, 34, 78-87`; `simulator/sensors.py:61-67`; `core.py:1414-1488, 1662-1760` |
| Agent lidar | off (agents do not see each other) | `discovery.py:33` (use_agent_lidar False) |
| Observation | [pos 2, vel 2, lidar 15] = 19 | `discovery.py:245-251` |
| Covering | target covered if ≥ 2 agents within 0.25 | `discovery.py:31, 37, 161-166` |
| Agent reward | number of covered targets the agent is within 0.25 of, × 1.0 | `discovery.py:42, 230-243` |
| Shared reward | **True** (BenchMARL task config): every agent gets Σ agent rewards / 2 | BenchMARL yaml; `discovery.py:168-171, 212-216` (VMAS default is False) |
| Collision / time penalty | 0 / 0 | `discovery.py:41, 43` |
| Respawn | covered targets respawn at a random position ≥ 0.2 from agents and other targets | `discovery.py:38, 181-205` |
| Termination | none (respawn on); episode = max_steps | `discovery.py:265-266`; `environment.py:415-429` |
| Episode length | **100** steps | BenchMARL yaml (`max_steps: 100`). CoDreamer used 500 (Table 8, P) |
| Physics | dt 0.1, 2 substeps, drag 0.25 once per step, semi-implicit Euler, mass 1 | `discovery.py:55-63`; `core.py:1095, 1125, 2862-2880`; `core.py:839` |
| Collisions | agent–agent and agent–target (targets immovable); F = 500 · k · log(1 + e^{(d_min − d)/k}) along the centre line when d < d_min, k = 1e-3 | `discovery.py:60, 74-77, 111-117`; `core.py:1106, 2805-2838` |
| Actions | **5 discrete**: stay, −x, +x, −y, +y; force magnitude u_range 1 | CoDreamer Table 8 (5 discrete actions, P); `core.py:851`. Current VMAS discrete default is 3×3 = 9 actions (`environment.py:656-700`): deviation, labelled |

Known differences from VMAS:
- numpy instead of torch;
- respawn uses rejection sampling per environment;
- respawn randomness is trajectory-dependent (a per-episode generator), so only the initial layout and the link
  traces are common random numbers across methods.

Tests: `test_disc.py` (10 tests). They cover spawn spacing and CRN; free-motion integration and drag (Δv = 0.1 and
Δx = 0.0075 per step under force 1); arena clamp; collisions push apart and immovable targets block; lidar geometry;
covering reward (individual and shared) and respawn spacing; episode length; quantiser error; rollout/recompute
consistency; behavioural causality with the link off.

### 0b. Methods, messages and bits (Discovery-lite)

| Method | Message | Bits per agent per step (total = payload + header) |
|---|---|---|
| nocomm (IPPO-GRU) | none | 0 |
| obsshare | own position (2 × 8 bits on [−1, 1]) + target lidar (15 × 4 bits on [0, 0.35]), dequantised at the receiver | 76 + 11 = **87** |
| learned (CommNet-style, ours) | 76 binary values from the GRU state (straight-through sign) | 76 + 11 = **87** |
| REF-C (reference) | none; every agent sees all 5 current observations (lag 0) | n/a |
| REF-L-state (reference) | obsshare + true current GE state of both directions of each teammate link | 87 |

- Header at N = 5, W = 1: 4 (creation step) + 3 (sender ID) + 4 (receipt bitmap) = 11 bits.
- GRU hidden size 64, the same as Predator-Prey. 128 was tried first. 64 was kept because the PPO update dominated
  wall time at 128 (decided before the pilot).
- PPO as in A1-0, except: 128 episodes of 100 steps per update (12,800 env steps), 1 minibatch, 4 epochs,
  full-episode BPTT. Lidar inputs are scaled by 1/0.35.

### 0c. Seeds, budget, rules

- Pilot seed 100 (nocomm R0, obsshare R1, learned R1, REF-C). It picks the best comm family and the budget: the
  curves must be flat, or the report says they are not.
- Confirmatory seeds 0–2. Order: D1 (R0 / R1, + REF-C) first, then retention (R3, R5b4, R5b1, TR-match;
  REF-L-state in R5b4).
- Evaluation: 500 held-out episodes (seeds 20000–20499), link traces CRN.
- Metric J = mean per-agent episode return (with shared reward, the team return). Secondary: targets covered per
  episode.
- Decision rules: D1 / D2 / GO and "insufficient evidence" exactly as in the protocol (Rev. 1). Decisions use the
  Welch interval over seeds.
- **D0 anchor:** no comparable published number exists. CoDreamer reports only aggregate IQMs, normalised by an
  observed max return of 14.2 at a 500-step horizon (P), and BenchMARL publishes no table for Discovery that we
  read. D0 is therefore "not available". The sanity check is internal: comm ≥ no-comm, REF-C ≥ comm, all above
  random.

Pre-declared expectations (tested, not claimed):
- D1 passes, with a smaller ratio than Predator-Prey: CoDreamer's VMAS gain over IDreamer was marginal (P).
- Retention under R5b4 is lower than for the static prey, because target information goes stale (respawns,
  agents move).
- A REF-L-state gap ≥ 0.2 ΔV in R5b4 → GO for the link mechanism on Discovery-lite.

## 1. A1-1a: Predator-Prey with moving prey ("PP-moving", our variant)

Design as pre-declared in `a1-0-screen.md` §8. Everything else is as in A1-0: 5×5 grid, 3 predators, vision 0, 20
steps, the same channel, methods, PPO and 4M-step budget. Only the prey moves.

### 1a. Pilot (seed 100; selection only; 500 held-out episodes)

| p_move | random | nocomm R0 | obsshare R1 | learned R1 | REF-C |
|---|---|---|---|---|---|
| 1.0 | −0.676 | −0.491 | **−0.456** | −0.478 | −0.408 |
| 0.5 | −0.750 | −0.536 | **−0.453** | −0.469 | −0.394 |

- Best comm family on the pilot: **obsshare** at both p_move values. It is the primary family below; learned is a
  sensitivity arm.
- Budget: 4M steps, as pre-declared ("4M, or less only if the pilot curves are flat by then").
- At p_move 1.0 the pilot curves were **not flat**: change over the last 25% was REF-C +0.025, nocomm +0.015.
  At p_move 0.5 all were within ±0.017.

### 1b. Main table (seeds 0–2, 500 held-out episodes each; mean and 95% Welch interval over seeds; TR-match)

All comm arms send 15 bits per agent per step: 7 payload + 8 header, total serialized.

**p_move = 1.0** (random −0.676)

| Method | Regime | J | Success | Steps | Age mean / p90 | Delivered |
|---|---|---|---|---|---|---|
| nocomm | R0 | −0.510 [−0.516, −0.504] | 0.51 [0.44, 0.58] | 16.1 | — | — |
| obsshare | R1 | **−0.466** [−0.489, −0.443] | 0.64 [0.59, 0.69] | 14.6 | 1.00 / 1 | 1.00 |
| learned | R1 | −0.476 [−0.569, −0.383] | 0.61 [0.37, 0.85] | 14.6 | 1.00 / 1 | 1.00 |
| obsshare | R3 | −0.479 [−0.493, −0.466] | 0.58 | 15.3 | 1.38 / 2 | 0.70 |
| learned | R3 | −0.502 [−0.521, −0.482] | 0.54 | 15.8 | 1.38 / 2 | 0.70 |
| obsshare | R5b4 | −0.497 [−0.541, −0.454] | 0.53 | 15.9 | 1.77 / 4 | 0.70 |
| learned | R5b4 | −0.500 [−0.518, −0.483] | 0.54 | 15.7 | 1.76 / 4 | 0.70 |
| obsshare | R5b1 | −0.491 [−0.526, −0.455] | 0.57 | 15.5 | 1.29 / 2 | 0.70 |
| learned | R5b1 | −0.504 [−0.514, −0.495] | 0.54 | 15.7 | 1.29 / 2 | 0.70 |
| REF-L-state | R5b4 | −0.499 [−0.521, −0.477] | 0.53 | 16.0 | 1.77 / 4 | 0.70 |
| REF-C | joint obs, lag 0 | −0.414 [−0.427, −0.400] | 0.76 [0.71, 0.81] | 12.2 | 0 | n/a |

- The learned R1 interval is wide because one seed (−0.435) is far from the other two (−0.508, −0.484).

**p_move = 0.5** (random −0.750)

| Method | Regime | J | Success | Steps | Age mean / p90 | Delivered |
|---|---|---|---|---|---|---|
| nocomm | R0 | −0.535 [−0.540, −0.530] | 0.53 [0.48, 0.57] | 16.5 | — | — |
| obsshare | R1 | **−0.459** [−0.482, −0.436] | 0.78 [0.76, 0.80] | 13.1 | 1.00 / 1 | 1.00 |
| learned | R1 | −0.475 [−0.513, −0.437] | 0.72 [0.66, 0.78] | 13.7 | 1.00 / 1 | 1.00 |
| obsshare | R3 | −0.495 [−0.526, −0.463] | 0.67 | 14.8 | 1.38 / 2 | 0.70 |
| learned | R3 | −0.489 [−0.521, −0.458] | 0.70 | 14.1 | 1.38 / 2 | 0.70 |
| obsshare | R5b4 | −0.497 [−0.527, −0.467] | 0.66 | 14.8 | 1.74 / 4 | 0.70 |
| learned | R5b4 | −0.499 [−0.508, −0.489] | 0.66 | 14.8 | 1.74 / 4 | 0.70 |
| obsshare | R5b1 | −0.480 [−0.485, −0.475] | 0.70 | 14.2 | 1.29 / 2 | 0.70 |
| learned | R5b1 | −0.477 [−0.506, −0.449] | 0.72 | 13.8 | 1.29 / 2 | 0.70 |
| REF-L-state | R5b4 | −0.494 [−0.516, −0.472] | 0.65 | 14.9 | 1.75 / 4 | 0.70 |
| REF-C | joint obs, lag 0 | −0.384 [−0.406, −0.362] | 0.86 [0.81, 0.91] | 11.0 | 0 | n/a |

TR-ideal (trained in R1, evaluated zero-shot), obsshare / learned:

| Eval regime | p_move 1.0 | p_move 0.5 |
|---|---|---|
| R3 | −0.476 / −0.489 | −0.483 / −0.489 |
| R5b4 | −0.486 / −0.484 | −0.495 / −0.505 |
| R5b1 | −0.476 / −0.485 | −0.477 / −0.482 |
| R0 (link cut) | −0.534 / −0.513 | −0.623 / −0.645 |

- With the link cut, the R1 policies fall to or below nocomm. They use the messages, more so at p_move 0.5.

Learning curves (TR-match; nocomm and REF-C repeated as references):

![PP-moving p_move 1.0](../../../runs/swarmwm/a1/a11_mp10_curves.png)

![PP-moving p_move 0.5](../../../runs/swarmwm/a1/a11_mp05_curves.png)

**Have the curves flattened?** Change of the seed-mean curve return over the last 25% of the budget:
- nocomm −0.011 … +0.004; REF-C 0.000 … +0.026; comm arms under R1 −0.015 … +0.024.
- Comm arms trained **under loss** still rise: +0.009 … +0.037 at p_move 0.5. The largest are obsshare R5b4 +0.037
  and obsshare R3 +0.024.
- These rises are the same size as the loss costs in §1d (0.02–0.04). Part of the measured retention loss is
  therefore slower learning under loss within 4M steps, not a loss cost at convergence. §1d is approximate for
  that reason.

### 1c. D1 (Rev. 1 wording, pre-registered; Welch intervals decide)

| Setting | Contrast | J_R1 | J_R0 | ΔV [Welch 95%] | ΔV [bootstrap] | ratio ΔV / (J_R1 − J_rand) [boot] | D1 outcome |
|---|---|---|---|---|---|---|---|
| p 1.0 | **Primary: obsshare** | −0.466 | −0.510 | **+0.044 [+0.022, +0.065]** | [+0.035, +0.052] | **0.21** [0.17, 0.24] | **(c) PASS** |
| p 1.0 | Sensitivity: learned | −0.476 | −0.510 | +0.034 [−0.058, +0.126] | [+0.002, +0.074] | 0.17 [0.02, 0.31] | (b) insufficient evidence (CI includes 0) |
| p 0.5 | **Primary: obsshare** | −0.459 | −0.535 | **+0.077 [+0.055, +0.098]** | [+0.066, +0.083] | **0.26** [0.24, 0.28] | **(c) PASS** |
| p 0.5 | Sensitivity: learned | −0.475 | −0.535 | +0.060 [+0.023, +0.097] | [+0.048, +0.076] | 0.22 [0.18, 0.26] | (c) PASS |

- Static prey (A1-0), for comparison: ΔV +0.201, ratio 0.43.
- Moving the prey shrinks the communication gain at lag 1 to a fifth (p 1.0) or a third (p 0.5).
- REF-C − obsshare R1:
  - p 1.0: +0.053 [+0.034, +0.072] = 120% of ΔV;
  - p 0.5: +0.074 [+0.054, +0.095] = 97% of ΔV;
  - static prey: 22% of ΔV.
- REF-C − nocomm: +0.097 [+0.085, +0.108] at p 1.0, +0.151 [+0.130, +0.172] at p 0.5.
- So with a moving prey, most of the value of teammates' information is in its **freshness**: lag 0 and
  centralised input, which the two references do not separate. A 1-step-old message keeps only about half of it.
  This is a lag effect, not a loss effect, and no link-state mechanism can recover it.

**D1 outcome: PP-moving passes D1 at both p_move values** (primary family obsshare). E1 holds.

### 1d. Retention ρ_r = (J_r − J^b_R0) / ΔV and loss contrasts

ΔV is the family's own R1 − R0 gap. ρ uses bootstrap 95% intervals. "Loss vs R1" = J_R1 − J_r, Welch 95%.

| Setting | Family | Regime | TR-match ρ [boot] | TR-match loss vs R1 | TR-ideal ρ [boot] | TR-ideal loss vs R1 |
|---|---|---|---|---|---|---|
| p 1.0 | **obsshare** | R3 p 0.3 | 0.70 [0.55, 0.91] | 0.013 [−0.006, 0.032] | 0.78 [0.58, 1.05] | 0.010 [−0.010, 0.029] |
| p 1.0 | **obsshare** | R5 burst 4 | **0.30** [0.03, 0.72] | 0.031 [−0.005, 0.067] | 0.54 [0.45, 0.68] | 0.020 [−0.003, 0.043] |
| p 1.0 | obsshare | R5 burst 1 (control) | 0.44 [0.21, 0.81] | 0.025 [−0.005, 0.054] | 0.77 [0.42, 1.19] | 0.010 [−0.024, 0.044] |
| p 1.0 | learned | R3 / R5b4 / R5b1 | 0.25 / 0.28 / 0.17 (intervals up to 2–4) | 0.026 / 0.025 / 0.029 (all CIs include 0) | 0.62 / 0.77 / 0.74 | 0.013 / 0.008 / 0.009 |
| p 0.5 | **obsshare** | R3 p 0.3 | **0.53** [0.37, 0.69] | **0.036 [0.010, 0.062]** | 0.69 [0.62, 0.79] | 0.024 [0.003, 0.045] |
| p 0.5 | **obsshare** | R5 burst 4 | **0.50** [0.36, 0.67] | **0.038 [0.013, 0.063]** | 0.53 [0.46, 0.62] | 0.036 [0.017, 0.056] |
| p 0.5 | obsshare | R5 burst 1 (control) | 0.73 [0.66, 0.84] | 0.021 [−0.001, 0.043] | 0.76 [0.59, 0.97] | 0.018 [−0.012, 0.048] |
| p 0.5 | learned | R3 / R5b4 / R5b1 | 0.77 / 0.61 / 0.97 | 0.014 / 0.023 / 0.002 (all CIs include 0) | 0.77 / 0.50 / 0.89 | 0.014 / 0.030 / 0.006 |

- The exact obsshare R5b4 value at p 0.5 is 0.4999.
- ΔV is small at p 1.0 (0.044), so ρ is noisy there: a 0.01 change in J moves ρ by 0.23. At p 1.0 no absolute loss
  interval excludes 0.
- At p 0.5 the obsshare losses under R3 and R5b4 exclude 0. They are about 0.04 J, half of ΔV.
- Static prey, for comparison: obsshare ρ 0.89 (R3) and 0.85 (R5b4). E2 holds for the point estimates, but not as
  pre-declared in its second part ("most at p_move 1.0"): at p 1.0 the R5b4 estimate is lower (0.30) but its
  interval covers p 0.5's.
- **Training in the regime does not help.** TR-match − TR-ideal in R5b4: obsshare −0.011 [−0.054, +0.033] (p 1.0),
  −0.002 [−0.029, +0.024] (p 0.5). For the static prey it was +0.017. With learning under loss still rising
  (§1b), this points to slower learning under loss, not a better link-aware policy.
- **Burst cost at equal mean loss** (J_R5b1 − J_R5b4, TR-match):
  - p 1.0: obsshare +0.006 [−0.031, +0.043]; learned −0.004 [−0.019, +0.011];
  - p 0.5: obsshare +0.017 [−0.012, +0.046]; learned +0.021 [−0.004, +0.046].
  - Not resolved at 3 seeds. The point estimates at p 0.5 are about 25% of ΔV, but both CIs include 0.

### 1e. REF-L-state in R5 burst 4 (obsshare + true current GE state of both link directions per teammate)

| Setting | REF-L-state J | − obsshare R5b4 [Welch 95%] | as fraction of ΔV (best family) | − learned R5b4 |
|---|---|---|---|---|
| p 1.0 | −0.499 | **−0.002 [−0.039, +0.034]** | **−0.05** | +0.001 [−0.017, +0.020] |
| p 0.5 | −0.494 | **+0.003 [−0.022, +0.028]** | **+0.04** | +0.005 [−0.014, +0.024] |

- This time the upper bound used in A1-0 does not rule out GO. The headroom to the ideal link is J_R1 − J_R5b4 =
  0.031 (70% of ΔV) at p 1.0 and 0.038 (50% of ΔV) at p 0.5.
- Even so, knowing the true link state recovers **none** of it: both point estimates are within ±0.005 J.
- The upper CI limits are +0.034 (0.77 ΔV) and +0.028 (0.37 ΔV). So the measurement cannot exclude a gain of the
  GO size at 3 seeds. The per-seed differences are small and of both signs: +0.005 / −0.012 / 0.000 at p 1.0
  (REF-L-state −0.503 / −0.489 / −0.506 vs obsshare −0.508 / −0.477 / −0.506), and −0.003 / +0.010 / +0.003 at
  p 0.5. The GO threshold is 0.009 J at p 1.0 and 0.015 J at p 0.5.
- E3 (burst cost and REF-L-state gap grow with p_move): **not supported**. The REF-L-state gap is ~0 at both
  values, and the burst cost is unresolved.

### 1f. D2 / GO reading (pre-registered rules; primary levels run: R3 p 0.3 and R5 burst 4)

| Rule | Needs | p_move 1.0 | p_move 0.5 |
|---|---|---|---|
| D2 (deprioritise) | ρ ≥ 0.80 in every primary regime **and** REF-L-state − best < 0.10 ΔV | ρ 0.70 / 0.30 → **not met** | ρ 0.53 / 0.50 → **not met** |
| D2-narrow | 0.5 ≤ ρ < 0.8 in some regime | **triggered** (R3 0.70) | **triggered** (R3 0.53; R5b4 0.4999 is on the boundary) |
| GO, ρ clause | ρ < 0.5 in ≥ 2 regimes | 1 primary regime (R5b4 0.30). The R5b1 control (0.44) is not a primary level → **not met** | R5b4 = 0.4999, R3 0.53 → **not met** (0 or 1 regime, on the boundary) |
| GO, REF-L-state clause | REF-L-state − best ≥ 0.2 ΔV in R5 | −0.05 ΔV → **not met** | +0.04 ΔV → **not met** |

- R2, R4, R6, TR-rand and REF-L-future were not run, so D2 cannot be fully evaluated. Its tested part already
  fails, so the task cannot be deprioritised for the new architecture by D2.
- The reading by the rules is **D2-narrow** at both p_move values: "proceed only with a pre-registered mechanism
  ablation in that regime".
- The REF-L-state result says what that ablation would have to find. The loss cost (0.03–0.04 J, 50–70% of ΔV)
  is real at p 0.5. But it is **not** recoverable by knowing the current link state, at least not by an IPPO-GRU
  given the true state as an input.
- What remains for a mechanism is the content side: keeping and predicting a moving prey's position from older
  facts. With a uniformly random prey walk, this is limited to widening a known position by one cell per step.

### 1g. Exploratory: harsher links, zero-shot (post-hoc; `posthoc_eval.py mp10|mp05`)

obsshare policies; J and ρ (vs that setting's ΔV) at levels not trained. These are lower bounds for a policy
trained at that level.

| Trained in → evaluated in | p 1.0: J (ρ) | p 0.5: J (ρ) |
|---|---|---|
| R1 → R3 p 0.5 | −0.492 (0.40) | −0.502 (0.43) |
| R1 → R3 p 0.7 | −0.499 (0.26) | −0.532 (0.05) |
| R1 → R5 burst 16 | −0.485 (0.57) | −0.502 (0.44) |
| R3 → R3 p 0.7 | −0.497 (0.29) | −0.521 (0.19) |
| R5b4 → R5 burst 16 | −0.493 (0.39) | −0.502 (0.44) |

- At 70% loss, almost all of the communication gain is gone at both p_move values (ρ 0.05–0.29). For the static
  prey it was 0.59.
- Files: `results/posthoc_stress_mp10.json`, `results/posthoc_stress_mp05.json`.

### 1h. What A1-1a shows

1. Making the information perishable does what was expected to the comm gain and retention. ΔV at lag 1 drops
   from 0.20 to 0.04–0.08, and retention under 30% loss drops from 0.85–0.95 to 0.3–0.7.
2. But the lost value does not come back from knowing the link state: REF-L-state − baseline is within ±0.005 J.
   It also does not come back from training in the regime (TR-match ≈ TR-ideal).
3. Freshness dominates. Lag 0 + centralised input (REF-C) is worth as much again as the whole lag-1 gain. A link
   mechanism that only reacts to the link state cannot buy this.
4. By the pre-registered rules: D1 PASS, D2 not met, **D2-narrow**, GO not met, at both p_move values.

## 2. A1-1b: Discovery-lite

### 2a. D0

Not available (§0c). The internal sanity check on the pilot (seed 100, 40M steps, 500 held-out episodes) passes:
all methods are far above random (0.21), and REF-C is the best. At 20M, comm was below nocomm (§2b).

### 2b. Pilot (seed 100; selection and budget)

The pilot ran in two extensions, by resume (no learning-rate schedule, so resuming is the same as one longer run):
- At **5M** steps, no curve was flat. The best comm arm, obsshare R1, was still rising steeply.
- At **20M**, nocomm and REF-C were flat; obsshare and learned were still rising. Snapshot in
  `results/archive_discpilot_20M/`.
- The pilot was therefore extended to **40M**. The pilot runs were stopped and resumed from checkpoint twice for
  the budget changes, and once more by the 09/12 05:00 shutdown (see Interruptions).

Final evaluation, 500 held-out episodes. J = team return per agent; covered = targets covered per episode.

| Method | J at 20M | J at 40M | Covered at 40M | Last-25% change of the curve at 40M | Wall at 40M |
|---|---|---|---|---|---|
| random | 0.21 | 0.21 | 0.21 | — | — |
| nocomm R0 | 4.21 | 3.67 | 3.63 | −0.30 | 2.1 h |
| obsshare R1 | 3.14 | **4.15** | 4.08 | **+0.49** | 2.7 h |
| learned R1 | 2.58 | 3.52 | 3.47 | +0.09 | 4.2 h |
| REF-C | 3.97 | **4.57** | 4.46 | −0.03 | 2.3 h |

- One policy evaluated on 500 episodes varies by about ±0.3 between nearby checkpoints. The 64-episode curves of
  nocomm swing between 3.6 and 4.3 from 24M to 40M. The pilot ordering of nocomm vs obsshare is within this noise.
- Selected comm family: **obsshare** (4.15 vs learned 3.52).
- **Budget: 40M env steps** for all confirmatory runs. obsshare is **not flat** at 40M (+0.49 over the last
  quarter). ΔV is therefore probably underestimated, which is the conservative direction for D1. Going to 80M
  would have doubled the about 20 h of wall time of the confirmatory set.

![Discovery-lite pilot](../../../runs/swarmwm/a1/a11_disc_pilot_curves.png)

### 2c. Confirmatory D1 at 40M (pre-registered budget; seeds 0–2, 500 held-out episodes)

Mean and 95% Welch interval over seeds (per-seed values in brackets after the interval).

| Method | Regime | J (team return / agent) | Covered / episode | Bits / agent / step (total) | Last-25% change of curve | Wall |
|---|---|---|---|---|---|---|
| random | — | 0.21 | 0.21 | 0 | — | — |
| nocomm | R0 | **4.36** [3.63, 5.08] (4.39, 4.63, 4.05) | 4.33 | 0 | −0.05 | 2.2 h |
| obsshare | R1 | 4.23 [3.88, 4.57] (4.07, 4.32, 4.30) | 4.16 | 87 | **+0.62** | 2.8 h |
| learned | R1 | 3.44 [3.18, 3.71] (3.51, 3.50, 3.32) | 3.39 | 87 | +0.40 | 3.9 h |
| REF-C | joint obs, lag 0 | 4.37 [4.05, 4.70] (4.30, 4.29, 4.52) | 4.28 | n/a | +0.25 | 2.3 h |

TR-ideal (R1-trained, evaluated zero-shot), obsshare / learned:
- R3: 4.09 / 3.40 (age at use 1.42);
- R5b4: 3.94 / 3.38 (age 2.12);
- R5b1: 4.12 / 3.45 (age 1.30);
- **R0 (link cut): 1.17 / 1.41.**

| Contrast | ΔV [Welch 95%] | ΔV [bootstrap] | ratio [boot] | D1 outcome (Rev. 1) |
|---|---|---|---|---|
| **Primary: obsshare R1 − nocomm R0** | **−0.13 [−0.74, +0.48]** | [−0.41, +0.17] | −0.03 [−0.10, +0.04] | **(b) insufficient evidence**: the CI includes 0 |
| Sensitivity: learned R1 − nocomm R0 | −0.91 [−1.55, −0.27] | [−1.18, −0.61] | −0.28 | comm **worse** than no-comm (CI below 0) |
| REF-C − nocomm R0 | +0.02 [−0.60, +0.63] | | | upper reference shows no gain either |
| REF-C − obsshare R1 | +0.15 [−0.16, +0.45] | | | |

- **D1 outcome at the pre-registered budget: insufficient evidence** (not "no communication dependency").
- The ΔV point estimate is negative, so the Rev. 1 trigger for a re-screen (a point estimate ≥ 0.10 with a wide
  CI) does not apply.
- The R1 policies **do use the messages**: with the link cut they fall from 4.2 / 3.4 to 1.2 / 1.4, far below
  nocomm. Yet with an ideal link they are no better than nocomm. Even REF-C, which sees all five current
  observations, is level with nocomm.
- The comm and REF-C curves are **still rising** at 40M (+0.62, +0.40, +0.25 over the last quarter), while nocomm is
  flat. So the 40M budget limits the comm arms more than nocomm. The 40M comparison is therefore not a
  converged-performance comparison.
- E1 for Discovery-lite (D1 passes, with a smaller ratio than Predator-Prey): **not supported** at 40M.
- Retention and REF-L-state (D2 / GO inputs) **cannot be evaluated**. ρ_r is defined relative to ΔV, and ΔV is
  not above 0.

Learning curves at 40M (R1 panel is the D1 comparison):

![Discovery-lite 40M](../../../runs/swarmwm/a1/a11_disc_curves_40M.png)

### 2d. Change of plan after the 40M D1 (decided 09/12 22:45, before any further result)

- The 21 retention runs (`disc_ret`: R3 / R5b4 / R5b1 × 2 families + REF-L-state, 3 seeds, about 13 h) were
  **stopped**. Five of them had started; their checkpoints are kept in `ckpt/`, so they can be resumed. With
  ΔV ≤ 0 their ρ is undefined, and they cannot change any D2 / GO verdict.
- Instead, the 12 D1 runs are extended from 40M to **80M** by resume, as a **post-hoc, exploratory** check. The
  question: does the comm arm overtake nocomm once its curve flattens?
- The pre-registered D1 result stays the 40M one (§2c; files in `results/archive_disc_40M/`). The 80M result is
  reported separately and labelled post-hoc.
- **Stop rule** (set by the coordinator on 09/12 about 23:00, before any 80M result existed; written here on 12/12,
  after the runs had finished):
  - No extension past 80M.
  - If a comm arm is ahead of nocomm at 80M, it is reported only as "budget-dependent, post-hoc". It does not
    change the D1 decision, and confirming it would need a new pre-registered run.
  - The retention runs (checkpoints kept) come back only if a pre-declared budget gives ΔV > 0 with a CI excluding
    0.

### 2e. Post-hoc 80M continuation

All 12 runs finished at 80M by 06:23 KST on 10/12. The completion script
`runs/swarmwm/a1/scripts/finish_disc_80m.py` validated the final step count and wrote the
[summary](../../../runs/swarmwm/a1/a11_disc_80M_summary.json) and
[curves](../../../runs/swarmwm/a1/a11_disc_80M_curves.png).

| Method | Mean return | Δ vs no-comm [Welch 95% CI], 3 seeds per arm |
|---|---:|---:|
| No-comm | 4.728 | |
| Obs-sharing | 4.951 | +0.223 [−0.650, +1.095] |
| Learned comm | 4.928 | +0.200 [−0.635, +1.036] |
| REF-C | 5.043 | +0.315 [−0.656, +1.286] |

Cross-check with `analyse_a11.py` (same 500 held-out episodes; `a11_disc_summary.json` now holds the 80M analysis):
the numbers above are reproduced.

| Quantity at 80M | Value |
|---|---|
| nocomm per seed | 4.28 / 4.83 / 5.07 (Welch interval of the mean [3.71, 5.74]) |
| ratio ΔV / (J_R1 − J_rand), obsshare | **0.047** [boot −0.03, +0.14] |
| ratio, learned | 0.043 [boot −0.05, +0.14] |
| REF-C − obsshare R1 | +0.09 [−0.27, +0.45] |
| Last-25% change of curve (40M → 80M runs) | nocomm +0.10, obsshare +0.38, learned +0.69, REF-C +0.61 |
| Link cut (R1 policies evaluated in R0) | obsshare 1.35, learned 1.25 |
| TR-ideal zero-shot under loss, obsshare R3 / R5b4 / R5b1 | 4.81 / 4.52 / 4.88 (R1: 4.95) |

Reading (post-hoc, budget-dependent):
- Both comm arms and REF-C have a higher mean return than nocomm at 80M. All three intervals include 0.
- Even the point estimates are small: about 5% of the R1-vs-random range. That is below the D1 threshold of 0.10,
  so even with a tight CI this would be outcome (a), not a pass.
- The comm and REF-C curves are still rising at 80M. By the stop rule there is no further extension.
- The pre-registered D1 outcome **remains insufficient evidence**. The 80M ranking is **budget-dependent,
  post-hoc**.

**Learned − nocomm: −0.91 at 40M, +0.20 at 80M (diagnostic, requested by the coordinator).**
- Settings: all arms use the same PPO settings (lr 7e-4, entropy 0.01, clip 0.2, 4 epochs, 1 minibatch). There
  are no per-method learning-rate or entropy differences.
- Input noise at initialisation: measured at init on 8 Discovery episodes (seed 0; no training). The share of the
  variance of the encoder pre-activation that comes from teammate slots is:

  | Method | Encoder input dimension | Share from teammate slots |
  |---|---|---|
  | nocomm | 29 | 0 |
  | REF-C | 105 | 0.57 |
  | obsshare | 113 | 0.64 |
  | learned | 349 | **0.97** |

  - The learned arm's 304 message bits are ±1 (sign of a random projection of an untrained GRU state). At
    initialisation they carry no task information.
  - They make up 97% of the encoder input signal. Default initialisation also shrinks each own-observation
    weight about 3.5× relative to nocomm (1/√349 vs 1/√29).
- So the 40M deficit fits a slow start caused by a large, initially uninformative message input. It does not fit
  "messages hurt": at 80M the learned arm is level with obsshare (4.93 vs 4.95) and still rising.
- The policies do rely on messages (link cut → 1.25–1.35, about a quarter of nocomm), but they have not converted
  that reliance into a measurable gain within the budget.
- A future screen should normalise or zero-initialise the message slots (or warm-start from nocomm) before
  comparing budgets. This is a design note for a new pre-registered run, not a re-analysis.

## 3. Limitations

- 3 confirmatory seeds and Welch intervals (df about 2–4): effects of about 0.02 J (PP-moving) or 0.5 J
  (Discovery-lite) are not resolved.
- One hyper-parameter set per environment, not tuned for any method.
  - PP-moving: the comm arms trained under loss were still rising at 4M.
  - Discovery-lite: comm and REF-C were still rising at 40M.
  - Both effects favour nocomm / the ideal link in the comparisons, and they have the size of the effects measured.
- The best family is chosen on a single pilot seed. On Discovery-lite the pilot ordering was within
  checkpoint-to-checkpoint noise (±0.3).
- Only TR-match and TR-ideal. Not run: TR-rand, R2 (bit cap), R4 (delay), R6 (topology), REF-L-future, belief
  baselines, TarMAC, the IC3Net gate. REF-L-state was tested only for obsshare in R5b4.
- REF-L-state gives the true GE state as an extra input to the same IPPO-GRU. It bounds what a link-state input can
  add to this learner, not what a planner using the state could add.
- PP-moving is our variant (IC3Net has no moving prey). Discovery-lite is our reimplementation of VMAS discovery,
  with 5 discrete actions instead of VMAS's 9 and numpy physics. It has not been checked against VMAS. No D0 anchor
  exists for either.
- Interrupted runs were resumed from checkpoints (see Interruptions), so they are not bit-identical to uninterrupted
  runs. Runs started before late code edits log the earlier code hash at the start and the later hash at the end.
  The edits added features (tags, windowed message stacking with identical outputs, tested); none changed the
  behaviour of a running method.
- Discovery-lite at 80M (§2e) is post-hoc: its budget was chosen after seeing the 40M result.

## 4. Recommendation and proposed next A-D step

What A1-0 and A1-1 together show (model-free IPPO-GRU, our environments):
- Static prey: strong comm dependency, but information never goes stale, so the link barely matters.
- Moving prey: the dependency is smaller and mostly about freshness. Loss costs 50–70% of ΔV at p 0.5, but knowing
  the true link state recovers none of it (±0.005 J). The rules give D2-narrow and GO not met.
- Discovery-lite: comm dependency is not detectable at 40M (insufficient evidence). The 80M result is post-hoc,
  small (ratio 0.05) and budget-dependent. Model-free learners with large message inputs start slowly.
- None of these tasks requires an agent to reason about **what a teammate knows**. In all three, the value of a
  message does not depend on the receiver's information state, so a link-aware or knowledge-aware mechanism has
  nothing to act on. This is a property of these benchmarks. It is not evidence against a learned multi-agent world
  model.

Recommendation:
- Stop comm-vs-nocomm screens on these tasks. Keep PP static as the positive control.
- Do not run the Discovery retention set unless a new pre-registered budget passes D1.

**Proposed A1-2: "PRef", perishable private reference with lossy links. First step toward a learned teammate model
plus imagination.** Not started. To be pre-registered after review; no long job before approval.

Task (ours, grid, CPU):
- 7×7 grid, N = 3 agents, 40 steps.
- Each agent has a goal cell that only one teammate observes, as in MPE `simple_reference`, but discrete. Goals
  switch with hazard h per step, so facts perish.
- An agent is rewarded for time spent on its current goal.
- Agents see each other's positions (lag 0). They do not see each other's goals.
- Channel as A1: GE links with receipt bitmaps and the same header accounting.
- **Binding send budget**: K sends per agent per episode (or a per-send cost), so "send always" is not available.
- A send is worth something only if the receiver does **not** already know the fact. To spend the budget well,
  the sender has to estimate the receiver's information state. It has three sources:
  - (i) link prior and GE state;
  - (ii) delayed receipts;
  - (iii) the receiver's **behaviour**: is it heading to the old or the new goal?
  - Source (iii) is the multi-agent part: knowledge inferred from another agent's actions.

Step 0, headroom gate (no learning; scripted receivers that go to their believed goal):
- Compare send rules:
  - send-on-change;
  - send-on-change + resend after T steps without a receipt;
  - receipts + GE HMM filter, with a threshold send;
  - **REF-K**: oracle of the receiver's true knowledge state, privileged;
  - REF-C: no channel limits.
- Choose the operating point (K, h, loss) on pilot episode blocks.
- G0: REF-K − best causal rule ≥ 0.2 × (REF-C − no-comm), with the CI excluding 0, on 5 fresh confirmatory blocks
  of 2,000 episodes.
- If no operating point passes, stop the task (a task-specific result). Estimated cost: minutes.

Step 1, learned teammate model (offline, supervised):
- A small GRU (about 50k parameters) predicts P(receiver knows my latest fact) and the receiver's next 5 positions
  from the sender's own history: sends, receipts, the receiver's observed track. Trained on logged scripted
  episodes.
- G1: log-loss of the knowledge prediction below the receipts + HMM filter, CI excluding 0. Otherwise the learned
  model adds nothing beyond the filter (D2-style).
- Pre-declared **negative control**: with the receiver's behaviour hidden and i.i.d. loss, the model must not
  beat the filter.
- Cost: under 1 CPU-hour.

Step 2, imagination:
- The sender evaluates send / no-send by short imagined rollouts (H = 5–10) of the receiver, using the learned
  model, and spends the budget where the imagined gain is largest.
- G2: it recovers ≥ 50% of the REF-K − best-rule gap and beats the filter-based planner (CI excluding 0).
- Cost: a few CPU-hours.

Step 3 (only if G0–G2 pass): learned receivers and senders (IPPO), with the teammate model as an auxiliary head,
and the zero-initialised message slots of §2e.

Prior art to check before pre-registration:
- ToM2C (Wang et al., ICLR 2022): theory-of-mind targets for whom to talk to;
- I2C (Ding et al., NeurIPS 2020): inferring whether communication is needed;
- the A-P branch ISWM work (receiver-knowledge oracles on UAV3D).
- The intended difference: inference of knowledge state under lossy links and receipts, plus imagined rollouts of
  the teammate.

## 5. Files

- Code (`swarmbridge/experiments/swarmwm/a1/`):
  - new: `discovery.py` (Discovery-lite), `test_disc.py` (10 tests), `analyse_a11.py`, `launch_queue.py` (queue
    file runner, adopts running jobs, skips finished ones);
  - changed: `predprey.py` (p_move), `agents.py` (Discovery, REF-L-state inputs, windowed message stacking),
    `run_a10.py` (--env / --p-move / reflstate / PPO options), `launch_a10.py` (mp_* and disc_* matrices),
    `analyse_a10.py` (generic plotting), `posthoc_eval.py` (tag argument), `test_a1.py` (23 tests).
  - All 33 tests pass.
- Results (`runs/swarmwm/a1/`):
  - `a11_mp10_*`, `a11_mp05_*`: summary.json, table.csv, curves.png, pilot_curves.png.
  - Discovery-lite outputs:
    - `a11_disc_{summary.json, table.csv, curves.png}`: the 80M analysis by `analyse_a11.py`.
    - `a11_disc_80M_{summary.json, curves.png}`: the 80M completion script `scripts/finish_disc_80m.py`.
    - 40M (pre-registered D1): `a11_disc_curves_40M.png` and `results/archive_disc_40M/`.
    - Pilot snapshots: `results/archive_discpilot_{5M,20M}/`, `results/a11_discpilot_40M_summary.json`.
  - `results/posthoc_stress_mp10.json`, `results/posthoc_stress_mp05.json`.
  - `results/*.json`, `*_curve.csv`; `logs/` (per run, `launcher_queue.log`, `no_throttle.log`); `queue.txt`.
- Checkpoints: `runs/swarmwm/a1/ckpt/*.pt` (git-ignored). The Discovery D1 checkpoints hold the 80M weights; the
  40M weights were not kept, but their evaluations are in `results/archive_disc_40M/`. The partial retention
  checkpoints (disc_{learned,obsshare}_{R3,R5b4}_s0, disc_learned_R5b1_s0) are kept.
- Reproduce: write the matrices into `runs/swarmwm/a1/queue.txt` (`matrix mp_screen10 4000000`, …), run
  `launch_queue.py` hidden via `runs/swarmwm/scripts/launch_hidden.ps1`, then
  `analyse_a11.py --tag mp10 --pilot mppilot10 --p-move 1.0` (and similarly mp05 / disc).
