# External interactive benchmark (WP-G): plan and adapter

Started 15/12/2026. This must not delay A5 or the PRef transition work.

**Purpose.** Before any paper lock, a claim that goes beyond PRef / UAV3D needs an external interactive task. In it,
communication actions and physical actions must change the future information states.

## 1. Choice of task

**Primary.** Speaker–listener from the MPE family (PettingZoo `simple_speaker_listener`; JaxMARL `MPE_simple_speaker_listener`).
- Communication is causally necessary by the task definition: only the speaker knows the goal, and only the listener
  moves.

**Second task, after the first works:** `simple_reference`. Both agents speak and move, and each one's goal is known
only to the other.

VMAS and Melting Pot are not first choices: not every VMAS task needs communication, and Melting Pot has no explicit
channel.

## 2. Software route

Installing PettingZoo, JaxMARL or MPE2 means running downloaded third-party code. Under the project's data/code
rules, downloads are read-only and never executed without the user's explicit authorisation. Until then:
- **In-house reimplementation** (numpy) of the documented task semantics, from the public documentation. Reading
  documentation and source as text is allowed; executing it is not.
  - Every difference from the documented environment is listed in §4 and in the module docstring.
- **If the user authorises installing a pinned package** in a separate venv, the adapter gets a backend switch, and a
  parity test compares the two backends on fixed seeds (positions, rewards).

## 3. Documented semantics to reproduce (speaker–listener)

- **World:**
  - 2 agents: the speaker (immovable, speaks) and the listener (moves, silent);
  - 3 landmarks with distinct colours;
  - one landmark is the goal, drawn uniformly per episode;
  - landmark and agent start positions uniform in [−1, 1]²;
  - episode length 25 steps.
- **Physics:**
  - point mass 1;
  - velocity v ← v (1 − damping) + (u · sensitivity / mass) dt, with damping 0.25, dt 0.1, sensitivity 5.0;
  - p ← p + v dt;
  - no collisions in this task.
- **Actions:**
  - listener: 5 discrete actions (no-op, ±x, ±y);
  - speaker: a 3-symbol communication action.
- **Observations:**
  - speaker: the goal colour (3);
  - listener: own velocity (2), landmark positions relative to itself (6), and the speaker's last communication (3).
- **Reward:** shared, −‖p_listener − p_goal‖².

**Parity.** These values are re-checked against the documentation text before the first run. Every mismatch found is
recorded here.

## 4. Communication layer (our modification; documented, task semantics preserved)

**Channel between speaker and listener:**
- **Budget:** at most B transmissions per episode by the speaker (B ∈ {1, 2, 4, ∞}). Each transmission carries one
  symbol: ⌈log2 3⌉ = 2 bits plus a header counted separately.
- **Loss:** i.i.d. with p (R3-like), or Gilbert–Elliott with the same parameterisation as PRef
  (`channel.REGIMES`, R5b4).
- **Delay:** d ∈ {0, 1, 2} steps (fixed or uniform).
- **Receipts:** the listener's ACK reaches the speaker one step later. It is causal and can be lost on an independent
  reverse link.
- **Holding:** the listener holds the last received symbol. "Nothing received yet" is its own value.
- **No free hidden receiver state:** the speaker sees only its own sends and the ACKs.

**Speaker actions:**
- SEND (a symbol) or SKIP;
- the original task is the special case B = ∞, p = 0, d = 0, with SEND every step.

**Dynamic-goal variant (declared modification).** The goal is redrawn with hazard h per step.
- h = 0 is the original task.
- With h > 0, the speaker's information keeps changing, so the budget and the information lifetime matter. This is
  the regime that tests information-state transitions.
- The variant is reported separately. Results for h = 0 are always reported too.

We will not tune the modification so that the proposed method wins:
- grids are fixed here: h ∈ {0, 0.02, 0.05, 0.1}, B ∈ {1, 2, 4, ∞}, p ∈ {0, 0.3}, GE R5b4;
- the grids are frozen before any method comparison.

## 5. Baselines (19-page report, WP-G)

- **Scripted listener:** moves greedily toward the held goal (oracle-symbol semantics); none for "nothing yet".
- **Recurrent IPPO / MAPPO:** speaker and listener policies with a GRU, trained end to end through the channel
  (CPU torch; small).
- **Explicit communication:** send on change, i.e. event-triggered with ACK-based retransmission (EoCR-style);
  periodic.
- **Bayesian belief model:**
  - the speaker keeps a belief over the listener's held symbol (its sends and receipts);
  - the listener keeps a belief over the goal (hazard prior, received symbols);
  - SEND by a myopic value-of-information rule.
- **Direct learned utility:** a regression of the counterfactual SEND − SKIP return on causal features.
- **CISDM model-based:** the PRef-transfer of the A-D transition model and the rollout planner.

## 6. Splits and seeds

Episode seeds:
- training: 20,000,000 + …;
- tuning: 21,000,000 + …;
- confirmatory: 22,000,000 + ….

Held-out:
- channel regimes (train on i.i.d., test on GE and the reverse);
- hazards (train h ∈ {0.02, 0.1}, test 0.05).

## 7. Adapter status

- 15/12: plan written. Implementation of `swarmbridge/experiments/swarmwm/ext/speaker_listener.py` (numpy env, comm
  layer, scripted baselines, tests) started.
- 15/12 (adapter v0): `ext/speaker_listener.py` + `ext/test_speaker_listener.py` written; 10 tests pass (original-task
  reproduction vs an independent scalar loop, causality, budget, delay, ACK, loss rates, dynamic goal). Parity
  correction vs §3: PettingZoo integrates position first with the OLD velocity, then velocity (§3 wrote it the other
  way round). Other §3 values verified from PettingZoo 1.24.3 source text. A listener obs symbol sent at t is first
  visible at t+1 (d=0 == MPE timing). Docs page and `master` raw paths returned 404; verification is from the 1.24.3
  tag via a text summariser, so re-check against the exact source before the paper. Smoke seeds 23,000,000+ only.
- 16/12 (policies v1): `ext/policies.py` (never-after-first, GE forward-state filter from ACKs, held-symbol belief,
  Bayes one-step VoI speaker, observation-aware rollout speaker, privileged `_H`/`_C`/`_HC` variants) +
  `ext/test_policies.py` (7 tests) + `ext/compare.py` (§8 driver/analysis). `rollout()` now also passes the true
  held symbol and forward GE state to the speaker (`held_true`, `fbad`), read only by privileged variants; default
  behaviour unchanged. 17 tests pass. Full §8 run launched 16/12 18:10 (hidden, 3 processes,
  `runs/swarmwm/scripts/ext_compare.sh`, outputs `runs/swarmwm/ext/compare.jsonl`, `compare_summary.json`).

## 8. Pre-declaration of the first communication-policy comparison (16/12, written before any comparison run)

Code: `ext/policies.py` (new policies), `ext/speaker_listener.py` (observation dict extended with the privileged
fields below; default behaviour unchanged, the 10 adapter tests still pass), `ext/compare.py` (runner + analysis),
tests `ext/test_policies.py` (7). Listener: the scripted greedy listener (§5). Learned policies (recurrent
IPPO / MAPPO, direct learned utility) are not part of this comparison.

### 8a. Declared modifications

- **Informed speaker.** The Bayesian and rollout speakers observe the physical world state (landmarks, listener
  position and velocity), which they need to value a message. They never observe the listener's held symbol or the
  channel state. The baselines (never, first, periodic, send-on-change, v0 VoI) ignore this information.
- **Privileged diagnostics** (mirror of the PRef decomposition):
  - `_H`: the speaker knows the listener's current held symbol exactly (receiver knowledge, the PRef v/w analogue);
  - `_C`: the speaker knows the current forward-link GE state exactly (channel state, the PRef F analogue). Under
    i.i.d. or ideal links there is no channel state, so `_C` is identical to the base policy (a negative control;
    asserted by a test);
  - `_HC`: both.

### 8b. Frozen grid

- **Primary:** h ∈ {0, 0.02, 0.05, 0.1} × B ∈ {1, 2, 4, ∞} × loss ∈ {R1 (ideal), R3 (i.i.d. 0.3), R5b4 (GE, burst
  4, mean 0.3)}, delay d = 0 (MPE timing). That is 48 points.
- **Secondary:** delay uniform {0, 1, 2} at h = 0.05, all B and losses (12 points). The model-based speakers use
  d̂ = 2 there.

### 8c. Policies and tuning

Every tunable family gets the same treatment. Its parameter is chosen per point as the value that maximises the
mean return on 2,000 pilot episodes (seeds 27,000,000 + i):

| policy | parameter grid |
|---|---|
| never, first (send at t = 0 only) | none |
| periodic | P ∈ {1, 2, 3, 5, 8, 12} |
| send-on-change with ACK retransmission | timeout ∈ {1, 2, 3, 5, 25} |
| v0 myopic VoI | τ ∈ {0.1, 0.2, 0.3, 0.5, 0.7} |
| Bayes (one-step VoI with belief and GE filter) | λ ∈ {0, 0.05, 0.1, 0.2, 0.5, 1, 2, 4, 8} |
| Rollout (observation-aware MC, M = 16, continuation = send-on-change with that point's tuned timeout) | λ ∈ {0, 0.3, 1, 3} |

- Privileged variants reuse the λ tuned for their base policy (no separate tuning).
- **Amendment (16/12, before any confirmatory episode).** The first grids were Bayes λ ≤ 2 and Rollout λ ∈ {0, 0.1,
  0.3, 1}. A smoke at one point (R5b4, B = 2, h = 0.05) tuned on 200 pilot episodes and picked the top value of
  both grids. Both grids were therefore extended upward to the values above. The same smoke also evaluated 2 × 200
  episodes from the original confirmatory range (seeds 26,000,000–26,000,399), so the confirmatory range was moved
  to 26,010,000 + 2000·block + i (§8d) and those episodes are not reused. Nothing else was changed.
- An oracle-listener reference (the listener knows the goal; no communication) is reported as the ceiling.

### 8d. Confirmatory run and statistics

- Seeds 26,010,000 + 2000·block + i (amended, see §8c), 5 blocks × 2,000 episodes, common random numbers across
  policies.
- Per point and policy: mean return, sends, bits (payload + header) and ACKs per episode.
- Contrasts are paired by block, with a 95% t interval (df 4):
  - every policy − send-on-change;
  - every policy − Bayes;
  - the decomposition for Bayes and Rollout: H − base, C − base, HC − base, and the interaction HC − H − C + base.
- Summaries give win / tie / loss counts over points (CI above 0 / containing 0 / below 0).
- Reported neutrally. Points where no speaker can gain (B = ∞ with no loss, h = 0) are kept.

### 8e. Amendment during the run (16/12, after 12 of 60 points; primary grid unaffected)

- Defect found in the partial results: `Bayes(priv_held=True)` replaces the eventual belief with the true current
  holding, so it ignores the speaker's own packets that are still in flight and sends duplicates of them. At d = 0
  nothing is in flight when the speaker decides (a send at t−1 arrives at t), so `bayes_H` and `bayes_HC` on the 48
  primary points are exactly what §8a describes. On the 12 delay-u points they understate what held-symbol knowledge is
  worth (seen at R1, B = 2: `bayes_H` −15.87 with 1.79 sends vs `bayes` −14.29 with 1.41). `Rollout(priv_held=True)`
  already keeps in-flight packets and is unaffected.
- Fix: an opt-in flag `Bayes(..., inflight=True)` (variants named `_He` and `_HCe`). It applies the speaker's own
  possibly-in-flight sends (τ + 1 + d̂ > t), each with weight 1 − p, on top of the true holding. The default is
  unchanged, so the running job stays reproducible. Covered by a test (identical to `_H` at d = 0; no more sends and
  no lower return under delay).
- Supplement: `compare.py supp` evaluates `bayes_He` and `bayes_HCe` on the 12 delay-u points, with the λ tuned in the
  main run and the same confirmatory seeds. It runs after the main job (`runs/swarmwm/scripts/ext_supp.sh`, output
  `runs/swarmwm/ext/compare_supp.jsonl`). For the delay-u decomposition, §9 reports the `e` variants and lists the
  §8a variants next to them.

## 9. Results of the first communication-policy comparison (§8; run 16/12, written 21/12)

Sources: `runs/swarmwm/ext/compare.jsonl` (60 points × 14 arms × 5 blocks × 2,000 episodes),
`compare_supp.jsonl` (§8e supplement), `compare_summary.json/.txt` (`compare.py analyse`) and `report9.json`
(`ext/report9.py`, the per-subset tables below). Statistics as declared in §8d: block-paired contrasts, 95% t
interval with df 4, win / tie / loss = CI above 0 / containing 0 / below 0, one count per point.

**Analysis fix (21/12).** `compare.py analyse` counted the `bayes_* - bayes` win/tie/loss twice (once in the
"− Bayes" loop and once in the decomposition loop), so the first `compare_summary.txt` showed 120 points for those
three rows. Means and per-point CIs were not affected. Fixed, `compare_summary.*` regenerated; all counts below are
from `report9.py`, which counts once.

### 9a. Primary grid (48 points, d = 0)

Mean return per episode over the 48 points (higher is better), with mean sends:

| arm | return | sends | | arm | return | sends |
|---|---|---|---|---|---|---|
| never | -33.08 | 0 | | Bayes | -14.59 | 2.22 |
| first | -18.08 | 1.00 | | Rollout | -14.67 | 2.11 |
| periodic | -14.75 | 8.00 | | Bayes_H / _C / _HC | -14.44 / -13.77 / -13.57 | 1.60 / 2.02 / 1.40 |
| send-on-change | -14.39 | 2.52 | | Rollout_H / _C / _HC | -14.64 / -13.88 / -13.76 | 1.77 / 1.99 / 1.59 |
| v0 VoI | -14.61 | 2.09 | | oracle listener (ceiling) | -9.74 | 0 |

Contrasts against send-on-change (mean over points; w/t/l):

| arm − send-on-change | all 48 | R1 ideal (16) | R3 i.i.d. 0.3 (16) | R5b4 GE burst (16) |
|---|---|---|---|---|
| periodic | -0.360 (5/25/18) | -0.431 (0/10/6) | -0.391 (3/7/6) | -0.258 (2/8/6) |
| v0 VoI | -0.220 (1/26/21) | -0.000 (0/16/0) | -0.057 (1/6/9) | -0.604 (0/4/12) |
| Bayes | -0.205 (16/21/11) | +0.056 (4/12/0) | -0.043 (7/6/3) | -0.629 (5/3/8) |
| Rollout | -0.280 (3/17/28) | +0.029 (3/13/0) | -0.347 (0/3/13) | -0.524 (0/1/15) |
| first | -3.696 (0/15/33) | | | |
| never | -18.693 (0/0/48) | | | |
| Bayes_HC (privileged) | +0.814 (30/17/1) | | | |
| oracle listener | +4.648 (48/0/0) | | | |

Against Bayes: send-on-change +0.205 (11/21/16), Rollout -0.075 (9/15/24), v0 VoI -0.015 (9/21/18), periodic -0.155
(7/20/21).

Privileged decomposition (contrast to the base policy; mean, w/t/l):

| | H (held symbol) | C (channel state) | HC | interaction HC−H−C+0 |
|---|---|---|---|---|
| Bayes, all 48 | +0.146 (11/37/0) | +0.824 (12/36/0) | +1.019 (18/30/0) | +0.048 (5/43/0) |
| Bayes, R1 | 0 (0/16/0) | 0 (0/16/0) | 0 | 0 |
| Bayes, R3 | +0.273 (6/10/0) | 0 (0/16/0) | +0.273 (6/10/0) | 0 |
| Bayes, R5b4 | +0.166 (5/11/0) | +2.473 (12/4/0) | +2.784 (12/4/0) | +0.145 (5/11/0) |
| Rollout, all 48 | +0.029 (16/26/6) | +0.784 (16/32/0) | +0.905 (28/20/0) | +0.092 (8/36/4) |
| Rollout, R1 | 0 | 0 | 0 | 0 |
| Rollout, R3 | +0.196 (12/4/0) | 0 | +0.196 (12/4/0) | 0 |
| Rollout, R5b4 | -0.108 (4/6/6) | +2.353 (16/0/0) | +2.520 (16/0/0) | +0.275 (8/4/4) |

Checks that hold as designed: `_C` is identical to the base under R1 and R3 (no channel state; negative control),
and under R1 at d = 0 the speaker already knows the held symbol, so `_H` = base there too.

### 9b. Secondary grid (12 delay-u points, h = 0.05)

| arm − send-on-change | all 12 | R1 | R3 | R5b4 |
|---|---|---|---|---|
| periodic | -0.403 (0/5/7) | -0.528 (0/1/3) | -0.342 (0/2/2) | -0.338 (0/2/2) |
| v0 VoI | -0.649 (0/5/7) | -0.754 (0/1/3) | -0.127 (0/3/1) | -1.066 (0/1/3) |
| Bayes | -0.130 (6/3/3) | +0.003 (1/2/1) | +0.083 (3/1/0) | -0.475 (2/0/2) |
| Rollout | -0.285 (1/3/8) | -0.036 (1/2/1) | -0.278 (0/1/3) | -0.542 (0/0/4) |
| oracle listener | +6.373 (12/0/0) | | | |

Bayes decomposition under delay, with the in-flight-aware variants of §8e (`_He`, `_HCe`) and the §8a variants beside
them:

| Bayes, delay-u | H (§8a) | He (§8e) | C | HC (§8a) | HCe (§8e) | interaction (§8a / §8e) |
|---|---|---|---|---|---|---|
| all 12 | -0.139 (2/7/3) | +0.069 (5/6/1) | +0.694 (3/9/0) | +0.624 (5/5/2) | +0.806 (7/5/0) | +0.069 / +0.044 |
| R1 | -0.383 (1/1/2) | +0.015 (1/3/0) | 0 | -0.383 | +0.015 | 0 / 0 |
| R3 | +0.098 (1/3/0) | +0.158 (2/2/0) | 0 | +0.098 | +0.158 | 0 / 0 |
| R5b4 | -0.132 (0/3/1) | +0.032 (2/1/1) | +2.082 (3/1/0) | +2.157 (3/1/0) | +2.246 (4/0/0) | +0.206 / +0.131 |

Rollout under delay (no supplement needed, §8e): H +0.108 (7/5/0), C +0.691 (4/8/0), HC +0.799 (9/3/0), interaction
+0.000 (1/10/1).

### 9c. Reading

- The tuned send-on-change baseline with ACK retransmission is the strongest non-privileged speaker on average:
  Bayes is within -0.21 of it (16 wins, 11 losses over 48 points), Rollout, VoI and periodic are below it. The model-
  based speakers are at or above it on the ideal and i.i.d. links and below it on the burst (GE) links, where Bayes
  loses on 8 of 16 points and Rollout on 15 of 16.
- On the burst links, knowing the current forward-channel state is worth about +2.4 to +2.5 per episode to either
  model-based speaker (C − base, CI > 0 on 12/16 and 16/16 points), more than the whole gap to send-on-change.
  Knowing the listener's held symbol is worth +0.15 to +0.27 where it can matter (i.i.d. loss, and burst for Bayes);
  for Rollout on burst links it is not positive (-0.108, 4/6/6). H and C add up (interaction +0.05 / +0.09, CI
  containing 0 on most points). The ranking C ≫ H matches the PRef privileged decomposition (§3.5 of
  `results-2026-12-16.md`: channel state F about 79% of the privileged gap, additive).
- Under delay, the §8a `_H` variant is below its base (-0.139), as the §8e defect predicted; the in-flight-aware
  `_He` is +0.069 (5/6/1) and `_HCe` +0.806 (7/5/0). The channel-state term again dominates (+2.1 to +2.2 on burst
  links).
- The best privileged speaker (Bayes_HC) is +0.81 above send-on-change; the oracle listener is +4.6 (d = 0) and +6.4
  (delay) above it. The oracle listener knows the goal at every step without any message, so this remaining distance
  includes the unavoidable cost of learning the goal over the channel (first-message latency, losses, goal changes),
  not only speaker timing; this comparison does not separate the two.
- What this means for the CISDM question: in this benchmark, a causal estimate of the forward-channel state is the
  information with the largest value for the send decision; receiver-knowledge estimation is second and small. The
  causal Bayes speaker (ACK-based GE filter) does not yet reach the value that the true channel state has.

### 9d. Limits

- One scripted listener (§5); learned listeners and learned speakers (IPPO / MAPPO, direct learned utility) are not
  in this comparison.
- λ for the privileged variants is the base policy's λ (no separate tuning, §8c), which can understate their value.
- Rollout uses M = 16 samples and send-on-change as continuation; a larger M was not tried.
- The grid has one hazard per delay point (h = 0.05) and one burst length (4).
