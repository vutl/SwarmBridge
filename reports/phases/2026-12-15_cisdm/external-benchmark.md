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
