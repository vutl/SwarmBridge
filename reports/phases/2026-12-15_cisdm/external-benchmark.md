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
