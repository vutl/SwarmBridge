# Candidate research directions (S0, 08/12)

> **Revised 08/12 by `s0-revision-r1.md` (review of 38363a83, R1–R9).** Where the two differ, the revision governs.

Umbrella question (reviewer): *how should multiple intelligent agents learn, maintain and share predictive models of
their world under constrained and uncertain communication?*

The three directions below are kept open in parallel. A negative result in one does not close the others. Existing
assets (UAV3D pipeline, Kalman, link adaptation, selective MPC) are used only where they fit the question; they do not
define it.

Notation:
- agents i = 1..N (UAVs), receiver or base station R;
- world state S_t (object set);
- observation o_t^i; message m_t^i; receiver belief b_t^R;
- arrival delay τ, with τ drawn from p(τ | n_t, m), where n_t is the network state.

---

## A. Communication-aware multi-agent world models

**Problem.** Each agent keeps a local predictive model, and communication is lossy, delayed and rate-limited. The
question is which predictive knowledge the agents should exchange, and how the models should be trained and updated so
that team prediction and task performance hold up.

**Motivation.** Prior work learns multi-agent world models without communication at execution (MA-JEPA), or values
messages with hand-built beliefs (GOSC). How communication shapes the learning and use of the models themselves is
open, pending MAMBA.

**Closest prior art.** MAMBA (unread), GOSC, MA-JEPA, MABL / MARIE, finite-rate belief sharing (arXiv 2610.40010).

**Algorithmic novelty candidate.** The exchanged content is a choice among:
- perceptions (detections);
- beliefs (predicted object states with uncertainty);
- latent states of the model.

The candidate is a model with **message-type-aware fusion** that is trained under the same stochastic link it is
deployed on, so that agents learn what to share.

Falsifiable core claim: at equal bits under loss and delay, belief/latent messages produced by a learned model beat
perception messages, and beat Kalman-belief sharing with covariance-intersection fusion, in team prediction and tracking.

**Formulation.**
- Local model: z_{t+1}^i = F_θ(z_t^i, a_t^i, m̃_t^{-i}), where m̃ is what actually arrived (with age).
- Message: m_t^i = g_φ(z_t^i, type, budget).
- Loss: L = Σ_i ‖P(z_{t+k}^i) − sg(E(o_{t+k}^{all}))‖ (JEPA-style, or a supervised object target) + λ_task · L_track,
  with links sampled from the uplink model during training.

**World model.**
- Inputs: local object tokens plus received messages tagged with age.
- Outputs: future object-set embeddings, existence and visibility.
- Rollout: k-step latent prediction.
- Communication enters as conditioning tokens.

**Communication assumptions.** Messages carry only causal content (no ground truth). Metadata and acknowledgements
count toward bits. Delivery uses the link-adapted uplink.

**Baselines.** No-communication local models; full perception sharing; Kalman + CI fusion of tracks; MA-JEPA-style
training-time-only joint predictor; MAMBA-style learned messages; GOSC-style value-priced typed messages.

**Data and compute.**
- UAV3D (5 UAVs, 4 s scenes, recorded).
- Longer sequences, if needed: Air-Co-Pred (static, ~20 s) or U2UData (15 s; access to be verified).
- Small object-token models: hours per run on one GPU.

**Hypotheses and early termination.**
- H-A1: belief/latent messages beat perception messages per bit (CI over seeds and scenes, held-out scenes).
- H-A2: link-aware training beats training without the link when tested under the link.
- Stop A if both fail against Kalman + CI fusion on held-out scenes.

**Risk.** Novelty depends on MAMBA. On 4 s scenes, learned dynamics may not beat Kalman.

---

## B. World models for semantic communication (cooperative perception)

**Problem.** Choose which UAV sends which object-level message, given receiver belief, scene dynamics and a contended
link-adapted uplink with random multi-slot delivery.

**Closest prior art.** WorldGT; WM-CDT; GOSC; SchedCP; remote estimation (Sun 2020, Chen–Ephremides 2024, Huang HARQ,
SE-DRL).

**Algorithmic novelty candidate.** The covered elements are listed in `novelty-audit.md`. What remains is a mechanism:
**arrival-time-integrated counterfactual value on a multi-object track belief, coupled across UAVs through channel
contention**. A message's value depends on:
- when it arrives (multi-slot delay distribution from link adaptation and ARQ);
- what the receiver will hold at that time (propagated multi-object belief, including association effects);
- what the other UAVs' messages will deliver in the same window.

This is a joint selection problem, not per-message scoring.

Falsifiable core claim: this valuation changes decisions and improves tracking per airtime, against:
- send-time valuation;
- mean-delay valuation;
- WorldGT/GOSC-style success-probability valuation;
- remote-estimation per-track policies.

**Formulation.**

V̄(A_t | b_t, n_t) = E_{τ ~ p(·|n_t, A_t)} [ R(b⁻_{t+τ}) − R(b^{+A_t}_{t+τ}) ] − λ·airtime(A_t)

*Superseded (R4):* a message set has a vector of arrival times τ = (τ_1..τ_J); the receiver belief is updated
event by event and the value is a cumulative counterfactual risk over a horizon with paired exogenous randomness.
See `s0-revision-r1.md` §R4.

Here A_t is the joint message set across UAVs, and R is a tracking risk (misses, false positives, ID switches,
position error).

**World model.** Two parts:
- **Scene dynamics:** action-free object-set prediction (CV / tuned Kalman, then GRU / Transformer / JEPA-style
  set models).
- **Receiver belief update:** counterfactual application of a message set at its arrival time.

The delay model comes from the uplink simulator (analytical or Monte Carlo).

**Communication assumptions.**
- The scheduler sees only causal metadata: message sizes, coarse summaries, and ACK / CQI history.
- Feedback and metadata bits are charged.
- Controller latency is reported.

**Baselines.** P0–P7 and R1–R3 in `experimental-protocol-v0.md`; a WorldGT-style twin; GOSC knapsack; SchedCP DDQN;
an AoI scheduler.

**Data and compute.**
- UAV3D v1.0: 4 rows downloaded, 200 scenes (140 / 30 / 30), mini scenes excluded.
- Per-UAV detections from the lowerbound checkpoint (GPU).
- CPU uplink simulation.

**Hypotheses and early termination.**
- H-B1 (headroom): the privileged best-found reference beats the best causal heuristic by more than the scene-bootstrap
  CI. This is an engineering gate, not a bound.
- H-B2: the arrival-distribution valuation beats send-time and mean-delay valuation, with effect size and CI.
- H-B3: a learned world model beats tuned Kalman within the valuation.
- If H-B1 fails, the specific scheduling hypothesis on UAV3D is rejected, not world models in general.

**Risk.** The novelty is a combination. The 05/11 pilot showed small scheduling headroom (0.008 AMOTA to a channel
oracle), on a different channel model.

---

## C. World models for embodied multi-agent intelligence

**Problem.** Multiple UAVs choose flight (viewpoints) and communication jointly. The world model predicts the
consequences of both: what new observations a move will produce, and what a message will change for teammates.

**Closest prior art.** WM-CDT (single UAV, passive sensing); CommDreamer (single UAV, radio-aware flight); GOSC
(movement + messages, hand-designed planner); multi-UAV active tracking with DRL + distributed cognitive MPC (unread).

**Algorithmic novelty candidate.** **Active sensing for others**: choosing viewpoints that maximise teammates' or the
receiver's future task value, jointly with message scheduling, through action-conditioned world-model imagination in a
multi-agent model-based RL setting.

Falsifiable core claim: joint flight + communication planning with a learned world model beats decoupled baselines
(coverage flight + greedy communication) and model-free MARL at equal sample budget.

**Formulation.**
- S_{t+1} ~ p_θ(S_{t+1} | S_t, A_t^{flight});
- o_{t+1}^i ~ p(o | S_{t+1}, q_{t+1}^i);
- reward r = −tracking risk − λ_B·bits − λ_E·energy;
- MAPPO or actor-critic in imagination (MABL / MARIE / Dreamer-style), with an MPC alternative (TD-MPC2-style).

**World model.** Action-conditioned multi-agent latent model whose observation model depends on UAV pose (FoV,
occlusion, range) and on a pose-dependent link.

**Communication assumptions.** As in B, plus a link quality that depends on position.

**Baselines.** Coverage / patrol flight + greedy communication; MPC with the true model (privileged); model-free MAPPO;
WM-CDT-style single-agent extension; CommDreamer-style radio-aware flight without perception value.

**Data and compute.** This direction needs a **closed-loop multi-agent simulator**; UAV3D is recorded. Candidates:
- a custom abstract 2D/3D simulator (targets, FoV, occlusion, position-dependent link), calibrated on UAV3D detection
  statistics;
- VMAS, OmniDrones or gym-pybullet-drones (to verify);
- U2USim+ (heavy);
- AeroCity-RT (single UAV, radio).

Compute: model-based RL runs of hours to a day; AirDreamer needed 38 h on 2x RTX 4090.

**Hypotheses and early termination.**
- H-C1 (headroom): privileged joint planning beats decoupled planning by a clear margin in the abstract simulator.
- H-C2: model-based RL reaches H-C1's gain with fewer samples than MAPPO.
- If H-C1 fails in the abstract simulator, stop before building a photorealistic one.

**Risk.** Simulator cost; WM-CDT closeness; evaluation credibility.

---

## Assessment

| | A | B | C |
|---|---|---|---|
| Research potential | high | medium | high |
| Gap after audit | open, pending MAMBA | narrow (combination + mechanism) | narrow-to-medium (active sensing for others) |
| Feasibility in 3 weeks | medium | high | low-to-medium |
| Reuse of assets | medium | high | low |
| First decisive experiment | message-type comparison under the link (UAV3D tracks) | Exp 0 headroom + valuation ablation | abstract-simulator headroom (privileged joint vs decoupled) |

**Recommended sequencing.**
- Run B's Exp 0 and A's message-type experiment on the **same** UAV3D track pipeline and uplink model; they share
  infrastructure.
- In parallel, verify the simulators for C (VMAS / OmniDrones / gym-pybullet-drones) and read MAMBA.
- Decide the primary direction from the evidence, not from asset reuse.
