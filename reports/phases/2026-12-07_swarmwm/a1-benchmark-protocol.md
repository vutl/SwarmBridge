# A1: benchmark selection, communication-dependency protocol A1-0, and candidate method sketch (direction A)

Date: 08/12. Status: **design, Revision 1** (no experiment results in this file; the A1-0 Predator-Prey screen is reported in `a1-0-screen.md`). Scope: direction A as made leading by the external
reviewer: communication-aware multi-agent world models trained and used under lossy / delayed / rate-limited /
outage-prone links.

Tags: **V** verified from the repo or paper on 08/12; **P** from the paper only; **U** unverified; **K** background
knowledge, not re-checked.

## Revision 1 (review of 4d9add81), 08/12

The external reviewer checked this file against commit 4d9add81. Changes (made in place in the sections named):

| # | Change | Where |
|---|---|---|
| 1 | REF-L split into **REF-L-state** (true current latent link state, e.g. GE hidden state or edge state, plus the causal transition model for the future) and **REF-L-future** (privileged realised future delivery outcomes). Only REF-L-state bounds what causal link-state inference can add. REF-L-future is a privileged reference only; it can help even under i.i.d. loss | §2a, §2f (D2, GO), §3c |
| 2 | The negative-control expectation (no gain under i.i.d. loss / burst 1) applies to the **link-predictability mechanism** (link filter L, availability model I), not to the whole ISWM. Teammate-knowledge modelling (Q, ledger) can help under i.i.d. loss | §2f, §3c, §3e |
| 3 | Primary resource comparison charges **total serialized bits** (payload + header + receipts). Payload-only is a diagnostic. The old header (8 + ⌈log2 N⌉ + 8N = 51 bits at N = 5) exceeded the 16-bit primary payload; replaced by a cheaper receipt encoding (W-bit bitmap per teammate, 4-bit creation step), and the header is always charged | §2a, §2c, R2 row of §2b |
| 4 | A non-significant D1 contrast means **"insufficient evidence"**, not "no communication dependency" | §2f |
| 5 | **Pilot / selection seeds are separate from confirmatory seeds.** The best baseline (and its hyper-parameters) is chosen on pilot seeds and evaluated on confirmatory seeds | §2e, §2f |
| 6 | Model-free and model-based arms are compared at **common environment-step budgets**. Wall-clock and compute are reported separately. A sample-efficiency claim needs budget-matched learning curves | §2e |
| 7 | MAMBA-lite and CoDreamer-lite are **our reimplementations**. They are called "MAMBA" / "CoDreamer" only after a fidelity check | §2d, §2f (D0) |
| 8 | **Pilot first** (choose task and mechanism with a small matrix), confirmatory matrix only afterwards. The full 5-seed matrix (all regimes × conditions × methods) is out of scope for one RTX 3070 now | §2e, §4b |

## 1. Benchmark selection

Machine: one RTX 3070 (**8 GB**, checked with `nvidia-smi`), 6 WSL cores. Nothing was installed or run. Repos were
read through the GitHub web page and API only.

### 1a. Baseline code: what exists and where it was evaluated

| Method | Public code | Evaluated on | Licence | Framework / stack | Last update | Execution-time comm. |
|---|---|---|---|---|---|---|
| **MAMBA** (AAMAS 2022) | github.com/jbr-ai-labs/mamba (V) | SMAC, Flatland only (V: README says "Two environments are supported") | MIT (V) | Python **3.7**, torch ~1.7.0, ray ~1.13.0, numpy ~1.18.5, wandb, SMAC from git (V, `requirements.txt`). 15 commits (V) | last push 2025-04-08 (V, API) | Yes: previous-step (z, a) of all agents, ideal channel (P) |
| **CoDreamer** (Toledo & Prorok, arXiv 2406.13600) | **None found** (V: no code link in the paper; web search found none). The paper text is CC BY 4.0, not code | VMAS Flocking (4 ag.), Discovery (5), Buzz Wire (2); Melting Pot Daycare, Coop. Mining, Collab. Cooking ×2 (2–4 ag.); a synthetic Sequential Estimate Game (P) | n/a | Not stated; trained on TPU v2/v3, ~9 h per run, 500k env steps, 8 workers (P) | n/a | Yes: one GNN layer over a distance graph (edge iff ‖p_i − p_j‖ ≤ C) in the world model (reward/terminal heads only) and in actor/critic; discrete 32×32 latents; no loss, delay or rate limit (P) |
| **MARIE** (TMLR 2025) | github.com/breez3young/MARIE (V) | Paper: SMAC (13 maps), MAMuJoCo. Repo also has SMAX (JaxMARL), MPE (PettingZoo), GRF (deprecated) (V) | MIT (V) | Python 3.10+, torch 1.13.1 / CUDA 11.7, ray 2.7.2; **built on MAMBA's code** (V) | last push 2025-12-14 (V) | No (world model only in training) (P) |
| **MABL** (AAMAS 2024) | **None found** (U) | SMAC, Flatland, MAMuJoCo (P, abstract) | — | — | — | No (P) |
| MATWM (arXiv 2506.18537) | not checked (U) | SMAC and others (U) | — | — | — | No; teammate predictor replaces messages (P, addendum) |
| Dreamer-CPC (arXiv 2607.19809, 07/2026) | None given (V) | Observer, CatchApple (custom) (P) | — | DreamerV3-based | — | Yes, discrete messages from WM latents, also in imagination; **no channel model** (P) |
| CommNet, IC3Net | github.com/IC3Net/IC3Net (V) | Predator-Prey, Traffic Junction (V, README) | MIT (V) | PyTorch, old (U version) | last push 2023-10-03 (V) | Yes (continuous, same step, ideal) |
| TarMAC (+IC3Net), MAGIC | github.com/CORE-Robotics-Lab/MAGIC (V) | Predator-Prey, Traffic Junction, GRF; flags `--commnet`, `--ic3net`, `--tarcomm` (V, README via search) | MIT (V) | PyTorch (U version) | last push 2024-04-28 (V) | Yes (ideal) |
| CDCMA (delay-aware MARL) | not checked (U) | MPE, SMAC (P, addendum) | — | — | — | Yes, integer random delays 1..5, no bit budget (P) |

Consequences:
- **No baseline that matters for A was evaluated under a lossy, delayed or rate-limited link.** "With link" means
  adding the link to each baseline ourselves.
- **CoDreamer must be re-implemented** (no code). MAMBA has code, but on a 2022 stack (Python 3.7, torch 1.7,
  ray 1.13, StarCraft II). MARIE inherits that code base and needs **22 GB GPU memory on SMAC** (P, its Table 16:
  1 day per 100k steps on an RTX 3090), which does not fit an 8 GB card.
- **MAMBA never ablated communication.** Its appendix ablates dropout, L_info, KL balancing and position encoding in
  the communication block (Flatland, 5 agents); there is no run without messages (P). So it is not known how much
  of MAMBA's SMAC performance depends on messages.
- **CoDreamer's VMAS gains over no-communication IDreamer are marginal** (IQM 0.84 [0.82, 0.84] vs 0.81 [0.79, 0.82],
  overlapping CIs; the paper calls them "relatively marginal"); its Melting Pot gains are clear (IQM 0.48 vs 0.30)
  (P, Tables 12–13). Per-task numbers are only in figures.

### 1b. Candidate benchmarks

Comm. dependency = partial observability where teammates hold task-critical information that the agent cannot infer.

| Benchmark | Baselines evaluated there (public code) | Communication dependency | Cost on RTX 3070 8 GB + 6 cores | Licence |
|---|---|---|---|---|
| **MPE** (MPE2 / PettingZoo / JaxMARL) | MARIE repo runs MPE (V); CDCMA (P); SARNet repo has CommNet/TarMAC/IC3Net on MPE predator-prey (search, U) | **Strong by design** in `simple_reference` / `simple_speaker_listener` (goal known only to the other agent) (K); **none** in `simple_spread` (full observation) (K). 2–3 agents, toy | Minutes to ~1 h per run (estimate, U) | MPE2 MIT (V); JaxMARL Apache-2.0 (V) |
| **VMAS** | CoDreamer (no code); BenchMARL (MIT, V) has model-free baselines, no comm methods (U) | **Moderate, unproven.** Discovery: own pos/vel + 15 target-lidar rays with range 0.35, target positions not observed, 2 agents must cover a target within 0.25, targets respawn (V, `discovery.py` defaults). CoDreamer's aggregate gain is marginal (P) | Light, vectorised torch; model-free runs < 1–2 h, small RSSM a few hours (estimates, U) | **GPL-3.0** (V, earlier survey): use as a pip dependency, do not vendor |
| SMAC | MAMBA (home), MARIE, MABL, CDCMA | **Weak.** Many SMAC maps are solvable by open-loop, timestep-only policies (SMACv2 paper, P); MAMBA never ablated messages (P) | **Heavy**: StarCraft II Linux binary under WSL, CPU-bound, MARIE 22 GB GPU (P). MAMBA wall-clock in its unread appendix (U) | SMAC MIT (V) + Blizzard AI/ML EULA for the binary (K) |
| SMACv2 | MARIE repo via SMAX `smacv2_*` maps only (V) | **Designed for it in the EPO variant** ("only the first agent to spot an enemy" sees it, so information must be passed on) (P). Default SMACv2: partial | Heavy (SC2); SMAX in JAX is lighter but is a re-implementation | MIT (V) + EULA (K); SMAX Apache-2.0 (V) |
| LBF | none of the model-based ones; TGCNet (2024) reports IC3Net/CommNet/TarMAC on LBF (search, U) | **None** at default full observation; **moderate** with small `sight` and forced cooperation (K) | Very light numpy grid | MIT (V) |
| RWARE | none relevant | **Weak**: local view, but the task is mostly exploration and coordination with sparse reward (K) | Env light, but MARL needs ~10^7 steps (K, U) | MIT (V) |
| MAMuJoCo | MARIE, MABL | **Unclear**: dependency is physical coupling through joints; `obsk` sets the view (K) | Moderate CPU; MAMBA "exceptionally time-consuming" there (MARIE App. E.1, P) | Gymnasium-Robotics MIT (V); MuJoCo Apache-2.0 (K) |
| Google Research Football | MAGIC (TarMAC/IC3Net/CommNet flags) (V) | **Weak** with the usual full `simple115` observation (K) | Heavy CPU game engine | Apache-2.0, **repo archived** (V) |
| IC3Net Predator-Prey / Traffic Junction | CommNet, IC3Net, TarMAC, MAGIC (V) | **Strong** at vision 0–1: an agent sees only its own cell (or 3×3), the prey location must come from teammates (K, IC3Net paper) | Very light; re-implementable in ~200 lines numpy | MIT (V) |
| **C0** (own UAV simulator) | none | **Unknown for UAV-to-UAV messages.** Today all fusion is at the BS and the controller is centralised (§5). Must be measured in A1-0 | numpy, 1 s steps, T = 200; 2,464 s for 11 regimes × 30 episodes × 7 policies on 6 procs (V, `c0-headroom.md`). RL needs a vectorised step | own code |

### 1c. Recommendation

| Role | Task | Why |
|---|---|---|
| Positive control for comm. dependency, model-free comm. baselines on their home task | **Predator-Prey, vision 0** (IC3Net setting; numpy re-implementation, config matched to the paper) | Dependency is strong by construction; CommNet / IC3Net / TarMAC were evaluated there with public MIT code; cheap on CPU (Rev. 1: screened first with 3 seeds and the primary levels, see §2e). Weakness: not a world-model benchmark |
| Standard world-model task | **VMAS Discovery** (5 agents, defaults; plus a variant with `lidar_range` 0.2 and `shared_reward=True`) | CoDreamer's home task (so CoDreamer-with-link is evaluated where it was designed); UAV-like search and joint coverage; partial observation verified in code. Risk: CoDreamer's VMAS gain is marginal, so A1-0 may drop it |
| Domain task | **C0, decentralised** (§5) | Position-dependent links and outages that are predictable from motion: the setting in which "predicting future message availability" can matter |
| Deferred | SMAC / SMACv2-EPO, one map, only as a MAMBA fidelity anchor | MAMBA's home benchmark, but SC2 + 8 GB GPU + unknown wall-clock; not in the 7-day plan. Running MAMBA's original code requires the user's approval and a code review (this sprint does not execute downloaded code) |
| Smoke test only | MPE `simple_speaker_listener` | Dependency is trivially strong; a 1-hour check that message plumbing works |

Not recommended: RWARE, MAMuJoCo and GRF (weak or unclear dependency, high cost); LBF only if VMAS Discovery fails
D1 and a second standard task is needed (LBF with `sight=1`, forced cooperation).

## 2. Communication-dependency protocol A1-0

Purpose: before any new architecture, measure (i) how much each task depends on communication and (ii) how much of
that value existing baselines keep under stochastic links when they are **trained with the link**.

### 2a. Execution-time information access (binding for every method)

At decision step t, agent i may use only:

| Allowed | Detail |
|---|---|
| Own observations and actions | o^i_{0..t}, a^i_{0..t−1}; own recurrent state |
| Delivered messages | the set D^i_{≤t} of packets (j, s, m, t_arr) with sender ID j, **creation step s**, payload m, arrival step t_arr ≤ t. Age at use = t − s |
| Causal ACK feedback | a receipt field piggybacked on teammates' packets: packet (j, s) carries, for every teammate k, a W-bit bitmap: bit w = "j had received k's packet created at s − w by step s" (w = 1..W; Rev. 1, replaces the 8-bit newest-step-per-teammate vector). Agent i therefore learns that j got its packet only when a later packet from j arrives. No separate free ACK channel. Header bits are always charged (§2c) |
| Public static knowledge | map, number of agents, link-regime **family** (not its realised outcomes) |

Not allowed: teammates' observations, latents, beliefs, actions or positions except through delivered packets; the
realised link state (loss draws, GE state, future delays); a teammate's receipt of a packet before the receipt vector
arrives. MAMBA's assumption that teammates' previous actions are observed is removed: actions travel inside the packet
(⌈log2|A|⌉ bits). Training may be centralised (CTDE: centralised critic, a world model trained on joint data), but
every input used at execution must pass a type guard and a behavioural causality test (perturb j's private state with
the link off; i's actions must not change), as in C0.

**Centralised references** (labelled references, never baselines):
- **REF-C (CTCE):** one controller sees the joint observation at t, same algorithm and budget. Upper reference for
  the value of information.
- **REF-L-state (link-state oracle, Rev. 1):** decentralised architecture, given the true current latent link state
  (GE Good/Bad state per pair, edge on/off in R6) and the true causal transition model for the future (so it can
  compute the exact P(arrival) for the next H steps, but not the realised draws). It is the upper bound for what a
  causal link-state filter (L) plus availability model (I) can add. Under i.i.d. loss (R3) and the R5 burst-1 control it
  carries no information beyond the mean loss, so REF-L-state − best baseline ≈ 0 there by construction.
- **REF-L-future (privileged future-outcome oracle, Rev. 1):** given the realised future delivery outcomes for the next
  H steps. This is non-causal. It can help even under i.i.d. loss (it knows which future packets will be lost), so it is
  reported as a privileged reference only and never used to justify a causal availability predictor.

### 2b. Regimes

Time unit = one environment decision step. Default topology T2 (direct broadcast, per-ordered-pair link). Each agent
sends one packet per step. "Lag" = arrival step − creation step.

| ID | Regime | Exact parameters | Severity levels (primary in bold) |
|---|---|---|---|
| R0 | No communication | nothing delivered, no receipt vectors | — |
| R1 | Ideal | lag 1 (MAMBA convention: packet from t used at t+1), no loss, float32 payload. **R1-0** (same-step, lag 0, CoDreamer convention) reported as an extra upper variant | — |
| R2 | Limited bits | payload hard cap B bits per agent per step, through a discrete bottleneck (k categoricals of 2^b classes, straight-through): 160 = 32×5 (MAMBA native), 64 = 16×4, 16 = 4×4, 4 = 1×4. Lag 1, no loss. Rev. 1: the header of §2c (8–15 bits) is charged on top; equal-bit comparisons use total serialized bits | 160, 64, **16**, 4 |
| R3 | Packet loss | i.i.d. Bernoulli per (sender, receiver, step), probability p. Lag 1 | 0.1, **0.3**, 0.5, 0.7 |
| R4 | Random delay | lag = 1 + D, P(D = k) ∝ q^k, k = 0..5 (truncated geometric). Out-of-order arrival allowed. Packets older than A_max = 8 steps are discarded | mean D ≈ 0.5, **1**, 2 |
| R5 | Gilbert-Elliott outages | two-state Markov chain per ordered pair; loss e_G = 0.01 (Good), e_B = 1 (Bad); stationary π_B = p_GB / (p_GB + p_BG) set to give mean loss ≈ 0.3; mean burst 1/p_BG. Lag 1. Variant R5-s: one chain per sender (uplink outage hits all receivers). Note (Rev. 1, found while implementing): the state chain has lag-1 autocorrelation 1 − p_GB − p_BG; with π_B = 0.293 it is 0 (exactly memoryless) at mean burst 1/(1 − π_B) ≈ 1.41, and −0.41 (slightly anti-correlated) at burst 1. Burst 1 is kept as the control (no positive correlation to exploit) | burst 1 (≈ i.i.d., negative control), **4**, 16 steps |
| R6 | Changing topology | (a) position-based (VMAS, C0): edge iff distance ≤ C; (b) Markov edge switching (Predator-Prey): each undirected edge off→on 0.3, on→off 0.1 per step. A missing edge = loss | VMAS C ∈ {∞, **0.5**, 0.3} world units (unverified scale: check the arena size); C0 air-to-air range §5 |
| R7 | Combined (optional) | B = 64, R5 burst 4, R4 mean 1, R6 primary | single |

Link draws use common random numbers: per evaluation episode, the loss uniforms, GE chains, delays and edge chains are
pre-drawn from the episode seed and are identical across methods. Delivery is action-independent here (unlike the
UAV3D uplink), except in R6(a) and C0, where positions depend on actions.

### 2c. Bit accounting

- Payload bits: B (R2) or the method's native size (R1, R3–R6, reported).
- **Primary resource measure (Rev. 1): total serialized bits per agent per step = payload + header + receipt field.**
  Every comparison of methods "at equal bits" uses this total. Payload-only bits are reported as a diagnostic.
- Why the old header was replaced: creation step 8 bits + sender ID ⌈log2 N⌉ + receipt vector 8N bits = 51 bits at
  N = 5, larger than the 16-bit primary R2 payload, so a header-free comparison was meaningless and a header-charged one
  was dominated by the header.
- **Header (Rev. 1):**
  - creation step mod 16: 4 bits. The receiver decodes it at arrival, where the in-flight age is < A_max = 8 < 16;
    held packets keep the decoded absolute step;
  - sender ID: ⌈log2 N⌉ bits;
  - receipt field: W-bit bitmap per teammate, W(N − 1) bits (bit w = "I had received your packet created at s − w").
    W = 1 is the default at lag 1 (no delay); W = 2 when R4 delay or bursts make single misses common. A lost
    receipt is recovered as long as one of the next W packets from that teammate arrives.
  - Totals: N = 3, W = 1: 4 + 2 + 2 = **8 bits**; N = 5, W = 1: 4 + 3 + 4 = **11 bits**; N = 5, W = 2: 15 bits.
- Alternative for very small payloads: receipts only every k-th packet (receipt cost W(N − 1)/k per step; confirmation
  delay up to k steps). Charged the same way if used.
- Methods that do not use receipts still pay for them when they share the protocol header; a "no-receipt header"
  (4 + ⌈log2 N⌉ bits) variant is allowed only if the method provably ignores receipts and is labelled.
- Report: total bits per agent per step (primary), payload bits (diagnostic), delivered packets per step, mean and
  p90 age at use.

### 2d. How messages are injected

| Method family | Ideal behaviour | Link injection (each a separate arm) |
|---|---|---|
| **MAMBA-style** latent broadcast (**MAMBA-lite**, our reimplementation; transformer "communication block" over all agents' (z_{t−1}, a_{t−1}), self token always present) | all senders' previous-step tokens | **M-mask:** attention mask removes senders with no packet arriving this step (the code already passes a `mask` argument to the attention stack; V, `rnns.py`). **M-hold:** use the newest delivered (z_s, a_s), no age. **M-hold+age:** add an age embedding and a "never received" token. **Imagination:** (a) ideal, as in MAMBA; (b) the same link regime sampled in imagination (masks, delays, holds). (b) is a baseline, not the new method (§3). Bits: z = 160 bits; R2 shrinks the categoricals |
| **CoDreamer-style** GNN (**CoDreamer-lite**, our reimplementation; no public code; same-step, distance graph) | one message round per step (R1-0) | Graph edges dropped per realised link; with lag ≥ 1 the GNN consumes the newest delivered node features with age as an edge feature; same three variants (mask / hold / hold+age) and the same two imagination options |
| **Model-free learned comm**: CommNet (mean), TarMAC (attention), IC3Net (learned gate) on a recurrent IPPO/MAPPO backbone | same-step in the originals; here lag 1 | Missing packets removed from the mean / attention set (mask), or newest-held with age; IC3Net's gate becomes the send decision. Discrete bottleneck for R2 |
| No-comm baselines | — | IPPO-GRU; IDreamer (independent world models); MATWM-style teammate predictor |
| Classical (Predator-Prey, C0) | — | Kalman / count-based belief per agent + timestamped buffer + newest-belief forward prediction (Schenato) + CI fusion; hand-coded policy on the fused belief |
| Obs-sharing heuristic | send own observation | quantised to B bits in R2 |

Training conditions for every learned baseline: **TR-ideal** (train R1, test regime: zero-shot), **TR-match** (train
and test on the same regime), **TR-rand** (train on a random mixture of R2–R6 levels, test each). Retention below uses
the best of TR-match and TR-rand, so baselines are not handicapped. Message dropout during training (TR-match under
R3) is itself the standard robustness trick and is therefore part of the baseline.

**Labels and fidelity (Rev. 1).** MAMBA-lite and CoDreamer-lite are our reimplementations and are always labelled
"-lite". A result is called "MAMBA" or "CoDreamer" only after a fidelity check:
- MAMBA-lite: reproduce the published ordering and the order of magnitude of MAMBA vs a no-comm world-model
  baseline on one task where MAMBA's paper or code gives numbers (or, approval-gated, one anchor run of the original
  code), with the same communication block (previous-step (z, a), attention over agents) and latent size;
- CoDreamer-lite: reproduce the sign and order of magnitude of CoDreamer vs IDreamer on VMAS Discovery at CoDreamer's
  settings (5 agents, 500k env steps, same GNN radius), since no code exists.
Until then, every table says "MAMBA-lite (ours)" / "CoDreamer-lite (ours)".

### 2e. Metrics, budgets and seeds

- **Return:** mean evaluation return at the end of a fixed env-step budget; aggregated as IQM over seeds (rliable
  style) with 95% stratified bootstrap CIs. Unit of independence = training seed.
- **Sample efficiency:** area under the learning curve normalised by budget, and env steps to reach 80% of the
  ideal-comm final return.
- **Common budgets (Rev. 1).** Model-free and model-based arms are compared at the **same environment-step budget**
  (and, as a secondary view, at every common checkpoint of the learning curves). Wall-clock time, GPU/CPU hours and
  gradient updates are reported separately and never mixed into the return comparison. A sample-efficiency claim
  ("model-based needs fewer steps") requires budget-matched learning curves for both arms up to the larger budget,
  not a model-based run at 300k compared with a model-free run at 2M.
- Budgets: fixed per task after the pilot (below) and before the confirmatory runs. Previous placeholders
  (Predator-Prey 2M model-free / 300k model-based; VMAS Discovery 5M / 500k, CoDreamer used 500k, P; C0 1M) are
  starting points only; any model-free vs model-based comparison is made at the common budget.
- **Seeds (Rev. 1): pilot / selection seeds are separate from confirmatory seeds.**
  - Pilot seeds (e.g. 100–102) are used to choose the task, the regime levels, the training budget, the
    hyper-parameters and the "best" method of each family (J^b in §2f).
  - Confirmatory seeds (0–4, or 0–2 in a screen) are used only to estimate J for the pre-selected methods.
    Choosing the winner on the confirmatory seeds and reporting its score on the same seeds is not allowed; if it is
    done (e.g. a max over families), it is labelled "optimistic, selection on the same seeds".
  - Evaluation episodes: CRN link traces, seeds 20000+ (≥ 100 per training seed); learning-curve episodes use a
    separate seed range (10000+).
- **Pilot first, confirmatory later (Rev. 1).** A1-0 is a pilot/screen (one task, few methods, 3 seeds, primary
  regime levels, TR-match only). The full matrix (7 regimes × all levels × 3 training conditions × all methods ×
  5 seeds) does not fit one RTX 3070 + 6 cores in this sprint and is out of scope now. A confirmatory matrix is
  pre-registered only after the pilot has chosen task and mechanism.
- Secondary: bits, age at use, delivered fraction; for world models, one-step and k-step teammate-state prediction
  error under the link.

### 2f. Decision rules (pre-registered)

Let J^b be the best value among method families in a condition (best no-comm family for R0; best comm family for R1),
J_rand the random policy, ΔV = J^b_R1 − J^b_R0. Rev. 1: "best" is chosen on pilot seeds (§2e) and J^b is then
estimated on confirmatory seeds; a max over families on the confirmatory seeds is reported only as an optimistic
sensitivity.

| Rule | Condition | Action |
|---|---|---|
| **D0 sanity** | ideal-comm baselines reach the order of their published results on their home task (IC3Net family on Predator-Prey; CoDreamer-lite vs IDreamer-lite on Discovery, Rev. 1: this is also the fidelity check of §2d) | otherwise fix the re-implementation before any decision |
| **D1 drop task (Rev. 1 wording)** | (a) the 95% CI of ΔV excludes 0 **and** ΔV / (J^b_R1 − J_rand) < **0.10** → "communication dependency too small for A": drop the task. (b) the 95% CI of ΔV includes 0 → **"insufficient evidence"** (not "no communication dependency"): the task is not used for A on this evidence; it is re-screened only with more seeds or a stronger method if there is a reason (e.g. ΔV point estimate ≥ 0.10 but wide CI). (c) CI excludes 0 and ratio ≥ 0.10 → task passes D1 | as stated |
| **D2 deprioritise new architecture** | retention ρ_r = (J^{best baseline}_r − J^b_R0) / ΔV ≥ **0.80** in every stochastic regime at the primary level (R2 16 bits, R3 p 0.3, R4 mean 1, R5 burst 4, R6 primary), **and** REF-L-state adds < 0.10 ΔV over the best baseline (Rev. 1: REF-L-state, not REF-L-future) | deprioritise the new architecture on that task |
| D2-narrow | 0.5 ≤ ρ_r < 0.8 in some regime | proceed only with a pre-registered mechanism ablation in that regime |
| GO | ρ_r < 0.5 in ≥ 2 regimes, or REF-L-state − best baseline ≥ 0.2 ΔV in R5 / R6 | build the §3 pilot on that task |
| REF-L-future (Rev. 1) | reported for every regime incl. R3 | privileged only; a large REF-L-future gap with a small REF-L-state gap means the remaining value is in unpredictable draws, not in link-state inference, and does **not** support GO |
| Negative-control check (Rev. 1 scope) | applies to the **link-predictability components** (link filter L, availability model I; arm A-noI vs ISWM): in R5 burst 1 (≈ i.i.d.), R3 and R1 they must not add over "stationary delivery rate" / "sampled link in imagination". The whole ISWM **may** beat A-naive under i.i.d. loss through the ledger and teammate-knowledge head Q; that is not a failure of the control | if L/I add a gain under i.i.d. loss, that gain is not from predicting availability |

If D1 drops VMAS Discovery, LBF (sight 1, forced cooperation) is screened as the replacement standard task.

## 3. Candidate method sketch (to be audited, not claimed)

Working name: **information-state world model (ISWM)**. Idea (reviewer): separate *physical dynamics* (what the world
and the teammates do) from *information dynamics* (what each agent will know after communication events, including
whether future packets will arrive), and use both in imagination so that each imagined agent acts only on what it
would know.

### 3a. Which component predicts what

| Component | State | Predicts | Learned or given |
|---|---|---|---|
| Physical model P (per agent, RSSM as in Dreamer/MAMBA) | h^i_t, z^i_t | own next observation embedding, reward, continuation; teammates' physical state as far as messages and own view support it | learned |
| Message encoder E | — | payload m^i_t ∈ {0,1}^B from (h^i_t, z^i_t) | learned (discrete bottleneck) |
| **Knowledge ledger K** | for every ordered pair: newest creation step delivered (j→i), newest receipt confirmed (i→j), ages | deterministic bookkeeping of what was sent, delivered and confirmed | **given** (exact rules of the protocol in §2a) |
| **Link-state filter L** | belief λ^i_t over the link state per pair (e.g. GE Good/Bad, edge on/off) | posterior from own arrivals and receipt vectors | given (HMM forward filter) when the link family is known; learned (GRU on ledger events) otherwise |
| **Information-dynamics model I** | (λ^i_t, own and estimated teammate positions, payload size) | P(packet from j created at s arrives by t+k) for k = 1..H; distribution of age at use | given analytic model / learned from logged deliveries; both arms |
| **Teammate-knowledge head Q** | (h^i_t, K^i_t, λ^i_t) | a summary of what teammate j currently knows about the task-relevant state (e.g. j's belief of the prey / target positions, or j's last received z^i) | learned; the target exists only in centralised training |
| Policy π^i, critic V | actor: (h^i_t, z^i_t, K^i_t, λ^i_t, Q outputs); critic may be centralised | actions; optional communication action (send / what) | learned |

### 3b. Imagination with information dynamics

1. Start from replayed states: each agent's (h, z), its ledger K and link belief λ, all from causal data.
2. Roll the physical model forward for all agents jointly (centralised in training, as MAMBA does).
3. At each imagined step, **sample link outcomes from I** (not from the true simulator), update each imagined agent's
   ledger and link belief, and deliver only the sampled packets, with ages.
4. Each imagined actor receives only its knowledge-consistent input: its own imagined observation embedding plus the
   packets its ledger says it holds. The critic may see everything.
5. Losses: Dreamer-style world-model losses; delivery log-likelihood for a learned I (Brier and calibration
   reported); Q supervised on true teammate knowledge; actor-critic on imagined returns.

The link model enters training twice: the real environment samples the link (data collection), and I samples it in
imagination. Mismatch between the two is an explicit test arm.

### 3c. Ablations that isolate the mechanism

| Arm | Removes | Expected if the mechanism is real |
|---|---|---|
| A-ideal | link in imagination (MAMBA original) | worse under R3–R6 |
| A-naive | ledger, L, I, Q; link sampled i.i.d. at the mean loss in imagination, inputs masked (M-hold+age) | worse under R5 burst ≥ 4 and R6. Under R3 / R5 burst 1 (Rev. 1): may still be worse than ISWM because of Q and the ledger; only the L/I part is expected to add nothing there |
| A-noI | I (and L) replaced by the stationary delivery rate | worse only where availability is predictable (bursts, distance); **≈ ISWM under R3 and R5 burst 1 (the negative control, Rev. 1)** |
| A-noQ | teammate-knowledge head | worse where acting depends on what teammates already know |
| A-mismatch | I trained on burst 4, tested burst 16 (and vice versa) | graceful degradation; quantifies robustness |
| A-givenI vs A-learnedI | learning of I | learned ≈ given when data suffice |
| REF-L-state (Rev. 1) | error of L (true current link state + true transition model given) | upper bound for causal link-state inference; ≈ A-noI under R3 / R5 burst 1 by construction |
| REF-L-future (Rev. 1) | all causal uncertainty about future deliveries (realised outcomes given) | privileged reference only; can help under i.i.d. loss; never evidence for I |
| Negative controls (Rev. 1 scope) | R1 (ideal) and R5 burst 1 / R3 | L and I add nothing over A-noI; ISWM vs A-naive may differ through Q |

### 3d. Closest prior art to check before any claim

| Line | Items | Overlap |
|---|---|---|
| Dec-POMDP planning with stochastic communication | **Spaan, Oliehoek & Vlassis, ICAPS 2008**: messages delayed by one or more stages, and the model "explicitly accounts for the probability that communication succeeds in future stages" (P, abstract); Oliehoek et al. one-step delayed communication via Bayesian games (P); Goldman & Zilberstein Dec-POMDP-Com (K); Wu, Zilberstein & Chen bounded communication (K) | **Direct conceptual overlap with "predict future message availability and plan with it"** (exact, small problems, no learned models) |
| Reasoning about what teammates know | Roth, Simmons & Veloso, joint beliefs for execution-time communication decisions (AAMAS 2005, K); MACKRL common knowledge (K); "Planning Not to Talk" (Karabag et al., AAMAS 2022: minimum-dependency policies robust to communication loss; imagined teammate copies) (P) | Overlap with the teammate-knowledge head Q and with planning for outages |
| Multi-agent world models with messages | MAMBA, CoDreamer, Dreamer-CPC (2026, messages also in imagination, no channel) (P) | Communication inside imagination is covered; channel is ideal everywhere |
| World models replacing or repairing messages | MATWM teammate predictor; RMIO (obs-loss reconstruction, arXiv 2411.19639); Zeng & Zhang (training-time sharing) | Zero-message and loss-repair baselines |
| Delayed / lossy-message MARL | CDCMA (random delay, predicted futures), DACOM (delay-aware), TMC (loss-robust temporal message control, arXiv 2010.14391), message dropout (Kim et al. 2019, K), Decoupled Delay Compensation (Mednikov & Gal 2026, belief filter under delay + loss), MARL with communication-constrained priors (arXiv 2512.03528, lossy, details unread) | Link-aware model-free and filter baselines |
| Networked estimation / control | Schenato 2008; HR3L (single link, Gilbert-Elliott loss in the loop); PPC | Belief sharing, outage-aware prediction on one link |

Reads owed: Spaan et al. 2008 full text, Roth et al. 2005, CDCMA and TMC experimental details, 2512.03528 channel
model, MATWM code/licence, MAMBA appendix (wall-clock).

### 3e. Novelty risks (honest)

1. **"Sample the channel in imagination" is a one-line extension of MAMBA.** It is arm A-naive and a baseline; it
   cannot be the contribution.
2. **Spaan et al. 2008 already formalise planning with the probability of future communication success**, and Roth et
   al. reason about joint beliefs for communication decisions. A contribution must be the scalable learned version with
   a demonstrated gain over A-naive, not the concept.
3. **Recurrent policies may infer link state implicitly** from ages and receipt vectors. If M-hold+age with TR-match
   matches ISWM, the explicit information model adds nothing (rule D2).
4. **Predictability is the whole lever for L and I.** Under i.i.d. loss, future availability is unpredictable beyond
   its mean, so the expected gain of the link-predictability components is zero there by construction (Rev. 1: the
   teammate-knowledge head Q is a separate lever and can help under i.i.d. loss). Any gain must come from correlated outages (GE bursts) or
   position-dependent topology. That narrows the claim to "predictable link dynamics", and in C0 overlaps with
   direction C (moving to restore links) and CommDreamer (single-UAV radio-aware flight).
5. **Benchmark dependency may be weak** (CoDreamer's VMAS gain is marginal; MAMBA never ablated messages). A1-0
   exists to find this out first.
6. **CTDE fairness critique** (DMAWM: latent broadcasting leaks teammate information). The access rules in §2a and the
   bit accounting must hold for every arm.
7. **Re-implemented baselines can be weaker than the originals.** D0 and, later, one MAMBA anchor run on SMAC with the
   original code (with approval) address this.

## 4. Implementation plan, next 7 days

Principle: re-implement small components in the existing Windows venv (torch 2.12 + CUDA, checked), with no
dependency on the MAMBA / MARIE stacks. VMAS is the only new pip dependency (GPL-3.0, not vendored).

**MAMBA's code base and adding a link.** Communication sits in one place: `RSSMTransition.forward` in
`networks/dreamer/rnns.py` runs `AttentionEncoder(3, hidden, hidden, dropout=0.1)` over
`cat(prev_actions, prev_states.stoch)` of all agents and already accepts a `mask`; the deterministic state stays
per agent (V, source read). Per-sender drop ≈ 5–15 lines plus passing masks through `rollout_representation` and
`rollout_policy` (which currently pass none); delay/hold ≈ 10–30 lines plus per-sender history buffers in the
controller, worker and rollouts (estimate). The obstacle is the stack, not the code: Python 3.7, torch 1.7, ray 1.13,
StarCraft II under WSL. Decision: read MAMBA as a reference, re-implement its RSSM + communication block (~600–900
lines) and validate against D0; an original-code anchor run is a later, approval-gated step.

### 4a. Files (new folder `swarmbridge/experiments/swarmwm/a1/`)

| File | Content | Tests |
|---|---|---|
| `channel.py` | regimes R0–R7; per-pair packet queues with creation step, lag, expiry; GE chains; edge chains; bit caps; receipt vectors; CRN traces per episode seed | `test_channel.py`: loss / burst / delay statistics match parameters; no packet delivered before creation + lag; CRN identical across methods; receipt causality (i never learns of a delivery before a packet from j carries it); bit ledger identities |
| `envs/predprey.py` | numpy Predator-Prey (IC3Net setting; vision 0; grid and agent count from the paper, to verify), vectorised over envs | causality, reward, termination |
| `envs/vmas_discovery.py` | thin wrapper over `vmas` Discovery returning per-agent obs + positions for R6(a) | shapes; positions only to channel, not to agents |
| `envs/c0_dec.py` | decentralised C0 adapter (§5) | type guard + behavioural causality across agents |
| `agents/ippo_rnn.py` | recurrent IPPO / MAPPO, optional message input (mask / hold / hold+age) | — |
| `agents/comm_mf.py` | CommNet, TarMAC, IC3Net gate on top of `ippo_rnn`, discrete bottleneck | bottleneck emits exactly B bits |
| `agents/wm_rssm.py` | small DreamerV3-style RSSM (discrete 16–32 categoricals), actor-critic in imagination | — |
| `agents/wm_comm.py` | MAMBA-style transformer block (previous step) and CoDreamer-style GNN (same step / with age), link injection variants | masked senders get exactly zero attention weight |
| `run_a10.py`, `analyse_a10.py` | regime × method × condition × seed driver (manifest, code hashes, CSV); IQM, bootstrap CIs, ΔV, ρ_r, D0–D2 verdicts | — |

### 4b. Day plan and compute (all compute figures are estimates to confirm by a timing pilot on day 1–2)

| Day | Work | Compute |
|---|---|---|
| 1 | `channel.py` + tests; `predprey.py` + tests; timing pilot | CPU minutes |
| 2 | `ippo_rnn.py`, `comm_mf.py`. **First runnable experiment (A1-0 pilot + screen on Predator-Prey, Rev. 1):** pilot seed(s) choose budget and best comm family; screen: IPPO-GRU (R0), IPPO + obs-sharing and one learned-comm baseline under R1, R3, R5 burst 4, R5 burst 1, REF-C; 3 confirmatory seeds | CPU, ≤ 6 processes, ≈ 3–4 h wall |
| 3 | Only if the pilot points to a task and a mechanism: E2 on that task (remaining primary levels R2, R4, R6; TR-ideal / TR-rand), classical belief baseline, REF-L-state / REF-L-future. `c0_dec.py` + tests | sized from the pilot timing; confirmatory matrix pre-registered first |
| 4 | `wm_rssm.py`, `wm_comm.py` (MAMBA-lite, CoDreamer-lite, IDreamer-lite); D0 on Predator-Prey R1 vs R0 | GPU: 3 seeds × 3 models × ≈ 2–3 h at 300k steps (est.) |
| 5 | VMAS Discovery wrapper; E3: D1 screen on Discovery (IPPO R0 / R1, MAMBA-lite R0 / R1, CoDreamer-lite R1-0), 3 seeds first | GPU ≈ 12–20 h total (est.); runs in the GPU lock |
| 6 | E4: C0-dec D1 screen (classical decentralised MPC with and without UAV-to-UAV messages; IPPO R0 / R1) and MAMBA-lite under R3 / R5 on Predator-Prey | CPU overnight + GPU ≈ 10 h (est.) |
| 7 | Analysis; D0–D2 verdicts per task; written decision on whether §3 (ISWM) gets a pilot, on which task and in which regimes | — |

Risks to the schedule: model-based runs are the bottleneck on one 8 GB GPU; if one MAMBA-lite run exceeds ~4 h at
300k steps, the world-model arms use 3 seeds and only R0, R1, R3 and R5 in week 1. Long jobs are launched detached
(WMI `Win32_Process Create`), not as session-bound background jobs.

Rev. 1: days 4–6 are conditional on the A1-0 pilot. World-model arms (MAMBA-lite, CoDreamer-lite) are run at the same
env-step budget as the model-free arms they are compared with (§2e), and a full 5-seed confirmatory matrix is not part
of this sprint.

## 5. C0 adaptation for decentralised execution

Current C0 (`sim.py`, read): one controller receives `Observation` with every UAV's pose, every UAV's local Kalman
tracks (`loc_m`, `loc_P`, `loc_has`), every UAV's detections (`det`) and the **exact** receiver belief (`rx_m`,
`rx_P`, `rx_has`, "known to the fleet via ACKs"); it returns all velocities and all messages. Messages go only to the
BS, over a Bernoulli distance link, and are applied the same step. Target IDs are global (association known). There
is no UAV-to-UAV channel at all, so direction A has nothing to test in C0 as it stands.

| # | Change | Detail |
|---|---|---|
| 1 | Per-agent observation | `LocalObservation_i(t, own pose, own loc tracks, own detections, delivered packets with (sender, creation step, arrival step), own receipt history)`; no other UAV's tracks, detections or pose |
| 2 | Per-agent controllers | runner calls `act_i(LocalObservation_i)` → (v_i, packets_i); no shared Python state between agents (separate objects, checked by a test) |
| 3 | UAV-to-UAV channel (T2) | per ordered pair, from `a1/channel.py`; base probability from an air-to-air distance model (sigmoid in distance with LoS blockage by obstacles; parameters to be fixed and stated as assumptions); the R2–R6 regimes on top; lag ≥ 1 |
| 4 | Relay topology (T1) as a variant | UAV → BS uplink (existing model), BS → all downlink broadcast charged in bits and lag |
| 5 | Receiver belief no longer known | remove `rx_*` from agent inputs; each UAV keeps its own estimate of what the BS holds from its own ACKs (ACK lag 1, ACK lost with the reverse-link probability); what teammates delivered to the BS is known only through teammates' packets |
| 6 | Packets in bits | payload = track message (194 bits per Kalman belief, as in R7) or a learned code of B bits; header and receipt vector charged; cap per step in bits instead of `k_msg` |
| 7 | Same-step application removed | packets created at t are applied from t + lag; BS update follows the same rule |
| 8 | Task variants | **R-BS** (current reward: BS tracking cost; UAV-to-UAV messages matter only for coordination) and **R-team** (mean over UAVs of each UAV's own belief error: team situational awareness, where peer messages matter directly). A1-0 D1 is evaluated on both |
| 9 | Baselines | decentralised joint MPC: each UAV runs the existing joint MPC on its own tracks + delivered teammate states (stale) + its own estimate of the BS belief; patrol and perception-aware variants as before; Kalman + CI fusion of received tracks |
| 10 | References | the current centralised `Observation` controller becomes REF-C; Rev. 1: two link oracles, REF-L-state (true current link state + transition model) and REF-L-future (future link uniforms, privileged only) |
| 11 | CRN | pre-draw per seed: air-to-air uniforms (T × N × N × slots), GE chains per pair, delays, ACK uniforms, alongside the existing streams |
| 12 | Tests | extend the field whitelist to `LocalObservation`; cross-agent behavioural causality (perturb UAV j's detections after t0 with all links to i off → UAV i's actions bit-identical); receipt causality; bit ledger identity |
| 13 | Learning speed | vectorise `step` over episodes (currently one Python loop per episode, MPC ≈ 105 ms per step) before any RL arm |
| 14 | Kept for now, labelled | global target IDs (no association); a later variant uses ID-free tracks with association |

Expected dependency in C0 is uncertain: with the BS as the only consumer (R-BS), peer messages help only to avoid
duplicated coverage; R-team is where peer communication carries task-critical information. If both fail D1, C0
remains a direction-C tool rather than an A benchmark.

## Sources checked on 08/12

- MAMBA: github.com/jbr-ai-labs/mamba (README, `requirements.txt`, file tree, `networks/dreamer/rnns.py`, GitHub API);
  arXiv 2205.15023 (HTML).
- CoDreamer: arXiv 2406.13600v1 (HTML). Code search: none found.
- MARIE: github.com/breez3young/MARIE (README, API); arXiv 2406.15836v2 (App. A.2, App. H, Table 16).
- MABL: arXiv 2304.06011, AAMAS 2024 (abstract and search only).
- Dreamer-CPC: arXiv 2607.19809. RMIO: arXiv 2411.19639 (search snippet). Planning Not to Talk: arXiv 2201.06619.
  Communication-constrained priors: arXiv 2512.03528 (abstract). Spaan, Oliehoek & Vlassis, ICAPS 2008 (abstract).
- IC3Net, MAGIC: GitHub API and READMEs (via search). SMACv2: arXiv 2212.07489 (via search).
- Licences via GitHub API: SMAC, SMACv2, LBF, RWARE, Gymnasium-Robotics, MPE2, BenchMARL (MIT); JaxMARL (Apache-2.0);
  GRF (Apache-2.0, archived). VMAS GPL-3.0 from the C0 survey. VMAS Discovery defaults from `discovery.py`.
- Local: `nvidia-smi` (RTX 3070, 8 GB); C0 `sim.py`.
