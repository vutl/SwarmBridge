# Novelty reads R2 (08/12/2026): DHD, DRL-DCMPC, Spaan 2008, Roth 2005

Scope: four reads owed by `novelty-addendum-r1.md` and `a1-benchmark-protocol.md` §3d. They are checked against
W0-X and the planned W0-Coverage (`w0-lite-ha3.md` §6), G-W2 fusion baselines, the ISWM sketch (`a1-benchmark-protocol.md`
§3) and directions A and C (`day7-decision-matrix.md`).

This is a targeted read, not a systematic review. Claim tags as in `novelty-addendum-r1.md`:
- **F**: full text read.
- **M**: method / system-model sections read.
- **A**: abstract only.
- **K**: textbook knowledge, not re-checked.
- **U**: unread or inaccessible.

| Paper | Tag | Source read |
|---|---|---|
| DHD, Wang et al., NeurIPS 2024 | **F** (main text, appendix, checklist) | local PDF `pdf/Drones Help Drones ...pdf` |
| DRL-DCMPC, Liu, Xie, Wang, IEEE Access 14, pp. 80590–80608, 2026 (CC BY 4.0) | **F** (main text, all tables and figures; updated 08/12 evening) | local PDF `pdf/world-models/Trajectory Planning and Tracking ... Cognitive MPC.pdf`, supplied by the user. The tables are vector outlines without text, so pages 8–14 were rendered to images (WSL `pdftoppm`) and read visually |
| Spaan, Oliehoek, Vlassis, ICAPS 2008 | **F** | local PDF `pdf/world-models/Spaan Oliehoek Vlassis ...pdf` |
| Roth, Simmons, Veloso, AAMAS 2005 | **F\*** (same algorithm, read in two same-author full texts; the exact AAMAS PDF is **U**) | (1) local PDF `pdf/world-models/Roth Simmons Veloso - Decentralized Communication Strategies for Coordinated Multi-Agent Policies.pdf`. Checked 08/12: the title page shows that title and the authors only, with no venue or year. The PDF was created 21/09/2004, and the manifest source is `cs.cmu.edu/~mmv/papers/05nrl-maayan.pdf`. So it is most likely the 2005 NRL multi-robot workshop chapter (venue inferred from the file name, not printed). **It is not the AAMAS paper** "Reasoning About Joint Beliefs for Execution-Time Communication Decisions". (2) Roth's PhD thesis, CMU-RI-TR-08-04, 2007, Ch. 4 (ACE-PJB-COMM). It says it presents the Roth et al. 2005 paradigm in detail and still calls the algorithm DEC-COMM in one place |

Downloads (thesis PDF only) and page renders were kept in the session scratchpad and treated as data.

---

## 1. DHD: Drones Help Drones (NeurIPS 2024) — F

**Setting.**
- N = 4 drones, CARLA Town10, fixed positions at intersections, 50 m altitude, one forward camera each (90° FoV,
  1600×900, oblique). Cover about 100 m × 100 m together. Sampled at 2 Hz.
- Task: end-to-end BEV instance segmentation plus future flow (PowerBEV decoder). 3 past frames (1 s) → 4 future
  frames (2 s). Vehicles only.

**What is sent.**
- Intermediate BEV features. Each drone sends a 1-channel compressed "information volume" map I_j (sliding-window
  feature discrepancy, Eq. 4) for comparison.
- **Receiver-aware selection:** complementary score S_jk = I_j · (1 − I_k), top-K cells sent. The sender ranks its cells
  by what the receiver lacks. Transmission ratio 25% of BEV cells.
- Receiver warps, fills gaps by learned Gaussian interpolation, fuses by learned per-pixel weights.

**Channel.** None. Synchronous, lossless, no delay. Bandwidth is a cell ratio, not bits. The limitation section lists
latency and communication frequency as future work.

**Prediction.** Physical future only (segmentation and flow). No prediction of message delivery or of teammates'
knowledge, beyond the one-shot I_k exchange.

**Results (val, 30 scenes, no error bars; checklist says no repeats).**

| Arm | IoU short / long (%) | VPQ short / long (%) |
|---|---|---|
| No collaboration | 38.1 / 32.6 | 31.1 / 27.8 |
| Late collaboration (merge outputs) | 57.1 / 51.4 | 47.5 / 43.6 |
| Early collaboration (raw images) | 62.8 / 54.5 | 51.7 / 45.9 |
| Where2comm / UMC / V2X-ViT / V2VNet | 57.5 / 51.4; 57.3 / 52.3; 61.5 / 53.3; 59.6 / 53.8 | 48.6 / 44.2; 48.3 / 44.3; 50.2 / 45.7; 50.5 / 46.9 |
| DHD (25% ratio) | 61.4 / 54.0 | 50.4 / 46.2 |

- Drones 1 → 2 → 3 → 4 (Table 4), long range IoU: 31.1 → 45.4 → 50.2 → 54.0. Short range saturates at 3 drones.
  The authors explain the long-range gain by coverage of road branches seen by one drone only.
- Transmission ratio: flat from 50% to 25%, large drop below 10%, no gain below 0.25%.
- Also: GBG depth module (ground prior) cuts BEV position error by > 20%; generalises to CoPerception-UAVs detection.

**What is evaluated.** Whole-area segmentation, IoU and VPQ over all GT vehicles in the BEV grid. **No split by objects
seen or unseen by the ego drone.** Occluded and out-of-range objects are shown only qualitatively (Fig. 7).

**Code / data.** Code on GitHub (WangzcBruce/DHD); the GitHub API reports **no licence file**. Air-Co-Pred on Baidu and
Hugging Face (BRUCE-WZC/AIR), 200 scenes (170 / 30), 32k images, ~430k 3D boxes, nuScenes format; **no licence on the
HF card**. The paper says data were made with CARLA (MIT). Reuse terms are unclear → ask the authors before any
redistribution; local research use as a baseline needs the same check.

**Overlap with W0-X / W0-Coverage.**
- **Covered by DHD:** "cooperative multi-drone trajectory prediction on CARLA helps a lot". Its +61–66% relative gain
  over no collaboration (from Table 2; the text quotes 42.6–79.4%, which does not match its own table) is a scene-level number that mixes coverage (objects outside the ego view) with better BEV
  geometry. W0-X measured something different: tracks the receiver already has, object-set inputs, delay and loss.
  The two results are consistent: the big value of communication is coverage, not refinement.
- **Not covered by DHD:** an object-level split ego-seen vs ego-unseen; any delay, age or loss; message size in bits;
  object-set (track) messages; per-UAV prediction under asynchronous links.
- **Receiver-aware selection** (I_j(1 − I_k)) is a cheap "what the teammate lacks" proxy. It is prior art for the ISWM
  teammate-knowledge head Q at feature level (ideal channel, one-shot exchange of I_k).
- **Cross-use.** Both datasets are CARLA, nuScenes-format, multi-UAV with camera poses. Running DHD on UAV3D (5 UAVs,
  irregular ~0.5 s steps) or OBJ-T on Air-Co-Pred (2 Hz, static drones) looks feasible but is **not checked**
  (UAV3D frame timing and DHD's fixed 2 Hz temporal model may not match).

---

## 2. DRL-DCMPC (IEEE Access 2026) — F

Read in full on 08/12 from the user-supplied PDF. Licence CC BY 4.0. Section and table numbers below are the paper's.

**Setting (§II-B, §IV-A).**
- N = 5 quadrotors track **one moving target** in a 3D power-line corridor.
- UAV model: double integrator; cruise 6 m/s, max 12 m/s, max acceleration 3 m/s².
- It is simulation only: a custom Python 3.10 simulator, no ROS.
  - Corridor geometry (towers, spans, buffers, terrain) is "reconstructed from measured field data".
  - Target trajectories and UAV logs are replayed from measured records.
  - Wind and packet loss are injected.
- The authors state explicitly that this is "not a full physical outdoor flight test".

**Observation and belief model.**
- A measurement z_i exists only when the target is inside the FoV and in line of sight.
- A differentiable visibility score ρ_i ∈ [0, 1] depends on viewing angle, range and an occlusion margin to towers,
  wires and terrain. The noise covariance R_i decreases with ρ_i.
- Each UAV keeps a local belief (μ_i, Σ_i), "e.g., EKF".
- There is **no real detector** in the loop. Camera/LiDAR perception with occlusion-aware detection is listed as future
  work.

**Fusion (§III-D, Eq. 3).** Standard two-source CI:
- Σ⁻¹ = ω Σ_a⁻¹ + (1 − ω) Σ_b⁻¹, and μ = Σ(ω Σ_a⁻¹ μ_a + (1 − ω) Σ_b⁻¹ μ_b).
- ω is chosen per fusion event by a 1-D search that minimises det(Σ).
- Beliefs are fused "only when communication occurs".
- **No time alignment is described.** There are no timestamps and no forward prediction of a delayed neighbour belief
  to the receive time. Asynchrony is handled only by CI's conservativeness.
- Table 11 (fixed ω vs adaptive):

| ω | Visibility (%) | RMSE (m) | Comm (kbps/UAV) | Violations (%) |
|---|---|---|---|---|
| 0.2 | 92.3 | 2.6 | 8.9 | 0.5 |
| 0.5 | 93.0 | 2.4 | 8.5 | 0.4 |
| 0.8 | 92.1 | 2.7 | 8.7 | 0.5 |
| adaptive | 93.5 | 2.3 | 8.2 | 0.4 |

**Link model (§IV-A, Fig. 5b).**
- Bandwidth cap 20 kbps per UAV and a **fixed 80 ms latency**.
- "Packet-loss characteristics matched to the measured communication statistics". No rate or process is given;
  Fig. 5b shows "e.g., 5%".
- Time-varying neighbour graph (Fig. 5b: 11 edge changes and a bandwidth-cap event).
- Not modelled: random delay distribution, bursts, ACKs, MAC contention, link quality as a function of position.
- Inconsistency: Fig. 5b labels the cap "e.g., 10 Mbps", while the text says 20 kbps.

**Event trigger (§III-D, §III-F, Table 1).**
- "UAVs transmit belief messages only when trigger conditions are met".
- The rule itself is given only as an example: "transmit if uncertainty–visibility degrades beyond a threshold".
- Thresholds: θ_unc = θ̄_unc + Δθ_unc and θ_vis = θ̄_vis + Δθ_vis. The offsets lie in [−0.2, 0.2]; the nominal θ̄ values
  are **not reported**.
- The trigger is **sender-local** (own uncertainty and visibility). Nothing depends on what the receiver knows.

**Message content and bit rate.**
- Content: the belief (μ_i, Σ_i) of the single target. **No bits per message or message rate are given.**
- 8.2 ± 2.1 kbps/UAV is measured usage under the 20 kbps cap. Other rates: periodic exchange with fixed weights
  18.0 ± 0.2; Geometry-MPC 5.0 ± 0.1; periodic exchange in the ablation 30 kbps.
- A 6-D Gaussian belief is about 27 floats (μ 6 + Σ 21), ≈ 0.9 kbit at 32 bit. 8.2 kbps would then be ≈ 9 such
  messages per second per UAV. The sampling time Δt is not reported, so the trigger rate cannot be checked.

**MPC (§III-C, Eq. 2).** The per-UAV cost has 7 terms:
- tracking error, control effort and input smoothness;
- w_vis(1 − ρ_i) (visibility), w_unc tr(Σ_i) (uncertainty), w_com c_i (communication usage);
- a terminal term w_T tr(Σ_i(k+H)).

Constraints: bounds, obstacles and no-fly zones, inter-UAV separation, optional chance constraints. The solver is
warm-started; if it fails, the last feasible plan or a backup manoeuvre is used. c_i is not defined further.
**There is no link-quality or connectivity term**, so UAVs are not steered to keep links.

**ADMM (§III-E).** Consensus decomposition of the coupled constraints (separation and consensus) into parallel UAV
subproblems with dual updates. Warm-started from step k − 1. Stops on primal and dual tolerances, or at I_max or the
time budget. ρ_admm and I_max are not reported numerically. Table 10 sensitivity:
- warm start: 98.9% feasible, 60 ± 9 ms;
- cold start: 95.6%, 72 ms; random start: 94.7%, 75 ms;
- 0.5 I_max: 93.9%, 54 ms.

**What SAC tunes (§III-F, Tables 1–3).**
- 5 bounded actions: weight multipliers λ_unc, λ_vis, λ_com ∈ [0.5, 2] (nominal w̄ = 0.5 / 1.0 / 0.2) and trigger
  offsets Δθ_unc, Δθ_vis ∈ [−0.2, 0.2].
- State: 9 **team-level** features (team covariance, min and mean visibility, clearances, bandwidth and energy use,
  wind level, corridor complexity). This implies one tuner with fleet-wide information; how it is distributed is not
  stated.
- Reward (Eq. 8): β_vis 1.0, β_unc 0.5, β_rmse 1.0, β_vio 10, β_com 0.2, β_energy 0.05.
- Training: 1,500 episodes × 200 steps (≈ 3·10⁵ transitions), 10–12 h on an RTX 4090. The policy is frozen for
  evaluation.
- Tracking weights are fixed.

**Scenarios and baselines.**
- Baselines: Geometry-MPC; DCMPC with fixed weights and periodic communication; DCMPC + event trigger (fixed
  thresholds); DRL-DCMPC.
- Variations: target manoeuvre (mild / aggressive), corridor complexity (low / high), wind (low / high), reward-weight
  ±20%, ω, solver settings.
- Ablation (Fig. 13): without DRL tuning, without event trigger, without the uncertainty term, without the visibility
  term.
- **There is no external baseline from the literature** and no link-aware or delay-compensating fusion arm.

**Results (Table 5, moderate occlusion, 50 Monte Carlo runs, "identical initial conditions").**

| Method | Visibility (%) | RMSE (m) | Violations (%) | Comm (kbps/UAV) | Solve (ms) |
|---|---|---|---|---|---|
| Geometry-MPC | 74.9 ± 5.8 | 4.5 ± 0.8 | 1.6 ± 0.15 | 5.0 ± 0.1 | 42 ± 7 |
| DCMPC fixed, periodic | 86.1 ± 4.2 | 3.3 ± 0.6 | 0.9 ± 0.10 | 18.0 ± 0.2 | 61 ± 10 |
| DCMPC + event trigger | 91.8 ± 3.1 | 2.6 ± 0.5 | 0.4 ± 0.05 | 9.6 ± 2.4 | 58 ± 9 |
| DRL-DCMPC | 93.5 ± 2.7 | 2.3 ± 0.4 | 0.4 ± 0.05 | 8.2 ± 2.1 | 60 ± 9 |

- Event-trigger vs DRL-DCMPC under the variations (visibility / RMSE / kbps):
  - mild manoeuvres: 92.6 / 2.4 / 8.7 → 94.0 / 2.1 / 7.8;
  - aggressive: 89.4 / 3.1 / 10.9 → 92.2 / 2.6 / 10.1;
  - low complexity: 92.6 / 2.4 / 8.7 → 94.1 / 2.1 / 7.9;
  - high complexity: 87.6 / 3.1 / 12.5 → 90.5 / 2.7 / 11.3;
  - high wind: 88.2 / 3.4 / 10.2 → 90.7 / 2.9 / 9.1.
  - Violations are equal in every pair.
- The SAC gain over the hand-tuned event trigger is small: +1.4..+2.9 pp visibility, −0.3..−0.5 m RMSE, −0.8..−1.4 kbps.
  The large step is Geometry → cognitive MPC with an event trigger.
- No significance tests are reported. Note that most of the gain over fixed-weight DCMPC comes from adding the event
  trigger (86.1 → 91.8). That a trigger *improves* tracking over periodic exchange at 18 kbps is not explained.

**Internal inconsistencies (reduce trust in exact numbers).**
- The Fig. 13 ablation reports the full method at 95% / 1.8 m / 8 kbps / **120 ms**, against 93.5% / 2.3 m / 8.2 / 60 ms
  in Table 5.
- The bandwidth cap is 20 kbps in the text and 10 Mbps in Fig. 5b.
- The nominal w̄_vis is 1.0 in §III-F and "default value 0.5" in §IV-B6.
- Training episodes are 1,500 in the text and "500–2000" in Table 3.
- The ablation's periodic exchange uses 30 kbps/UAV, above the stated 20 kbps cap.

**Code and data.** Code and data are available "upon reasonable request" only.

**Stated limitations and future work (§V).** These are their plans, not results, and **not our novelty**:
- more realistic UAV models;
- camera/LiDAR perception with occlusion-aware detection and **delayed measurements**;
- **multi-target and multi-hypothesis tracking with data association**;
- formal safety and stability for learned tuning;
- hardware-in-the-loop and field trials, including communication outages.

**Overlap verdict vs A-P** (UAV3D complementary cooperative perception: event-triggered sharing, CI fusion, learned
OBJ-T memory and message model, receiver-knowledge-aware selection).

| A-P element | DRL-DCMPC | Verdict |
|---|---|---|
| Event-triggered belief sharing among UAVs, thresholds tuned by learning | yes (single target, sender-local trigger, SAC-tuned offsets) | **covered** for one target; event triggering itself is classical (K) |
| CI fusion of neighbour beliefs under loss and asynchrony | yes (Eq. 3, adaptive ω) | **covered** (classical, K) |
| Delay compensation (timestamps, forward prediction to receive time) | no (fixed 80 ms latency, not compensated as described) | open, but classical (Kalman forward prediction, Schenato r1) |
| Multi-object track sets, association across UAVs, complementary views | no (one target; listed as future work) | not covered here; a future-work line is not novelty, and multi-target distributed tracking with CI/GCI exists elsewhere (r1: Fantacci, Li et al.) |
| Real detections from images (UAV3D) | no (visibility function plus noise model) | not covered here |
| Learned motion memory / message model (OBJ-T) | no (EKF; the learning only tunes weights) | not covered |
| Receiver-knowledge-aware selection | no (sender-local trigger) | not covered here; DHD (ideal channel) and Roth (perfect channel) cover the principle |
| Bits per message, rate accounting | kbps reported, message size not | partial |

**Overlap verdict vs C.**
- **Covered:** distributed viewpoint MPC whose cost couples visibility, belief uncertainty and communication usage,
  with an ADMM coordination layer, real-time on 5 UAVs.
- **Covered as a quantitative claim:** "perception-aware beats geometry-only MPC" (74.9 → 91.8–93.5% visibility).
  This matches our perception-aware (PA-MPC) vs geometry comparison in C0 and makes it a baseline, not a contribution.
- **Not covered:** communication-*aware* motion, i.e. moving to keep or restore links (the cost has no link term);
  predicted link quality; any learned target predictor (C1's question). Spaan 2008 covers moving to restore
  communication in concept.

**Baselines it forces** (see §6):
- per-target KF/EKF + CI with adaptive ω (min det);
- an event trigger on own uncertainty/visibility with tuned thresholds;
- periodic exchange at the same cap;
- Geometry-MPC and fixed-weight cognitive MPC (for C);
- optionally a learned threshold tuner. The SAC gain over a hand-tuned trigger is small, so a tuned fixed threshold is
  the fair primary baseline.

---

## 3. Spaan, Oliehoek, Vlassis, ICAPS 2008 — F

**Setting.** Finite Dec-POMDP, 2 agents in all experiments (Dec-Tiger, GridSmall, OneDoor, "Meet in corner").
Centralised offline planning, decentralised execution.

**What is sent.** Each agent broadcasts its full local observation (and last action) every step. There is **no send
decision** and no bit budget. Successful communication = full synchronisation (common knowledge of the joint history).

**Channel.**
- A cdf f_c(τ) of the time to synchronise. p0TD = sync within the stage, p1TD = one stage late, p2TD, ...
- **State-dependent** success p0TD(s, a) (Eq. 16), e.g. strong links when robots are close. Stage-dependence is noted as
  trivial. Synchronised clocks assumed. Noisy (corrupted) messages not modelled; learning f_c online is future work.

**What is planned / predicted.**
- **Level 2 (future delivery inside planning): yes.** Q_SD = R + p0TD·F_0TD + pD·F_1TD (Eq. 12). Exact for delays ≤ 1
  stage; PWLC over the joint belief, solved by point-based value iteration.
- **Acting to make communication succeed: yes.** In "Meet in corner" with p0TD = 0 on the cheap route, the Q_SD policy
  takes the dearer CCW route where communication works (5.22). For reference, policies computed for uniform
  p0TD = 1 / 0 take the cheap route (5.73 / 2.61).
- **Level 3 (teammates' knowledge after communication events): partly.** For delays > 1 stage, an online open-loop
  algorithm "similar to Dec-COMM (Roth et al. 2005)": every agent tracks the distribution over joint histories since the
  last synchronisation, acts only on common knowledge, and re-synchronises fully when the link returns.

**Teammate knowledge representation.** Common knowledge = the last synchronised joint history; uncertainty over
teammates' later observations as a distribution over joint histories. Not used for send decisions (there are none).

**Results.**
- V(b0) rises monotonically with p0TD; the size of the effect is problem-dependent.
- Mismatch (Fig. 2c): a policy computed for p0TD = 1 degrades badly when actual p0TD = 0; a policy computed for 0.5
  is good over the whole range.
- With delays > 1 stage (six communication models), Q_SD beats a POMDP-value baseline in all six.
- No code.

**Overlap with ISWM.** Direct, at concept level:
- the information-dynamics model I (probability that a future packet arrives, state-dependent) = p0TD(s, a);
- "move to restore links" = the route example;
- the A-mismatch arm = Fig. 2c;
- imagined agents acting only on what they would know = the common-knowledge rule.

**What remains different:** learned and scalable (Spaan: tiny exact models); pairwise, asymmetric, partial knowledge
(Spaan: all-or-nothing sync); agents that also act on private information; correlated link dynamics learned from data
(Spaan could put a link state in s, but assumes the model is known); explicit send decisions under bits.

---

## 4. Roth, Simmons, Veloso, AAMAS 2005 (DEC-COMM) — F\*

**Identity of the local file (checked 08/12).**
- `pdf/world-models/Roth Simmons Veloso - Decentralized Communication Strategies for Coordinated Multi-Agent
  Policies.pdf` is **not** the AAMAS 2005 paper.
- It is a 12-page chapter with that title. No venue or year is printed; the PDF is dated 21/09/2004 and its CMU file
  name is `05nrl-maayan.pdf`, probably the 2005 NRL multi-robot workshop volume (inferred).
- The exact AAMAS 2005 text ("Reasoning About Joint Beliefs for Execution-Time Communication Decisions", pp. 786–793)
  was **not read**: ACM returned 403 and the CMU copy is gone.
- The claims below come from this chapter and from the thesis Ch. 4. Both present the same DEC-COMM algorithm, and the
  thesis says it details the Roth et al. 2005 paradigm.

**Chapter vs thesis: what differs.**
- The algorithm is the same: Q-POMDP over a tree of possible joint beliefs, and send iff the action change is worth the
  cost.
- Particle version: the chapter keeps two filters (L_joint for team-common beliefs, L_own for beliefs consistent with
  the agent's own observations) and resamples with a history-similarity heuristic.
- Experiments: the chapter has 2-agent Tiger only, 8 steps, 30,000 trials. Reward: 17.0 ± 37.9 with full
  communication, 8.9 ± 28.9 for DEC-COMM (tree), 9.4 ± 30.3 for DEC-COMM (particles, 2,000 samples). Messages: 16 vs
  2.9 vs 2.6.
- The thesis numbers below (6 steps, 20,000 trials, plus 3-agent Tiger and MABC) are a later, different run. They
  should not be cited as AAMAS 2005 numbers.

**Setting.** Dec-POMDP; a centralised joint POMDP policy is computed offline assuming free communication. Domains:
2-agent and 3-agent Tiger, MABC (thesis). Later chapters of the thesis add observation selection (Ch. 5) and factored
state features (Ch. 6); those are not the AAMAS 2005 paper.

**What is sent.** When an agent decides to talk, it broadcasts **all its not-yet-communicated observations** (tell
paradigm). Fixed cost per message.

**Channel.** Instantaneous, reliable broadcast ("delivered to all of their teammates"). Agents wait for messages to
settle before acting; at most one message per agent per step.

**Teammate knowledge representation.**
- A **tree of possible joint beliefs** L_t: each leaf = one possible joint observation history since the last
  communication, its joint belief and its probability. Every agent computes the same tree, because it ignores its own
  private observations until they are broadcast.
- Particle-filter version for long silences (synchronised random seeds required).

**Communication decision (the core).**
- a_NC = Q-POMDP action over L_t. Prune L_t with own history → L′ ("what the team would believe if I spoke").
  a_C = Q-POMDP over L′.
- Send if Q(L′, a_C) − Q(L′, a_NC) > cost.
- So it **predicts the teammates' knowledge after a communication event and its effect on the team's joint action**,
  one step ahead, and uses that to decide whether to send.

**Restriction.** Agents act **only on common knowledge**. Local observations are ignored until broadcast. This avoids
miscoordination but makes the team conservative.

**Results (thesis Ch. 4, 20,000 trials; not the AAMAS numbers).** 2-agent Tiger, 6 steps: reward 5.31 vs 7.14 (full communication) vs −2.18
(random at similar rate); messages 1.77 vs 10.0; observations 5.13 vs 10.0. 3-agent Tiger and MABC: similar savings,
no significant reward loss in MABC. No code.

**Overlap with ISWM.**
- **Level 3: covered as a principle.** The teammate-knowledge head Q is a learned version of the possible-joint-belief
  tree.
- **"Send iff the predicted change in the team's action is worth the cost": covered.** This is the value-of-communication
  rule ISWM would use.
- **Not covered:** delay, loss, link prediction (Level 2); multi-step effects of not sending; pairwise or asymmetric
  knowledge; acting on private information; learned or high-dimensional models.

---

## 5. Element-overlap table

| Element (ours) | Status after R2 | Occupied by | Gap left |
|---|---|---|---|
| Learned cooperative multi-drone object trajectory prediction (CARLA) | **covered** | DHD (dense BEV, ideal channel) | object-set tracks, link in the loop |
| Large collaboration gain at scene level (incl. out-of-view objects) | **covered** | DHD (+61–66% rel. IoU/VPQ vs no collaboration; 1→4 drones) | none for the claim itself |
| Gain split into ego-seen vs ego-unseen objects | not found | — | W0-Coverage can fill it |
| Multi-drone prediction under delay / age / loss | not found in DHD (future work there) | V2X: CoBEVFlow, SyncNet, FFNet (r1) | UAV, object-level, measured delivery |
| Receiver-aware selection (send what the receiver lacks) | **covered** (ideal channel) | DHD SISW I_j(1−I_k); Where2comm-type maps (K) | with delay and receipts |
| Planning with the probability of future communication success, state-dependent | **covered** (exact, small, delay ≤ 1 exact) | Spaan 2008 | learned, scalable, correlated links |
| Acting to make future communication succeed | **covered** (toy) | Spaan 2008 (route example). Not DRL-DCMPC: its cost has a usage term only, no link term | — |
| Policy computed under an assumed link, tested under mismatch | **covered** | Spaan 2008 Fig. 2c | — |
| Distribution over teammates' possible knowledge | **covered** (exact tree / particles) | Roth 2005; Spaan 2008 (> 1 delay) | learned head, pairwise |
| Send iff predicted change of team action exceeds cost | **covered** (perfect channel, one step) | Roth 2005 | with delivery probability, multi-step |
| Send decision using predicted delivery **and** predicted teammate knowledge | **not found** in these four | — | open (narrow) |
| Pairwise asymmetric knowledge ledger with receipts + link-state belief (bursts) | **not found** in these four | — | open (narrow; mostly engineering) |
| CI belief fusion (adaptive ω) over lossy, time-varying links + event triggering, multi-UAV | **covered** (F; one target, fixed 80 ms latency, sender-local trigger) | DRL-DCMPC | multi-object, association, delay compensation |
| Learned tuning of event-trigger thresholds and cost weights | **covered** (F) | DRL-DCMPC (SAC meta-tuner; small gain over hand-tuned, +1.4..+2.9 pp visibility) | — |
| Timestamped forward prediction of delayed neighbour beliefs before fusion | not in DRL-DCMPC | classical (K); Schenato 2008 (r1) | none as a principle |
| Event trigger that depends on the receiver's estimated knowledge, under delay/loss | not found in these four | DHD (ideal channel), Roth (perfect channel) give the principle | open (narrow) |
| Viewpoint MPC with visibility, uncertainty and communication-usage terms; perception-aware beats geometry-only | **covered** (F) | DRL-DCMPC (74.9 → 93.5% visibility) | learned predictor inside; link-aware motion |

---

## 6. Consequences

**W0-Coverage.**
- Do not claim "communication helps prediction through coverage". DHD shows it at scene level (ideal channel).
- The test is worth running only in the form DHD lacks: an object-level split (ego-seen / ego-unseen / missed),
  under the same delay, age and loss arms as W0-X, with message size in bits.
- Cite DHD as the ideal-channel upper reference. An external anchor (DHD on UAV3D or OBJ-T on Air-Co-Pred) is optional;
  first check UAV3D timing compatibility and the licence (none stated for code or data).

**G-W2 fusion baselines.**
- The W0-X classical baseline (fuse-dD: averaging within 2 m, no covariances) is weaker than the literature's.
  The line "classical fusion < no-comm learned model" must not be used as a claim until it is re-run with:
  1. per-track KF with timestamps, forward prediction of received tracks to the current time, and **CI fusion with ω
     chosen per event by min det(Σ)**. This is the DRL-DCMPC rule plus the time alignment that DRL-DCMPC does not
     describe; report both variants. Add the Schenato smart-sensor variant from r1;
  2. **event-triggered sending** on own uncertainty/visibility at matched rate, with tuned fixed thresholds. In
     DRL-DCMPC the learned threshold tuner adds little over hand tuning;
  3. periodic sending at the same rate;
  4. optionally a DHD-style receiver-aware selection rule (send tracks the receiver lacks).
- Multi-object association across UAVs (needed on UAV3D) is outside DRL-DCMPC (single target). Use the r1 multi-object
  CI/GCI references with label matching for that part.

**A-P (complementary cooperative perception on UAV3D).**
- After the full DRL-DCMPC read, these are classical and occupied as a single-target loop: event-triggered sharing,
  CI fusion and learned threshold tuning. They are baselines, not contributions.
- Open in these four papers:
  1. multi-object track sets with association under complementary views (DRL-DCMPC lists multi-target tracking as
     future work; that line is not our novelty, and multi-object CI/GCI exists, r1);
  2. a learned motion memory / message model (OBJ-T) in that loop;
  3. a **receiver-knowledge-aware** trigger under delay and loss. The principle is in DHD (ideal channel) and Roth
     (perfect channel); the classical form is "send when the receiver's predicted error on this object exceeds a
     threshold" (K).
- A-P's claim must therefore come from measured gains of (2) or (3) over B-CI + B-ET + receiver-aware heuristics, on
  real detections.

**ISWM novelty.**
- **Level 2 (future delivery inside planning) is Spaan 2008.** This includes state-dependent links, acting to restore
  communication and mismatch robustness.
- **Level 3 (predicting teammates' knowledge after communication, and its effect on team action) is Roth 2005**,
  one step ahead with a perfect channel. Spaan 2008 adds a Dec-COMM-like tracker for long delays.
- Neither has the combination: a send decision that uses both predicted delivery and predicted teammate knowledge,
  with pairwise asymmetric knowledge, agents that also use private information, and learned link dynamics.
- That combination is the only defensible claim. It is a **scalable learned version of a known formal idea**, so it
  must beat the formal-idea baselines below, not only A-naive.
- Risk 2 in `a1-benchmark-protocol.md` §3e is confirmed, and is sharper than written there.

**A1 baselines (add to §3c / §4 of the protocol).**

| # | Baseline | Why |
|---|---|---|
| B-R | DEC-COMM rule: send iff the predicted value change of the team action exceeds the cost; exact tree or particles where the task is small enough | Roth 2005; the direct rival of head Q plus a send decision |
| B-S | Q_SD-style planning with p0TD (stationary or state-dependent) in a small A1-0 variant; at least the "computed for p0TD = 0.5" robustness check | Spaan 2008; the direct rival of model I |
| B-CI | KF + CI fusion with adaptive ω (min det Σ), with and without timestamped forward prediction | DRL-DCMPC (F); classical rival for A and A-P |
| B-ET | Event trigger on own uncertainty/visibility, thresholds tuned; plus periodic at equal rate | DRL-DCMPC (F); already r1 #11 |
| B-RA | Receiver-aware selection, I_j(1 − I_k) on tracks or cells | DHD |
| C-geo | Geometry-only MPC; cognitive MPC with visibility + tr(Σ) + comm-usage terms (fixed and tuned weights) | DRL-DCMPC (F), for any C follow-up. Our C must add something beyond it: link-aware motion or a learned predictor |

**Reads still owed.**
- DRL-DCMPC: done (F, 08/12 evening). The trigger rule, nominal thresholds, bits per message and Δt are not in the paper;
  code and data are available only on request.
- The exact Roth et al. AAMAS 2005 PDF (ACM, pp. 786–793), to confirm that the chapter and thesis match it. Low
  priority: the algorithm is the same; only its numbers could differ.
