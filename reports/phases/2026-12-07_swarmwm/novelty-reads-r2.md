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
| DRL-DCMPC, Liu, Xie, Wang, IEEE Access 14, pp. 80590–80608, 2026 | **A** (abstract only, verbatim via Semantic Scholar API) | IEEE Xplore PDF/stamp pages returned HTTP 418/502 to automated requests; no repository copy (OpenAlex: none) |
| Spaan, Oliehoek, Vlassis, ICAPS 2008 | **F** | local PDF `pdf/world-models/Spaan Oliehoek Vlassis ...pdf` |
| Roth, Simmons, Veloso, AAMAS 2005 | **F\*** (same algorithm read in two same-author full texts; exact AAMAS PDF **U**) | (1) local 2005 workshop paper "Decentralized Communication Strategies for Coordinated Multi-Agent Policies" (algorithm DEC-COMM); (2) Roth's PhD thesis, CMU-RI-TR-08-04, 2007, Ch. 4 (ACE-PJB-COMM), which says it presents the Roth et al. 2005 paradigm in detail and still calls it DEC-COMM in one place |

Downloads (thesis PDF only) were kept in the session scratchpad and treated as data.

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

## 2. DRL-DCMPC (IEEE Access 2026) — A

The full text was not obtained (second attempt). Only the abstract is used here.

**From the abstract.**
- Low-altitude multi-UAV target tracking in power-transmission corridors. Tower–cable occlusions, terrain LoS loss,
  range–angle-dependent sensing noise, "weak/intermittent communication with bandwidth and packet-loss constraints".
- Distributed cognitive MPC whose receding-horizon objective couples **visibility, belief uncertainty and communication
  usage**.
- Belief-space estimation with **conservative covariance-intersection (CI) fusion under asynchronous links**.
- **Event-triggered communication** to bound bandwidth.
- ADMM distributed solver; MPC keeps hard safety and feasibility constraints.
- SAC is an **online meta-tuner** of the cognitive weights and trigger thresholds. It does not act directly.
- N = 5 UAVs; measured corridor geometry, replayed target trajectories; 50 Monte Carlo trials.
- Results: visibility 93.5 ± 2.7%, RMSE 2.3 ± 0.4 m. Geometry-MPC 74.9 ± 5.8%, 4.5 ± 0.8 m. Fixed-weight DCMPC
  86.1 ± 4.2%, 3.3 ± 0.6 m. Versus event-triggered DCMPC: 8.2 ± 2.1 vs 9.6 ± 2.4 kbps per UAV, same 0.4% violation
  rate, ~60 ms solve time. Robustness under manoeuvres, corridor complexity, wind.

**Unknown without the full text:** delay model, loss rate and process, topology, number of targets, what a message
contains, the trigger rule, how CI handles asynchrony (prediction to a common time or not), code.

**Overlap with directions A and C.**
- **C (viewpoint MPC with belief and communication terms):** covered at abstract level. No learned predictor is
  claimed; the learning is a meta-tuner.
- **A (belief sharing over asynchronous lossy links):** CI fusion plus event triggering is the classical rival
  `day7-decision-matrix.md` already names. This paper shows it on a multi-UAV tracking loop.

**Baselines it forces** (see §6): CI fusion of timestamped track beliefs; event-triggered sending at equal rate;
Geometry-MPC (visibility-only); fixed-weight vs tuned weights.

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

**Results (thesis Ch. 4, 20,000 trials).** 2-agent Tiger, 6 steps: reward 5.31 vs 7.14 (full communication) vs −2.18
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
| Acting to make future communication succeed | **covered** (toy) | Spaan 2008 (route example); DRL-DCMPC objective term (A) | — |
| Policy computed under an assumed link, tested under mismatch | **covered** | Spaan 2008 Fig. 2c | — |
| Distribution over teammates' possible knowledge | **covered** (exact tree / particles) | Roth 2005; Spaan 2008 (> 1 delay) | learned head, pairwise |
| Send iff predicted change of team action exceeds cost | **covered** (perfect channel, one step) | Roth 2005 | with delivery probability, multi-step |
| Send decision using predicted delivery **and** predicted teammate knowledge | **not found** in these four | — | open (narrow) |
| Pairwise asymmetric knowledge ledger with receipts + link-state belief (bursts) | **not found** in these four | — | open (narrow; mostly engineering) |
| CI belief fusion over asynchronous lossy links + event triggering, multi-UAV | **covered** (A) | DRL-DCMPC | details unknown |
| Viewpoint MPC with visibility, uncertainty and communication terms | **covered** (A) | DRL-DCMPC | learned predictor inside |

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
  1. per-track KF with timestamps, forward prediction of received tracks to the current time, and **CI fusion**
     (DRL-DCMPC style; Schenato smart-sensor variant from r1);
  2. **event-triggered sending** (innovation or covariance threshold) at matched rate;
  3. optionally a DHD-style receiver-aware selection rule (send tracks the receiver lacks).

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
| B-CI | KF + timestamped forward prediction + CI fusion | DRL-DCMPC (A); classical rival for A |
| B-ET | Event-triggered sending at equal rate | DRL-DCMPC (A); already r1 #11 |
| B-RA | Receiver-aware selection, I_j(1 − I_k) on tracks or cells | DHD |
| C-geo | Geometry-only (visibility) MPC and a fixed-weight vs tuned-weight cognitive MPC | DRL-DCMPC (A), for any C follow-up |

**Reads still owed.**
- DRL-DCMPC full text. Automated downloads are blocked by IEEE; it needs a manual download by the user (open access,
  CC BY).
- The exact Roth et al. AAMAS 2005 PDF, to confirm that the thesis and workshop versions match it. Low priority: the
  algorithm is the same.
