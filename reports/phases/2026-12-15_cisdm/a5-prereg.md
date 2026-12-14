# A-P / A5 pre-registration: counterfactual SEND/SKIP utility learning on UAV3D

Pre-registered 15/12/2026, before any A5 code or data. Sources: the 7-page update (A5 section and the implementation
brief), which takes precedence, and the 19-page report (WP-B, WP-D, WP-E, interpretation rules). Harness, receiver and
baselines are frozen at commit `29de5067` (WP-A).

## 0. Question and claim boundary

**Question.** On real perception data, can a model learned from paired SEND/SKIP counterfactuals predict the
longer-lived downstream utility of one uplink message better than classical receiver-relative scores? The utility
includes object validity, far-false estimates, G4, finite memory and delayed delivery. And does using that
prediction improve matched-rate closed-loop results?

**What this branch can claim, if it works.** Learned long-term utility under an uncertain receiver state beats:
- the classical receiver-relative heuristics (r, age, covariance, analytic lifetime, q3u / q3uc);
- the planner-v3 greedy receiver-model baseline.

**What it cannot claim** (prior art, see [novelty-audit.md](novelty-audit.md)):
- "counterfactual message value", "receiver-relative packet utility" or "receiver twin" on its own (WorldGT /
  Guess-and-Send, Mirror-JEPA, MirrorComm);
- "world-model communication".

Mirror-JEPA and WorldGT are not reproduced end to end, because their representations and tasks differ. They are
placed in the conceptual baseline taxonomy (§6).

**Known scale.** Total communication value on the 12 design scenes is small:
- best AP with communication 0.2464 (greedy L0, Rc0.1) vs own view 0.2428, i.e. +0.0036;
- G4@p goes from 0.126 to 0.244.

Any A5 gain is bounded by this headroom and is reported against it.

## 1. Harness facts that limit the claim (stated up front)

- One uplink message per receiver per frame. Frames are ~0.5 s apart; 20 frames per scene; 5 UAVs, each a receiver.
- **Delivery is stochastic delay only:** 0, 1 or 2 frames, uniform, seeded per (scene index, frame, sender,
  receiver) (`planning2.delay_actual`). There is no loss.
  - A loss variant may be added later as a separately declared harness version. It is not part of this prereg.
- **Information level.** The scheduler for receiver r sees:
  - all senders' live tracks;
  - r's own estimates;
  - r's table of received estimates.

  This is a **centralized per-receiver uplink scheduler**, the same level as q3u / q3uc and the planners. It is
  labelled as such in every table.
- Receiver Rc0.1: confidence-scored output; received estimates dead-reckoned for MEM_S = 5 s; validity model from
  `runs/swarmwm/planning3/validity.json`, frozen.
- G-groups per (receiver, frame), causal:
  - G1 detected now;
  - G2 live track;
  - G3 seen before by the receiver;
  - G4 receiver never detected, a teammate has detected (not "physically occluded");
  - G5 nobody has detected.

## 2. Data (WP-B)

### 2a. Scenes

- UAV3D train split, stride 12, offsets 1, 2, 4, 5, 7, 8, 10, 11: 93 scenes.
- Disjoint from:
  - the 12 design scenes (offset 0), which are frozen for closed-loop evaluation;
  - the validity / receiver fit scenes (offsets 3, 6, 9).
- Official val is not opened; test is untouched.
- The delay seed is the scene's index within its offset subset, as in every earlier run.

### 2b. Behaviour (logging) policies, all under receiver Rc0.1

| code | arm | role |
|---|---|---|
| BG | `greedy-objt-L0-Rc0.1-Osn7` (A2, highest rate) | deployed-planner distribution |
| BQ | `q3u-T9.21-Rc0.1` | classical same-uplink distribution |
| BR | `rand-P0.3-Rc0.1` (new arm) | rate-constrained random |

The random arm BR:
- at each (receiver, frame) it sends with probability p = 0.3;
- it picks a uniformly random sendable message (sender track with hits ≥ 2 and an OBJ-T message, the planner's
  candidate set `Forecast.cands[0]`);
- random stream: (scene index, frame, receiver, 777);
- p = 0.3 targets a rate inside the planner range. The realised kbit/s is reported.

### 2c. Decision-grouped PAIR records (new mode `PAIR5`, module `a5data.py`)

For every decision (receiver r, frame f) of a logged trajectory:
- **Candidates** (up to 8):
  - SKIP;
  - the executed message;
  - the top-4 of the planner-v3 shortlist (A2 objective, Rc0.1);
  - 2 uniformly random further sendable messages, so that the candidate space covers what a learned policy may pick
    at deployment.
- Each candidate replaces only the action at f. All other logged actions, delays and memory rules are unchanged, as
  in PAIR, and the receiver is simulated to the scene end.
- Logged per candidate:
  - per frame f2 ≥ f, each output estimate's (score, matched GT index, group, error, distance to the nearest GT);
  - the message's own lifetime trace (in table and not superseded, age, error to its labelled object, nearest-GT
    distance);
  - actual bits (serialized, `decoded_packet`);
  - the decision-time features (§3).
- Logged per decision:
  - decision id (scene, behaviour, r, f);
  - behaviour policy = continuation policy;
  - frames remaining;
  - wall time.
- **Continuation.** The label is the marginal effect under the logged continuation of that behaviour policy (fixed).
  Labels are produced under three behaviour / continuation policies, so the sign stability of the labels across
  continuations is measured (§5d).

### 2d. Labels

All labels are differences candidate − SKIP, summed over frames f … NF − 1 for receiver r. They are also stored per
lag k = 0 … NF − 1 − f, so that other horizons can be studied without re-running.

**Operating point.** s_op = the output-score threshold at which the pooled precision of the BG logged trajectories
on all 93 A5 scenes equals the matched precision target p_target that G4@p uses.
- It is fit once, on A5 scenes only, before any model is trained.
- It is a label definition, not a model parameter.

| label | definition |
|---|---|
| ΔTP | TPs with score ≥ s_op (match radius 2 m, greedy by score as in evaluation) |
| ΔFP | unmatched estimates with score ≥ s_op |
| ΔFP_far | unmatched estimates with score ≥ s_op whose nearest GT is farther than c = 4 m |
| ΔG4 | TPs with score ≥ s_op on G4 objects |
| ΔE_loc | on GT objects matched at s_op in **both** trajectories at that frame: change in summed matched error (localisation only, no count effect) |
| L_valid | frames the candidate's message stays in the table, not superseded, and within 2 m of its labelled object (SKIP: 0) |
| L_drift | frames it stays reported while farther than 4 m from every GT (SKIP: 0) |
| **ΔU** (primary decision utility) | ΔTP − β ΔFP with β = 1. Sensitivity: β = 0.5 |

Also stored, all at s_op: ΔTP per group G1–G5, and ΔFP_near.

**Not a training target:** pooled ΔAP. AP is a whole-set ranking metric and does not decompose into additive
per-message rewards. It is evaluation-only (closed loop). ΔG4 is never used alone as a reward.

## 3. Features (information-access labels are part of the data)

**S: sender-local, causal.**
- Message and track state:
  - existence r (`exist_prob`);
  - hits;
  - track length;
  - detected now;
  - time since last detection;
  - speed;
  - message std (sqrt of the variance sum);
  - bits.
- Sender ledger for (sender → r, this track):
  - time since last sent;
  - whether that packet has arrived by f − 1 (an ACK at arrival + 1 frame);
  - age at r of the last delivered copy, as known from the sender's ACKs;
  - packets this sender sent to r in the last 4 frames.
- Frames remaining (episode structure; flagged).

**C: centralized, the scheduler's existing information level.**
- r's held copy of this key: present, age, validity u, variance trace.
- Relation to r's fused set:
  - Mahalanobis d² to the nearest fused estimate (the q3u score) and Euclidean distance to it;
  - that estimate's u and output score;
  - whether it is own or received;
  - number of r's estimates within 2 m and within 4 m.
- In-flight packets to r about this key, or within 2 m.
- Message validity at age 0 under r's model, and the score the message would get at r.

**G: planner-derived (C level).** The greedy-v3 A2 Δcost of this candidate. It is used only in the declared
variant "S+C+G" (learned residual on top of the planner).

**P: privileged.** GT, groups, future frames, labels. Never an inference input.

**Normalisation.** Feature normalisation is fit on training folds only.

Every model is trained in two feature sets:
- **S+C**: the deployable model at the q3u / planner information level (primary);
- **S**: a decentralized sender-local variant.

## 4. Models and baselines

**Decision rule** (for every scoring model). At (r, f):
- score every sendable candidate;
- send the best if its score exceeds the threshold θ (for utility predictors, ΔÛ > λ · bits);
- else SKIP.

**Classical scores** (no learning):
- **r-only:** argmax r.
- **age-only:** argmax age of the delivered copy at r, known from the sender ledger (never delivered = MEM_S + 1);
  ties by r.
- **covariance-only:** argmax of the held copy's dead-reckoned variance trace / the message variance trace; no
  copy = ∞, ties by r.
- **analytic lifetime:** r · Σ_{τ = 0}^{H_rem} [u_new(τ) − u_held(τ)]₊ with the frozen validity model.
  - u_new(τ) = validity of the new message at age τ · dt;
  - u_held(τ) = the same for the held copy at its age + τ · dt (0 if none);
  - H_rem = min(frames remaining, MEM_S / dt).
- **q3u / q3uc, greedy-v3 (A2):** frozen arms.

**Learned on identical features:**
- linear / logistic: ridge for ΔU; logistic for 1[ΔU > 0];
- GBDT: sklearn HistGradientBoosting, regression on ΔU;
- **MLP multitask (A5 primary):**
  - 2 hidden layers of 64, SiLU;
  - heads ΔTP, ΔFP, ΔFP_far, ΔG4, ΔE_loc, L_valid and ΔU;
  - Huber loss per head, scaled by train-fold SD;
  - decision score = the ΔU head;
  - early stopping on an inner scene-grouped split.

Relational / set encoders are added only after a specific representation failure has been shown (e.g. errors that
concentrate where several candidates refer to the same object).

## 5. Offline evaluation (scene-grouped CV, train scenes only)

### 5a. Folds

4 folds by offset pairs {1, 2}, {4, 5}, {7, 8}, {10, 11}. Pooled over behaviour policies. Each held-out fold is
also reported per behaviour policy.

### 5b. Metrics

**Primary:** within-decision regret.
- Per decision: (U_best − U_chosen) / (U_best − U_min), over decisions with span > 0. Raw regret is reported too.
- Chosen = the model's best candidate, with SKIP allowed through its threshold, fit on the training folds.

Further metrics:
- top-1 accuracy (best candidate including SKIP);
- SEND-vs-SKIP AUC and calibration, with label 1[max over candidates of U > 0];
- signed-utility AUC / PR-AUC per candidate (1[U > 0]);
- binned calibration of predicted vs realised ΔU;
- within-decision Spearman (mean over decisions);
- the utility–rate curve: Σ U achieved when sending at the top q fraction of decisions, q ∈ {0.1, …, 1}, vs the
  oracle curve.

**Diagnostic only:** pooled Spearman.

### 5c. Diagnostic oracles

These are not deployable policies and are never called upper bounds.
- **O-local:** the label-argmax candidate per decision under the fixed logged continuation.
- **O-budget:** the same labels; sends chosen across a scene's decisions by U − λ · bits, with λ set to match a
  target rate.
- **O-closed (closed-loop replay):** run on the 12 design scenes in closed loop.
  - At each decision the PAIR candidates are evaluated online along the realised trajectory, with continuation =
    q3u-T9.21 (cheap and recomputed after every action), and the argmax is executed.
  - It uses GT, so it is a diagnostic only.
  - If its cost is too high, it is run on a declared subset and reported as such.

**Order.** The oracles' offline and closed-loop scale is computed first, before any model training, and reported
as "attainable under this harness and continuation".

### 5d. Label diagnostics (WP-B)

- Label variance.
- Sign agreement of the same (decision, candidate) under the three continuation policies, where the same decision
  state recurs. Because trajectories differ, this is measured on the frame-0 decisions, whose states are identical
  across behaviours, and on matched candidates.
- Within-decision rankability: the fraction of decisions with span > 0.
- Linear / GBDT fits of existence-only and lifetime-only scores.

## 6. Closed-loop evaluation (design scenes)

- **Scenes and receiver:** the 12 design scenes, receiver Rc0.1.
- **Rate sweep:**
  - each scoring rule runs at a pre-declared grid of 5 thresholds;
  - the grid is chosen on the A5 scenes to span 0.03–0.15 kbit/s per receiver, then frozen;
  - matched-rate contrasts come from interpolation at common rates, the same tool as p3_matched, with a scene
    bootstrap of 200 resamples.
- **Arms:** A5-MLP (S+C), A5-MLP (S), A5-GBDT (S+C), the classical scores, q3u / q3uc, greedy-v3 A2, own view, and
  O-closed (diagnostic).
- **Reported:**
  - AP, F1, G4@p, G1–G3 recall at p;
  - far-false and near-false estimates per frame;
  - GOSPA parts;
  - kbit/s (actual serialized bits);
  - decision latency.

  A gain in G4 that comes with a loss in G1–G3 or in more far-false estimates is reported as such and is not called
  a gain.
- **Conceptual taxonomy** (in the report, not run):
  - exact receiver mirror (Mirror-JEPA): unavailable here because delivery is stochastic and the fusion is not
    mirrored;
  - receiver twin with counterfactual task impact (WorldGT): ≈ our planner-v3 greedy with its receiver model;
  - our learned long-term utility.

**Distribution shift.** A learned policy visits states that the behaviour policies did not. One pre-declared
aggregation round is allowed:
1. log the A5-MLP policy on the A5 scenes;
2. run PAIR5 on those trajectories;
3. retrain on the union;
4. re-evaluate.

Both rounds are reported.

## 7. Secondary component V: learned validity transition (WP-D, CISDM-lite)

**Target.** P(a received estimate is valid at age τ), valid = within 2 m of its object. DRIFT data (lifetime.py) on
the A5 scenes.

**Compared on scene-grouped CV:**
- age only;
- the frozen logistic (validity.json);
- analytic dead-reckoning variance;
- GBDT;
- an MLP;
- a GRU only if the MLP leaves temporal structure in the residuals.

**Inputs.** Causal message and receiver features only.

**Metrics:**
- NLL, Brier, ECE;
- then, only if the calibration gain is non-trivial, the receiver with the learned validity in closed loop.

## 8. Harness checks run alongside (WP-D item)

- Rc0.1 calibration: reliability of u against realised validity, on A5 scenes.
- Tracking metrics: track continuity from the existing disc / reacq hooks if they can be enabled; otherwise stated
  as missing.
- 3-bit metadata serialization: the packet size with metadata equals the declared bits, checked against the codec
  byte stream.

## 9. Interpretation rules (from the 19-page report, applied as written)

- Classical regression / GBDT ≈ MLP on regret and closed loop: no neural claim.
- Learned ≈ greedy-v3 or ≈ q3u at matched rate: no algorithmic gain; reported as such.
- Offline regret improves but closed loop does not: diagnose the policy shift and the objective / value coupling;
  no architecture is added blindly.
- Gains on receiver ranking only (own-view AP changes without communication): not attributed to communication.
- Direct utility regression > later transition + imagination models: the value branch is kept and the result is
  reported as it is.

## 10. Order of work

1. Code:
   - `rand` arm in planning3 (new mode; frozen arms unchanged, test that the old arms reproduce);
   - `a5data.py` (PAIR5 + features + labels);
   - tests: causality (features at f do not change when anything at or after f is perturbed), the SKIP label equals
     0, the PAIR5 executed candidate reproduces the logged trajectory.
2. Logging runs BG / BQ / BR on the 93 A5 scenes (hidden launch, 10 processes).
3. PAIR5 on all three; s_op; label diagnostics; oracle scale (offline).
4. Baselines and models; offline CV.
5. Closed loop on the design scenes, with O-closed.
6. Aggregation round.
7. Component V and the harness checks, in parallel when CPUs are free.
