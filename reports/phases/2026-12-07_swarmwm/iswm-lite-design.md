# ISWM-lite on UAV3D: design (pre-implementation, 08/12)

## Revision 1 (08/12 night, after the review of 3ae01804)

**Oracle defects in the first grid (verified in the source, `iswm.py` at 6b0d7200).** That grid is kept as
*exploratory only*: `runs/swarmwm/w0/iswm_val.json`, arms Q7/Q8/Q7g/Q8g.
1. `known_at(i, f2, (j, tid))` dropped every cached and in-flight update with the same (sender, track). The receiver's
   existing knowledge about the track was removed, not only the candidate message. Q8 therefore over-stated what the
   receiver lacked.
2. It checked raw extrapolated positions, not the receiver's fused set. There was no association, CI,
   newest-timestamp rule or expiry.
3. Q7 (previous-frame fused set) and Q8 (future raw candidates, realised delay, future own observations) differed in
   several mechanisms at once.
4. Q4 used `T[f + D̂]`, a future irregular timestamp, which is not causal.

**v2 arms** (`ISWM_GRID=v2`, 117 arms, val, d1 and rd, caps N2/N4/N8/∞, threshold sweeps). Every oracle uses the
receiver's own processing (`rx_fused`): current tables plus in-flight packets, deletes, newest-timestamp rule, expiry,
then sender-by-sender association and CI. Its no-send branch keeps all existing knowledge. It excludes only this
frame's new candidate messages, which is the same continuation for every candidate on a link.

| Arm | Receiver knowledge | Future own observations | Delay | Track quality |
|---|---|---|---|---|
| Q7p | fused set at f − 1 (old Q7) | — | — | real |
| Q7x | exact fused set at f | — | — | real |
| Q8c | fused set at f + D, causal continuation (own estimates extrapolated from what was observed by f) | no | distribution only (rd: averaged over {0, 1, 2}) | real |
| Q8x | fused set at f + D | yes (privileged) | realised (privileged) | real |
| Q7xg / Q8xg | as Q7x / Q8x | as above | as above | GT false-track filter |
| **Q0g / Q1g** | none (**quality-only oracles**: periodic / send-on-delta with the GT false-track filter) | — | — | GT filter |
| Q1r | send-on-delta plus a refresh every 5 frames | — | — | real |

- Q4 now estimates arrival time causally, as D̂ × the mean past frame interval.
- Q1 and Q1g sweep thresholds 0.5–5 m. Every other family sweeps the per-link cap.
- In-frame order: senders decide in order j = 0..4. A sender's oracle sees packets already sent this frame by lower
  j. This is a known simplification.

**Contrasts at matched actual rate.** Each family's metric is interpolated on its Pareto curve at 1.5, 3 and
6 kbit/s, with scene-bootstrap CIs (200 draws):
- Q7x − Q7p: timing of the knowledge reference;
- Q8c − Q7x: value of predicting knowledge at arrival time, without privileged observations;
- Q8x − Q8c: value of privileged future observations and realised delay;
- Q8xg − Q8x and Q8xg − Q0g: knowledge × reliability;
- Q0g − Q0 and Q1g − Q1: reliability alone;
- Q7x / Q8c − Q4 and Q4 − Q1 / Q1r / Q2 / Q3: classical vs oracle.

Privileged references are diagnostics, not certified upper bounds.

**P–Q–C framing (external review).** A message's value needs three predictions:
- P: physical motion (OBJ-T, established);
- Q: what the receiver will know at arrival (the open ISWM question);
- C: whether the sender's track is valid and still useful (reliability).

The objective is the change in a downstream loss counting misses, false objects and localisation, minus the resource
cost. Binary receiver coverage alone is not the objective. Decision rule for the learned heads (Q5/Q6, and C):
- if quality-only oracles recover most of Q8xg, the problem is reliability, not receiver knowledge;
- a knowledge-head contribution needs Q8c > Q7x at matched rate **beyond** what Q0g/Q1g give.

**Further items from the review:**

| Item | Status |
|---|---|
| Factorial main effects and interaction with direct scene bootstrap (500 draws) | queued |
| OBJ-T seed-1 repeat of the factorial arms | queued |
| Per-scene dumps for re-analysis | queued |
| Confidence baselines for AP ranking: covariance, detector score, classical track confidence (hits/age/misses), calibrated learned validity head (cross-fitted), relational reliability | to implement in coverage2 |
| Evaluation populations: all GT (kept); a pre-defined mission region; fleet-observed (G1–G4) | to implement; region defined before results |
| Novelty audit for reliability-aware cooperative perception and receiver-aware communication | owed |

This is the design the review of 6abd9bb4 asked for (§e, §i): a send decision based on what the receiver is predicted
to know, compared with strong classical and privileged arms at matched total bits. It is built on the coverage2
harness (`swarmwm/w0/coverage2.py`: actual codec, sender-by-sender association + CI fusion, OOSM rule, random delay,
PR/AP, recall at matched precision, KM curves). Data: UAV3D train for learning, 20 reserved train scenes (ids `[::7]`)
for calibration and threshold matching, val for evaluation. The test split stays untouched.

## 1. Decision problem

At every frame f, sender j holds confirmed tracks k and decides for every receiver i whether to send an update of k.
The message format, the channel (delay D ∈ {d1, d2, rd}, optional loss) and the receiver (memory + fusion) are fixed.
Only the selection rule changes. A per-frame cost is the actual codec bits; arms are compared on **Pareto frontiers**
(tracking quality vs actual kbit/s) and at **matched total bits** (thresholds matched on the reserved scenes, then
frozen for val).

**Value of a send.** The value of sending k to i is the improvement in i's knowledge of the car at arrival time
f + D, relative to not sending. Operational target: whether i's fused set, at arrival, covers the car within 2 m
(binary), plus the localisation error when covered. A send is wasted if i already covers the car (own view, memory or
another teammate's message), or if the message arrives too late to matter.

## 2. Arms

All arms use the same codec, receiver and channel. Inputs at execution time are **causal and sender-side only**:
j's own tracks and detections, j's log of what it sent to i and when, and what j received from i (i's tracks,
delayed). GT and the exact receiver belief are used only as supervision targets or in the privileged arms Q7/Q8.

| Arm | Rule | Knowledge model |
|---|---|---|
| Q0 periodic | send every track every P frames (P sweeps the rate) | none |
| Q1 event-triggered | send-on-delta of the receiver's extrapolation of the last sent message (the coverage2 `et-k` policy; k sweeps the rate) | own message history only |
| Q2 DHD-style receiver-aware | send k iff i is not believed to observe it: I_j(k)·(1 − Î_i(k)), where Î_i(k) = 1 if a track from i's latest received report lies within the association gate of k | i's reported tracks (delayed) |
| Q3 DEC-COMM-inspired | send iff the expected change of i's estimate exceeds a cost: ‖x̂_j(k) − x̂_i^{pred}(k)‖ weighted by Σ, where x̂_i^{pred} is the sender's simulation of i's belief (last sent message, extrapolated, or i's own report) | explicit simulated receiver belief |
| Q4 classical ledger | per (j, i, k) ledger: last sent state and time, last report from i near k, delay prior; predicted P(i lacks k at f + D) from a hand-built rule (extrapolation error of the last sent message under the KF covariance, and i's own coverage evidence) | hand-built, delay-aware |
| Q5 recurrent current-knowledge Q | learned head q̂_now(j, i, k) = P(i does not cover k now), from a GRU over the per-(j, i, k) ledger features and the OBJ-T track embedding | learned, current |
| Q6 predictive Q | learned head q̂_arr(j, i, k) = P(i does not cover k at arrival time f + D, if j does not send), from the same features plus the delay estimate; it must model ageing of i's estimate, i's own future observations, and other teammates' messages | learned, at arrival |
| Q7 oracle current | true indicator: i does not cover k now (exact receiver set) | privileged |
| Q8 oracle future | true indicator: i would not cover k at f + D without this message (no-send continuation) | privileged |

The send rule for Q2–Q8 is the same: rank (j, i, k) by score s = q · c(k), where c(k) is j's track confidence
(hits, covariance), and send the top items under the per-frame budget, or all items above a threshold matched to the
budget. Q0/Q1 have their own rate knob.

**Key contrasts** (paired, scene bootstrap, matched total bits):
- Q5 − Q4: does learning the knowledge model beat the classical ledger?
- Q6 − Q5: does predicting knowledge at arrival time (delay-aware) beat current knowledge?
- best proposed − max(Q1, Q2, Q3, Q4): does the proposal beat the strongest baseline at matched bits?
- Q7, Q8 − proposed: how much of the oracle headroom is recovered.
- Q8 − Q7 (oracle-level): how much delay-awareness can be worth at all. **This is the first gate**: if Q8 ≈ Q7 on
  val at d1/d2/rd, Q6 has nothing to learn and the delay-aware claim is dropped.

## 3. Learning targets and data

- **Logging policy.** Labels depend on what was sent. Training data is logged on train scenes under a randomised
  send policy (each (j, i, k) sent with probability p ∈ {0.1, 0.3, 0.6, 1.0}, plus the Q1 policy at several k) so
  the heads see the full range of receiver states. The send decision taken at logging time is a feature.
- **Labels.**
  - Q5: y_now = 1 if i's fused set at f has no estimate within 2 m of the car (GT-associated through the sender
    track's matched GT id; tracks without a GT match are labelled as false tracks and excluded from the coverage head,
    but kept for a separate "is this a false track" head, which also helps precision).
  - Q6: y_arr = 1 if, in the no-send continuation, i has no estimate within 2 m at f + D. The no-send continuation
    is computed exactly for the label by replaying the receiver at f + D with this one update removed.
- **Features (causal, sender-side).** Track state and covariance, hits, age, OBJ-T embedding; time since last sent
  to i, extrapolation error of the last sent message under KF covariance; distance from k to the nearest track in i's
  latest report and that report's age; i's pose and view footprint as reported (UAV3D gives poses); the delay
  estimate (frame gap of recent packets from i); count of other teammates whose latest reports cover k.
- **Calibration.** Reliability diagrams and ECE per delay regime on the reserved scenes; temperature scaling only.

## 4. Evaluation (per review §a)

Reported separately, so a good head with a bad decision rule (or vice versa) can be told apart:
1. **Head quality:** Brier, log-loss, AUC, ECE of q̂ vs y (Q4/Q5/Q6), per delay regime and per group (G1–G4 from the
   receiver's point of view).
2. **Decision quality:** at matched bits, the fraction of sends that are useful (Q8 label = 1) and the fraction of
   useful items that were sent.
3. **Downstream:** AP and micro F1 of the receiver sets, G3/G4 recall at matched precision, KM discovery and
   reacquisition curves, all vs actual kbit/s (Pareto). AMOTA/HOTA through the G-W2 harness for the final arms.
4. Recall per bit is a secondary diagnostic only.

## 5. Novelty audit before any claim

| Element | Prior art | What would be new |
|---|---|---|
| Receiver-aware selection | DHD I_j(1 − I_k) (ideal channel, dense BEV) | object tracks, delayed reports, measured codec bits |
| Send iff the teammate's action/estimate would change | Roth DEC-COMM (perfect channel, one step) | delay and loss, learned knowledge model |
| Planning with delivery probability | Spaan 2008 (exact, small) | — (not claimed here) |
| CI + event trigger | DRL-DCMPC (single target) | multi-object, association, delay compensation (classical) |
| Learned prediction of the receiver's knowledge at arrival time (Q6) | not found in the four reads or r1 | **the candidate contribution**, only if Q6 > Q5 > Q4 at matched bits and Q8 − Q7 > 0 |

## 6. Order of work

1. Privileged diagnostics first: Q7 and Q8 on val at d1, d2, rd (no learning). Gate: is Q8 − Q7 > 0, and is
   Q7 − max(Q1, Q2) > 0 at matched bits?
2. Classical arms Q0–Q4 with rate sweeps; Pareto frontiers.
3. Logging on train scenes; Q5/Q6 training; calibration on reserved scenes; head-quality metrics.
4. Downstream evaluation at matched bits; contrasts; AMOTA for the final arms.

## Revision 2 (09/12): learned Q/C phase 1, after the review of 0b886f7b (GO)

**Targets.**
- C = P(Y=1 | H), where Y = the sender track is valid (associated with a GT car present at f). Trained on all rows.
- Q = P(M=1 | Y=1, H), where M = the receiver's current fused set (`rx_fused`, the same object as Q7x) does not cover
  that GT car. Trained on rows with Y=1.
- Q·C therefore estimates P(Y=1, M=1 | H). The direct joint head U = P(Y=1, M=1 | H) is the unfactorised baseline.

**Features.** 21 per (sender j, track k, receiver i, frame f). All are causal and sender-side (`FEAT_NAMES` in
iswm.py):
- Own track state: hits, age, frames since the last detection, last detection score, OBJ-T variance, KF covariance,
  speed, own-track density.
- Link history: ever sent, frames since the last send, Q1 deviation, Q3 Mahalanobis distance, Q2 gate.
- What j has received from i: distance to and age of the nearest i-report, number of i-reports, time since the last
  packet from i.
- Other: teammates' reports near k, D_hat, frame index.

**Metadata cost.** No feature uses information the sender has not already received over the charged links. No
receipts, poses or footprints are used. Nothing extra needs to be charged in phase 1.

**Data.**
- Train scenes, stride 2: 70 of 140, spread over the towns. Whole link-frames are subsampled at 10%.
- Logging policies: Q0-N4, Q1-t2-N4, Q3-N4, each at d1 and rd.
- Logger: `ISWM_LOG_FRAC` → `COV2_LOG_OUT` npz, kept outside git.

**Trainer (`qc_train.py`).**
- Models: LR and MLP (2×64).
- Offline evaluation: 5-fold scene-grouped cross-fit, plus leave-one-logging-policy-out.
- Metrics: AUC, Brier, NLL, ECE, and P@K / hit@1 of truly-missing valid objects within a link-frame (the decision
  the scheduler takes).
- Baselines: Q3, Q1 deviation, staleness, Q2 gate.

**Closed loop (val, `qc_chain.sh`).**

| Arm | Rule |
|---|---|
| Lq | rank by q (Q5 only) |
| Lqc | rank by q·c |
| Lu | rank by the joint head u |
| Lc0 | periodic, filtered by c ≥ 0.5 |
| L3c | Q3 eligibility and ranking, filtered by c ≥ 0.5 |

- Learned arms use threshold 0.02 (the base rate of U is about 5%), so cap N is the rate knob.
- Arms run alongside Q0, Q0g, Q3, Q7x and Q7xg at caps N1–Ninf, d1 and rd. LR variants of Lq and Lqc are included.
- The comparisons named in the review are Q5+C (Lqc) vs Q3+C (L3c), Lq vs Q3, Lu vs Lqc, and the oracle Q7xg.
- Oracle-gap recovery η = (AP_L − AP_Q3)/(AP_Q7x − AP_Q3) is descriptive only.

**Interaction.**
- `ISWM_FACTORIAL` computes I = J_QC − J_Q − J_C + J_0 at matched rate, with a direct scene bootstrap of the
  interaction term.
- The tuple (Q0, Q0g, Q7x, Q7xg) gives the oracle factorial; (Q0, Lc0, Lq, Lqc) gives the learned one.
- The interaction is not claimed until this test is in.

**Distribution shift.**
- Offline vs closed-loop metrics are reported separately.
- Leave-one-policy-out provides the offline shift test.
- One DAgger-inspired on-policy dataset aggregation round (not full DAgger imitation learning): log the Lqc and Lu policies (heads r0) on train scenes, retrain r1 on the union, rerun the val
  learned arms.

**In-frame sender order audit.**
- The `-ro` suffix randomises sender order per frame.
- At d ≥ 1 it is identical to fixed order by construction: smoke test Q3-d1-N4 vs Q3-d1-N4-ro gives bit-identical
  metrics. A sender only sees packets that have already arrived, so same-frame sends of other senders cannot
  influence it. Senders are effectively simultaneous.

**Known limitation.**
- OBJ-T is trained on the same train scenes, so its in-sample variance features are optimistic on train logs. Correction (review of e489a01f): out-of-fold OBJ-T predictions within the train split (scene-grouped folds), with normalisation, calibration and model selection inside training folds. A val cross-fit is at most a separately labelled diagnostic; val scenes are not used to fit heads in the primary protocol.
- A val cross-fit (heads trained on val folds, evaluated on held-out val scenes) is the phase-2 robustness check,
  together with Q-GRU and Q-Transformer.

## Revision 3 (09/12 evening): after closed-loop r0 and the review of e489a01f

The offline gain did not transfer to the closed loop (iswm-qc-phase1.md §2). Three hypotheses are tested, all on
train scenes only. Val is used only for closed-loop evaluation. Test stays untouched.

1. **Receiver geometry (phase 1b).**
   - Receiver i broadcasts a footprint summary of its own set at f − D_hat: centroid, covariance and track count,
     costing FP_BITS = 72 per link-frame.
   - Features fp_dm / fp_dc / fp_n.
   - The cost is charged in the closed loop for fp heads.
2. **Counterfactual target (phase 1b).**
   - Paired send/no-send labels at realised arrival, using the v2 `rx_fused` with privileged future in the labels
     only:
     - Ucf: delivering the message alone makes the GT car covered;
     - FPcf: it adds an unmatched false track.
   - Arm Lcf ranks by p(ucf) − p(fpcf).
   - In a smoke scene only about 51% of U = Y·M candidates satisfy Ucf. Same-frame redundancy with other senders
     is not yet in the label.
3. **Out-of-fold physical predictions (phase 1c).**
   - OBJ-T is trained on 5 scene-grouped folds of the train split (`objt_oof.py`).
   - The train-scene logs use the model of the fold that excludes each scene (`ISWM_MODEL_MAP`).
   - Heads therefore see the feature distribution of unseen scenes.
   - The val closed loop keeps the full-train OBJ-T.

**Also changed.**
- `qc_train2.py`:
  - PR-AUC, lift@K and reliability bins;
  - normalisation inside training folds;
  - 3 MLP seeds;
  - direct U vs Q×C under reduced training data, held-out delay and held-out logging policy.
- Matched-rate families now separate model variants. The r0 Lq/Lqc curves had pooled LR and MLP points, and the
  re-analysis is running.

**Decision rule** (descriptive; carried over from the review):
- If fp / Ucf heads beat Q3 in the closed loop at matched rate (including the footprint bits), the learned
  receiver model has a contribution.
- If they beat Q3 only offline, the remaining gap is a decision-interaction problem: redundancy across senders and
  joint selection. That moves the work toward joint (set-level) selection, not bigger heads.
