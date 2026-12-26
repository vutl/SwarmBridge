# Action-conditioned predictive receiver information model (PRM): design (23/12)

> **Correction 26/12 (section 9):** the version-1 targets held / cov / gain were contaminated by the action executed at the
> decision frame. All version-1 results of the rules PRM and ABPRM are diagnostic only. Use version 2.

Workplan: workplan-2026-12-21.md, amendment of 23/12 (review of 312cbe14), item 5. This design was written before any
PRM training. Nothing here is a screening gate: every arm declared below is run and reported, positive or negative.

## 1. Question

The A5 scorers rank a candidate message (sender s, track tid) for receiver r by its counterfactual utility
dU = dTP - dFP over the scene remainder. So far, the receiver context they use is either privileged (C: r's table and
fused set) or a static sender-side estimate of it (geometry prior, analytical belief AB, C-hat). The question here is
different: does a model of **what r will know over the next H frames, under SEND and under SKIP**, improve the
sender's decision?

The model is p(z^r_{t+1:t+H} | h^s_t, a_t). Here h^s_t is the sender-causal history, a_t is SEND(c) or SKIP for
candidate c, and z^r is r's information about the candidate's object:
- **obs_k**: r itself detects the object at t+k (action-independent);
- **cov_k**: r's output set covers the object at t+k (own estimate or a valid received copy within 2 m of it) under
  SKIP (the logged behaviour continues);
- **gain_k**: SEND at t makes r cover the object at t+k when SKIP would not. The sent copy has arrived by t+k (data
  channel realisation), is within memory and validity, and is within 2 m of the object at t+k;
- **arr**: arrival delay of a packet sent at t on s -> r (lost = never), from the regime's channel.

The reviewer's example is the intended use. If r is about to see the object itself (obs_k high for small k), SEND now
is worth little. If r will not see it and the packet arrives in time and stays valid, SEND is worth more.

Horizons: k in {1, 2, 3, 4, 6} frames (0.5-3 s; frame interval about 0.5 s), plus k = 0 (current, the analogue of
C near_own / held).

## 2. Information access (workplan 23/12 table)

PRM inputs are sender-causal only:
- the sender's track state (FEAT_S) and the OBJ-T learned forecast of the candidate's object at t + k
  (Scene.off grid from the sender's last detected snapshot; the sender's own model);
- broadcast poses up to t. r's pose at t + k is extrapolated at constant velocity from the last two received poses
  (default variant `pred`). Variants: `now` (r's pose at t held), `stale1` (poses up to t - 1, then extrapolated), and
  `plan` (r's true pose at t + k, a shared-flight-plan assumption, reported as a diagnostic). Pose telemetry is
  uncharged C&C here (64 bit per pose at 2 Hz, about 0.128 kbit/s per UAV, above the 0.03-0.15 kbit/s perception
  budget), as declared in receiver-belief.md;
- the ACK ledger and analytical belief AB (rxbelief / chan known_packets) and the channel belief P(arrive by k),
  which is analytical for every regime (chan.p_d_le, chan.p_held_noack).

Never used as inputs: r's own set, r's table, r's detections, GT. GT and r's own set build the training targets only.

## 3. Data

- Rows are the PAIR5 decision candidates (non-SKIP) of the logged source-arm trajectories, the same rows and row keys
  (scene, arm, decision, candidate) as rxbelief offline features and the A5 label cache. Each row therefore has its
  A5 utility label dU (R0) and its AB features.
- Targets come from replaying the logged trajectory (rxbelief.scene_job pattern, a5data.Sim). r's own set per frame
  gives own_k, the replayed true table gives held_k, `Scene.labels[r][t+k]` gives obs_k, and GT positions give
  coverage. Candidate object = the GT id of the sender's track snapshot (`sn["gt"]`). Rows of false tracks
  (gid < 0) have masked state targets and is_real = 0. They keep their dU label: sending them creates FPs, which the
  utility model must learn from S.
- Under SEND, gain_k uses the R0 delay realisation of the packet (planning2.delay_actual, common random numbers). For
  lossy regimes the same replay uses chan.packet(reg, ...). The rest of the trajectory is held fixed (as PAIR5 does
  for the counterfactual send).
- Scene pools:
  - Phase 1: the 93 row-1 A5 train scenes (labels and AB features exist).
  - Phase 2: the 686-scene train pool once its label cache exists (label-scaling work), holding out the 47 rxb/chan
    evaluation scenes (12 design + 35 OOF). They are row-1 train scenes, not among the 93.
  - Val and test are never used.
- Lossy regimes: state targets and gain_k are regime-specific through the channel. Utility labels under loss do not
  exist yet (workplan item 4, other workstream). For Li30 and Lb30 the declared utility proxy is
  dU_R0 x P(delivered in time | regime), and only the state-prediction part is evaluated there until regime PAIR
  labels exist.

## 4. Models

- **State model (stage A).** Per target and horizon, a gradient-boosted classifier (sklearn HistGradientBoosting,
  fixed hyperparameters: 300 iterations, learning rate 0.05) on [FEAT_S, AB, PRM geometry inputs]. PRM geometry
  inputs per k:
  - horizontal distance of the forecast object position to r's extrapolated pose;
  - r's altitude;
  - distance of the forecast position to the sender and to the nearest other UAV;
  - forecast displacement from t;
  - forecast std;
  - P(arrive by k).
  Cross-fitted predictions only (2 inner scene folds inside each outer training fold, as rxb_analyse's S+LB), so
  that stage B never sees in-sample predictions. A small sequence model (shared across k) is tried only if per-k GBDT
  leaves a clear gap to the privileged-future diagnostic.
- **Decision model (stage B).** The A5 GBDT on [FEAT_S, predicted z (P(obs_k), P(cov_k), P(gain_k), k = 0..6)],
  dU target, as rxb_analyse.
- **Arms (offline, same folds and metrics as rxb_analyse):**

  | arm | features |
  |---|---|
  | S | FEAT_S |
  | S+GEO | S + rxbelief F_GEO (geometry-only) |
  | S+AB | S + analytical belief |
  | S+LB | S + static C-hat (cross-fitted) |
  | S+PRMg | S + PRM geometry inputs only (no learned state model) |
  | S+PRM | S + predicted z |
  | S+AB+PRM | S + AB + predicted z |
  | S+C | diagnostic, privileged |
  | S+Z | diagnostic: S + true future z (privileged future) |
  | S+C+Z | diagnostic |

  "Direct learned utility" is S+PRMg: the same inputs without the structured state model. If S+PRM does not beat
  S+PRMg, the state factorisation adds nothing over feeding the forecasts straight to the utility model.

## 5. Evaluation

- Prediction: per target and horizon, out-of-fold AUC, Brier score and log loss of the state model against:
  - a geometry-only logistic on the horizontal distance (to r's extrapolated pose for k > 0, current pose for k = 0);
  - the analytical belief where it predicts the same quantity (AB pv for held at k = 0);
  - the base rate.
  Scene-cluster bootstrap.
- Decision: OOF utility per decision at matched send fractions q in {0.05, 0.1, 0.2, 0.3, 0.5}, dS = U(arm) - U(S),
  and the recovered fraction rec = (U(arm) - U(S)) / (U(S+C) - U(S)), with scene-cluster bootstrap 1000. Absolute
  gaps are reported next to rec. Folds: the A5 offsets folds (AA.FOLDS). Leave-one-town-out is reported in phase 2
  (the 93 row-1 scenes span 4 towns but only row 1).
- Pose variants pred / now / stale1 / plan: S+PRM refit per variant.
- Closed loop (step 4): new rule a5-prm_<arm> in chan_policy-style dispatch through a new module (prm_policy.py)
  with arm suffix -CH<id>-Vack. It is evaluated matched-rate on the 12 design + 35 OOF scenes against S, SG, SAB,
  SLB, SC and the centralised greedy / q3u / q3uc (labelled centralised), for R0 first and then Li30 / Lb30. It is
  queued behind the running chains.
- Decision use of SEND vs SKIP: stage B already scores SEND(c) against SKIP, because dU is relative to SKIP. An
  explicit "send later" option (wait k frames) is deferred to the planner integration after pref6 (PROBE also
  deferred).

## 6. Prior art (from memory, not re-checked against the papers in this session; novelty is NOT established)

| line of work | examples | covered | not covered (as far as known) |
|---|---|---|---|
| learned who / when / where to communicate in cooperative perception | Who2com (Liu et al., ICRA 2020), When2com (Liu et al., CVPR 2020), Where2comm (Hu et al., NeurIPS 2022), What2comm / How2comm (2023) | learned selection of partners and spatial regions from confidence / request maps, bandwidth-aware | explicit model of the receiver's future self-observation and of packet arrival / loss; Where2comm's request maps are receiver feedback (charged here as a digest, infeasible at 0.03-0.15 kbit/s) |
| learned communication in MARL | CommNet (2016), DIAL / RIAL (2016), IC3Net (2019, learns when to communicate), SchedNet (2019, bandwidth-limited scheduling), TarMAC (2019) | end-to-end gating and scheduling of messages | an explicit receiver information-state model; evaluation under lossy, delayed links with common random numbers |
| belief-space / Dec-POMDP communication decisions | Roth, Simmons and Veloso (AAMAS 2005, joint beliefs for execution-time communication), Spaan, Gordon and Vlassis (AAMAS 2006), Unhelkar and Shah (ConTaCT, AAAI 2016) | communicate when the joint belief diverges; value of communication in belief space | learned perception-level receiver models at UAV scale; these cover the analytical / tracked-belief level (ISWM levels 2-3; see HISTORY 08/12) |
| value / age of information scheduling | AoI and VoI scheduling for networked control (e.g. Ayan et al., ICCPS 2019) | freshness- or value-aware transmission under channel models | object-level perception utility and the receiver's own future observations |
| world models with communication | model-based MARL with communication (e.g. MAMBA, 2022) | learned dynamics used for planning in MARL | prediction of a specific receiver's information state as a function of communication actions in cooperative perception |

A literature check against the repo's `pdf/` library and reports/literature is required before any novelty claim.
The closest risk is the Where2comm family plus Roth-style joint-belief communication.

## 7. Implementation plan

- `swarmwm/w0/prm_data.py` (new; additive). Mode `feats` mirrors rxbelief.scene_job: replay, then per decision
  candidate the PRM inputs (all pose variants), the targets and the row key. Output PRM_OUT/prm_<scene>.npz,
  outside git. Mode `chan` (phase 2) repeats it with chan.packet realisations for a regime.
- `swarmwm/w0/prm_analyse.py` (new): joins the A5 label cache, the rxb features and the PRM rows; stage A / stage B
  cross-fitting; prediction and decision metrics; runs/swarmwm/prm/offline.json.
- `swarmwm/w0/test_prm.py`: target construction on synthetic tables; extrapolated poses; causal masking (no input
  reads a frame > t, no input reads r's own set or table); row-key alignment with rxbelief.
- Runs: `runs/swarmwm/scripts/prm_feats.sh` at <= 2 processes with a resource gate (busy python workers
  <= 15 - procs, MemAvailable >= 4.5 GB), resumable per scene (existing npz skipped), status log and completeness
  check (93 npz).

## 8. Status 23/12 (implementation; no results yet)

Code: prm_data.py, prm_analyse.py, prm_policy.py (rules PRM / PRMg / ABPRM; dispatched by the `prm_` branch of
chan_sim.run, arms `a5-prm_<rule>-T<thr>-Rc0.1-CH<reg>-Vack`), test_prm.py (5 passed), prm_feats.sh, prm_closed.sh.

Deviations from s4-s5, declared before any result:
- Closed loop under Li30 / Lb30 uses the models trained on R0 rows; the p_arr input is fed with the training regime
  (R0), so the PRM rules are regime-blind there (a regime-specific p_arr would be outside the training distribution).
  Regime-specific stage A (phase 2, prm_data with PRM_CH=Li30 / Lb30) is not queued yet.
- Stage-A targets used in the arms: obs, cov, gain (own and held stay in the S+Z diagnostic only).
- S+Z / S+C+Z use the TRUE future targets (privileged ceiling, not a deployable arm).

Smoke checks only (NOT evidence; 7 of 93 scenes, 16,842 rows, OOF over the 4 offset folds):
- the full analysis pipeline runs end to end (24.5 min at 1 thread, 1.0 GB);
- stage-A AUC above the geometry-only logistic on all horizons (for example obs@0 0.867 vs 0.817, cov@0 0.863 vs 0.771,
  gain@1 0.753 vs 0.664), but stage-A Brier worse than geometry-only at k >= 2-3 for several targets: with 7 scenes the
  classifier is not calibrated; recheck on 93 scenes;
- closed loop: 3 PRM arms on one design scene (smoke models trained on one scene), about 100 s per arm and scene,
  0.85 GB.

Queued (prm_closed.sh, hidden, P = 3): wait for feats_R0.done, then analyse, then train, then the R0 / Li30 / Lb30
closed loop (design 12 scenes + oof 35 scenes, 15 arms each), then chan_report.

## 9. Correction 26/12: contaminated counterfactual targets (version 1) and version 2

This section was written before any version-1 or version-2 PRM result was read. Review of the 23/12 commits, P0 and P1.

### 9.1 The error

Section 1 defines cov_k as coverage "under SKIP" and gain_k as "SEND at t makes r cover the object when SKIP would not".
prm_data.py (version 1) did not build the SKIP branch. It read held_k, cov_k and gain_k from the factual replay, which
contains the action executed at the decision frame f:
- **executed candidate:** after arrival, the "SKIP" coverage contains the very message being evaluated, so cov_k = 1
  and gain_k = 0 by construction;
- **other candidates of a decision with a send:** the "SKIP" coverage contains the other message sent at f. It is
  wrong whenever that message covers the same object.

Verification on 26/12:
- Synthetic case (no self-observation, nothing held, the behaviour sends the evaluated candidate at f, delivery
  succeeds, no later duplicate), run through the real a5data.Sim.step: version 1 gives cov = 1, gain = 0 after arrival.
  The correct values are cov_SKIP = 0, cov_SEND = 1, gain = 1.
- Version-1 cache (24 of the 93 scenes, every fourth file). Rows where the copy has arrived and covers the object and
  r's own set does not: gain = 1 for 0.0-2.0% of executed candidates, against 72-92% of non-executed ones, at every
  horizon. The full audit on all rows is `label_audit.json` (s9.6).

### 9.2 What is affected

| item | affected | reason |
|---|---|---|
| targets held, cov, gain; stage-A models cov, gain | yes | wrong SKIP branch |
| rules PRM, ABPRM (offline S+PRM, S+AB+PRM; closed loop R0 / Li30 / Lb30) | yes | use predicted cov, gain |
| diagnostics S+Z, S+C+Z | yes | use the true held, cov, gain |
| targets obs, own; all inputs (FEAT_S, AB, geometry) | no | action-independent or causal inputs |
| utility labels dU (PAIR5) | no | a5data rolls out SKIP and SEND(c) from the state before f |
| rule PRMg (direct utility on geometry), S, S+AB, S+LB, S+C | no | do not use these targets |

Existing outputs are kept as diagnostic artifacts and are not evidence about the state model:
`runs/swarmwm/prm/v1_contaminated/` and `~/work/swarmwm/prm/v1_contaminated/`. The chain had finished on 25/12, so no
running job was stopped.

**Channel consistency.** Version 1 replayed the history with the R0 channel (a5data.Sim.step) even when PRM_CH named a
lossy regime, while the candidate's arrival used chan.packet of that regime. The two branches would have used different
channels. Only R0 features were ever extracted, where both are the same function, so no output carries this error.
Version 2 uses one channel object for the history, the candidate and all later messages.

### 9.3 Version 2 targets (prm_cf.py, test_prm_cf.py)

For every decision (r, f), starting from r's state before the action at f:
- **SKIP:** one rollout per decision, no message at f, the same logged actions after f;
- **SEND(c):** one rollout per candidate, c at f, the same logged actions after f;
- both with the same channel realisations (chan.packet of one regime; common random numbers), arrival rule and memory.

Per horizon k in {0, 1, 2, 3, 4, 6}:
- coverage under SKIP and SEND(c) in three definitions: **fused** (r's fused output set has an estimate within 2 m),
  **proxy** (own set or a received copy within 2 m, the version-1 notion) and **matched** (the object is a true positive
  of the evaluation at the operating score, the event counted by dU);
- coverage gain **G+ = 1{C_SEND = 1, C_SKIP = 0}** and coverage loss **G- = 1{C_SEND = 0, C_SKIP = 1}** separately, for
  each definition. A loss occurs when the new copy replaces a better one of the same track, or when fusion pulls an
  estimate that covered the object away from it.

The PRM state is z = {P(obs_k), P(fused coverage under SKIP), P(G+_k), P(G-_k)} with the **fused** definition. This
choice was made before any result: the fused set is what r actually uses. Proxy and matched definitions are reported in
the audit.

Checks in every extraction job (the job fails on any difference): the evaluated outputs of both branches equal the evals
stored in the PAIR5 file for all candidates and frames f ... f + 6, and the SEND branch of the executed candidate equals
the factual replay. The cache carries version = 2, and the loaders reject other files.

Tests (test_prm_cf.py): the reviewer's case; a different executed candidate; a later duplicate; a previously held copy;
packet replacement (G- = 1); fused coverage different from the proxy; delayed, lost and bursty delivery with the same
channel in history and candidate; a mismatching reference raises.

### 9.4 Matched-input direct baseline (P1)

In version 1, S+PRMg had inputs [S, G], while stage A used [S, AB, G]. The comparison S+PRM vs S+PRMg therefore mixed two
changes: the state factorisation and the belief features. Version 2 adds
- **S+AB+PRMg** (closed-loop rule ABPRMg): direct utility GBDT on [S, AB, G], exactly the stage-A inputs;
- **S+AB+PRMg+PRM** (rule HYB2): the hybrid [S, AB, G, z].

All arms share rows, folds, utility labels and estimator. They are reported with the declared fixed hyperparameters and,
separately, with one grid of six configurations tuned per arm and outer fold on two inner scene halves. Contrasts that
decide whether predicting z is useful: S+AB+PRMg+PRM - S+AB+PRMg, and S+AB+PRM - S+AB+PRMg. The predicted z is a function
of [S, AB, G], so it adds no information. It can only help through the structure it imposes or through the additional
supervision (the state targets).

Closed loop: rules ABPRMg, HYB2, ABPRM2, PRM2 at the five rates, on the 12 design and 35 OOF scenes, in R0, then Li30 and
Lb30. The R0-trained models stay regime-blind there, as declared in s8. PRMg does not use the corrected targets. Its
version-1 runs are reused only if retraining reproduces its thresholds.

### 9.5 Follow-up runs (queued after the 93-scene R0 run; not conditional on its outcome)

- **Lossy regimes.** Targets come from the lossy PAIR labels (chan_labels.py), whose source behaviour, utility labels and
  now also candidate keys and logged actions are generated under the regime. History, candidate and utility then share
  one channel. A sample of decisions per scene is re-rolled to the scene end and compared with the stored dU.
- **Label scaling.** The version-2 extraction runs on the full-pool PAIR5 files (593 further train scenes). Evaluation is
  on the scenes held out in label-scaling.md s8, never on the closed-loop evaluation scenes used for training elsewhere.

### 9.6 Status

- Code: prm_cf.py, prm_analyse2.py (audit, offline), prm_policy.py (rules ABPRMg, PRM2, ABPRM2, HYB2; `train2`),
  prm2_data.sh, prm2_closed.sh. Outputs: `runs/swarmwm/prm/v2/`.
- Independent check (26/12, second implementation written from the PAIR5 files only, without prm_cf): matched coverage and
  its G+ / G- agree on every valid cell of two scenes (scene_0019, scene_0254; six horizons). The stored version-1 labels
  are reproduced exactly by the heldL / covL / gainL columns. Extra tests: test_prm_cf_extra.py (20).
- Declared details:
  - G- is rare (0.03-0.5% of rows in five scenes), so its stage-A models have few positives.
  - The tuning halves of stage B are not the halves of the z cross-fit. This is confined to the outer training folds.
  - Closed-loop thresholds come from the PAIR5 candidate sample, while the online rule scores all candidates (about 230 per
    decision). This also holds for the S / SAB rules; comparisons are at matched realised rate.
  - The recovered fraction is a ratio of sums over scenes. Its CI is flagged (`rec_stable`) where the S+C gap CI reaches 0.
- Lossy regimes (prm_lossy.py, prm2_lossy.sh): 32 label scenes, rows 2-5, disjoint from the 47 closed-loop scenes (checked);
  genuine lossy dU; regime-specific stage A, stage B and p_arr; closed loop ABPRMg, HYB2, ABPRM2 in Li30 and Lb30.
- Label scaling (prm_scale.py, prm2_scale.sh): the 47 closed-loop scenes are removed from every training split, which leaves
  sizes 93, 253, 453 and about 600 (the 140 split equals the 93 December scenes). Evaluation on the 186 held-out scenes E.
- Bug found before it ran: ctl_closed.sh exported the scene stride 12 into its lossy-label stage, which would have
  labelled 3 of 32 scenes. The chain was idle (waiting for resources) and was restarted with stride 1 for that stage.
- Results: section 9.7.

### 9.7 Results (27/12; version-2 files only)

Tables are generated from the JSON files named below. `*` = the 95% scene-bootstrap interval excludes 0. No correction for
the number of rates, metrics and pairs is applied.

**(a) Size of the version-1 label error** (label_audit.json; 93 scenes, 222,262 rows; recomputed version-1 labels equal the
stored ones on all rows, 0 mismatches). Same own-or-held definition in both versions, so the difference is the error alone.

| k | SKIP coverage wrong: all / executed / not executed | gain rate, executed: v1 -> v2 | gain rate, not executed: v1 -> v2 | gain wrong: all / executed |
|---|---|---|---|---|
| 0 | 2.5% / 14.0% / 1.2% | 0.000 -> 0.140 | 0.096 -> 0.101 | 1.8% / 14.0% |
| 1 | 3.6% / 20.6% / 1.7% | 0.000 -> 0.205 | 0.134 -> 0.145 | 3.1% / 20.6% |
| 2 | 3.7% / 22.0% / 1.7% | 0.001 -> 0.218 | 0.132 -> 0.147 | 3.5% / 21.9% |
| 3 | 2.7% / 16.5% / 1.2% | 0.001 -> 0.164 | 0.098 -> 0.108 | 2.6% / 16.5% |
| 4 | 2.1% / 12.9% / 1.0% | 0.001 -> 0.128 | 0.079 -> 0.086 | 2.0% / 13.0% |
| 6 | 1.5% / 9.2% / 0.7% | 0.002 -> 0.092 | 0.057 -> 0.061 | 1.4% / 9.4% |

- Executed candidates that had arrived at k = 0: SKIP coverage wrong for 42%, and the version-1 gain was 1 for 0.0% instead of 42%.
- Non-executed candidates are wrong only when another message was sent at the same decision (1.1-2.7% by horizon). With no
  message sent, both versions agree on every row, as they must.
- Definitions (both correct): own-or-held proxy vs fused gain differ in 1.7-3.1% of rows; fused vs matched SKIP coverage in 0.1-0.3%.

**(b) Stage A, held-out scenes** (range over the six horizons):

| target | rate | AUC [S,AB,G] | AUC geometry-only reference |
|---|---|---|---|
| own observation | 0.561-0.665 | 0.87-0.90 | 0.78-0.82 |
| fused coverage under SKIP | 0.651-0.829 | 0.85-0.91 | 0.76-0.80 |
| G+ | 0.046-0.130 | 0.83-0.88 | 0.71-0.73 |
| G- | 0.001-0.004 | 0.40-0.78 | 0.59-0.74 |

G- is too rare to be predicted reliably (AUC below 0.5 at k = 0).

**(c) Offline utility** (dU per decision at a matched send fraction q; 93 scenes, outer folds by scene offset):

| contrast | fixed, q = 0.1 | fixed, 0.2 | fixed, 0.3 | tuned, 0.1 | tuned, 0.2 | tuned, 0.3 |
|---|---|---|---|---|---|---|
| S+AB+PRMg+PRM - S+AB+PRMg | +0.029 [+0.004, +0.056]* | +0.021 [-0.003, +0.044] | +0.019 [-0.000, +0.041] | +0.026 [+0.001, +0.051]* | +0.020 [-0.006, +0.047] | +0.028 [+0.006, +0.051]* |
| S+AB+PRM - S+AB+PRMg | +0.015 [-0.014, +0.044] | +0.008 [-0.016, +0.030] | -0.009 [-0.031, +0.015] | -0.001 [-0.034, +0.031] | -0.014 [-0.039, +0.012] | -0.019 [-0.043, +0.006] |
| S+PRM - S+AB+PRMg | +0.016 [-0.013, +0.046] | +0.013 [-0.009, +0.037] | -0.005 [-0.031, +0.023] | +0.002 [-0.031, +0.034] | +0.001 [-0.029, +0.029] | -0.009 [-0.037, +0.021] |
| S+AB+PRMg - S+AB | +0.055 [+0.025, +0.086]* | +0.096 [+0.065, +0.130]* | +0.118 [+0.085, +0.152]* | +0.068 [+0.042, +0.095]* | +0.105 [+0.074, +0.137]* | +0.116 [+0.086, +0.148]* |
| S+AB+PRMg - S+PRMg | +0.001 [-0.013, +0.016] | +0.002 [-0.017, +0.023] | -0.006 [-0.026, +0.015] | +0.006 [-0.009, +0.022] | +0.011 [-0.006, +0.028] | +0.004 [-0.016, +0.023] |
| S+C - S+AB+PRMg | -0.017 [-0.058, +0.027] | -0.020 [-0.055, +0.019] | -0.041 [-0.083, +0.003] | -0.027 [-0.074, +0.022] | -0.039 [-0.080, +0.006] | -0.053 [-0.095, -0.007]* |
| S+AB+PRMg+Z - S+AB+PRMg | +0.460 [+0.372, +0.550]* | +0.671 [+0.570, +0.772]* | +0.762 [+0.660, +0.860]* | +0.453 [+0.365, +0.540]* | +0.663 [+0.558, +0.763]* | +0.757 [+0.652, +0.857]* |

The hybrid minus the matched direct scorer has CI > 0 at 2 of 5 send fractions with fixed and 2 of 5 with tuned
hyperparameters. Z (true future state) is privileged and close to the label itself; it bounds what a perfect state
prediction could add, not what is reachable.

**(d) Closed loop, R0 channel, 0.12 kbit/s, ACK bits not charged** (ABPRMg = S+AB+PRMg, HYB2 = S+AB+PRMg+PRM, ABPRM2 =
S+AB+PRM, PRM2 = S+PRM; greedy and q3u are centralised, SC is privileged). OOF, 35 scenes (report_R0_oof.json):

| contrast | AP | F1 | G4 recall at matched precision |
|---|---|---|---|
| HYB2 - ABPRMg | +0.0003 [-0.0000, +0.0007] | +0.0004 [+0.0002, +0.0008]* | +0.008 [+0.003, +0.015]* |
| ABPRM2 - ABPRMg | +0.0002 [-0.0001, +0.0006] | +0.0005 [+0.0001, +0.0008]* | +0.010 [+0.004, +0.017]* |
| PRM2 - ABPRMg | +0.0003 [-0.0001, +0.0007] | +0.0003 [+0.0000, +0.0006]* | +0.007 [+0.001, +0.014]* |
| ABPRMg - SAB | +0.0004 [+0.0001, +0.0007]* | +0.0005 [+0.0003, +0.0007]* | +0.008 [+0.003, +0.014]* |
| HYB2 - SAB | +0.0007 [+0.0003, +0.0012]* | +0.0010 [+0.0006, +0.0013]* | +0.016 [+0.011, +0.023]* |
| ABPRMg - PRMg | +0.0002 [-0.0001, +0.0005] | +0.0001 [-0.0001, +0.0003] | +0.001 [-0.003, +0.005] |
| HYB2 - greedy | +0.0007 [+0.0001, +0.0013]* | +0.0014 [+0.0006, +0.0021]* | -0.027 [-0.050, -0.007]* |
| ABPRMg - greedy | +0.0003 [-0.0003, +0.0012] | +0.0009 [+0.0001, +0.0017]* | -0.035 [-0.059, -0.013]* |
| HYB2 - q3u | +0.0020 [+0.0011, +0.0030]* | +0.0044 [+0.0032, +0.0057]* | -0.015 [-0.033, +0.002] |
| SC - HYB2 | +0.0006 [+0.0001, +0.0010]* | +0.0012 [+0.0007, +0.0017]* | +0.023 [+0.014, +0.031]* |

Design, 12 scenes (report_R0_design.json):

| contrast | AP | F1 | G4 recall at matched precision |
|---|---|---|---|
| HYB2 - ABPRMg | +0.0007 [+0.0001, +0.0014]* | +0.0007 [+0.0002, +0.0013]* | +0.012 [+0.005, +0.020]* |
| ABPRM2 - ABPRMg | +0.0005 [-0.0002, +0.0012] | +0.0004 [-0.0001, +0.0011] | +0.008 [-0.001, +0.020] |
| PRM2 - ABPRMg | +0.0006 [-0.0000, +0.0014] | +0.0007 [+0.0001, +0.0016]* | +0.019 [+0.007, +0.035]* |
| ABPRMg - SAB | -0.0001 [-0.0006, +0.0005] | +0.0001 [-0.0007, +0.0009] | +0.004 [-0.010, +0.015] |
| HYB2 - SAB | +0.0007 [-0.0001, +0.0015] | +0.0009 [+0.0001, +0.0017]* | +0.016 [+0.004, +0.027]* |
| ABPRMg - PRMg | -0.0005 [-0.0008, -0.0002]* | -0.0003 [-0.0006, -0.0000]* | -0.001 [-0.005, +0.002] |
| HYB2 - greedy | +0.0004 [-0.0009, +0.0023] | +0.0015 [-0.0002, +0.0034] | -0.036 [-0.070, -0.009]* |
| ABPRMg - greedy | -0.0004 [-0.0015, +0.0012] | +0.0008 [-0.0009, +0.0026] | -0.047 [-0.086, -0.017]* |
| HYB2 - q3u | +0.0020 [+0.0008, +0.0036]* | +0.0051 [+0.0030, +0.0075]* | -0.024 [-0.039, -0.008]* |
| SC - HYB2 | +0.0013 [+0.0003, +0.0024]* | +0.0019 [+0.0008, +0.0028]* | +0.033 [+0.013, +0.052]* |

Recovered part of the S -> SC gap in AP at 0.12 kbit/s:

| rule | OOF | design |
|---|---|---|
| SLB | 0.42 [0.29, 0.53] | 0.32 [0.11, 0.58] |
| SAB | 0.55 [0.44, 0.66] | 0.41 [0.21, 0.59] |
| PRMg | 0.64 [0.51, 0.76] | 0.53 [0.21, 0.81] |
| ABPRMg | 0.69 [0.60, 0.78] | 0.39 [0.05, 0.68] |
| PRM2 | 0.80 [0.69, 0.96] | 0.57 [0.38, 0.78] |
| ABPRM2 | 0.78 [0.69, 0.91] | 0.53 [0.35, 0.73] |
| HYB2 | 0.81 [0.68, 0.96] | 0.61 [0.36, 0.90] |

**(e) Lossy channel Li30 (design, 12 scenes only so far).** R0-trained rules, regime-blind, 0.12 kbit/s (report_Li30_design.json):

| contrast | AP | F1 | G4 recall at matched precision |
|---|---|---|---|
| HYB2 - ABPRMg | -0.0000 [-0.0008, +0.0006] | +0.0001 [-0.0004, +0.0007] | +0.008 [-0.001, +0.016] |
| ABPRM2 - ABPRMg | +0.0001 [-0.0009, +0.0009] | +0.0004 [-0.0003, +0.0010] | +0.007 [-0.003, +0.020] |
| PRM2 - ABPRMg | +0.0002 [-0.0006, +0.0010] | +0.0005 [-0.0002, +0.0012] | +0.009 [-0.007, +0.026] |
| ABPRMg - SAB | +0.0005 [-0.0000, +0.0012] | +0.0004 [-0.0003, +0.0013] | +0.011 [-0.005, +0.024] |
| HYB2 - SAB | +0.0005 [-0.0001, +0.0011] | +0.0006 [-0.0001, +0.0012] | +0.019 [+0.009, +0.029]* |
| HYB2 - q3u | +0.0015 [+0.0008, +0.0024]* | +0.0035 [+0.0021, +0.0052]* | -0.013 [-0.024, +0.002] |
| SC - HYB2 | +0.0012 [+0.0004, +0.0023]* | +0.0017 [+0.0007, +0.0027]* | +0.023 [+0.007, +0.042]* |

Rules trained on the 32 lossy label scenes (prm/lossy/report_Li30_design.json, 0.15 kbit/s, the rate every rule reaches):

| contrast | AP | F1 | G4 recall at matched precision |
|---|---|---|---|
| HYB2 - ABPRMg | -0.0001 [-0.0007, +0.0003] | -0.0003 [-0.0010, +0.0002] | -0.006 [-0.015, +0.003] |
| ABPRM2 - ABPRMg | +0.0001 [-0.0004, +0.0005] | +0.0000 [-0.0007, +0.0007] | -0.005 [-0.017, +0.012] |
| ABPRMg - SAB | -0.0010 [-0.0016, -0.0005]* | -0.0013 [-0.0018, -0.0007]* | -0.009 [-0.031, +0.004] |
| HYB2 - SAB | -0.0012 [-0.0019, -0.0006]* | -0.0016 [-0.0019, -0.0011]* | -0.015 [-0.032, -0.005]* |
| SABx - SAB | -0.0016 [-0.0024, -0.0009]* | -0.0020 [-0.0026, -0.0013]* | -0.019 [-0.031, -0.008]* |
| SABx - S0x | -0.0002 [-0.0006, +0.0002] | -0.0000 [-0.0004, +0.0003] | -0.002 [-0.009, +0.008] |
| ABPRMg - S0x | +0.0004 [-0.0002, +0.0011] | +0.0007 [+0.0001, +0.0014]* | +0.008 [-0.008, +0.020] |

Offline on the same 32 scenes (4 scene folds, tested on the lossy labels; @R0 = trained on the R0 labels of the same scenes):

| contrast | Li30, q = 0.1 | Li30, 0.2 | Li30, 0.3 | Lb30, 0.1 | Lb30, 0.2 | Lb30, 0.3 |
|---|---|---|---|---|---|---|
| S+AB+PRMg+PRM - S+AB+PRMg | -0.056 [-0.118, +0.002] | -0.087 [-0.159, -0.028]* | -0.111 [-0.194, -0.041]* | -0.006 [-0.052, +0.032] | -0.005 [-0.056, +0.039] | -0.012 [-0.062, +0.037] |
| S+AB+PRM - S+AB+PRMg | -0.173 [-0.258, -0.090]* | -0.223 [-0.325, -0.130]* | -0.255 [-0.364, -0.159]* | -0.085 [-0.140, -0.043]* | -0.077 [-0.130, -0.032]* | -0.101 [-0.165, -0.044]* |
| S+AB+PRMg+PRM@R0 - S+AB+PRMg@R0 | -0.027 [-0.067, +0.015] | -0.033 [-0.069, +0.000] | -0.071 [-0.114, -0.035]* | -0.042 [-0.079, -0.012]* | -0.045 [-0.085, -0.011]* | -0.064 [-0.111, -0.026]* |
| S+AB+PRMg - S+AB | +0.106 [+0.037, +0.187]* | +0.109 [+0.044, +0.189]* | +0.117 [+0.053, +0.193]* | +0.078 [+0.018, +0.159]* | +0.078 [+0.004, +0.171]* | +0.086 [+0.015, +0.173]* |
| S+AB+PRMg - S+PRMg | +0.003 [-0.026, +0.029] | +0.008 [-0.022, +0.036] | +0.009 [-0.026, +0.045] | +0.003 [-0.023, +0.032] | +0.002 [-0.016, +0.019] | -0.006 [-0.032, +0.020] |
| S+AB - S+AB@R0 | -0.018 [-0.046, +0.003] | -0.036 [-0.074, -0.003]* | -0.037 [-0.091, +0.007] | -0.024 [-0.067, +0.019] | -0.030 [-0.085, +0.012] | -0.041 [-0.097, +0.006] |
| S+AB+PRMg - S+AB+PRMg@R0 | +0.027 [-0.001, +0.059] | +0.012 [-0.016, +0.041] | +0.005 [-0.027, +0.039] | -0.016 [-0.060, +0.039] | -0.031 [-0.066, +0.005] | -0.034 [-0.073, +0.005] |

**Reading.**
1. Version 1 was wrong mainly on the executed candidates. No conclusion was drawn from it.
2. In R0 OOF, the geometry inputs alone (direct utility, no state prediction) give +0.0004 AP over SAB, and the hybrid
   +0.0007. In design, the direct scorer equals SAB and only the hybrid is higher. AB adds nothing detectable once the
   geometry inputs are present, offline and in OOF; in design it is slightly negative in AP.
3. Adding the predicted state to exactly the same inputs gives a small gain in R0. In OOF, F1 and G4 recall improve and
   the AP interval touches 0; in design, all three intervals exclude 0. Offline, only some send fractions exclude 0.
4. This gain does not transfer to the other conditions tested so far. In Li30 the same models show no detectable
   difference (12 scenes). When the models are trained on the 32 label scenes, adding the predicted state never raises the
   offline utility and often lowers it: with Li30 labels (CI < 0 at q = 0.2 and 0.3), with Lb30 labels (CIs include 0), and
   with R0 labels of the same scenes (CI < 0 in 4 of 6 cells). So the sign depends on the training set. The cause
   (fewer scenes and rows, other map rows, two instead of four source behaviours) is not separated here; the scaling run
   (93 / 253 / 453 / about 600 scenes) tests the first part.
5. HYB2 is above centralised greedy in OOF AP and F1 at 0.12 kbit/s, and below it in G4 recall at matched precision. The
   two metrics disagree, so this is not a general superiority claim. In design the AP difference includes 0.
6. Li30-trained rules do not beat the frozen R0 rule SAB. This is not evidence against channel adaptation: the training
   sets differ (32 vs 93 scenes). The size-matched contrast available so far, SABx - S0x, includes 0 but also changes the
   inputs.
7. The privileged SC rule remains above HYB2 in every table, so part of the receiver-knowledge gap is still open.

Pending: Li30 OOF and Lb30 (R0-trained and lossy-trained), label scaling, R0-trained AB / PRM rules on the 32 lossy scenes
as the size-matched closed-loop control.

