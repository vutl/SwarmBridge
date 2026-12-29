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

The items pending here on 27/12 02:00 are in 9.8 (label scaling), 9.9 and 9.10 (Li30 OOF, Lb30).

### 9.8 Label scaling of the predicted-state question (27/12)

Question: does the predicted receiver state z add anything to the matched-input direct rule ABPRMg (S+AB+G) as the number of label scenes grows? Offline utility per decision on the same 186 test scenes (446404 candidate rows) at every level; training scenes 93 / 253 / 453 / 601-602 (the last level is 5-fold cross-validated, each fold tested on its own held-out scenes, pooled to the same 186 scenes). Sources: `runs/swarmwm/prm/v2/scale/offline_scale.json` (levels and contrasts per size) and `runs/swarmwm/prm/v2/scale/dod.json` (change of contrasts between sizes; script `prm_scale_dod.py`, 1000 paired scene resamples, the same resample indices for all levels and arms, seed 0). Before computing the new quantity the script recomputed every level and arm-contrast entry it uses and matched `offline_scale.json` exactly (max abs difference 0 over point estimates and interval ends). Brackets are 95% percentile intervals; * = interval excludes 0. Tables are generated from the JSON by a script.

**Utility per decision by rule and size** (fitted threshold; growth with interval)

| rule | 93 | 253 | 453 | ~602 (5-fold) | ~602 - 93 | ~602 - 253 |
|---|---|---|---|---|---|---|
| SAB | +0.162 | +0.262 | +0.290 | +0.286 | +0.124 [+0.100, +0.145]* | +0.024 [+0.010, +0.037]* |
| ABPRMg | +0.194 | +0.330 | +0.357 | +0.364 | +0.170 [+0.142, +0.196]* | +0.035 [+0.021, +0.048]* |
| S+AB+z | +0.242 | +0.329 | +0.357 | +0.352 | +0.110 [+0.090, +0.130]* | +0.023 [+0.009, +0.037]* |
| HYB2 | +0.216 | +0.351 | +0.375 | +0.372 | +0.156 [+0.127, +0.181]* | +0.022 [+0.011, +0.033]* |

**Contrast per size** (utility per decision; columns: fitted threshold, then matched send fraction 0.1 / 0.2 / 0.3)

| contrast | train scenes | fitted thr | send 0.1 | send 0.2 | send 0.3 |
|---|---|---|---|---|---|
| HYB2 - ABPRMg (z added to S+AB+G) | 93 | +0.022 [+0.006, +0.040]* | +0.010 [-0.002, +0.024] | +0.001 [-0.015, +0.017] | +0.007 [-0.009, +0.022] |
|  | 253 | +0.021 [+0.008, +0.033]* | -0.003 [-0.016, +0.012] | +0.005 [-0.009, +0.018] | +0.015 [+0.001, +0.029]* |
|  | 453 | +0.018 [+0.004, +0.034]* | +0.008 [-0.004, +0.020] | +0.010 [-0.004, +0.025] | +0.012 [-0.001, +0.027] |
|  | ~602 (5-fold) | +0.008 [-0.006, +0.022] | +0.006 [-0.006, +0.018] | +0.012 [-0.002, +0.026] | +0.015 [+0.004, +0.027]* |
| (S+AB+z) - ABPRMg (z instead of G) | 93 | +0.048 [+0.026, +0.071]* | +0.010 [-0.006, +0.026] | +0.007 [-0.013, +0.027] | +0.013 [-0.007, +0.030] |
|  | 253 | -0.000 [-0.019, +0.017] | -0.012 [-0.029, +0.005] | -0.009 [-0.028, +0.009] | -0.006 [-0.026, +0.010] |
|  | 453 | +0.000 [-0.017, +0.016] | +0.000 [-0.016, +0.016] | -0.003 [-0.020, +0.013] | -0.004 [-0.020, +0.012] |
|  | ~602 (5-fold) | -0.012 [-0.030, +0.006] | -0.004 [-0.019, +0.010] | -0.001 [-0.017, +0.016] | -0.004 [-0.019, +0.012] |
| ABPRMg - SAB (G added to S+AB) | 93 | +0.032 [-0.000, +0.070] | +0.032 [+0.010, +0.057]* | +0.053 [+0.025, +0.083]* | +0.057 [+0.029, +0.089]* |
|  | 253 | +0.068 [+0.045, +0.093]* | +0.048 [+0.027, +0.071]* | +0.060 [+0.034, +0.089]* | +0.051 [+0.030, +0.076]* |
|  | 453 | +0.067 [+0.044, +0.092]* | +0.039 [+0.020, +0.060]* | +0.059 [+0.035, +0.085]* | +0.070 [+0.047, +0.096]* |
|  | ~602 (5-fold) | +0.079 [+0.054, +0.105]* | +0.046 [+0.027, +0.067]* | +0.059 [+0.038, +0.083]* | +0.068 [+0.046, +0.092]* |

**Change of the contrast between sizes** (difference of differences, large size minus small size; paired bootstrap over scenes)

| contrast | sizes | fitted thr | send 0.1 | send 0.2 | send 0.3 |
|---|---|---|---|---|---|
| HYB2 - ABPRMg (z added to S+AB+G) | ~602 - 93 | -0.014 [-0.034, +0.005] | -0.005 [-0.021, +0.013] | +0.011 [-0.006, +0.029] | +0.008 [-0.009, +0.028] |
|  | ~602 - 253 | -0.013 [-0.028, +0.004] | +0.009 [-0.006, +0.023] | +0.007 [-0.007, +0.021] | +0.000 [-0.012, +0.013] |
|  | 453 - 93 | -0.004 [-0.023, +0.016] | -0.003 [-0.019, +0.013] | +0.009 [-0.010, +0.029] | +0.006 [-0.013, +0.026] |
| (S+AB+z) - ABPRMg (z instead of G) | ~602 - 93 | -0.060 [-0.083, -0.036]* | -0.014 [-0.033, +0.006] | -0.008 [-0.028, +0.015] | -0.017 [-0.034, +0.002] |
|  | ~602 - 253 | -0.012 [-0.030, +0.009] | +0.007 [-0.009, +0.024] | +0.008 [-0.009, +0.028] | +0.003 [-0.013, +0.022] |
|  | 453 - 93 | -0.048 [-0.071, -0.024]* | -0.009 [-0.029, +0.012] | -0.010 [-0.032, +0.011] | -0.017 [-0.037, +0.004] |
| ABPRMg - SAB (G added to S+AB) | ~602 - 93 | +0.046 [+0.018, +0.074]* | +0.014 [-0.008, +0.037] | +0.006 [-0.016, +0.031] | +0.011 [-0.013, +0.034] |
|  | ~602 - 253 | +0.011 [-0.009, +0.027] | -0.002 [-0.017, +0.012] | -0.001 [-0.015, +0.014] | +0.017 [+0.001, +0.031]* |
|  | 453 - 93 | +0.035 [+0.005, +0.062]* | +0.006 [-0.014, +0.027] | +0.006 [-0.017, +0.030] | +0.013 [-0.012, +0.036] |

Reading of the tables:

- Absolute growth. Every rule gains utility from 93 to ~602 scenes with an interval excluding 0 on all four metrics (fitted threshold: SAB +0.124, ABPRMg +0.170, S+AB+z +0.110, HYB2 +0.156). From 253 to ~602 the growth is smaller (+0.022 to +0.035 at the fitted threshold, * for all four rules); at matched send fractions it is * for the two rules with z at all three fractions, and for SAB and ABPRMg only for ABPRMg at 0.3.
- z added to ABPRMg (HYB2 - ABPRMg): +0.022 / +0.021 / +0.018 / +0.008 at the fitted threshold for 93 / 253 / 453 / ~602 scenes; the first three exclude 0, the last includes 0. The change of this contrast between sizes is -0.014 [-0.034, +0.005] (~602 vs 93), -0.013 [-0.028, +0.004] (~602 vs 253) and -0.004 [-0.023, +0.016] (453 vs 93) at the fitted threshold, and all 12 entries of this contrast (three pairs, four metrics, i.e. including the matched fractions) include 0. The shrinkage of the z gain is therefore not resolved by the bootstrap: the data neither establish a decline nor exclude one.
- Matched send fraction. HYB2 - ABPRMg includes 0 at 0.1 and 0.2 at every size. At 0.3 it excludes 0 at 253 and ~602 scenes (+0.015 in both) and includes 0 at 93 and 453; that is 2 of the 12 matched-fraction entries, uncorrected for multiplicity, and the other send fractions at those sizes include 0. I do not read these as a consistent z gain at the operating budget.
- z instead of G ((S+AB+z) - ABPRMg): +0.048* at 93 scenes, -0.000 / +0.000 / -0.012 (all include 0) at 253 / 453 / ~602. The decline from 93 is resolved at the fitted threshold (~602 vs 93: -0.060 [-0.083, -0.036]*; 453 vs 93: -0.048*) and not at the matched send fractions (all intervals include 0). S+AB+z is not detectably better than ABPRMg at any size above 93.
- G over SAB: +0.032 (lower end -0.000) at 93 scenes and +0.067 to +0.079* at larger sizes at the fitted threshold; at the matched send fractions it excludes 0 at every size. Its increase from 93 is resolved at the fitted threshold (~602 vs 93: +0.046*; 453 vs 93: +0.035*) and not at the matched fractions; ~602 vs 253 excludes 0 only at send fraction 0.3 (+0.017*).

Caveats.

- This is offline utility, not closed loop. The earlier A5 scaling showed offline gains that did not appear in the closed loop, so none of these contrasts should be carried over to closed-loop recovery without a closed-loop run.
- The levels differ in more than the number of scenes: the 93-scene level has map row 1 only, whereas the larger levels (E) add rows 2-5, so part of the growth from 93 can come from map coverage and not from the count; the training sets are nested (93 in 253 in 453, and 453 in every ~602 fold; checked), so 253 / 453 / ~602 do not have that confound.
- One fixed hyper-parameter set (not re-tuned per size) and one training seed were used. The intervals reflect resampling of the 186 test scenes only, not variation from training randomness.
- The change-of-contrast table holds 36 intervals (3 contrasts, 3 size pairs, 4 metrics) and the per-size table 48; no multiplicity correction is applied, so intervals that exclude 0 by a small margin should be read with that in mind.
- The transfer part of the scaling design (leave-one-row-out, leave-one-town-out) was still running when this section was written and is not covered here.

### 9.9 Lossy channels: Li30 OOF and Lb30 design (27/12)

Question: outside R0, (1) does the predicted receiver state help beyond the matched direct rule (HYB2, ABPRM2, PRM2 against ABPRMg), (2) does the geometry gain (ABPRMg - SAB) hold under loss, (3) what do rules trained on the lossy labels show. Compare with the R0 OOF table of 9.7 (d).

Sources (all closed loop, scene bootstrap 1000, `*` = 95% interval excludes 0, no multiplicity correction): `runs/swarmwm/prm/v2/report_{Li30_oof, Li30_design, Lb30_design}.json` (rules trained on the R0 labels, regime-blind, reported at 0.12 kbit/s as in 9.7 (d)) and `runs/swarmwm/prm/lossy/report_*.json` (the same rules retrained on the 32 lossy label scenes of the regime; SABx = S+AB trained on the same lossy labels), plus the `_ack` versions (ACK bits charged). Lb30 OOF is still running for both families, so Lb30 has design scenes only. The design split has 12 scenes, so its intervals are wide; a CI that includes 0 means no difference was detected, not that the rules are equal.

Rate choice. R0-trained rules have a point at 0.12 kbit/s in every uncharged report, so 9.7 (d) is reproduced at 0.12. Lossy-trained rules do not: at 0.12 these rules have no point in the uncharged reports: Li30 oof: ABPRMg, HYB2, ABPRM2; Li30 design: HYB2; Lb30 design: ABPRMg, ABPRM2. The lowest grid rate (0.05, 0.08, 0.10, 0.12, 0.15) at which SAB, SABx, ABPRMg, HYB2, ABPRM2, SC and q3u all have a point in all three reports is 0.15 (checked in the script), so the lossy-trained tables are at 0.15. R0-trained rules at 0.15 are given beside them for a same-rate comparison.

**(a) R0-trained rules, regime-blind, 0.12 kbit/s, ACK bits not charged** (same layout as 9.7 (d); greedy is not in these reports because it runs last for lossy regimes).

Li30 OOF (35) (report_Li30_oof.json):

| contrast | AP | F1 | G4 recall at matched precision |
|---|---|---|---|
| HYB2 - ABPRMg | +0.0000 [-0.0002, +0.0003] | +0.0000 [-0.0002, +0.0003] | +0.005 [+0.000, +0.011]* |
| ABPRM2 - ABPRMg | -0.0000 [-0.0003, +0.0002] | +0.0001 [-0.0001, +0.0004] | +0.006 [+0.001, +0.011]* |
| PRM2 - ABPRMg | +0.0001 [-0.0002, +0.0003] | +0.0000 [-0.0003, +0.0003] | +0.004 [-0.001, +0.008] |
| ABPRMg - SAB | +0.0004 [+0.0001, +0.0007]* | +0.0005 [+0.0002, +0.0007]* | +0.006 [+0.001, +0.010]* |
| HYB2 - SAB | +0.0005 [+0.0000, +0.0009]* | +0.0005 [+0.0002, +0.0008]* | +0.011 [+0.005, +0.017]* |
| ABPRMg - PRMg | +0.0000 [-0.0002, +0.0003] | +0.0000 [-0.0002, +0.0002] | -0.002 [-0.006, +0.002] |
| HYB2 - q3u | +0.0015 [+0.0009, +0.0021]* | +0.0032 [+0.0023, +0.0041]* | -0.010 [-0.021, +0.003] |
| SC - HYB2 | +0.0007 [+0.0003, +0.0011]* | +0.0012 [+0.0007, +0.0016]* | +0.020 [+0.013, +0.027]* |

Li30 design (12) (report_Li30_design.json):

| contrast | AP | F1 | G4 recall at matched precision |
|---|---|---|---|
| HYB2 - ABPRMg | -0.0000 [-0.0008, +0.0006] | +0.0001 [-0.0004, +0.0007] | +0.008 [-0.001, +0.016] |
| ABPRM2 - ABPRMg | +0.0001 [-0.0009, +0.0009] | +0.0004 [-0.0003, +0.0010] | +0.007 [-0.003, +0.020] |
| PRM2 - ABPRMg | +0.0002 [-0.0006, +0.0010] | +0.0005 [-0.0002, +0.0012] | +0.009 [-0.007, +0.026] |
| ABPRMg - SAB | +0.0005 [-0.0000, +0.0012] | +0.0004 [-0.0003, +0.0013] | +0.011 [-0.005, +0.024] |
| HYB2 - SAB | +0.0005 [-0.0001, +0.0011] | +0.0006 [-0.0001, +0.0012] | +0.019 [+0.009, +0.029]* |
| ABPRMg - PRMg | -0.0002 [-0.0005, +0.0001] | -0.0003 [-0.0006, +0.0000] | -0.001 [-0.009, +0.005] |
| HYB2 - q3u | +0.0015 [+0.0008, +0.0024]* | +0.0035 [+0.0021, +0.0052]* | -0.013 [-0.024, +0.002] |
| SC - HYB2 | +0.0012 [+0.0004, +0.0023]* | +0.0017 [+0.0007, +0.0027]* | +0.023 [+0.007, +0.042]* |

Lb30 design (12) (report_Lb30_design.json):

| contrast | AP | F1 | G4 recall at matched precision |
|---|---|---|---|
| HYB2 - ABPRMg | +0.0003 [-0.0002, +0.0008] | +0.0002 [-0.0002, +0.0007] | +0.005 [-0.004, +0.015] |
| ABPRM2 - ABPRMg | +0.0002 [-0.0005, +0.0008] | +0.0001 [-0.0007, +0.0009] | +0.001 [-0.010, +0.017] |
| PRM2 - ABPRMg | -0.0000 [-0.0008, +0.0007] | +0.0000 [-0.0006, +0.0009] | +0.005 [-0.007, +0.026] |
| ABPRMg - SAB | +0.0005 [+0.0000, +0.0010]* | +0.0006 [-0.0001, +0.0012] | +0.007 [-0.009, +0.017] |
| HYB2 - SAB | +0.0008 [+0.0004, +0.0013]* | +0.0008 [+0.0003, +0.0015]* | +0.013 [-0.002, +0.026] |
| ABPRMg - PRMg | -0.0003 [-0.0007, +0.0001] | -0.0001 [-0.0005, +0.0002] | +0.001 [-0.007, +0.006] |
| HYB2 - q3u | +0.0017 [+0.0009, +0.0027]* | +0.0038 [+0.0022, +0.0056]* | -0.014 [-0.029, +0.000] |
| SC - HYB2 | +0.0011 [+0.0004, +0.0018]* | +0.0016 [+0.0007, +0.0024]* | +0.027 [+0.008, +0.046]* |

**(b) Lossy-trained rules, 0.15 kbit/s, ACK bits not charged.** SABx is the size-matched reference for ABPRMg / HYB2 / ABPRM2 (same lossy labels, 32 scenes); SAB is the frozen R0-trained rule, so any contrast against SAB mixes the regime with the training set (see 9.7 reading 6).

Li30 OOF (35) (prm/lossy/report_Li30_oof.json):

| contrast | AP | F1 | G4 recall at matched precision |
|---|---|---|---|
| HYB2 - ABPRMg | -0.0000 [-0.0003, +0.0003] | +0.0001 [-0.0002, +0.0005] | +0.002 [-0.005, +0.011] |
| ABPRM2 - ABPRMg | +0.0004 [-0.0001, +0.0008] | +0.0005 [+0.0000, +0.0010]* | +0.009 [+0.000, +0.021]* |
| ABPRMg - SABx | +0.0001 [-0.0004, +0.0005] | -0.0001 [-0.0006, +0.0003] | -0.004 [-0.015, +0.006] |
| HYB2 - SABx | +0.0001 [-0.0003, +0.0004] | -0.0000 [-0.0004, +0.0003] | -0.003 [-0.011, +0.005] |
| ABPRM2 - SABx | +0.0005 [+0.0002, +0.0008]* | +0.0004 [+0.0001, +0.0007]* | +0.005 [+0.000, +0.011]* |
| SABx - SAB | -0.0010 [-0.0016, -0.0006]* | -0.0012 [-0.0015, -0.0008]* | -0.013 [-0.019, -0.007]* |
| ABPRMg - SAB | -0.0009 [-0.0015, -0.0005]* | -0.0013 [-0.0019, -0.0007]* | -0.017 [-0.030, -0.006]* |
| HYB2 - SAB | -0.0010 [-0.0014, -0.0006]* | -0.0012 [-0.0017, -0.0008]* | -0.015 [-0.027, -0.005]* |
| HYB2 - q3u | +0.0002 [-0.0002, +0.0007] | +0.0019 [+0.0011, +0.0026]* | -0.036 [-0.048, -0.024]* |
| SC - SABx | +0.0022 [+0.0015, +0.0029]* | +0.0028 [+0.0022, +0.0034]* | +0.043 [+0.037, +0.050]* |
| SC - HYB2 | +0.0021 [+0.0015, +0.0028]* | +0.0029 [+0.0022, +0.0035]* | +0.046 [+0.036, +0.058]* |

Li30 design (12) (prm/lossy/report_Li30_design.json):

| contrast | AP | F1 | G4 recall at matched precision |
|---|---|---|---|
| HYB2 - ABPRMg | -0.0001 [-0.0007, +0.0003] | -0.0003 [-0.0010, +0.0002] | -0.006 [-0.015, +0.003] |
| ABPRM2 - ABPRMg | +0.0001 [-0.0004, +0.0005] | +0.0000 [-0.0007, +0.0007] | -0.005 [-0.017, +0.012] |
| ABPRMg - SABx | +0.0005 [-0.0001, +0.0013] | +0.0007 [-0.0001, +0.0016] | +0.010 [-0.006, +0.024] |
| HYB2 - SABx | +0.0004 [-0.0001, +0.0008] | +0.0004 [+0.0000, +0.0008]* | +0.004 [-0.005, +0.010] |
| ABPRM2 - SABx | +0.0006 [+0.0001, +0.0012]* | +0.0007 [+0.0001, +0.0014]* | +0.006 [-0.001, +0.013] |
| SABx - SAB | -0.0016 [-0.0024, -0.0009]* | -0.0020 [-0.0026, -0.0013]* | -0.019 [-0.031, -0.008]* |
| ABPRMg - SAB | -0.0010 [-0.0016, -0.0005]* | -0.0013 [-0.0018, -0.0007]* | -0.009 [-0.031, +0.004] |
| HYB2 - SAB | -0.0012 [-0.0019, -0.0006]* | -0.0016 [-0.0019, -0.0011]* | -0.015 [-0.032, -0.005]* |
| HYB2 - q3u | -0.0000 [-0.0005, +0.0005] | +0.0018 [+0.0007, +0.0032]* | -0.047 [-0.060, -0.036]* |
| SC - SABx | +0.0032 [+0.0019, +0.0045]* | +0.0042 [+0.0028, +0.0055]* | +0.059 [+0.043, +0.079]* |
| SC - HYB2 | +0.0028 [+0.0016, +0.0042]* | +0.0038 [+0.0026, +0.0050]* | +0.055 [+0.040, +0.080]* |

Lb30 design (12) (prm/lossy/report_Lb30_design.json):

| contrast | AP | F1 | G4 recall at matched precision |
|---|---|---|---|
| HYB2 - ABPRMg | +0.0001 [-0.0005, +0.0006] | +0.0000 [-0.0006, +0.0007] | -0.003 [-0.013, +0.008] |
| ABPRM2 - ABPRMg | +0.0003 [-0.0003, +0.0009] | +0.0003 [-0.0007, +0.0012] | +0.004 [-0.011, +0.022] |
| ABPRMg - SABx | +0.0006 [-0.0003, +0.0015] | +0.0006 [-0.0004, +0.0015] | +0.007 [-0.013, +0.026] |
| HYB2 - SABx | +0.0006 [-0.0000, +0.0014] | +0.0006 [-0.0001, +0.0013] | +0.003 [-0.009, +0.018] |
| ABPRM2 - SABx | +0.0009 [+0.0003, +0.0016]* | +0.0009 [+0.0001, +0.0016]* | +0.011 [+0.003, +0.022]* |
| SABx - SAB | -0.0013 [-0.0022, -0.0006]* | -0.0016 [-0.0023, -0.0009]* | -0.019 [-0.033, -0.007]* |
| ABPRMg - SAB | -0.0007 [-0.0016, +0.0000] | -0.0010 [-0.0021, +0.0001] | -0.012 [-0.036, +0.002] |
| HYB2 - SAB | -0.0007 [-0.0014, -0.0000]* | -0.0009 [-0.0017, -0.0003]* | -0.016 [-0.033, -0.003]* |
| HYB2 - q3u | +0.0004 [-0.0002, +0.0009] | +0.0024 [+0.0012, +0.0039]* | -0.042 [-0.059, -0.025]* |
| SC - SABx | +0.0032 [+0.0021, +0.0043]* | +0.0041 [+0.0029, +0.0051]* | +0.057 [+0.037, +0.079]* |
| SC - HYB2 | +0.0026 [+0.0014, +0.0037]* | +0.0035 [+0.0022, +0.0046]* | +0.054 [+0.033, +0.077]* |

**(c) Same rate, AP only: R0-trained vs lossy-trained at 0.15 kbit/s.** The geometry row is ABPRMg - SAB for R0-trained rules and ABPRMg - SABx for lossy-trained rules.

| contrast (AP, 0.15) | Li30 OOF (35): R0-trained | Li30 OOF (35): lossy-trained | Li30 design (12): R0-trained | Li30 design (12): lossy-trained | Lb30 design (12): R0-trained | Lb30 design (12): lossy-trained |
|---|---|---|---|---|---|---|
| HYB2 - ABPRMg | +0.0000 [-0.0002, +0.0003] | -0.0000 [-0.0003, +0.0003] | -0.0001 [-0.0009, +0.0006] | -0.0001 [-0.0007, +0.0003] | +0.0003 [-0.0002, +0.0008] | +0.0001 [-0.0005, +0.0006] |
| ABPRM2 - ABPRMg | -0.0001 [-0.0004, +0.0003] | +0.0004 [-0.0001, +0.0008] | -0.0000 [-0.0010, +0.0007] | +0.0001 [-0.0004, +0.0005] | +0.0001 [-0.0006, +0.0007] | +0.0003 [-0.0003, +0.0009] |
| geometry gain (ABPRMg - SAB / SABx) | +0.0004 [+0.0001, +0.0007]* | +0.0001 [-0.0004, +0.0005] | +0.0005 [-0.0001, +0.0012] | +0.0005 [-0.0001, +0.0013] | +0.0005 [-0.0001, +0.0010] | +0.0006 [-0.0003, +0.0015] |
| HYB2 - SAB / SABx | +0.0004 [-0.0000, +0.0008] | +0.0001 [-0.0003, +0.0004] | +0.0004 [-0.0002, +0.0010] | +0.0004 [-0.0001, +0.0008] | +0.0008 [+0.0003, +0.0013]* | +0.0006 [-0.0000, +0.0014] |
| HYB2 - q3u | +0.0016 [+0.0010, +0.0023]* | +0.0002 [-0.0002, +0.0007] | +0.0016 [+0.0009, +0.0025]* | -0.0000 [-0.0005, +0.0005] | +0.0018 [+0.0010, +0.0028]* | +0.0004 [-0.0002, +0.0009] |
| SC - HYB2 | +0.0007 [+0.0003, +0.0011]* | +0.0021 [+0.0015, +0.0028]* | +0.0012 [+0.0004, +0.0022]* | +0.0028 [+0.0016, +0.0042]* | +0.0011 [+0.0005, +0.0018]* | +0.0026 [+0.0014, +0.0037]* |

**(d) AP levels** (mean AP at the stated rate, same files):

| rule | rate | Li30 OOF (35) | Li30 design (12) | Lb30 design (12) |
|---|---|---|---|---|
| S | 0.12 | 0.2411 | 0.2437 | 0.2440 |
| SAB | 0.12 | 0.2423 | 0.2447 | 0.2446 |
| ABPRMg (R0-trained) | 0.12 | 0.2427 | 0.2453 | 0.2452 |
| HYB2 (R0-trained) | 0.12 | 0.2428 | 0.2452 | 0.2455 |
| q3u | 0.12 | 0.2413 | 0.2438 | 0.2438 |
| SC | 0.12 | 0.2435 | 0.2465 | 0.2466 |
| SAB | 0.15 | 0.2424 | 0.2450 | 0.2448 |
| HYB2 (R0-trained) | 0.15 | 0.2429 | 0.2453 | 0.2456 |
| SABx (lossy-trained) | 0.15 | 0.2414 | 0.2434 | 0.2435 |
| ABPRMg (lossy-trained) | 0.15 | 0.2415 | 0.2439 | 0.2441 |
| ABPRM2 (lossy-trained) | 0.15 | 0.2419 | 0.2440 | 0.2444 |
| HYB2 (lossy-trained) | 0.15 | 0.2414 | 0.2438 | 0.2442 |
| SC | 0.15 | 0.2436 | 0.2466 | 0.2467 |

**(e) Recovered part of the S -> SC gap in AP** (ratio of sums, bootstrap interval; R0 columns from prm/v2/report_R0_*.json = 9.7 (d)).

| rule | R0 OOF (35) | R0 design (12) | Li30 OOF (35), R0-trained | Li30 design (12), R0-trained | Lb30 design (12), R0-trained |
|---|---|---|---|---|---|
| SLB | 0.42 [0.29, 0.53] | 0.32 [0.11, 0.58] | 0.42 [0.26, 0.55] | 0.28 [0.01, 0.53] | 0.28 [-0.04, 0.68] |
| SAB | 0.55 [0.44, 0.66] | 0.41 [0.21, 0.59] | 0.49 [0.31, 0.65] | 0.37 [0.04, 0.69] | 0.25 [-0.00, 0.48] |
| PRMg | 0.64 [0.51, 0.76] | 0.53 [0.21, 0.81] | 0.66 [0.49, 0.82] | 0.63 [0.24, 0.94] | 0.56 [0.26, 0.82] |
| ABPRMg | 0.69 [0.60, 0.78] | 0.39 [0.05, 0.68] | 0.67 [0.54, 0.80] | 0.56 [0.08, 0.94] | 0.46 [0.05, 0.80] |
| PRM2 | 0.80 [0.69, 0.96] | 0.57 [0.38, 0.78] | 0.71 [0.56, 0.85] | 0.62 [0.35, 0.84] | 0.44 [0.20, 0.73] |
| ABPRM2 | 0.78 [0.69, 0.91] | 0.53 [0.35, 0.73] | 0.65 [0.53, 0.77] | 0.58 [0.33, 0.87] | 0.52 [0.29, 0.76] |
| HYB2 | 0.81 [0.68, 0.96] | 0.61 [0.36, 0.90] | 0.69 [0.56, 0.83] | 0.55 [0.26, 0.84] | 0.58 [0.30, 0.81] |

Same rate 0.15, R0-trained and lossy-trained:

| rule | Li30 OOF (35), R0-tr. | Li30 design (12), R0-tr. | Lb30 design (12), R0-tr. | Li30 OOF (35), lossy-tr. | Li30 design (12), lossy-tr. | Lb30 design (12), lossy-tr. |
|---|---|---|---|---|---|---|
| SAB (frozen) | 0.51 [0.34, 0.68] | 0.41 [0.08, 0.74] | 0.29 [0.03, 0.55] | 0.51 [0.34, 0.68] | 0.41 [0.08, 0.74] | 0.29 [0.03, 0.55] |
| SABx | n/a | n/a | n/a | 0.08 [-0.25, 0.31] | -0.17 [-0.53, 0.11] | -0.19 [-0.44, -0.01] |
| ABPRMg | 0.69 [0.55, 0.82] | 0.59 [0.12, 1.00] | 0.47 [0.08, 0.81] | 0.12 [-0.21, 0.34] | 0.02 [-0.34, 0.35] | 0.02 [-0.38, 0.33] |
| ABPRM2 | 0.67 [0.54, 0.79] | 0.57 [0.33, 0.85] | 0.50 [0.29, 0.70] | 0.29 [0.02, 0.47] | 0.06 [-0.31, 0.38] | 0.15 [-0.16, 0.47] |
| HYB2 | 0.70 [0.56, 0.85] | 0.55 [0.26, 0.83] | 0.59 [0.35, 0.78] | 0.11 [-0.20, 0.32] | -0.03 [-0.38, 0.30] | 0.05 [-0.32, 0.33] |

**(f) ACK bits charged** (the `_ack` reports: 16 bits per ACK added to the rate, so rates are re-matched; key contrasts only). R0-trained, 0.12:

| set | contrast | AP charged | F1 charged | G4 charged | interval vs 0 changes (uncharged -> charged) |
|---|---|---|---|---|---|
| Li30 OOF (35) | HYB2 - ABPRMg | +0.0000 [-0.0002, +0.0002] | +0.0000 [-0.0002, +0.0002] | +0.005 [+0.000, +0.011]* | none |
| Li30 OOF (35) | ABPRM2 - ABPRMg | -0.0001 [-0.0004, +0.0002] | +0.0001 [-0.0002, +0.0003] | +0.006 [+0.000, +0.011]* | none |
| Li30 OOF (35) | ABPRMg - SAB | +0.0005 [+0.0002, +0.0008]* | +0.0005 [+0.0002, +0.0007]* | +0.006 [+0.002, +0.011]* | none |
| Li30 OOF (35) | HYB2 - SAB | +0.0005 [+0.0001, +0.0009]* | +0.0005 [+0.0002, +0.0009]* | +0.011 [+0.005, +0.018]* | none |
| Li30 OOF (35) | HYB2 - q3u | +0.0014 [+0.0008, +0.0020]* | +0.0030 [+0.0022, +0.0038]* | -0.009 [-0.019, +0.003] | none |
| Li30 OOF (35) | SC - HYB2 | +0.0008 [+0.0004, +0.0012]* | +0.0012 [+0.0008, +0.0016]* | +0.020 [+0.013, +0.027]* | none |
| Li30 design (12) | HYB2 - ABPRMg | +0.0000 [-0.0007, +0.0006] | +0.0002 [-0.0004, +0.0007] | +0.007 [-0.001, +0.015] | none |
| Li30 design (12) | ABPRM2 - ABPRMg | +0.0000 [-0.0009, +0.0008] | +0.0003 [-0.0004, +0.0009] | +0.005 [-0.004, +0.017] | none |
| Li30 design (12) | ABPRMg - SAB | +0.0006 [+0.0001, +0.0012]* | +0.0005 [-0.0002, +0.0013] | +0.012 [-0.003, +0.025] | AP: includes 0 -> excludes 0 |
| Li30 design (12) | HYB2 - SAB | +0.0006 [+0.0001, +0.0011]* | +0.0007 [-0.0000, +0.0013] | +0.019 [+0.011, +0.028]* | AP: includes 0 -> excludes 0 |
| Li30 design (12) | HYB2 - q3u | +0.0014 [+0.0007, +0.0024]* | +0.0033 [+0.0019, +0.0049]* | -0.012 [-0.023, +0.003] | none |
| Li30 design (12) | SC - HYB2 | +0.0012 [+0.0003, +0.0022]* | +0.0016 [+0.0006, +0.0027]* | +0.023 [+0.007, +0.043]* | none |
| Lb30 design (12) | HYB2 - ABPRMg | +0.0003 [-0.0001, +0.0008] | +0.0003 [-0.0002, +0.0007] | +0.005 [-0.004, +0.013] | none |
| Lb30 design (12) | ABPRM2 - ABPRMg | +0.0001 [-0.0005, +0.0007] | +0.0000 [-0.0007, +0.0009] | -0.000 [-0.010, +0.015] | none |
| Lb30 design (12) | ABPRMg - SAB | +0.0006 [+0.0001, +0.0010]* | +0.0006 [+0.0000, +0.0012]* | +0.008 [-0.007, +0.018] | F1: includes 0 -> excludes 0 |
| Lb30 design (12) | HYB2 - SAB | +0.0009 [+0.0005, +0.0014]* | +0.0009 [+0.0003, +0.0015]* | +0.013 [-0.001, +0.025] | none |
| Lb30 design (12) | HYB2 - q3u | +0.0016 [+0.0008, +0.0028]* | +0.0036 [+0.0020, +0.0054]* | -0.014 [-0.029, +0.001] | none |
| Lb30 design (12) | SC - HYB2 | +0.0011 [+0.0004, +0.0018]* | +0.0015 [+0.0006, +0.0024]* | +0.027 [+0.009, +0.047]* | none |

Lossy-trained, 0.15:

| set | contrast | AP charged | F1 charged | G4 charged | interval vs 0 changes (uncharged -> charged) |
|---|---|---|---|---|---|
| Li30 OOF (35) | HYB2 - ABPRMg | no point at 0.15 kbit/s in the charged report | | | n/a |
| Li30 OOF (35) | ABPRM2 - ABPRMg | +0.0004 [-0.0001, +0.0008] | +0.0005 [-0.0000, +0.0010] | +0.010 [+0.000, +0.022]* | F1: excluded 0 -> includes 0 |
| Li30 OOF (35) | ABPRMg - SABx | +0.0001 [-0.0004, +0.0005] | -0.0001 [-0.0007, +0.0003] | -0.004 [-0.015, +0.005] | none |
| Li30 OOF (35) | HYB2 - SABx | no point at 0.15 kbit/s in the charged report | | | n/a |
| Li30 OOF (35) | ABPRM2 - SABx | +0.0005 [+0.0002, +0.0008]* | +0.0004 [+0.0001, +0.0007]* | +0.006 [+0.000, +0.012]* | none |
| Li30 OOF (35) | SABx - SAB | -0.0010 [-0.0015, -0.0005]* | -0.0011 [-0.0015, -0.0008]* | -0.012 [-0.019, -0.006]* | none |
| Li30 OOF (35) | HYB2 - q3u | no point at 0.15 kbit/s in the charged report | | | n/a |
| Li30 OOF (35) | SC - HYB2 | no point at 0.15 kbit/s in the charged report | | | n/a |
| Li30 design (12) | HYB2 - ABPRMg | no point at 0.15 kbit/s in the charged report | | | n/a |
| Li30 design (12) | ABPRM2 - ABPRMg | +0.0001 [-0.0004, +0.0005] | +0.0001 [-0.0006, +0.0007] | -0.002 [-0.016, +0.016] | none |
| Li30 design (12) | ABPRMg - SABx | +0.0006 [-0.0001, +0.0014] | +0.0007 [-0.0001, +0.0016] | +0.011 [-0.004, +0.024] | none |
| Li30 design (12) | HYB2 - SABx | no point at 0.15 kbit/s in the charged report | | | n/a |
| Li30 design (12) | ABPRM2 - SABx | +0.0006 [+0.0002, +0.0012]* | +0.0007 [+0.0002, +0.0014]* | +0.009 [+0.002, +0.016]* | G4: includes 0 -> excludes 0 |
| Li30 design (12) | SABx - SAB | -0.0015 [-0.0023, -0.0009]* | -0.0019 [-0.0025, -0.0013]* | -0.019 [-0.032, -0.007]* | none |
| Li30 design (12) | HYB2 - q3u | no point at 0.15 kbit/s in the charged report | | | n/a |
| Li30 design (12) | SC - HYB2 | no point at 0.15 kbit/s in the charged report | | | n/a |
| Lb30 design (12) | HYB2 - ABPRMg | +0.0001 [-0.0005, +0.0006] | +0.0000 [-0.0007, +0.0007] | -0.003 [-0.013, +0.010] | none |
| Lb30 design (12) | ABPRM2 - ABPRMg | +0.0003 [-0.0003, +0.0009] | +0.0002 [-0.0007, +0.0011] | +0.004 [-0.011, +0.021] | none |
| Lb30 design (12) | ABPRMg - SABx | +0.0006 [-0.0004, +0.0015] | +0.0005 [-0.0005, +0.0015] | +0.005 [-0.015, +0.025] | none |
| Lb30 design (12) | HYB2 - SABx | +0.0006 [-0.0001, +0.0014] | +0.0006 [-0.0002, +0.0012] | +0.002 [-0.011, +0.017] | none |
| Lb30 design (12) | ABPRM2 - SABx | +0.0009 [+0.0003, +0.0016]* | +0.0008 [+0.0000, +0.0016]* | +0.009 [+0.000, +0.021]* | none |
| Lb30 design (12) | SABx - SAB | -0.0013 [-0.0021, -0.0006]* | -0.0015 [-0.0022, -0.0008]* | -0.016 [-0.029, -0.005]* | none |
| Lb30 design (12) | HYB2 - q3u | +0.0003 [-0.0003, +0.0009] | +0.0023 [+0.0010, +0.0038]* | -0.041 [-0.058, -0.024]* | none |
| Lb30 design (12) | SC - HYB2 | +0.0025 [+0.0014, +0.0037]* | +0.0034 [+0.0022, +0.0046]* | +0.053 [+0.031, +0.075]* | none |

Over all contrasts in the reports (3 metrics each; cells with no charged counterpart are not compared):

| set | R0-trained 0.12: cells compared / interval-vs-0 changes / no charged point / max |AP change| | lossy-trained 0.15: same |
|---|---|---|
| Li30 OOF (35) | 36 / 0 / 12 / 0.0001 | 33 / 2 / 18 / 0.0001 |
| Li30 design (12) | 48 / 2 / 0 / 0.0001 | 33 / 1 / 30 / 0.0001 |
| Lb30 design (12) | 48 / 1 / 0 / 0.0001 | 63 / 0 / 15 / 0.0001 |

Changes (contrast @ rate, metric, direction):

- Li30 OOF (35), R0-trained: none
- Li30 OOF (35), lossy-trained: ABPRM2 - SAB @ 0.15 G4 lost (bound within 0.0009 of 0); ABPRM2 - ABPRMg @ 0.15 F1 lost (bound within 0.0000 of 0)
- Li30 design (12), R0-trained: ABPRMg - SAB @ 0.12 AP gained (bound within 0.0001 of 0); HYB2 - SAB @ 0.12 AP gained (bound within 0.0001 of 0)
- Li30 design (12), lossy-trained: ABPRM2 - SABx @ 0.15 G4 gained (bound within 0.0017 of 0)
- Lb30 design (12), R0-trained: ABPRMg - SAB @ 0.12 F1 gained (bound within 0.0001 of 0)
- Lb30 design (12), lossy-trained: none

**Reading (neutral; 12 design scenes are few, so the design columns mostly bound effects rather than locate them).**

1. Predicted state beyond the matched direct rule, R0-trained. AP: the interval excludes 0 in 0 of 9 cells (HYB2, ABPRM2, PRM2 minus ABPRMg, three sets). HYB2 - ABPRMg in AP: +0.0000 [-0.0002, +0.0003] (Li30 OOF), -0.0000 [-0.0008, +0.0006] (Li30 design), +0.0003 [-0.0002, +0.0008] (Lb30 design); in R0 OOF it was +0.0003 [-0.0000, +0.0007] with F1 and G4 intervals above 0 (9.7 (d)). In G4 recall the interval excludes 0 for: HYB2 - ABPRMg in Li30 OOF (35), ABPRM2 - ABPRMg in Li30 OOF (35); those intervals have a lower bound at or just above 0. F1 (HYB2 - ABPRMg): +0.0000 [-0.0002, +0.0003] in Li30 OOF. So the R0 signature (small F1 and G4 gains, AP interval touching 0) is weaker here: it is detected only in G4 recall in Li30 OOF (and not in F1 or AP in any set). The AP upper bound is +0.0003 in Li30 OOF, at the R0 point estimate (+0.0003), but +0.0006 and +0.0008 in the two 12-scene sets, so these sets do not exclude a gain larger than the R0 one.
2. Geometry gain under loss, R0-trained rules. ABPRMg - SAB in AP: +0.0004 [+0.0001, +0.0007]* (Li30 OOF), +0.0005 [-0.0000, +0.0012] (Li30 design), +0.0005 [+0.0000, +0.0010]* (Lb30 design); R0 OOF was +0.0004 [+0.0001, +0.0007]*. The point estimates are +0.0004 to +0.0005 in all three sets, within 0.0001 of R0 OOF; the interval excludes 0 in Li30 OOF and Lb30 design (lower bound +0.0000 there) and touches 0 in Li30 design. Adding AB to geometry (ABPRMg - PRMg) stays at 0 (+0.0000 [-0.0002, +0.0003] in Li30 OOF; design: -0.0002 [-0.0005, +0.0001], -0.0003 [-0.0007, +0.0001]), as in R0 OOF, so the SAB -> ABPRMg gain is attributable to the geometry inputs in this comparison. The gain does hold in loss for the R0-trained rules, within the resolution of these scenes.
3. Lossy-trained rules. Size-matched geometry gain, ABPRMg - SABx in AP: +0.0001 [-0.0004, +0.0005] (Li30 OOF), +0.0005 [-0.0001, +0.0013] (Li30 design), +0.0006 [-0.0003, +0.0015] (Lb30 design): positive points in all three, every interval includes 0. Predicted state, HYB2 - ABPRMg: -0.0000 [-0.0003, +0.0003] / -0.0001 [-0.0007, +0.0003] / +0.0001 [-0.0005, +0.0006] (same order), includes 0 in AP, F1 and G4 in all three; ABPRM2 - ABPRMg in Li30 OOF is +0.0005 [+0.0000, +0.0010]* in F1 and +0.009 [+0.000, +0.021]* in G4 (intervals exclude 0), with AP +0.0004 [-0.0001, +0.0008]. ABPRM2 - SABx excludes 0 in AP in all three sets (+0.0005 [+0.0002, +0.0008]*; +0.0006 [+0.0001, +0.0012]*; +0.0009 [+0.0003, +0.0016]*), but ABPRM2 - ABPRMg includes 0 in AP in all three, so this cannot be split into predicted state and geometry. The lossy-trained HYB2 is below the frozen SAB in AP in all three sets (-0.0010 [-0.0014, -0.0006]* in Li30 OOF), and ABPRMg is below it in Li30 OOF and Li30 design but not detectably in Lb30 design (-0.0007 [-0.0016, +0.0000]) and SABx - SAB is negative in all sets (-0.0010 [-0.0016, -0.0006]* in Li30 OOF); the recovered share of the S -> SC gap is about 0 or negative for SABx (table (e)), against 0.51 [0.34, 0.68] for SAB in Li30 OOF (design 0.41 [0.08, 0.74], 0.29 [0.03, 0.55]). Because the lossy training set has 32 scenes and the frozen SAB comes from the R0 training, regime and training size are confounded (9.7 reading 6); the label-scaling run is the test of the size part. Against centralised q3u, R0-trained HYB2 has AP above (+0.0015 to +0.0017 at 0.12; +0.0016 to +0.0018 at 0.15; intervals exclude 0), lossy-trained HYB2 does not differ detectably at 0.15 (+0.0002 [-0.0002, +0.0007]; -0.0000 [-0.0005, +0.0005]; +0.0004 [-0.0002, +0.0009]). F1 is above q3u for both families in all three sets. G4 recall is below q3u for the lossy-trained HYB2 in all three sets (intervals exclude 0), but for the R0-trained HYB2 its interval includes 0 in all three (point estimates -0.010 to -0.014), so a G4 deficit is not detected there.
4. Open gap to the privileged rule. SC - HYB2 in AP excludes 0 in every set: R0-trained +0.0007 [+0.0003, +0.0011]* / +0.0012 [+0.0004, +0.0023]* / +0.0011 [+0.0004, +0.0018]*; lossy-trained at 0.15 +0.0021 [+0.0015, +0.0028]* / +0.0028 [+0.0016, +0.0042]* / +0.0026 [+0.0014, +0.0037]*. HYB2 recovers 0.69 [0.56, 0.83] of the S -> SC gap in Li30 OOF (R0 OOF: 0.81 [0.68, 0.96]); the intervals overlap, so no loss-related decrease is established, and the design columns are wide.
5. ACK charging. The comparisons in (f) give: R0-trained, 3 interval-vs-0 changes in 132 compared cells; lossy-trained, 3 changes in 129 compared cells, and the largest change of an AP point estimate is 0.0001 (R0-trained) and 0.0001 (lossy-trained). Each change is one interval bound crossing 0: the crossing bound is within 0.0001 of 0 in AP and F1 and within 0.0017 in G4 (largest over the changes, from either report), so these are shifts of an interval bound near 0 (AP point changes are given in the table above). In the lossy-trained Li30 reports HYB2 has no point at 0.15 once ACK bits are charged (OOF and design), so its contrasts there are not available; the cause (operating-point grid versus the charged rate) was not examined. No conclusion in readings 1-4 changes.
6. Not established here: whether lossy-trained models improve with more scenes, and the effect of the label channel at equal scenes and sources (prm2_matched.sh, running); greedy is absent from these reports. Lb30 OOF for the R0-trained rules is in 9.10; for the lossy-trained rules it is still running.

### 9.10 Lb30 OOF and the three channels together (27/12)

R0-trained rules, 35 OOF scenes, 0.12 kbit/s, ACK bits not charged (report_{R0,Li30,Lb30}_oof.json). Lb30 = burst loss, mean 30%. `*` = 95% scene-bootstrap interval excludes 0; no multiplicity correction. The three channels use the same scenes, so they are not independent replications.

**AP**

| contrast | R0 | Li30 | Lb30 |
|---|---|---|---|
| HYB2 - ABPRMg | +0.0003 [-0.0000, +0.0007] | +0.0000 [-0.0002, +0.0003] | +0.0001 [-0.0002, +0.0003] |
| ABPRM2 - ABPRMg | +0.0002 [-0.0001, +0.0006] | -0.0000 [-0.0003, +0.0002] | +0.0002 [-0.0001, +0.0005] |
| PRM2 - ABPRMg | +0.0003 [-0.0001, +0.0007] | +0.0001 [-0.0002, +0.0003] | +0.0002 [-0.0002, +0.0004] |
| ABPRMg - SAB | +0.0004 [+0.0001, +0.0007]* | +0.0004 [+0.0001, +0.0007]* | +0.0004 [+0.0001, +0.0007]* |
| HYB2 - SAB | +0.0007 [+0.0003, +0.0012]* | +0.0005 [+0.0000, +0.0009]* | +0.0005 [+0.0001, +0.0008]* |
| ABPRMg - PRMg | +0.0002 [-0.0001, +0.0005] | +0.0000 [-0.0002, +0.0003] | +0.0001 [-0.0001, +0.0004] |
| ABPRMg - q3u | +0.0017 [+0.0008, +0.0027]* | +0.0014 [+0.0008, +0.0021]* | +0.0014 [+0.0007, +0.0023]* |
| HYB2 - q3u | +0.0020 [+0.0011, +0.0030]* | +0.0015 [+0.0009, +0.0021]* | +0.0015 [+0.0008, +0.0023]* |
| SC - ABPRMg | +0.0009 [+0.0005, +0.0012]* | +0.0008 [+0.0004, +0.0011]* | +0.0006 [+0.0002, +0.0009]* |
| SC - HYB2 | +0.0006 [+0.0001, +0.0010]* | +0.0007 [+0.0003, +0.0011]* | +0.0005 [+0.0001, +0.0008]* |

**G4 recall at matched precision**

| contrast | R0 | Li30 | Lb30 |
|---|---|---|---|
| HYB2 - ABPRMg | +0.008 [+0.003, +0.015]* | +0.005 [+0.000, +0.011]* | +0.004 [-0.002, +0.012] |
| ABPRM2 - ABPRMg | +0.010 [+0.004, +0.017]* | +0.006 [+0.001, +0.011]* | +0.005 [-0.000, +0.011] |
| PRM2 - ABPRMg | +0.007 [+0.001, +0.014]* | +0.004 [-0.001, +0.008] | +0.003 [-0.002, +0.011] |
| ABPRMg - SAB | +0.008 [+0.003, +0.014]* | +0.006 [+0.001, +0.010]* | +0.005 [+0.001, +0.009]* |
| HYB2 - SAB | +0.016 [+0.011, +0.023]* | +0.011 [+0.005, +0.017]* | +0.009 [+0.004, +0.016]* |
| ABPRMg - PRMg | +0.001 [-0.003, +0.005] | -0.002 [-0.006, +0.002] | +0.002 [-0.001, +0.006] |
| ABPRMg - q3u | -0.024 [-0.039, -0.007]* | -0.015 [-0.025, -0.004]* | -0.016 [-0.028, -0.002]* |
| HYB2 - q3u | -0.015 [-0.033, +0.002] | -0.010 [-0.021, +0.003] | -0.011 [-0.025, +0.005] |
| SC - ABPRMg | +0.032 [+0.024, +0.040]* | +0.025 [+0.018, +0.032]* | +0.024 [+0.017, +0.031]* |
| SC - HYB2 | +0.023 [+0.014, +0.031]* | +0.020 [+0.013, +0.027]* | +0.020 [+0.011, +0.029]* |

**Lb30, F1 and AP with ACK bits charged**

| contrast | F1 | AP, ACK charged |
|---|---|---|
| HYB2 - ABPRMg | +0.0001 [-0.0002, +0.0004] | +0.0001 [-0.0002, +0.0003] |
| ABPRM2 - ABPRMg | +0.0003 [-0.0000, +0.0006] | +0.0002 [-0.0001, +0.0005] |
| PRM2 - ABPRMg | +0.0001 [-0.0002, +0.0004] | +0.0001 [-0.0002, +0.0004] |
| ABPRMg - SAB | +0.0004 [+0.0003, +0.0006]* | +0.0004 [+0.0001, +0.0007]* |
| HYB2 - SAB | +0.0005 [+0.0003, +0.0009]* | +0.0005 [+0.0001, +0.0008]* |
| ABPRMg - PRMg | +0.0001 [-0.0001, +0.0003] | +0.0001 [-0.0001, +0.0004] |
| ABPRMg - q3u | +0.0030 [+0.0020, +0.0041]* | +0.0013 [+0.0006, +0.0021]* |
| HYB2 - q3u | +0.0031 [+0.0021, +0.0041]* | +0.0014 [+0.0007, +0.0022]* |
| SC - ABPRMg | +0.0012 [+0.0008, +0.0015]* | +0.0006 [+0.0003, +0.0010]* |
| SC - HYB2 | +0.0011 [+0.0006, +0.0014]* | +0.0006 [+0.0002, +0.0009]* |

Reading:

1. Geometry inputs in the direct rule (ABPRMg - SAB) give the same small AP gain in all three channels, with the interval above 0 each time.
2. Adding the predicted receiver state to those same inputs (HYB2 - ABPRMg) has no detectable AP effect in any channel. In R0 F1 and G4 exclude 0, in Li30 only G4, in Lb30 none.
3. ABPRM2 (state without geometry inputs in the final scorer) has the highest AP point in Lb30, but its difference from ABPRMg includes 0. State and geometry inputs carry largely the same information for this decision.
4. The privileged rule SC stays above both in AP in every channel, so knowledge of the receiver that none of these inputs supply still has value.
5. Together with 9.8 (at ~602 label scenes the offline gain of z includes 0 at the fitted threshold and at two of three send fractions), the evidence supports the simpler direct rule with geometry inputs as the default. It does not show that predicted state is useless: small gains (up to about +0.0003 AP in Li30 and Lb30 OOF) are not excluded.

Running (27/12): closed loop of the rules trained on 639 scenes (prm2_scale_closed.sh); lossy against R0 labels on the same scenes and sources, 32 and 93 scenes (prm2_matched.sh). In the matched test AB2 (= S+AB) is the clean contrast: for ABPRMg and HYB2 the served arrival-probability input also differs (regime value for lossy-trained, R0 value for R0-trained rules).

### 9.11 Correction 28/12: OBJ-T input normalisation in the full-pool label runs

**Error.** The harness (coverage2.py, coverage.py) computed the input normalisation of the OBJ-T forecaster from the training-track file on the command line. The network objt_s0.pt was trained with the statistics of tracks_train_m0.npz (December). Every full-pool run passed tracks_train_full_m0.npz, so the same network received inputs on another scale (feature standard deviations differ by up to 12%). It was found when the OBJ-T inputs of a December scene were recomputed with the full-pool arguments and did not match the stored ones (max 5.4 m), while the Kalman inputs were identical.

**Size.** 8,000 December snapshots, forecast error against ground truth:

| median forecast time | right statistics, median error (m) | full-pool statistics | constant velocity | within 2 m: right / full-pool / CV |
|---|---|---|---|---|
| 1.0 s | 0.82 | 1.12 | 1.48 | 0.78 / 0.75 / 0.61 |
| 1.8 s | 1.10 | 1.59 | 2.22 | 0.68 / 0.61 / 0.46 |
| 2.5 s | 1.38 | 2.07 | 3.07 | 0.60 / 0.48 / 0.38 |
| 3.3 s | 1.70 | 2.80 | 4.19 | 0.55 / 0.33 / 0.27 |

Messages carry this forecast, so the affected labels describe messages that go stale faster than the messages the rules send in the closed loop.

**Affected**

| result | status |
|---|---|
| PAIR5 full-pool labels (593 scenes), label-scaling.md | generated with the wrong statistics; the 93 December scenes were not. The size curve mixes sizes with two label distributions: its test scenes are full-pool scenes, its 93-scene point was trained on December labels |
| 9.8 (offline scaling, difference of differences), LORO / LOTO transfer | same data: withdrawn until recomputed |
| rules trained on 639 scenes (prm2_scale_closed.sh, R0 done, not reported before) | trained on mixed labels, deployed with right forecasts: not evidence about label size |
| loss-trained rules on 32 scenes (Sx, SABx, prm_lossy; 9.9 lossy-trained parts, channel-regimes-results.md), part 1 of prm2_matched.sh | labels from the wrong statistics; the l - r contrast inside part 1 is matched but describes the wrong messages |
| new-row generation runs (a5_gen_newrows.sh) and the closed loops of label-scaling.md | every arm ran with degraded forecasts; comparisons between arms are matched, levels are not comparable with row 1 |

**Not affected:** every rule trained on the 93 December scenes and every closed loop on the 47 row-1 scenes (R0, Li10/30, Lb10/30, ACK variants, sender-local and pose controls), hence 9.7, the R0-trained parts of 9.9, 9.10, and PRef.

**Fix.** The statistics are stored with the model (objt_s0_norm.npz, objt_norm.py) and used whatever track file is passed; `OBJT_NORM=tracks` restores the old behaviour for reproduction. Checked: a December scene recomputed with the December arguments, and a full-pool scene with the old behaviour, reproduce their stored inputs exactly. Regeneration of the source logs and labels of the 593 scenes: a5_labels_v2.sh (running since 28/12 16:50; version-1 files kept). prm2_scale_closed.sh and part 1 of prm2_matched.sh were stopped; part 2 (93 December scenes, right statistics) continues.

## 10. Objective alignment and mechanism ablation (review of Report 2)

### 10.1 The arrival-probability input is never used

prm_parr_audit.py: inside a training regime p_arr is one number per horizon (R0: 1/3, 2/3, 1, 1, 1, 1; no missing rows), so no tree can split on it. Counted in all stored models (R0 with 93, 639 and 32 scenes, Li30 and Lb30 with 32 scenes; stage A, ABPRMg, HYB2): 0 splits. Replacing the served values by those of R0 or Li30, by 0 or by 1 on 60,000 candidate rows changes no prediction and no action. The 2 x 2 factorial (label channel x served input) therefore has one factor, the label channel, and is not run. This also removes the caveat of 9.9 and 9.10 that ABPRMg and HYB2 are not clean contrasts in the matched channel test.

### 10.2 The trained utility and AP rank rules differently (existing dumps, no new simulation)

prm_objective.py measures the quantity the rules are trained on, dU = dTP - dFP at the operating score, in the closed loop against the receiver without communication (objective/realised.json). 35 OOF scenes, R0, 0.12 kbit/s, per decision:

| rule | dU | dTP | dFP | AP |
|---|---|---|---|---|
| q3u | -2.00 | +0.46 | +2.45 | 0.2416 |
| greedy | -0.59 | +0.64 | +1.23 | 0.2429 |
| S | +0.12 | +0.26 | +0.14 | 0.2413 |
| SAB | +0.34 | +0.45 | +0.11 | 0.2429 |
| ABPRMg (93 scenes) | +0.46 | +0.52 | +0.06 | 0.2433 |
| HYB2 (93 scenes) | +0.48 | +0.60 | +0.11 | 0.2436 |
| SC (privileged) | +0.62 | +0.78 | +0.17 | 0.2441 |

greedy has the AP of SAB at a utility 0.93 lower. Reason: AP charges a false positive by its rank. Its first-order change (10.3) prices a false positive at score 0 at 0.09 of a true positive, at -2 at 0.02; dU prices both at 1. Over the arms of this table and their other thresholds, the first-order AP change computed from the no-communication curve correlates 0.99 with the measured AP gain, dU 0.59. This diagnostic uses evaluation scenes and only motivates 10.3; no quantity from it enters training.

### 10.3 Declaration: AP-aligned label (written before any closed-loop run)

- **Label.** U_ap(c) = sum over later frames of h(y, s) over the estimates under SEND(c) minus the same sum under SKIP; h is the exact first-order change of N x AP when an estimate with score s is added (prm_aplab.py). The reference curve is the pooled logged trajectories of the 93 training scenes. No free parameter. dU, dTP and dFP recomputed in the same pass equal the stored labels on all 222,262 rows.
- **Rules.** AB2Ap, ABPRMgAp, HYB2Ap: rows, order, inputs, estimator, stage-A models and threshold rule of the frozen rules; only the label differs. Control: with label dU the code must reproduce the frozen ABPRMg model and the frozen HYB2 thresholds.
- **Scalar alternative.** ABPRMgBt with label dTP - beta dFP, beta from the regression of U_ap on (dTP, dFP) over the training rows. It tells whether a cheaper false positive is enough or whether the score dependence matters.
- **Evaluation.** R0, design then OOF, metrics and rates of the earlier reports. Primary: AP at 0.12 kbit/s on OOF, ABPRMgAp - ABPRMg (frozen). Secondary: AB2Ap - SAB, HYB2Ap - ABPRMgAp, ABPRMgAp - ABPRMgBt, each against q3u, greedy and SC; G4 at matched precision, F1, dTP and dFP. Primary metric unchanged. A label aligned with AP is expected to raise AP; the open question is by how much, at what cost in F1 and false positives.
- If the label helps in R0, Li30 and Lb30 follow with the same models.

### 10.4 Declaration: what in the geometry block adds value

AB already contains the current distance to the receiver, its altitude and the distance to the sender. Nested blocks on [S, AB], same 93 scenes, label dU: `static` (last detected position, current poses, one instant), `cv` (Kalman velocity, extrapolated poses, six horizons), `objt` (OBJ-T positions, same poses and horizons), full G (objt plus forecast standard deviation; p_arr unused). Offline: 5-fold scene cross-validation, both labels, matched send fractions. Closed loop R0, design then OOF: ABGs, ABGcv, ABGo against SAB (no block) and ABPRMg (full). Contrasts: cv - static = prediction, objt - cv = learned against constant-velocity forecasts, full - objt = uncertainty.

### 10.5 Rankings under a fitted threshold and at matched rate; far false positives (existing logs)

prm_objective.py calib (objective/calib.json, scene bootstrap 1000). Far = no object within 4 m of the estimate, near = unmatched but within 4 m of an object (duplicate or displaced estimate); both from the GOSPA assignment in the action logs, so they do not add up exactly to dFP (2 m matching, operating score). Every packet has 96 bits: matched send fraction and matched rate are the same comparison (ratio constant over all arms). The logs and the evaluation dumps agree on the bits of every arm.

**Rate calibration, OOF, R0.** Thresholds were fitted so that the best candidate of a logged decision passes at the nominal rate.

| rule | realised rate at nominal 0.03 | 0.06 | 0.09 | 0.12 | 0.15 kbit/s |
|---|---|---|---|---|---|
| S | 0.112 | 0.156 | 0.173 | 0.184 | 0.192 |
| SAB | 0.094 | 0.130 | 0.162 | 0.183 | 0.192 |
| ABPRMg | 0.085 | 0.139 | 0.169 | 0.189 | 0.192 |
| HYB2 | 0.087 | 0.129 | 0.164 | 0.187 | 0.192 |
| SC | 0.043 | 0.099 | 0.142 | 0.170 | 0.192 |

**Same nominal rate (0.03) and same realised rate (0.12), OOF, per decision against no communication**

| rule | rate | dU | dFP far | AP | G4 | dU @0.12 | dFP far @0.12 | AP @0.12 | G4 @0.12 |
|---|---|---|---|---|---|---|---|---|---|
| q3u | - | - | - | - | - | -2.00 | +2.10 | 0.2416 | 0.228 |
| greedy | - | - | - | - | - | -0.59 | +1.01 | 0.2429 | 0.240 |
| S | 0.112 | +0.12 | +0.14 | 0.2413 | 0.177 | +0.12 | +0.14 | 0.2413 | 0.178 |
| SAB | 0.094 | +0.33 | +0.10 | 0.2426 | 0.194 | +0.34 | +0.12 | 0.2429 | 0.197 |
| ABPRMg | 0.085 | +0.43 | +0.06 | 0.2431 | 0.202 | +0.46 | +0.06 | 0.2433 | 0.205 |
| HYB2 | 0.087 | +0.45 | +0.09 | 0.2433 | 0.210 | +0.48 | +0.09 | 0.2436 | 0.213 |
| SC | 0.043 | +0.48 | +0.10 | 0.2434 | 0.220 | +0.62 | +0.20 | 0.2441 | 0.236 |

| contrast at 0.12 | dU OOF | dFP far OOF | AP OOF | AP design |
|---|---|---|---|---|
| SAB - S | +0.22 [+0.13, +0.31]* | -0.03 [-0.08, +0.03] | +0.0016 [+0.0008, +0.0025]* | +0.0014 [+0.0006, +0.0024]* |
| ABPRMg - SAB | +0.11 [+0.06, +0.17]* | -0.05 [-0.09, -0.01]* | +0.0004 [+0.0001, +0.0007]* | -0.0001 [-0.0006, +0.0005] |
| HYB2 - ABPRMg | +0.03 [-0.04, +0.09] | +0.03 [+0.00, +0.05]* | +0.0003 [-0.0000, +0.0007] | +0.0007 [+0.0001, +0.0014]* |
| SC - ABPRMg | +0.16 [+0.07, +0.24]* | +0.13 [+0.09, +0.17]* | +0.0009 [+0.0005, +0.0012]* | +0.0020 [+0.0009, +0.0034]* |
| SAB - greedy | +0.93 [+0.76, +1.12]* | -0.89 [-1.08, -0.72]* | -0.0001 [-0.0008, +0.0007] | -0.0003 [-0.0012, +0.0010] |
| ABPRMg - greedy | +1.04 [+0.86, +1.23]* | -0.95 [-1.14, -0.76]* | +0.0003 [-0.0003, +0.0012] | -0.0004 [-0.0015, +0.0012] |
| ABPRMg - q3u | +2.45 [+1.99, +2.90]* | -2.03 [-2.38, -1.68]* | +0.0017 [+0.0008, +0.0027]* | +0.0012 [+0.0002, +0.0025]* |

Reading.
- The fitted thresholds do not control the rate. A nominal 0.03 gives 0.04 to 0.11 kbit/s, depending on the rule. One known difference: the closed loop offers all candidates, the logged decisions at most about seven.
- This does not change the order of the learned rules (S < SAB < ABPRMg < HYB2 < SC in dU, AP and G4 under both comparisons, OOF point estimates), and it costs little AP: ABPRMg at nominal 0.03 and 0.15 (0.085 and 0.192 kbit/s) has AP 0.2431 and 0.2434. A rate-calibrated threshold is needed to hold a budget, not to explain the missing AP.
- The order does change when greedy and q3u are included: they are last in dU, but greedy is level with SAB in AP and first in G4 recall. The dU gap is mostly far false positives (+1.0 and +2.1 per decision against about +0.1), which AP hardly charges.
- The geometry gain over SAB (ABPRMg - SAB) is seen on the 35 OOF scenes and not on the 12 design scenes. The gain of HYB2 over ABPRMg is resolved in AP on the design scenes only; on OOF it is resolved in G4 but not in AP.
- Not covered here: how much is lost because the label assumes the logged later actions rather than those of the rule itself. That needs a paired replay on closed-loop trajectories.

### 10.6 Result: the AP-aligned label (R0, 29/12)

Closed loop as declared in 10.3; align_R0_{design,oof}.json, scene bootstrap 1000, `*` = the 95% interval excludes 0, no multiplicity correction. dU and far false positives per decision from calib_{oof,design}.json (300 resamples).

**Levels at 0.12 kbit/s, OOF**

| rule | label | AP | F1 | G4 | dTP | far FP | dU |
|---|---|---|---|---|---|---|---|
| q3u | - | 0.2416 | 0.3576 | 0.228 | +0.46 | +2.10 | -2.00 |
| greedy | - | 0.2429 | 0.3607 | 0.240 | +0.64 | +1.01 | -0.59 |
| S | dU | 0.2413 | 0.3598 | 0.178 | +0.26 | +0.14 | +0.12 |
| SAB | dU | 0.2429 | 0.3611 | 0.197 | +0.45 | +0.12 | +0.34 |
| ABPRMg | dU | 0.2433 | 0.3616 | 0.205 | +0.52 | +0.06 | +0.46 |
| HYB2 | dU | 0.2436 | 0.3621 | 0.213 | +0.60 | +0.09 | +0.48 |
| AB2Ap | U_ap | 0.2435 | 0.3618 | 0.222 | +0.63 | +0.31 | +0.18 |
| ABPRMgBt | dTP - 0.072 dFP | 0.2439 | 0.3622 | 0.229 | +0.69 | +0.24 | +0.28 |
| ABPRMgAp | U_ap | 0.2440 | 0.3622 | 0.224 | +0.67 | +0.20 | +0.33 |
| HYB2Ap | U_ap | 0.2440 | 0.3622 | 0.226 | +0.67 | +0.24 | +0.30 |
| SC | dU | 0.2441 | 0.3633 | 0.236 | +0.78 | +0.20 | +0.62 |

**Contrasts at 0.12 kbit/s**

| contrast | AP OOF | AP design | F1 OOF | G4 OOF |
|---|---|---|---|---|
| **ABPRMgAp - ABPRMg (primary)** | +0.0008 [+0.0004, +0.0012]* | +0.0014 [+0.0007, +0.0021]* | +0.0006 [+0.0002, +0.0010]* | +0.019 [+0.010, +0.031]* |
| AB2Ap - SAB | +0.0006 [+0.0002, +0.0010]* | +0.0005 [-0.0002, +0.0012] | +0.0007 [+0.0003, +0.0011]* | +0.025 [+0.015, +0.037]* |
| HYB2Ap - HYB2 | +0.0005 [+0.0002, +0.0007]* | +0.0004 [-0.0004, +0.0011] | +0.0001 [-0.0002, +0.0004] | +0.013 [+0.006, +0.023]* |
| HYB2Ap - ABPRMgAp | +0.0000 [-0.0003, +0.0002] | -0.0003 [-0.0008, +0.0002] | -0.0001 [-0.0003, +0.0002] | +0.002 [-0.003, +0.008] |
| ABPRMgAp - AB2Ap | +0.0006 [+0.0003, +0.0009]* | +0.0008 [+0.0004, +0.0014]* | +0.0004 [+0.0002, +0.0007]* | +0.002 [-0.003, +0.007] |
| ABPRMgBt - ABPRMg | +0.0006 [+0.0001, +0.0011]* | +0.0011 [+0.0004, +0.0019]* | +0.0006 [+0.0003, +0.0011]* | +0.024 [+0.016, +0.036]* |
| ABPRMgAp - ABPRMgBt | +0.0002 [-0.0001, +0.0004] | +0.0003 [-0.0002, +0.0008] | -0.0000 [-0.0003, +0.0003] | -0.005 [-0.011, +0.000] |
| ABPRMgAp - greedy | +0.0011 [+0.0004, +0.0019]* | +0.0010 [-0.0002, +0.0028] | +0.0015 [+0.0007, +0.0023]* | -0.016 [-0.039, +0.004] |
| AB2Ap - greedy | +0.0005 [-0.0002, +0.0014] | +0.0002 [-0.0010, +0.0016] | +0.0011 [+0.0003, +0.0019]* | -0.018 [-0.040, +0.002] |
| ABPRMgAp - q3u | +0.0024 [+0.0014, +0.0036]* | +0.0026 [+0.0014, +0.0041]* | +0.0046 [+0.0032, +0.0060]* | -0.005 [-0.023, +0.013] |
| SC - ABPRMgAp | +0.0001 [-0.0003, +0.0005] | +0.0007 [-0.0002, +0.0015] | +0.0011 [+0.0005, +0.0015]* | +0.013 [+0.002, +0.022]* |

Reading.
- The primary contrast is positive on both sets. F1 and G4 recall also rise. The label does what it was built for: more true positives are bought with false positives that AP hardly charges. Against ABPRMg: dTP +0.15 [+0.08, +0.21], far false positives +0.14 [+0.09, +0.18], dU -0.12 [-0.20, -0.06] per decision.
- ABPRMgAp, HYB2Ap and ABPRMgBt are the first rules without receiver state above greedy (which fuses the true receiver set) in AP and F1 with intervals that exclude 0 on OOF. On the 12 design scenes the AP difference of ABPRMgAp has the same size but its interval includes 0. ABPRMgAp produces -0.81 [-0.99, -0.64] far false positives per decision relative to greedy. G4 recall is below greedy in the point estimate; the interval includes 0.
- Most of the gain comes from the price of a false positive, not from the exact AP shape: the scalar label with beta = 0.072 is not distinguishable from U_ap.
- The predicted receiver state adds nothing under the new label (HYB2Ap - ABPRMgAp). Its earlier point advantage over ABPRMg (+0.0003 AP, n.s.) is gone.
- SC - ABPRMgAp is +0.0001 n.s. on OOF, but SC was trained on dU. It is not a ceiling for rules trained on U_ap. SC and S with the new label are declared in 10.8.
- The reference curve, the label and beta use training scenes only. The choice to try this label was motivated by the OOF diagnostic in 10.2, so the 47 scenes are not a fresh test of that choice. A fresh test needs scenes that were not used so far.

### 10.7 Result: what in the geometry block adds value (29/12)

Offline: 5-fold scene CV on the 93 scenes, 20% of decisions sent, value per decision in the units of each label. Closed loop: AP at 0.12 kbit/s, label dU.

| step | offline dU (label dU) | offline U_ap (label U_ap) | closed loop AP OOF | closed loop AP design |
|---|---|---|---|---|
| static - none | +0.014 [-0.011, +0.037] | +0.027 [+0.014, +0.041]* | -0.0002 [-0.0006, +0.0001] | -0.0004 [-0.0012, +0.0003] |
| constant velocity - static (prediction) | +0.006 [-0.029, +0.039] | -0.001 [-0.020, +0.020] | +0.0002 [-0.0000, +0.0005] | +0.0004 [-0.0004, +0.0013] |
| OBJ-T - constant velocity (learned forecast) | -0.001 [-0.028, +0.029] | +0.012 [-0.007, +0.031] | +0.0001 [-0.0001, +0.0004] | -0.0002 [-0.0007, +0.0002] |
| full - OBJ-T positions (forecast uncertainty) | +0.062 [+0.032, +0.091]* | +0.023 [+0.005, +0.041]* | +0.0003 [-0.0000, +0.0006] | +0.0002 [-0.0006, +0.0011] |
| full - none | +0.081 [+0.050, +0.112]* | +0.061 [+0.035, +0.088]* | +0.0004 [+0.0001, +0.0007]* | -0.0001 [-0.0006, +0.0005] |

Reading.
- The only step that is resolved offline with both labels is the last one: adding the standard deviation of the OBJ-T forecast at the six horizons. Its closed-loop AP is +0.0003 on OOF with an interval that touches 0, and not resolved on design.
- Future positions add no detectable value over the current geometry, and OBJ-T positions add none over constant velocity. The block should be described as forecast uncertainty (how fast this message goes stale), not as future geometry.
- 93 scenes limit the resolution. The same blocks are being fitted on the 639 clean scenes (10.8).

### 10.8 Declaration: follow-ups (written 30/12 before any of their closed loops finished)

- **Li30 and Lb30** (announced in 10.3): the four new rules, same models and thresholds; prm_align_lossy.sh.
- **S and SC with the label U_ap** (SAp, SCAp): same 93 scenes, rows, inputs, estimator. Control passed: with label dU the code reproduces the frozen S and SC models exactly, and the new serving path reproduces their logged actions on one scene. Use: the gap SCAp - ABPRMgAp and the recovered share (X - SAp) / (SCAp - SAp) are the ones to report for U_ap rules. Descriptive, no pass mark.
- **639 clean scenes** (labels regenerated with the right statistics, 0 missing rows, 0 mismatched blocks): AB2, ABPRMg, HYB2 with label dU (suffix V2) and U_ap (V2Ap), closed loop R0 design then OOF. Primary for the size question: ABPRMgV2Ap - ABPRMgAp, AP, OOF, 0.12 kbit/s. Secondary: ABPRMgV2 - ABPRMg, ABPRMgV2Ap - ABPRMgV2, HYB2V2Ap - ABPRMgV2Ap, and against greedy and q3u.
- **Offline on the same data** (prm_v2off.py): size 93 / 300 / 500 / about 602, leave one row out, leave one town out, geometry blocks, both labels, every rule judged by all outcomes at matched send fractions. This replaces the withdrawn parts of 9.8 for the rules without predicted state.

### 10.9 Correction and declaration: reference curve per split, matched U_ap ablation (review of 30/12; written before any of these results)

**The problem.** In the offline comparison on the 639 clean scenes (prm_v2off.py, 10.8) all splits used one label file, whose reference curve was pooled over all 639 scenes. The score distribution of held-out towns and rows therefore entered the training label, and the small training sizes used a reference from the larger pool. Same in the 5-fold CV of 10.7 (reference and beta from all 93 scenes). Not affected: every closed loop (93 or 639 training scenes, 47 evaluation scenes outside both), and every fit with the label dU.

**The correction.**
- `prm_aplab.py splits` computes the label with the reference curve of the training scenes of each split only, from the stored PAIR5 evaluations. Checks: the pooled reference repeated in the same pass must reproduce the old labels, dTP and dFP must equal the label cache.
- New labels in prm_v2off.py: `apl` = U_ap with the reference of the split (primary), `btl` = dTP - beta dFP with beta fitted on the training rows of the split (ABPRMg only). The pooled version (`ap`) is kept as a sensitivity analysis. The 5-fold CV of the 93 scenes is repeated with apl and btl.
- Outcome yardstick: dU, dTP, dFP, far dFP, dG4 do not depend on a reference. The outcome U_ap keeps the pooled reference for every arm, so that sizes and splits are compared in the same unit; no fit of du, apl or btl sees it.
- The operating score of dU (precision target on the logged greedy trajectories of the 93 scenes) is also a pooled constant. It is recomputed per split and its effect on dU is reported; the rules are not refitted with it.
- Scope of the transfer splits: only the utility model is held out. The detector (all official training scenes) and OBJ-T (row-1 training tracks) are fixed and have seen the held-out towns and rows. The splits test transfer of the utility model, not of the whole pipeline.

**Matched ablation with the label U_ap, closed loop R0, design then OOF, 93 training scenes.** On [S, AB]: nothing (AB2Ap), OBJ-T positions (ABGoAp), forecast standard deviation alone (ABGuAp, six columns), positions and standard deviation (ABPRMgAp; G also contains p_arr, which no tree uses). Same rows, estimator and threshold rule. Primary: ABPRMgAp - ABGoAp, AP, OOF, 0.12 kbit/s (does the forecast uncertainty add value under the AP label). Secondary: ABGuAp - AB2Ap, ABPRMgAp - ABGuAp, ABGoAp - AB2Ap; F1, G4, far false positives. No pass mark. If ABGuAp is level with ABPRMgAp, the simpler input is described as sufficient; the primary method stays ABPRMgAp until the validation lock.

**Terms.** U_ap is called the *first-order AP-aligned counterfactual utility*: it is the first-order change of N x AP under the logged later actions, not the AP change. beta of ABPRMgBt is derived automatically from the training rows (least squares of U_ap on dTP and dFP), as is U_ap; neither is tuned on evaluation scenes. The 80% fewer far false positives of ABPRMgAp against greedy in 10.6 are *additional* far false positives relative to no communication, not all false positives of the system.

### 10.10 Audit of the split references, and declaration of the ETSI-style baseline (30/12)

**Audit** (`Uap_splits_dec.json`, `Uap_splits_v2.json`; no missing or mismatched block; the pooled reference repeated in the same pass agrees with the old labels to 1.5e-5). Label of a split against the pooled label, on the training rows of the split:

| splits | training scenes | correlation | rmse / sd | sign differs | beta |
|---|---|---|---|---|---|
| 5-fold CV of the 93 scenes | 74-75 | >= 0.9999 | <= 1.6% | <= 0.5% | 0.070-0.073 |
| sizes n93, s300, s500 (639 pool) | 93-453 | >= 0.9995 | 3.5%, 2.4%, 1.2% | <= 0.6% | 0.072-0.089 |
| 5-fold CV of the 639 scenes | 509-515 | >= 0.9999 | <= 0.7% | <= 0.2% | 0.087-0.088 |
| one row out | 499-546 | >= 0.9998 | <= 2.4% | <= 0.3% | 0.085-0.089 |
| one town out | 475-490 | >= 0.9968 | 2.5%-8.5% | <= 2.9% | 0.068-0.098 |

The shared reference was a real leak of the score distribution, but a small one; the largest change is without Town10. The affected fits are repeated with the split references all the same, and those are the reported ones.

The count label depends more on the scene set than U_ap does: its operating score is -4.72 on the 93 scenes and -2.77 on the 639 scenes, and between -2.0 and -10.1 without one town. Recomputing it per split changes dU on 14-16% of the rows for s300 and s500 and on 6-25% for one town out (n93: none, its value is the operating score in use). U_ap has no operating score. This is a property of the labels; whether it changes the learned rules is measured by the fits.

**ETSI-style baseline** (`etsi_rule.py`, tests in `test_etsi_rule.py`). The literature check of 30/12 found no baseline of the kind used in V2X standards in our set. ETSI TS 103 324 V2.1.1 (2023-06), clause 6.1.2, selects an object if it was never included, or since its last inclusion moved more than 4 m, changed speed by more than 0.5 m/s or direction by at least 4 deg, or 1 s has passed; clause 6.1.3.2 orders the selected objects by the sum of quality, position change (0-8 m), speed change (0-1 m/s), direction change (0-8 deg) and time since inclusion (0.1-1 s), each scaled to [0, 1].
- Adaptation: one packet per receiver and frame goes to the first object of this order over all senders. Quality is the existence probability of the track. Objects never included get 1 for the four change terms (the standard leaves this open), so they come first. "Included" is taken from the packet log of the sender; no acknowledgement and no receiver data are used.
- Rate control: threshold on the sum, as for all other rules. Thresholds are chosen on nine A5 training scenes for the seven nominal rates, before any evaluation scene is run. Random thinning at threshold 0 is a sensitivity arm.
- Runs: R0, design and OOF, same receiver and codec. Contrast: ABPRMgAp - ETSI, AP, F1, G4, far false positives at 0.12 kbit/s. No pass mark. The rule goes into the validation lock whatever the outcome.

### 10.11 Audit of the operating score of the count and scalar labels; fold-local results (30/12)

**Question of the review.** Does the operating score of the labels dU (`du`) and dTP - beta dFP (`btl`) use held-out scenes?

**Source.** One constant, s_op = -4.71917 (`a5_analyse.s_op_from_base`): the lowest score at which the pooled precision of the logged greedy trajectories of the 93 December training scenes is at least p_target. p_target = 0.61420 is the precision of the greedy arm on the 12 design scenes (`planning3/p3a2.json`).

| use | held-out scenes involved? | consequence |
|---|---|---|
| closed loops, 93 and 639 training scenes | the 93 scenes are training scenes in both cases. The 12 design scenes enter through one number, p_target. Out-of-fold and validation scenes: no | valid; stated in the paper. The design-scene results of count-label and scalar-label rules are not fully independent of that number; the out-of-fold results are |
| U_ap | never used | none |
| 5-fold CV of the 93 scenes | yes: the score was set on all 93 | corrected below |
| sizes, one row out, one town out (639 pool) | size n93: no. Others: the 93 scenes are partly held out | corrected in the running fits |

**Correction.** Two more labels, each with the score at the same precision level on the greedy trajectories of the training scenes of the split only: `dul` (count) and `bts` (scalar; beta also of the split). dTP and dFP at these scores come from the stored PAIR5 evaluations (`prm_aplab.py splits`). Split scores: -3.88 to -5.54 in the CV of the 93 scenes.

**Result, 93 scenes, 5-fold CV, inputs S + B + G, 30% of the decisions sent** (`align_offline93_sop.json`; true positives per decision, 95% scene bootstrap; * interval excludes 0):

| contrast | outcome U_ap | far false positives | G4 |
|---|---|---|---|
| count, split score - count, common score | +0.014 [+0.003, +0.027]* | -0.007 [-0.013, -0.002]* | +0.006 [-0.003, +0.015] |
| scalar, split score - scalar, common score | -0.006 [-0.017, +0.004] | +0.001 [-0.012, +0.014] | -0.003 [-0.012, +0.006] |
| U_ap - count, common score | +0.126 [+0.084, +0.169]* | +0.162 [+0.125, +0.203]* | +0.143 [+0.106, +0.182]* |
| U_ap - count, split score | +0.112 [+0.071, +0.152]* | +0.169 [+0.133, +0.211]* | +0.137 [+0.101, +0.180]* |
| U_ap - scalar, common score | +0.010 [-0.008, +0.029] | -0.023 [-0.041, -0.005]* | -0.002 [-0.016, +0.011] |
| U_ap - scalar, split score | +0.016 [-0.000, +0.034] | -0.024 [-0.042, -0.007]* | +0.001 [-0.011, +0.013] |

The common score did not favour the count label: with the split score the count label is slightly better, and the distance to U_ap is about a tenth smaller. The order of the labels does not change. In the tables on the 639-scene pool, `dul` and `bts` are the reported versions; `du` and `btl` stay as sensitivity.

**Which geometry input matters, U_ap label, fold-local references** (`align_offline93_fold.json`, same unit and send share; replaces the pooled-reference values of 10.7 for this label):

| contrast | outcome U_ap |
|---|---|
| forecast standard deviation alone - nothing | +0.056 [+0.032, +0.081]* |
| forecast positions alone - nothing | +0.049 [+0.026, +0.072]* |
| both - nothing | +0.084 [+0.053, +0.115]* |
| both - standard deviation alone | +0.028 [+0.005, +0.051]* |
| both - positions alone | +0.036 [+0.017, +0.054]* |
| OBJ-T positions - constant velocity | +0.007 [-0.008, +0.021] |
| belief B - sender track only | +0.190 [+0.150, +0.233]* |
| privileged state - S + B + G | -0.004 [-0.037, +0.035] |

Only the standard deviation lowers the far false positives (-0.098 [-0.126, -0.072] per decision against nothing). Offline and 93 scenes; the closed loops of 10.9 are the primary evidence.

**ETSI-style rule, thresholds.** The existence probability saturates near 1, so the sum of the rule is close to 5 for all new objects and the first grid stopped at 4.998, which still sends 0.097 kbit/s. The threshold for 0.12 kbit/s is inside the grid. A finer grid (up to 4.99999) and extra low-rate thresholds are queued (`etsi_low.sh`); they do not affect the comparison at 0.12.

**Added to the plan.** The rule of the review ("same training scenes for all label variants") needs the scalar, sender-only and privileged rules on the 639 scenes. They were missing and are now queued (`prm_v2extra.py`, arms ABPRMgV2Bt, SV2, SCV2Ap; control: the count-label rule through this code must equal the one of `prm_deploy.py`).

### 10.12 Matched information access, out-of-fold; privileged and sender-only rules with the U_ap label, design (30/12)

**Matched access** (`v2n/loc_R0_oof.json`; R0, 0.12 kbit/s, 35 scenes). The planners keep their objective but lose the receiver's private estimates. These are replaced by the senders' tracks within 110 m or 75 m of the receiver's broadcast pose, or by nothing. q3uc is q3u restricted to tracks with an existence probability of at least 0.5.

| rule | receiver set | AP | F1 | G4 | ABPRMgAp - rule, AP | ABPRMg - rule, AP |
|---|---|---|---|---|---|---|
| ABPRMgAp | - | 0.2440 | 0.3622 | 0.224 | - | - |
| ABPRMgBt | - | 0.2439 | 0.3622 | 0.229 | +0.0002 [-0.0001, +0.0004] | - |
| q3uc | 110 m | 0.2421 | 0.3597 | 0.212 | +0.0020 [+0.0013, +0.0028]* | +0.0012 [+0.0006, +0.0019]* |
| q3u | 110 m | 0.2419 | 0.3591 | 0.207 | +0.0022 [+0.0014, +0.0031]* | +0.0014 [+0.0008, +0.0022]* |
| greedy | 75 m | 0.2413 | 0.3586 | 0.177 | +0.0027 [+0.0017, +0.0038]* | +0.0019 [+0.0011, +0.0029]* |
| greedy | nothing | 0.2409 | 0.3580 | 0.166 | +0.0031 [+0.0021, +0.0043]* | +0.0024 [+0.0015, +0.0035]* |
| greedy, centralised | true | 0.2429 | 0.3607 | 0.240 | +0.0011 [+0.0004, +0.0019]* | - |

- With the same information, every learned rule, also the one with the count label, is above every planner in AP and F1. The advantage of ABPRMgAp over the best of these planners is about twice its advantage over the centralised greedy planner.
- Greedy loses 0.0016-0.0020 AP and 0.06-0.07 G4 without the receiver's estimates. The discrepancy rule loses no AP (+0.0003 [-0.0002, +0.0007]) and gains F1, but loses G4 (-0.021 [-0.035, -0.008]).
- q3u with 75 m covers only the higher rates and is not compared at 0.12.
- Not included here: acknowledgement and pose bits (`loccost_*`, `pose_*`, running), simple priorities and the ETSI-style rule (rehearsal of the lock statistics, running).

**Labels for the privileged and the sender-only rule** (`v2n/apx_R0_design.json`; 12 design scenes; the out-of-fold run is queued)

| contrast, 0.12 kbit/s | AP | G4 |
|---|---|---|
| SCAp - SC (privileged, label only) | +0.0008 [+0.0004, +0.0013]* | +0.030 [+0.022, +0.045]* |
| SAp - S (sender track, label only) | +0.0001 [-0.0004, +0.0006] | +0.011 [+0.004, +0.023]* |
| ABPRMgAp - SAp | +0.0026 [+0.0017, +0.0035]* | +0.042 [+0.034, +0.056]* |
| SCAp - ABPRMgAp | +0.0015 [+0.0007, +0.0023]* | +0.045 [+0.028, +0.065]* |

With the aligned label the true receiver state is again worth something on the design scenes. The earlier statement that ABPRMgAp reaches the privileged rule compared it with SC trained on the count label; that comparison mixes label and information. The matched reference is SCAp, and the paper will use it. The label helps when the inputs describe the receiver, and does little for the sender track alone.

### 10.13 Rehearsal of the lock statistics on the out-of-fold scenes (30/12)

`lock_stats.py` with 10,000 replicates on the 35 out-of-fold scenes (`prm/lock/lock_dev_oof.json`). No new simulation. AP and rate are recomputed in every replicate.

**A defect of the protocol, found before the lock.** No rate was common to the three tests. A rule counts as covered at 0.12 kbit/s only if 0.12 lies inside its range of realised rates in 99% of the replicates, and the ranges move with the resampled scenes. Two rules had too few thresholds: ABPRMg starts at 0.085 kbit/s (its nominal rate of 0.015 was never run), and q3uc with 110 m ends at 0.155. By the written rule all three tests would have been descriptive.
- Repair: more thresholds, not a weaker rule. ABPRMg and S get the training-set quantiles for nominal 0.0075 and 0.015 (`lock_lowthr.py`; the stored thresholds are reproduced exactly), q3uc gets T = 0 and 4 (`lock_rates.sh`, queued). The rules with 75 m or no receiver set, which start above 0.13 kbit/s, get T = 250 and 1000.
- The learned rules on 639 scenes already include nominal 0.015.

**Contrasts that are covered** (AP, 95%):

| contrast | rate | this tool | earlier reports (rates of the full sample, 1000 replicates) |
|---|---|---|---|
| ABPRMgAp - greedy | 0.12 | +0.0011 [+0.0005, +0.0018] | +0.0011 [+0.0004, +0.0019] |
| ABPRMgAp - ABPRMg | 0.15 | +0.0008 [+0.0004, +0.0013] | - |
| ABPRMgAp - ABPRMgBt | 0.12 | +0.0002 [-0.0001, +0.0004] | +0.0002 [-0.0001, +0.0004] |
| ABPRMgAp - AB2Ap | 0.12 | +0.0006 [+0.0003, +0.0009] | +0.0006 [+0.0003, +0.0009] |
| ABPRMgAp - q3u | 0.12 | +0.0024 [+0.0016, +0.0032] | +0.0024 [+0.0014, +0.0036] |
| ABPRMgAp - q3u, 110 m | 0.12 | +0.0022 [+0.0015, +0.0028] | +0.0022 [+0.0014, +0.0031] |
| ABPRMgAp - position uncertainty | 0.12 | +0.0038 [+0.0029, +0.0047] | - |
| ABPRMgAp - existence | 0.15 | +0.0039 [+0.0029, +0.0049] | - |
| ABPRMgAp - age | 0.15 | +0.0040 [+0.0029, +0.0050] | - |
| ABPRMgAp - analytic lifetime | 0.12 | +0.0052 [+0.0039, +0.0063] | - |

Interpolating the rate again changes no conclusion. The intervals against the planners become narrower.

**Scalar label.** Exploratory TOST at 0.12: 90% interval [-0.0001, +0.0004]. It is inside a margin of 0.0005 AP and not inside 0.00025. No equivalence is claimed.

**Comparator of the second test.** Highest AP at 0.12 among the rules without private receiver data that reach this rate: q3uc with 110 m (0.2421), then q3u with 110 m (0.2419), greedy with 75 m (0.2413), greedy without a receiver set (0.2409), the simple priorities (0.2389-0.2402). The choice is repeated when the extra thresholds and the ETSI-style rule are there.

**Driver.** `lock_val.sh repro` runs two thresholds of every rule on one out-of-fold scene with arms, models and environment taken from the manifest. The records (scores, matches, errors, bits) must equal the stored ones bit by bit. Result: see `prm/lock/repro_93.txt`. The first output said "different" for six rules; the comparison treated empty position errors (nan) as unequal. The records were identical, the function is corrected and tested.
