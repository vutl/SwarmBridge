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
- Results: pending. They will be added below only from version-2 files.
