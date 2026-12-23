# Action-conditioned predictive receiver information model (PRM): design (23/12)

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
