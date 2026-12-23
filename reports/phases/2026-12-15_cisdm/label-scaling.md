# A5 counterfactual label scaling: profile, exact fast path, nested subsets, driver (21/12/2026)

Workplan 2026-12-21 §2. Steps: profile PAIR5 label generation first, optimise only what the profile shows, prove
equivalence with the original, then design the nested 140/300/500/700 train subsets and a resumable label driver.
Nothing here reduces the scientific scope. Every scene in every subset gets the same four source arms and the same
PAIR5 candidate set as the December row-1 labels.

## 1. What a label costs (original code)

One PAIR5 job is one (scene, source arm) pair (a5data.py). It covers 5 receivers × 20 frames = 100 decisions. Each
decision has SKIP, the executed action, a planner-v3 shortlist and 2 random messages (~6.7 candidates). Every
candidate is rolled out to the end of the scene.

December production (372 jobs, 12 in parallel on 15 CPUs):
- 424 s mean per job, **excluding** the scene build. The OBJ-T tracker build takes 108–203 s per (scene, arm) and
  is repeated for every arm.
- Source logging (planning3 harness, 3 arms + 1 aggregation arm) ran before PAIR5, at roughly 300–1,300 s per scene.

cProfile, original code, 3 train scenes (offset 1), greedy source arm, machine shared with pref6 (load 14–16):

| function (cumulative s) | scene_0002 | scene_0019 | scene_0037 |
|---|---|---|---|
| PAIR5 total | 592.9 | 1020.9 | 975.4 |
| **planning2.shortlist → planning3._priority** | **392.5 (66%)** | **736.6 (72%)** | **670.3 (69%)** |
| ↳ planning3.fuse (inside _priority and elsewhere) | 324.1 | 523.6 | 452.7 |
| ↳ coverage.ci_fuse | 228.6 | 327.9 | 253.2 |
| planning3.Forecast.__init__ (cands, targets, cluster) | 75.0 | 134.5 | 150.7 |
| planning3.skip_cost (gd feature) | 50.5 | 61.1 | 66.4 |
| a5data.Sim.step (candidate rollouts) | 40.0 | 47.7 | 42.6 |
| coverage.objt_msg (least squares) | 36.4 | 55.2 | 56.6 |
| a5data.evaluate | 18.2 | 23.5 | 25.0 |
| scene build (outside PAIR5) | 108.2 | 151.5 | 203.0 |

The hot spot is the shortlist, not the rollouts. The shortlist scores every candidate message of a decision
(155–263 messages) under each of the planner's delivery scenarios. For every (message, scenario) pair, `_priority`
recomputes the projected receiver table (`arrive`) and fuses it with the receiver's own set (`fuse` + `ci_fuse`).
That projected fused set depends on the scenario only, not on the message. In scene_0002 it was fused 104,598
times, where 700 fusions (100 decisions × 7 scenarios) give the same result.

## 2. Exact fast path (a5fast.py)

The new code is in `swarmbridge/experiments/swarmwm/w0/a5fast.py`. `a5data.py`, `planning2.py`, `planning3.py` and
`coverage*.py` are unchanged, so the original path stays available. Changes, in order of measured effect:

1. **FastPlanner.shortlist.** Each scenario's projected fused set is computed once per shortlist call. The min
   Mahalanobis term is screened on stacked arrays. The original per-row expression is then re-evaluated on every
   row within 1e-9 (relative) of the screened minimum. A NaN falls back to the original loop. The returned
   priorities are bit-identical. `A5_FAST_CHECK=1` asserts this against `planning3.Planner.shortlist` at every
   decision.
2. **Per-scene memo of pure functions** for the duration of one `pair5_scene` call:
   - `scene.objt_msg`, returned as fresh array copies so callers cannot alias the cache;
   - `planning2.delay_actual` and `delay_scen`, which are seeded integer draws.
3. **Packet cache** for the logged actions that are re-encoded in every rollout.
4. **Executed-candidate reuse.** The candidate equal to the logged action reproduces the logged trajectory (this is
   what `a5data.check_scene` asserts). Its evaluations are copied, and its trace is read from the logged post-step
   tables.
5. **Convergence cut-off.** Once a rollout's receiver state equals the logged state, the logged evaluations are
   copied for the remaining frames. The rule is strict: identical pending queue and identical table, *including
   key order*. The first version also accepted entries that were expired in both tables, and it ignored the key
   order. The scene-level equivalence test caught this: 47 of 6,750 evaluations differed on scene_0002, because
   `received()` follows table insertion order and `fuse()` associates in that order. The strict rule fires rarely
   (104 of 5,700 rollout frames on scene_0002, none on the other two). It is kept because it is exact and costs
   nothing.

The source-arm logging uses the same planner shortlist, so `a5srclog.py` runs the planning3 harness with
`FastPlanner.shortlist` patched in (`A5_SRCLOG_FAST=0` turns this off).

### Speed

Same 3 scenes, same source arm, cProfile on. The machine load was lower during the fast run (all shared with
pref6), so the build time, which is unchanged code, is given as a load reference:

| scene | build orig → fast (s) | PAIR5 orig → fast (s) | raw speedup | load-normalised (÷ build ratio) |
|---|---|---|---|---|
| scene_0002 | 108.2 → 74.4 | 592.9 → 99.1 | 6.0× | 4.1× |
| scene_0019 | 151.5 → 103.6 | 1020.9 → 141.3 | 7.2× | 4.9× |
| scene_0037 | 203.0 → 111.0 | 975.4 → 153.4 | 6.4× | 3.5× |

The shortlist itself went from 392–737 s to 5–8 s per scene. What remains after the fast path:

| function | time per scene (s) |
|---|---|
| Forecast.__init__ | 31–67 (of which `cluster` 15–42) |
| skip_cost | 33–43 |
| rollouts | ~18 |
| evaluate | 9–13 |

Each of these is needed once per decision or per candidate and has no repeated work left that could be reused
exactly. A bit-identical rewrite of `cluster` is the next candidate if more speed is ever needed.

The source-log reproduction run, fast shortlist, greedy arm, gave planner time per decision of 564 / 882 ms,
against 1,896 / 3,113 ms in the December logs (scene_0002 / scene_0019).

### Production timing (no profiler): label driver smoke run

The smoke run used `a5_labels_smoke.sh`: a5labels.py on the same 3 scenes, all four source arms, December source
logs as input, 3 processes, machine load 13–16. A second start skipped all 12 (scene, arm) files, which confirms the
resume works.

| scene | build (once) | greedy | q3u | rand | mlp | scene total | December (4 builds + 4 PAIR5) |
|---|---|---|---|---|---|---|---|
| scene_0002 | 162 | 118 | 89 | 68 | 74 | 512 | ≈ 4×108 + 1,096 = 1,528 |
| scene_0019 | 299 | 146 | 135 | 146 | 173 | ≈ 900 | ≈ 4×151 + 1,881 = 2,485 |
| scene_0037 | 341 | 141 | 136 | 181 | 157 | ≈ 957 | ≈ 4×203 + 1,835 = 2,647 |
| mean | | | | | | **≈ 790 s** | **≈ 2,220 s** |

All times are in seconds. December PAIR5 times are from `runs/swarmwm/a5/logs/pair5_off1_*.log`; December build
times are taken from the profiled builds. The builds in the smoke run were 1.5–2× slower than in the profiling run
because the machine was busier, so the ≈2.8× per-scene gain is a conservative figure. These 3 scenes are
representative of the pool: their December mean was 401 s per (scene, arm), against 424 s over all 372 jobs.

Source logging with the four arms and one build per scene (`a5_srclog_time.sh`, 2 scenes, 2 processes, load 4–8)
took 165 s and ≈ 290 s per scene.

## 3. Equivalence evidence

Every comparison is exact (bit-identical floats, NaN-aware), not a tolerance check.

| set | source arm | scenes | decisions / candidates | result |
|---|---|---|---|---|
| A (offset 1) | greedy-objt-L0-Rc0.1-Osn7 | scene_0002, 0019, 0037 | 300 / 2,010 | all fields identical |
| B (offset 4) | rand-P0.3-Rc0.1 | scene_0007, 0024 | 200 / 1,386 | all fields identical; shortlist priorities asserted at 200 decisions |
| C (offset 7) | q3u-T9.21-Rc0.1 | scene_0010, 0028 | 200 / 1,424 | all fields identical; shortlist priorities asserted at 200 decisions |
| source logs | greedy (fast shortlist, index seeds) | scene_0002, 0019 | 92 / 95 actions | actions and bits identical to the committed December logs |

Each scene's comparison covers base, n_gt, base_gospa, and every decision field except the wall time (keys, flags,
executed, bits, X, evals, traces, gids). In sets B and C the fast run had `A5_FAST_CHECK=1`, so its timings
include the original shortlist and are not speed evidence. Raw output: `~/work/swarmwm/a5/eq_all.txt`.

A bug found on the way: the first convergence rule was not exact (section 2, point 5). The scene-level test caught
it, and the strict rule passes on all 7 scenes.

Tests: `swarmbridge/experiments/swarmwm/w0/test_a5fast.py`. The unit tests always run:
- the convergence rule, including the key-order case;
- `min_d2` bit-identity on 3,000 random cases with exact ties, near ties and NaN rows;
- the subset properties.

`test_scene_equivalence` compares, field by field, the pickles of both implementations written by a5prof.py
(`A5_EQ_DIR=<dir>`). The fields are base, n_gt, base_gospa, and every decision field except the wall time (keys,
flags, executed, bits, X, evals, traces, gids). The test runs with `python -I test_a5fast.py <dir>`.

## 4. Nested stratified subsets (a5subsets.py → runs/swarmwm/a5/subsets_full.json)

- The pool is the official train split by the index rule (i mod 20 ∉ {1,3,5,11,13,15}) minus scene_0850..0869
  (v1.0-mini, used for development and decoder fine-tuning; excluded by the full manifest). That leaves **686**
  train scenes. The workplan's 700 is the nominal pool before the mini exclusion, so the top size is all 686. The
  14 excluded train scenes are all in town10_row3, which has 21 train scenes left.
- **140** = every row-1 train scene, the pool of all A5 results so far. Labels for the 93 December A5 train scenes
  are reused as they are. The other 47 row-1 scenes were used for held-out evaluation of the row-1 models (offsets
  0/3/6/9). They enter training only from S140 on, so any scaling evaluation must use val or scenes outside the
  subset in question, never these.
- **300 / 500 / 686** add rows 2–5:
  - each (town, row) cell has a fixed random order (`default_rng((20261221, town, row))`), and each size takes a
    prefix of every cell's order;
  - the new scenes are spread by water-filling, so S300 = 10 per new cell, S500 = 21–23 per cell (town10_row3
    capped at 21), and S686 = all;
  - the subsets are nested by construction and checked by assertion and by test.
- Verification against the full manifest (row read from sample_data by the pipeline agent's manifest builder):
  0 mismatches in town/row and split, and every subset scene is a manifest train scene. Val and test never enter.

Label work per size, given the 93 scenes already labelled:

| size | scenes | new scenes to log + label | cumulative new |
|---|---|---|---|
| 140 | 140 | 47 | 47 |
| 300 | 300 | 160 | 207 |
| 500 | 500 | 200 | 407 |
| 686 | 686 | 186 | 593 |

## 5. Label driver

- `runs/swarmwm/scripts/a5_labels_full.sh <size> [procs=10]`:
  - waits for the pipeline agent's `full_flags/tracks_train.done`;
  - rebuilds the to-do lists on every start from what exists;
  - runs two steps, each skipped when its list is empty.
- Step 1, source logs: `a5srclog.py` (planning3 harness with the fast shortlist).
  - The four December source arms: greedy-objt-L0-Rc0.1-Osn7, q3u-T9.21-Rc0.1, rand-P0.3-Rc0.1, and
    a5-mlp_SC-T0.17633-Rc0.1 (models_round1, as in December).
  - Output goes to `runs/swarmwm/a5/actions_full/<scene>_<arm>.json`, small json files that are committed like the
    December logs.
- Step 2, labels: `a5labels.py`.
  - The scene is built once and all four arms are labelled from it (a5data rebuilds it for every arm).
  - It uses `a5fast.pair5_scene` and skips (scene, arm) files that already exist in `~/work/swarmwm/a5/pair5_full`
    or in the December `~/work/swarmwm/a5/pair5`.
  - Files are written atomically (tmp + rename) in the a5data pickle format, plus `impl="a5fast"`.
- Scene seed. coverage2 passes the scene's position in the selected list as its seed (delivery delays, random
  candidates), and that position changes when a resumable run's list changes. Both new scripts therefore use the
  scene number as the seed (`a5fast.stable_seed`). The December row-1 logs and labels keep their own seeds and are
  reused together.
- Inputs: `det_train_full`, `gt_full/gt_tracks_train.npz`, `timebase_trainval_full.json` (restricted per run to
  the to-do scenes) and `tracks_train_full_m0.npz`. The pipeline agent's files are only read.
- Launch: `powershell -NoProfile -ExecutionPolicy Bypass -File runs\swarmwm\scripts\launch_hidden.ps1 "bash
  /mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/scripts/a5_labels_full.sh 300 10"`.
  - Sizes run one after another (300, then 500, then 686). Each start reuses everything already produced.
  - Status goes to `runs/swarmwm/a5/labels_full/status.log`, logs to `runs/swarmwm/a5/logs/labels_full_*`.

## 6. Wall-time projection at ~10 free CPUs

Cost per **new** scene on one CPU, measured as above:
- source logs, 4 arms, fast shortlist, one build: ≈ 230 s;
- labels, 4 arms, one build: ≈ 790 s;
- total ≈ 1,000 s.

For the original path, the cost per scene is ≈ 2,220 s of labels plus source logs with the original shortlist. The
December logs had planner times 3.4× higher, so the source logs are taken as ≈ 400 s, for a total of ≈ 2,600 s.

| size | new scenes (cumulative) | fast path, 10 CPUs | original path, 10 CPUs |
|---|---|---|---|
| 140 | 47 | ≈ 1.3 h | ≈ 3.4 h |
| 300 | 207 | ≈ 5.8 h | ≈ 15 h |
| 500 | 407 | ≈ 11 h | ≈ 29 h |
| 686 | 593 | ≈ 16.5 h | ≈ 43 h |

Each figure is new scenes × cost per scene ÷ 10, cumulative from the 93 December scenes.

Caveats:
- **CPUs available now.** pref6 holds 12 of the 15 CPUs at the moment, and the full-pool GPU/CPU pipeline is still
  running, so "10 free CPUs" is a planning figure. At 3 free CPUs, multiply the times by ≈ 3.3.
- **Memory.** A label worker uses ≈ 0.2–0.3 GB RSS. The WSL VM has 12 GB, and swap was already in use during these
  runs (GPU inference ≈ 4.7 GB per process, pref6 ≈ 8 GB), so start the driver with `procs` matched to free RAM.
- **Unrelated stages.** The full-pool caches (`tracks_train_full_m0.npz`) are a precondition and are not counted.
  The A5 analysis and model refits after labelling are not counted either.

Scope is unchanged: every scene in every size gets the same four source arms and the same candidate set and
features as the December labels.

## Files

- code:
  - `swarmbridge/experiments/swarmwm/w0/a5prof.py` (profiler; `A5_NOPROF=1` for plain wall time)
  - `a5fast.py`, `test_a5fast.py`, `a5subsets.py`, `a5srclog.py`, `a5labels.py`
- scripts:
  - `runs/swarmwm/scripts/a5_prof.sh`, `a5_eq_check.sh`, `a5_labels_smoke.sh`, `a5_srclog_time.sh`,
    `a5_labels_full.sh`
- outputs outside git: `~/work/swarmwm/a5/prof*/` (profiles and pickles), `~/work/swarmwm/a5/eq_all.txt`,
  `~/work/swarmwm/a5/labels_smoke/`

## 7. Training exposure (23/12)

| component | trained on | new-row train scenes (rows 2-5) | row-1 train scenes |
|---|---|---|---|
| detector `lowerbound.pth` (BEVFusion camera, authors' checkpoint) | all 700 official train scenes, all 20 rows | **in-sample** | in-sample |
| decoder `ego_s2/decoder.pt` | mini scenes 0850-0869 (excluded everywhere) | held out | held out |
| OBJ-T `run1/objt_s0.pt`, existence model, validity table (`planning3/validity.json`), receiver Rc0.1 | row-1 train scenes only | held out | in-sample |
| December A5 models (round 1 / round 2) | 93 row-1 train scenes | held out | in-sample for those 93 |
| scaling models (this section) | the subset of each size | held out only when not in the subset (s8) | in-sample from S140 on |

Every closed-loop or offline number on train scenes therefore uses an in-sample detector. Only the official val
split (after the design is locked) holds out the detector as well. The scaling question below is about the A5
scorer's labels, with the detector held fixed.

## 8. Scaling retrain (23/12; written before any scaling model was trained)

Question: does the A5 utility scorer improve with more counterfactual labels, and does it transfer across rows and
towns? Training scenes only. Val and test are not read.

Labels: all 686 x 4 source arms (2,744 PAIR5 files: 372 December + 2,372 new). dU = dTP - dFP at the December
operating score s_op = -4.7192 (from `labels.npz`, fixed for every size so that the label definition does not change
with the pool). The candidate features and the 4 source arms are as in December.

Models (hyper-parameters fixed as in round 2, no per-size tuning): GBDT S, GBDT S+C (HistGradientBoosting,
300 iterations, lr 0.05) and MLP S, MLP S+C (multi-task, round-2 trainer with its internal 15% scene validation
split for early stopping). Thresholds for offline decision metrics are fitted on the training decisions (fit_thr).
Thresholds for the closed loop are rate-matched on the training decisions (as a5policy.thresholds).

### 8a. Offline scaling curve (fixed evaluation set)

- E = S686 \ S500: 186 new-row train scenes, all towns. They are held out from S140, S300 and S500.
- Points:
  - 93: the December round-2 training set;
  - 140, 300, 500: the nested subsets;
  - "686-cv": E split into 5 folds stratified by (town, row) cell (seed 20261223). Fold f is predicted by a model
    trained on S686 \ E_f (about 649 scenes, each containing all of S500).
- Metrics per held-out decision, aggregated over E (a5_analyse definitions): chosen utility per decision at the
  training-fitted threshold, normalised regret (rankable decisions), top-1, within-decision Spearman, utility at
  fixed send fractions 0.1 and 0.3 (utility-rate curve), SEND-vs-SKIP AUC and signed-utility AUC.
- Intervals: scene-cluster bootstrap over the 186 E scenes (1000 resamples; 200 for the AUCs). Contrasts between
  sizes are paired on the same decisions.

### 8b. Transfer across rows and towns (686 pool)

- Leave-one-row-out (5 folds, about 137 held-out scenes each) and leave-one-town-out (4 folds, 39-51 per town
  across rows).
- Reference: random 5-fold scene-grouped CV on all 686 scenes (stratified by cell, seed 20261223). Its training
  sets (about 549 scenes) match the LORO sizes (about 549) and are close to LOTO (about 515).
- Per held-out decision, the LORO / LOTO prediction is compared with the random-CV prediction of the same decision.
  Transfer gap = metric(LORO or LOTO) - metric(random CV), with a paired scene bootstrap, reported per held-out
  row / town and pooled.

### 8c. Closed loop (matched rate)

- Scenes C: the 29 scenes of E that are also in the frozen new-row run (a5/gen_newrows/selection.json: 6 per
  new-row cell). By town: town03 7, town06 9, town07 8, town10 5.
- The runs use that run's timebase and inputs. Scene seeds are positions in its 96-scene list, preserved by a new
  additive coverage2 filter `COV2_SCENE_KEEP`. So greedy-objt, q3u, O-OBJT and the frozen round-1 / round-2 A5
  arms are reused from its dumps with identical channel realisations.
- New arms per size:
  - 140, 300, 500: gbdt_S, gbdt_SC, mlp_SC at 5 rate-matched thresholds each;
  - 686-cv: each C scene uses the fold model in which it was held out (5 runs, one per fold, on that fold's C
    scenes). Arms are renamed by size and threshold index (`s<size>-<rule>-q<i>`) for the matched-rate analysis.
- Analysis: AP, F1, G3/G4 recall at matched precision (O-OBJT on C), at 0.05-0.15 kbit/s, scene bootstrap 1000.
  Contrasts: each size vs 140, 686-cv vs 500, each size vs greedy-objt / q3u / frozen round-2 gbdt_SC.
- Queued after the primary closed loop (stage 2, same arms, declared now): C+ = 32 further E scenes, 8 per town,
  stratified by row, on their own timebase with greedy-objt and q3u run fresh. It adds closed-loop power when
  CPU allows.
- The 35 row-1 OOF scenes used in December are training scenes from S140 on. They are not used here and never pick
  a model. No model selection happens anywhere: every model, size and rule above is reported.

Runner: `runs/swarmwm/scripts/a5_scale.sh` (labels, then fits, then offline analysis, then closed loop, then the
closed-loop report). It is resumable with flags in `runs/swarmwm/a5/scale/flags`, a status log, exit codes and
completeness checks, and waits for free memory. Code: `swarmbridge/experiments/swarmwm/w0/a5scale.py`.

### 8d. Status 23/12 21:15 (preliminary, not the final analysis)

- Label cache: 2,744 / 2,744 files, 1,647,468 candidates, 686 scenes. The `fit` stage is running (92 jobs).
- Implementation checks:
  - the COV2_SCENE_KEEP run of the frozen round-2 gbdt_SC on scene_0058 is bit-identical to the new-row dump;
  - the offline and closed-loop report code was exercised on the real cache and dumps with synthetic predictions;
  - tests: 5 passed.
- Early GBDT look on E (186 scenes; scene bootstrap 100, AUC 20; the final run uses 1000 / 200). Chosen utility per
  decision, dU = dTP - dFP:

| model | S140 | S300 | S500 | 686-cv | S300 - S140 | S500 - S300 | 686cv - S500 |
|---|---|---|---|---|---|---|---|
| gbdt S | 0.082 | 0.154 | 0.173 | 0.176 | +0.073 [+0.057, +0.085] | +0.019 [+0.006, +0.034] | +0.002 [-0.007, +0.013] |
| gbdt S+C | 0.226 | 0.298 | 0.303 | 0.307 | +0.072 [+0.055, +0.086] | +0.005 [-0.004, +0.015] | +0.004 [-0.005, +0.014] |

  - Normalised regret falls by 0.010-0.015 from S140 to S300/S500 and is flat after that.
  - SEND-vs-SKIP AUC does not rise (S+C 0.706 -> 0.694).
  - Caveat: S140 is row 1 only and E is rows 2-5, so the S140 -> S300 step mixes more labels with the first
    new-row training scenes. The LORO / LOTO analysis (8b) separates the two.
