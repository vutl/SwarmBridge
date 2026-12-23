# UAV3D 20-row pipeline: inventory, caches, row shift, exposure (21/12)

Workstream (3) of [workplan-2026-12-16.md](workplan-2026-12-16.md), with the amendment in
[workplan-2026-12-21.md](workplan-2026-12-21.md) §1 and §4. The goal is to extend the per-scene caches from the 4
local row-1 rows (200 scenes) to all 20 rows, without touching the official test split.

Status at writing: the manifest and GT tracks are done. The detector caches are running, and with them the W0 tracks,
the full audit, the shift analysis and the frozen-A5 run on the new rows (these steps wait for the detector job).
Sections marked PENDING are filled in when their step finishes.

## 1. Inventory (done)

All 20 rows are on disk since 21/12 (`~/data/uav3d/v1.0/sweeps/townXX_rowY`, 25 camera folders × 1,000 png each).

The full manifest is `runs/swarmwm/uav3d_v1_manifest_full.json`, built by `data/uav3d_manifest_full.py`. The
200-scene manifest is unchanged.

**Row → scene map** (from `sample_data.json` file paths; every scene maps to exactly one row):
- each row holds 50 consecutive scenes;
- towns are ordered 03, 06, 07, 10 (town03 rows 1-5 = scenes 0000-0249, town06 = 0250-0499, town07 = 0500-0749,
  town10 = 0750-0999);
- row k of a town = the k-th block of 50.

**Split.** The split follows the official `splits.py` index rule:
- val if i mod 20 ∈ {1, 3, 5};
- test if i mod 20 ∈ {11, 13, 15};
- train otherwise.

`v1.0-test/*.json` is a byte copy of `v1.0-trainval/*.json` (scene.json and sample.json compared with `cmp`), so the
folder does not give the split. A first version of the builder used the folder and labelled every scene as test. It
was caught when the detector job found 0 new train scenes. Fixed in c80066aa, which also adds a check for the official
700/150/150 counts.

| | train | val | test | total |
|---|---|---|---|---|
| official (1,000 scenes) | 700 | 150 | 150 | 1,000 |
| after excluding the mini scenes 0850-0869 (town10_row3; used for decoder fine-tuning) | 686 | 147 | 147 | 980 |
| row 1 (old 200-scene manifest) | 140 | 30 | 30 | 200 |
| **new (rows 2-5)** | **546** | **117** | (117, untouched) | 780 |

Checks:
- all 200 old scenes agree on row and split with the old manifest;
- every train and val sample has 25 image files on disk (0 missing);
- every scene has 20 samples;
- per row: 35/7-8/7-8 (town10_row3: 21/3/6 after the mini exclusion).

Test scenes are listed in the manifest only. Their images are never read, and no detection or GT extraction is run on
them.

## 2. Caches

| Cache | Namespace | Scenes | Status |
|---|---|---|---|
| GT tracks | `~/work/swarmwm/gt_full/gt_tracks_{train,val}.npz` | 686 train (2,279,897 object-frames), 147 val (487,338) | done 21/12 03:03 |
| timebase | `runs/swarmwm/data_audit/timebase_trainval_full.json` | 833 train+val | done 21/12 (identical to the old timebase on the 170 common scenes) |
| detector | `~/work/swarmwm/det_{train,val}_full/` | 686 train (7 old chunks linked + 28 new), 147 val (1 old + 6 new) | running |
| W0 tracks | `~/work/swarmwm/w0/tracks_{train,val}_full_m0.npz` | all train / val | waits for detector |
| audit | `runs/swarmwm/data_audit/uav3d_coverage_full.json` | 686 train | waits for W0 tracks |

The GT tracks are the same extraction as `gt_dynamics.sh` (`data/uav3d_gt_dynamics.py`).

**Detector.** `gpu_infer_full.sh` runs through the GPU lock with the same `infer_v1.py` command, config (lowerbound),
checkpoint and decoder as the 140/30-scene caches. Old chunks are symlinked, not recomputed. New scenes are run in
chunks of 20 (`chunk_n*`, each with `scenes.txt` and `RUN_DONE`).

**Memory pressure.** The first launch lost new chunks 0 and 1 to the OOM killer: a DataLoader worker was killed, then
the whole process (exit 137). WSL RAM was full (about 0.1-0.2 GB available of 12 GB, swap 14.6/16 GB), held mostly by
the concurrent pref6 mini stage (6 processes of about 1.3-1.7 GB), the a5prof profiler (3 processes) and the rxbelief
feature job. While it ran, speed was about 7.6 s per step, about 50 min per chunk (about 20 min before).

The job was stopped before it could write a false FULL_ALL_DONE. `gpu_infer_full.sh` rev2:
- waits before each chunk until MemAvailable ≥ 3.5 GB;
- uses 1 loader worker (`INFER_WORKERS=1` in infer_v1.py; the default stays 2, and detections do not depend on it);
- retries failed chunks for up to 4 passes;
- writes FULL_ALL_DONE only when every chunk has RUN_DONE, and FULL_INCOMPLETE otherwise.

The CPU chain waits for FULL_ALL_DONE, so it cannot build tracks from a partial cache. Timing now depends on when the
other jobs release memory: 34 chunks × about 20-50 min means about 12-30 h once memory is free.

## 3. Row shift: rows 2-5 vs row 1 (train scenes)

### 3a. GT-only descriptors (density, motion)

Computed by `data/uav3d_gt_shift.py`. It uses `uav3d_audit.scene_stats` with empty detections, so the code and the
'bad id' rule (> 30 m/s jump) are the same as the audit. The comparison is `uav3d_shift.py` on the GT keys, over 686
train scenes: 140 in row 1 and 546 in rows 2-5.

Outputs: `runs/swarmwm/data_audit/uav3d_gt_perscene_full.json`, `uav3d_gt_shift_full.json`.

**Timebase check.** The full timebase reproduces the old 170-scene timebase exactly (max difference 0.0 s). Frame
intervals keep the same irregular 0.1-1.85 s pattern; the median scene lasts 9.25 s in train and 8.65 s in val.

**Pooled comparison.** "sd" is the row-1 sd.

| descriptor | row 1 | rows 2-5 | std. diff | MW p |
|---|---|---|---|---|
| GT objects per frame | 165.0 ± 34.7 | 164.6 ± 34.7 | -0.01 | 0.11 |
| distinct objects | 166.8 | 166.4 | -0.01 | 0.12 |
| speed median (m/s) | 4.63 ± 0.21 | 4.59 ± 0.28 | -0.19 | 0.67 |
| speed p90 (m/s) | 5.91 | 5.72 | -0.12 | 0.35 |
| moving share | 0.835 | 0.832 | -0.04 | 0.76 |
| scene duration (s) | 9.5 ± 4.3 | 8.6 ± 3.5 | -0.22 | 0.003 |
| ids with > 30 m/s jumps ('bad') | 0.91 | 1.69 | +0.47 | 1e-5 |

**Town × row means.** Town dominates density; rows add almost nothing.

| town | objects / frame, rows 1..5 | speed median, rows 1..5 | duration (s), rows 1..5 |
|---|---|---|---|
| town03 | 195.8 196.0 195.5 196.4 195.2 | 4.62 4.65 4.64 4.64 4.67 | 7.3 7.3 7.6 8.2 **4.6** |
| town06 | 198.7 198.6 196.1 194.3 197.2 | 4.93 4.91 4.90 4.88 4.91 | **14.0** 11.7 11.0 9.9 11.7 |
| town07 | 115.3 115.2 114.3 114.8 114.8 | 4.48 4.51 4.42 4.43 4.37 | 13.0 12.5 11.6 11.8 12.3 |
| town10 | 150.1 149.5 150.3 149.7 149.6 | 4.49 4.51 4.50 4.35 **4.12** | 3.9 3.8 3.9 3.8 3.8 |

Reading:
- **The GT workload is set by the town, not the row.** Objects per frame differ by under 2% across rows within a town,
  against 115-199 across towns. The traffic population is essentially the same in every row of a town.
- The within-town standardised differences look large (e.g. town06 density -0.93 sd), but only because within-town
  row-1 sds are tiny. In absolute terms they are a few objects per frame.
- What does vary by row:
  - **scene duration:** town03_row5 is 4.6 s against 7.3 s in row 1; town06_row1 is 14.0 s against 9.9-11.7 s;
  - **town10_row5 motion:** median speed 4.12 against 4.49 m/s; town10's moving share has std diff -1.12;
  - **'bad' id count:** town06 rows 3-4 have 3.9 and 5.7, against 1.3 in row 1.
- Row 1 is therefore representative of the GT population (density, speed) of each town. Whether it is representative
  of what the detectors see (recall, FP, G4 share) depends on the UAV formation per row, which only the detection
  descriptors (3b) can show.

### 3b. Detection descriptors (recall, visibility, FP, G groups incl. G4)

PENDING (full audit after the detector caches; `data/uav3d_shift.py`).

## 4. Training exposure of each component

This table separates **scorer-only** held-out from **full-pipeline** held-out. "TR" means the official train split.

| Component | Trained / tuned on | New train rows (2-5) | New val rows (2-5) |
|---|---|---|---|
| Detector `lowerbound.pth` (BEVFusion camera, authors' checkpoint) | official train (`nuscenes_infos_train.pkl`, all 700 train scenes of all 20 rows; s0-revision-r1.md:187) | **in-sample** | held out |
| Decoder `ego_s2/decoder.pt` | mini scenes 0850-0869 (excluded everywhere) | held out | held out |
| OBJ-T `run1/objt_s0.pt` | all 140 row-1 train scenes (tracks_train_m0) | held out | held out |
| Existence model `exist_lr.json` | 70 row-1 train scenes (stride 2) | held out | held out |
| Validity / variance growth `validity.json`, receiver Rc0.1 | 35 row-1 fit scenes (stride 12, offsets 3/6/9) | held out | held out |
| A5 scorer, round 1 (`models_round1`, thresholds_round1) | 93 row-1 A5 scenes (offsets 1, 2, 4, 5, 7, 8, 10, 11) | held out | held out |
| A5 scorer, round 2 (`models_round2`) | same 93 scenes + aggregation round on them | held out | held out |
| Planner v3 design (objective, λ grid, Osn7) | 12 row-1 design scenes | held out | held out |

Sources: [uav3d-coverage-audit.md](uav3d-coverage-audit.md) §2 and [uav3d-scene-usage.md](uav3d-scene-usage.md).

What this means for the frozen-A5 run on new **train** rows:
- Every learned SwarmWM component (OBJ-T, existence, validity, A5) is held out at the row level, and also at the
  town-row level.
- The detector is not held out. Train-scene detections are cleaner than val/test, the same train/deployment shift
  already noted for row 1.

A **full-pipeline** row-held-out test therefore needs the new **val** rows (detector held out). By the workplan that
waits until the design is locked, or until a detector is retrained without the held-out rows (not planned).

Towns are not held out by any row-level split: all 4 towns appear in row 1. Town-level hold-out needs retraining
OBJ-T, validity and A5 on 3 towns (ladder step 3).

## 5. Frozen row-1 A5 on the new train rows (done 23/12)

Script: `runs/swarmwm/scripts/a5_gen_newrows.sh 6`. It starts automatically after `audit.done`.

**Scenes.** 6 per new town-row cell (16 cells, evenly spaced in sorted order), 96 scenes in total. They are selected
by a subset timebase file (`data_audit/timebase_newrows_sel.json`); planning3 and coverage2 are not edited.

**Arms.**
- the same 10 baselines as the row-1 generalisation runs: O-OBJT, q3u T0/9.21/25/50/100, greedy L0/3e-5/1e-4/3e-4,
  all with Rc0.1 and Osn7;
- round-1 gbdt_SC / mlp_SC / mlp_S at the 5 round-1 thresholds;
- round-2 arms from `post/arms_round2.txt`.

Nothing is refit.

**Matched-rate analysis.** plan2_analyse at rates 0.05-0.15 with 1,000 bootstrap draws, for the same contrasts as
a5_gen*.sh.

**newrows_analyse.py** reports per row (2/3/4/5) and per town:
- AP at rates 0.05/0.10/0.15 for each family;
- A5 minus greedy and A5 minus q3u, with a 200-draw scene bootstrap.

Outputs: `runs/swarmwm/a5/gen_newrows_r{1,2}.json`, `gen_matched_newrows_r{1,2}.json`, `newrows_analysis.json`.

**Results (done 23/12 00:28; scene bootstrap 200, 96 scenes).** All A5 arms here are S+C scorers. They read the
receiver's true context (privileged C), so this tests the transfer of the frozen row-1 utility scorer, not of a
sender-local rule. The baselines greedy-objt and q3u are centralised and fuse r's own observations (workplan
amendment 23/12).

| contrast (AP) | 0.05 kbit/s | 0.10 kbit/s | 0.15 kbit/s |
|---|---|---|---|
| r1 gbdt S+C - greedy-objt | +0.0012 [+0.0008, +0.0014] | +0.0009 [+0.0005, +0.0012] | +0.0006 [+0.0003, +0.0010] |
| r2 gbdt S+C - greedy-objt | +0.0013 [+0.0009, +0.0016] | +0.0011 [+0.0007, +0.0014] | +0.0007 [+0.0003, +0.0012] |
| r2 mlp S+C - greedy-objt | +0.0014 [+0.0010, +0.0017] | +0.0012 [+0.0007, +0.0016] | +0.0008 [+0.0004, +0.0013] |
| r1 gbdt S+C - q3u | +0.0013 [+0.0010, +0.0016] | +0.0019 [+0.0015, +0.0022] | +0.0022 [+0.0017, +0.0026] |
| r2 gbdt - r1 gbdt (S+C) | +0.0001 [-0.0001, +0.0003] | +0.0002 [-0.0000, +0.0004] | +0.0001 [-0.0001, +0.0003] |
| greedy-objt - own view | +0.0006 | +0.0012 | +0.0016 |

- The frozen row-1 scorer keeps a positive margin over greedy on rows 2-5 at every rate. The margin is smaller than
  on the row-1 OOF scenes (gbdt S+C - greedy +0.0017 at 0.10 on row 1, +0.0009 here).
- By town at 0.10 (r2 gbdt S+C - greedy): town03 +0.0009 [+0.0005, +0.0014], town06 +0.0007 [+0.0003, +0.0010],
  town07 +0.0002 [-0.0005, +0.0009]. town10 has no value at 0.10 (a family's rate range does not cover it).
- Own-view AP differs strongly by town (town06 0.12, town03 0.21, town07 0.32, town10 0.38), as in the GT shift
  (section 3).
- The new-row train scenes are in-sample for the detector (section 4), so this is not a full-pipeline held-out test.
  That test needs the new val rows after the design is locked.

## 6. G4 dependence (cluster-aware), planned analysis

In newrows_analyse.py, the per-scene gain over own view is the AP of an arm minus the own-view AP (O-OBJT). The arms
are greedy L0 and the middle-threshold arm of each A5 family. Each gain is regressed on standardised:
- G4 share;
- detector recall (mean per UAV);
- near FP per UAV-frame (nearest GT ≤ 4 m);
- far FP per UAV-frame (> 4 m, as a5_analyse.py);
- town fixed effects.

Inference:
- wild cluster bootstrap over the 16 town-row cells (Rademacher, 999 draws);
- the pooled slope with a town-cluster bootstrap (4 clusters: reported, but too few for reliable intervals);
- within-town Spearman correlations.

The row-1 Spearman of 0.85 is an association. With 4 towns, the town-row cells are not independent environments, so
the within-town slopes are the main evidence.

**Results (23/12).** Slope per SD of the per-scene gain over own view, town fixed effects, wild cluster bootstrap
over 16 town-row cells:

| gain | G4 share | detector recall / UAV | near FP | far FP | within-town Spearman (G4) |
|---|---|---|---|---|---|
| greedy L0 | +0.0005 [-0.0010, +0.0021] | +0.0011 [+0.0004, +0.0019] | -0.0005 [-0.0022, +0.0011] | +0.0008 [-0.0018, +0.0035] | 0.34-0.66 |
| r1 gbdt S+C (mid threshold) | +0.0001 [-0.0015, +0.0017] | +0.0010 [+0.0001, +0.0018] | +0.0006 [-0.0014, +0.0028] | +0.0014 [-0.0011, +0.0039] | 0.39-0.60 |
| r2 gbdt S+C (mid threshold) | +0.0009 [-0.0005, +0.0023] | +0.0008 [+0.0002, +0.0015] | +0.0014 [-0.0010, +0.0038] | +0.0001 [-0.0018, +0.0021] | 0.38-0.53 |

- Unadjusted, the gain correlates with G4 share (Spearman 0.44-0.49 over 96 scenes; within town 0.34-0.66).
- With detector-quality controls and town fixed effects, the G4 slope interval includes 0 for every arm. The
  detector recall per UAV keeps a positive slope (CIs exclude 0). The pooled town-cluster bootstrap with 4 clusters
  gives the same picture (G4 slope intervals include 0) but is reported only for completeness.
- The row-1 Spearman of 0.85 is therefore not supported as a G4 effect once detector quality and town are
  controlled. The gain tracks how much each UAV detects, and G4 share is correlated with that.
