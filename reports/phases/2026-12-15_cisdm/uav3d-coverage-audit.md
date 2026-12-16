# UAV3D coverage and representativeness audit (16/12)

Parallel workstream requested by the 16/12 external review. It does not stop A5, Component V, PRef or the external
benchmark, and it adds no gate. Code: `swarmbridge/experiments/swarmwm/uav3d_audit.py` (inventory + per-scene
descriptors, cached detections and GT only, no image read). Output: `runs/swarmwm/data_audit/uav3d_coverage.json`.
Scene-usage table: [uav3d-scene-usage.md](uav3d-scene-usage.md) (file:line evidence per row). Generalisation runs:
`runs/swarmwm/scripts/a5_gen.sh` (queued).

## 1. Local data: what exists

| Item | Value |
|---|---|
| Downloaded | v1.0 metadata + **one row per town** (town03/06/07/10 row1), RGB only (segmentation skipped). **75 GB** in WSL. The "~350 GB full dataset" figure in the 07/12 README was an extrapolation from v1.0-mini; it was never downloaded. The review's "full ~300-350 GB downloaded" is not correct. |
| Scenes | 200 = **140 train / 30 val / 30 test** (official split; per row 35 train, 6-9 val, 6-9 test) |
| Frames (samples) | 2,800 / 600 / 600 (20 per scene, irregular ~0.5 s step) |
| Images | 100,000 files = 4 rows x 5 UAVs x 5 cameras (FRONT/BACK/LEFT/RIGHT/BOTTOM) x 1,000 |
| Metadata | v1.0-trainval and v1.0-test JSONs (identical file sizes, sample_annotation 3.3 GB); infos pkl for train/val/test; `samples/` is empty (UAV3D puts frames in `sweeps/`) |
| Detector caches | `det_train`: 7 chunks x 20 scenes = **all 140 train scenes**, 2,800 frames, per UAV raw decoder (`agent{j}`), fine-tuned single-UAV decoder (`agentft{j}`, used by the harness) and collaborative output (`official`). `det_val`: 30 val scenes. **No `det_test`.** |
| GT tracks | `gt_tracks_train.npz` (140 scenes, 464k rows), `gt_tracks_val.npz` (30 scenes). **No test GT tracks.** |
| Excluded | v1.0-mini scenes 0850-0869 (development / decoder fine-tuning) lie in town10_row3, not downloaded. |

The detector checkpoint was trained on the official train split, so train-scene detections are cleaner than val/test
detections (train-deployment shift; s0-revision-r1).

**Full dataset (verified 16/12 from the repo, the paper and the local `splits.py`; details and open points in
[uav3d-full-inventory.md](uav3d-full-inventory.md)):**
- 1,000 scenes = 4 towns x 5 rows x 50 scenes; official split 700 / 150 / 150, interleaved by scene index (val = index
  mod 20 in {1, 3, 5}, test = mod 20 in {11, 13, 15}).
- We hold 4 of 20 rows = 20% of the scenes. The 16 missing rows are about 270 GB RGB-only (full RGB about 340 GB; the
  paper's ~400 GB likely includes segmentation).
- Download: Google Drive folders (and a Baidu mirror), no Hugging Face mirror. No dataset licence file and no access
  form; the only legal text is an ARL federal-purpose rights clause and a citation request. The earlier repo note that
  the download "requires accepting terms" is not supported by anything found. The use stays research-only, with no
  images or per-image artifacts in git.
- Local free space: 771 GB (WSL), so all remaining rows fit.

## 2. Which scenes each experiment used

The full table (27 rows) is in [uav3d-scene-usage.md](uav3d-scene-usage.md). Summary:

| Scenes | Used by | Role |
|---|---|---|
| 12 design scenes (train, stride 12 offset 0: 0000 0018 0036 0252 0269 0287 0504 0520 0538 0756 0772 0789; 3 per town) | planner v2, planner v3 (incl. objective choice), A5 closed loop rounds 1-2, O-closed oracle, matched-rate | design **and** reporting |
| 35 fit scenes (offsets 3, 6, 9) | validity / variance-growth model (validity.json), receiver tuning (offset 6, chose Rc0.1) | calibration |
| 93 A5 scenes (offsets 1, 2, 4, 5, 7, 8, 10, 11) | A5 behaviour logs, PAIR5 labels, models, thresholds, offline CV | training |
| 70 train scenes (stride 2, contains the 12 design scenes) | learned Q/C logs and heads, existence model exist_lr.json (used by planner v2/v3) | training |
| all 140 train | OBJ-T `objt_s0.pt` (used by every planner and A5 run), track datasets | training |
| 30 val | W0-lite/H-A3, W0 round 2 + uncertainty, W0-X, coverage v1/v2, ISWM-lite grids, learned Q/C closed loops (r0 -> 1b/1c redesign after seeing r0), W1/G-W2 tracking | evaluation, and several **design iterations** |
| 30 test | no model, detection or GT-track use; **annotation statistics only** (`data_audit/windows.json`: track lengths / window counts of the 30 test scenes) | none |
| PRef / C0 / C1 | synthetic, no UAV3D scenes | - |

Consequences that the earlier reports did not state together:
- The 12 design scenes are **in-sample for OBJ-T** (all 140 train) and **for the existence model** (stride-2 set). Only
  the qc1c chain used out-of-fold OBJ-T. So "out-of-fold" below means out-of-fold for the A5 scorer only.
- Val is **not clean**: it served as evaluation and, for coverage/ISWM/Q-C, as a development set (arm sets and the
  1b/1c feature set were designed after val results). Planner v3 and A5 never touched val, but their mechanisms were
  chosen after those val studies. A later val evaluation of planner v3 / A5 is a first evaluation of these policies,
  not an untouched split.
- Test is untouched for models/detections, but not for annotation counts (windows.json). Strict statement: "test
  scenes have never been passed to the detector, a tracker, a model or a policy".

## 3. Are the 12 design scenes representative of the 140 train scenes?

Per-scene descriptors (cached `agentft` detections at score >= 0.3, GT match <= 2 m, the harness setting). G-groups
are computed without the tracker: G1 detected by the receiver now, G3' seen by it before only, G4 seen by another UAV up
to f but never by the receiver, G5 never seen. G4 is the object mass a message can add.

| Descriptor | design (12) mean ± sd | other 128 mean ± sd | std. diff | Mann-Whitney p |
|---|---|---|---|---|
| GT objects per frame | 165.0 ± 35.5 | 165.0 ± 34.8 | 0.00 | 0.94 |
| median object speed (m/s) | 4.63 ± 0.22 | 4.63 ± 0.21 | 0.01 | 0.94 |
| moving share (> 0.5 m/s) | 0.836 | 0.835 | 0.01 | 1.00 |
| per-UAV detection recall | 0.226 ± 0.113 | 0.226 ± 0.110 | 0.00 | 0.99 |
| object-frames seen by >= 2 UAVs | 0.261 | 0.261 | 0.00 | 0.92 |
| union recall (any UAV) | 0.283 | 0.286 | -0.02 | 0.88 |
| false detections per UAV-frame | 13.4 ± 14.7 | 15.8 ± 20.1 | -0.12 | 0.93 |
| G4 share (complementary) | 0.033 ± 0.028 | 0.033 ± 0.029 | 0.00 | 0.85 |
| objects never seen by receiver but by another UAV | 0.034 | 0.035 | -0.02 | 0.91 |

Towns: design 3/3/3/3; the 140 are 35/35/35/35. The design scenes' G4 values lie at the 7th-96th percentiles of the
other 128, and union recall at the 7th-92nd.

**On these descriptors the design set matches the train population.** The variation is between towns, not
between the design set and the rest:

| Town (35 train scenes each) | objects/frame | per-UAV recall | >= 2 UAVs | union recall | false det./UAV-frame | G4 share |
|---|---|---|---|---|---|---|
| town03 | 196 | 0.224 | 0.251 | 0.268 | 8.6 | 0.033 |
| town06 | 199 | **0.070** | 0.077 | 0.080 | 1.3 | **0.004** |
| town07 | 115 | 0.273 | 0.301 | 0.314 | 6.6 | 0.022 |
| town10 | 150 | 0.336 | 0.416 | 0.480 | **46.0** | **0.073** |

The G4 mass a message can add is about 0.4% of object-frames in town06 and 7.3% in town10, an 18x range. Two
consequences:
- The small average communication gains on the design set (round 1: own view AP 0.2428, q3u 0.2442, greedy 0.2460, gbdt S+C 0.2469, O-closed oracle 0.2487) are
  averages over towns with very different addressable mass. They are not a dataset-wide ceiling, and they have to be
  reported per town (in progress, section 4).
- About 71% of GT object-frames are detected by no UAV (vis0). Most of the GT is outside every camera, so AP ceilings
  from communication are low on this dataset under any policy; this is a property of the scenes and the single-UAV
  detector, not of a policy.

These descriptors do not measure the AP gain itself. Whether the closed-loop contrasts carry over is measured
in section 4.

## 4. Generalisation of the frozen policies (queued, `a5_gen.sh`)

Nothing is refit: A5 round-1 models and thresholds, tie-safe thresholds, validity.json, receiver Rc0.1 and OBJ-T are
reused as they are. The run starts when the A5 post pipeline (round 2) finishes, because of WSL memory (~0.7 GB per
process).

| Stage | Scenes | Arms | Status for the A5 scorer |
|---|---|---|---|
| G1 | 12 design | tie-safe classical (r_only, age_only, cov_only, analytic_lifetime) x 5 rates | design set |
| G2 | **35 scenes, offsets 3/6/9** | own view, q3u x5, q3uc x4, greedy x4, gbdt S+C x5, mlp S+C x5, mlp S x5, tie-safe classical x20 (49 arms) | **out of fold** (but in-sample for OBJ-T; the validity model was fit on these scenes) |
| G3 | 93 A5 scenes | own view, q3u, q3uc, greedy, gbdt S+C, mlp S+C, mlp S (29 arms) | **in sample** |
| G4 | 35 out-of-fold | O-closed oracle, lambda 0 and 4 | diagnostic |

Analysis plan, fixed before the results:
- Matched-rate contrasts with scene bootstrap as on the design set: gbdt S+C vs greedy, q3u, q3uc and mlp S+C; mlp S+C vs
  greedy; mlp S vs greedy; greedy vs q3u; each tie-safe rule vs q3u; oracle vs gbdt S+C.
- Report separately for in-sample (93), out-of-fold (35) and design (12). Also report per town, and against the
  per-scene G4 share from section 3.
- Own view vs best causal at matched rate, per scene and per town: does the communication gain scale with G4?
- Multistep: q3u (roll/greedy-H3 family) vs greedy on the 35 + 93 scenes. Does "roll = greedy" hold beyond the design
  set?

Estimated time: G1 about 20 min, G2 about 5-6 h, G3 about 5-6 h, G4 about 5 h (11 processes).

**First results (16/12, 35 out-of-fold scenes, see results-2026-12-16.md s3.2):** every design-set sign carries
over with narrower CIs (gbdt S+C - greedy +0.0011 to +0.0023, CI > 0 at all rates). The communication gain per scene
correlates with the G4 share (Spearman 0.85). Town06: +0.0007 AP; towns 03/07: +0.0035 to +0.0037.

## 5. Roadmap: full val (30) and test (30)

1. **Val (30 scenes), after the A5 / planner-v3 design is locked.** All inputs exist: `det_val`, `gt_tracks_val`,
   timebase. Run the locked arm set once with matched rates, per town. Label it "first evaluation of these policies on
   val; val has been used before for development of OBJ-T, the coverage and ISWM arms, and the Q/C heads".
2. **Test (30 scenes), once only, after the val result is written down.** Needs:
   - (a) the detector cache via the GPU lock (`infer_v1.py`, like `gpu_infer_val.sh`; about 600 frames, a single
     GPU pass);
   - (b) GT tracks for test (the same extraction as `gt_tracks_val`);
   - (c) the timebase for test.

   None of these have been made yet. Preparing (a)-(c) does not look at results, so it can be done before the lock. The
   evaluation run itself waits for the lock.
3. **More data** (optional): each extra row is about 18 GB and roughly 7-8 val/test scenes. Download only if the val
   CIs are too wide, and only after the terms check.

## 6. Corrections to statements in the review

- "Full dataset 300-350 GB downloaded": no. 75 GB, one row per town, 200 scenes, RGB only.
- "A5 uses 93 train + 35 receiver dev + 12 design": correct (the 35 are the validity/receiver fit scenes).
- "OBJ-T evaluated on 30 val": correct (W0-lite), and OBJ-T was **trained on all 140 train scenes**, so every train-scene
  closed loop uses it in sample.
- "Test untouched": true for models, detections and tracks; test annotation counts are in windows.json.
