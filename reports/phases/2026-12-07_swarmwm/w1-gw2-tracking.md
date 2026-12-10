# G-W2 — downstream tracking with a learned motion predictor (UAV3D val, per UAV)

Date 08/12. Val split only (30 official val scenes x 5 UAVs). The test split is untouched (only `v1.0-trainval` is
loaded). Code: `swarmbridge/experiments/swarmwm/w1/`. Scripts: `runs/swarmwm/scripts/w1_*.sh`. Results (JSON only):
`runs/swarmwm/w1/`. Logs: `runs/swarmwm/logs/w1_*.log` and `~/work/swarmwm/w1/*.log` (WSL).

**Question.** W0-lite showed that the learned predictors (GRU, OBJ-T) forecast object positions much better than
the Kalman filter (OBJ-T 5 s error 5.60 m vs KF 8.84 m). Does this help a real tracker, scored with the official
UAV3D tracking metric (AMOTA)?

**Short answer.**
- **Learned association (OBJ-T prediction as the gate centre) helps clearly on identity.** ID switches drop by
  about 20-23% (−1,000 of ~4,500 over all tracks), at every max_miss, with CIs far from 0. FRAG and FP also drop.
- **AMOTA gains are small.** About +0.005 to +0.008 at matched max_miss 2 (CIs exclude 0). That is less than one
  AMOTA quantisation step (~0.017, see 4.3).
- **Learned coasting (GRU / OBJ-T output while a detection is missed) is a very small effect.** About +0.001 to
  +0.003 AMOTA. Coasting boxes are rare and mostly false positives in every arm, so their better position matters little.
- **G-W2 verdict: weak PASS on identity, not on AMOTA.** Consistent and significant, but small. Every arm costs
  2-3x the Kalman tracker's CPU time per frame.
- **The classical baseline W1-0 is not a learned-model result.** Its large margin over the PubTracker pattern (official,
  all 5 UAVs: AMOTA +0.055 to +0.077, IDS about 300 vs 1,300-1,500 per UAV; section 2a) belongs to the classical
  tracker. Learned-predictor effects are only the differences against W1-0 at matched max_miss, scoring and
  detections (section 4.7).

## 1. Setup

**Detections.** Fine-tuned per-UAV decoders `agentft{j}` (the W0 detections), score ≥ 0.3, global frame. Same input
for every arm.

**Tracker** (`w1/tracker.py`). This is exactly the W0 tracker (`w0/tracks.py run_tracker`):
- constant-velocity Kalman filter on the reconstructed time axis, q 1.5, r 0.8;
- Hungarian association on the Mahalanobis distance, χ² 99% gate, capped at 6 m;
- birth from every unmatched detection; deletion after `max_miss` consecutive misses.

A test checks that W1-0 reproduces `run_tracker` exactly (same tracks, same KF states, 3 val scenes).

**Output box.**
- Position: KF position after update. For a coasting frame, the coasting prediction.
- z, size, rotation, score: from the track's last detection. Coasting boxes keep the last detection score.
- Velocity: KF velocity (the evaluator does not score velocity).
- Tracking name: 'car'.

**Learned predictor use.**
- The learned predictor runs from the track's last detected state, the "anchor". The features are the W0 features:
  6-frame history, KF state and covariance, age/miss, and 8 neighbours. The horizon is the time since the last
  detection.
- The models are the W0 models `run1/{gru,objt}_s0.pt`. Input normalisation is the W0 train statistics.
- Tracks whose last detection came with fewer than 2 hits fall back to the KF. The models were trained only on
  anchors with ≥ 2 hits.
- **No double counting.** The learned prediction never enters the Kalman update. It is used only as (a) the coasting
  output position or (b) the association gate centre / cost.

**Arms.**

| Arm | Association | Coasting output | Output |
|---|---|---|---|
| W1-0d | KF | none (detected boxes only; the evaluator interpolates gaps itself, non-causally) | det |
| **W1-0** | KF | KF prediction | full (every live confirmed track, every frame) |
| W1-1 | KF | GRU prediction | full |
| W1-2 | KF | OBJ-T prediction | full |
| W1-3 | OBJ-T mean, KF predicted covariance in the gate | KF | full |
| W1-3L | OBJ-T mean, OBJ-T Laplace scale in the gate (S = diag(2b²) + r²I) | KF | full |
| W1-4 | as W1-3L, scale × c with c = 1.128 calibrated on TRAIN anchors (90% coverage at Δ ≤ 1.5 s; c = 1 covers 85.7%) | KF | full |
| W1-5 | as W1-3 | OBJ-T | full |

W1-0 is the baseline for every difference.
- "Full" output covers confirmed tracks only (hits ≥ 2).
- W1-0d is the PubTracker convention (detected boxes only).

**max_miss.** Tuned per arm on TRAIN scenes only:
- 35 train scenes (every 4th train scene) x 5 UAVs, grid 1/2/3/4/6/8;
- criterion: pooled AMOTA, fast evaluator (section 2).

Train detections are optimistic: the detector was trained on those scenes.

| Arm | mm 1 | mm 2 | mm 3 | mm 4 | mm 6 | mm 8 | chosen |
|---|---|---|---|---|---|---|---|
| W1-0d | 0.736 | 0.750 | 0.747 | 0.743 | 0.735 | 0.727 | 2 |
| W1-0 | 0.747 | 0.737 | 0.726 | 0.722 | 0.694 | 0.673 | 1 |
| W1-1 | 0.748 | 0.739 | 0.740 | 0.726 | 0.699 | 0.679 | 1 |
| W1-2 | 0.748 | 0.740 | 0.742 | 0.728 | 0.703 | 0.682 | 1 |
| W1-3 | 0.750 | 0.754 | 0.743 | 0.731 | 0.707 | 0.689 | 2 |
| W1-3L | 0.749 | 0.740 | 0.742 | 0.730 | 0.707 | 0.685 | 1 |
| W1-4 | 0.749 | 0.740 | 0.743 | 0.731 | 0.707 | 0.686 | 1 |
| W1-5 | 0.751 | 0.757 | 0.746 | 0.735 | 0.711 | 0.693 | 2 |

- Long coasting (max_miss ≥ 3) hurts every full-output arm. Most coasting boxes are false positives (see 4.4).
- Learned coasting makes long max_miss hurt a little less.
- On val, every arm is also run at fixed max_miss 1, 2 and 6. These values were pre-set and not chosen on val.

## 2. Evaluator and its validation

**Official evaluator.** The UAV3D TrackingEval (`projects/evaluate.py`, UAV3D-modified loaders, tracking_nips_2019).
Its main settings:
- class car, centre distance < 2 m;
- GT within ±102.4 m of the UAV0 bottom camera, ego distance < 150 m;
- 40 recall thresholds;
- prediction gaps filled by the devkit's own interpolation.

`w1/official.py` runs it in the legacy env from `~/work/uav3d_track`. The split lists are overridden in memory
(val = the 30 val scenes). Nothing on disk is modified, and `uav3d_comm/` is untouched.

**Trimmed DB.**
- The full trainval DB needs 7.5 GB RAM, because sample_annotation.json is 3.3 GB.
- So the official runs use a val-only copy of the tables (`w1/trim_db.py`).
- Check: the GT exported through the official loaders from the trimmed DB is identical to the export from the full
  DB (27,663 GT boxes): `True`.

**Fast evaluator** (`w1/evalfast.py`). This re-implements the official pipeline:
- GT export from the official loaders;
- the prediction range filter, track-mean score and devkit interpolation;
- py-motmetrics 1.1.3 matching (carry-forward pass, then Hungarian with the same NaN handling);
- the threshold rule and MOTAR / MOTA / MOTP / IDS / FRAG.

It keeps one accumulator per (scene, UAV). Counts at every unique track score are stored, so pooled AMOTA can be
recomputed exactly on scene resamples. Tests (`w1/test_w1.py`, all pass):
- GT used as the prediction gives AMOTA 1;
- synthetic ID swap gives IDS 2;
- a gap with a new id gives FRAG 1 and IDS 1; a gap without a new id is filled by the evaluator's interpolation;
- step table = direct counts;
- learned coasting changes only coasting boxes.

**Validation: fast vs official, same files, 30 val scenes** (official per file ≈ 13-14 min).

| Run (UAV0) | Official AMOTA | Fast AMOTA | Official TP / FP / FN / IDS / FRAG | Fast |
|---|---|---|---|---|
| W1-0 (max_miss 1) | 0.79569 | 0.79569 | 21459 / 1417 / 5895 / 309 / 164 | identical |
| W1-0d (max_miss 2) | 0.78268 | 0.78268 | 21449 / 1250 / 5884 / 330 / 172 | identical |
| PubTracker (official pattern) | 0.72195 | 0.72195 | 20167 / 1665 / 6055 / 1441 / 301 | identical |
| PubTracker UAV1 | 0.69715 | 0.69715 | 19510 / 1628 / 6822 / 1331 / 302 | identical |

- Largest absolute difference over all metrics (AMOTA, AMOTP, MOTA, MOTP, recall, IDS, FRAG, TP, FP, FN, GT): ≤ 3e-13.
  The fast evaluator is therefore the official metric, computed faster, with per-scene accumulators. Details: `runs/swarmwm/w1/xcheck_partial_val30.json`,
  `official_partial_val30.json`.
- Update 09/12: the official per-UAV runs for all 5 UAVs, the 6-scene subset and the pooled official evaluation of
  W1-0 have now finished. They match the fast evaluator on every UAV (≤ 3e-13, apart from one threshold tie worth 1.2e-5 AMOTA); see
  section 2a. The pooled official run of
  PubTracker was still running when this was written.

**Reference tracker.** PubTracker follows the `uav3d_comm/track_run.py` pattern: CenterPoint greedy matching, max_age 3,
dt = reconstructed time step, the same thresholded detections. On the same detections and evaluator, W1-0 has a
higher AMOTA than PubTracker (UAV0 0.796 vs 0.722; UAV1 0.774 vs 0.697, official). Pooled over the 5 UAVs (fast
evaluator) it is 0.751 vs 0.693, with 1,684 vs 7,066 ID switches at the best-MOTA threshold.
The detector's velocity is ≈ 0, so PubTracker's motion compensation does nothing. The Kalman baseline is therefore
a strong baseline, not a weak one. W1-0 is a classical tracker and has no learned component. Its margin over
PubTracker is not an OBJ-T result (see 2a and 4.7).

**Bootstrap.** Scene bootstrap: draw 30 scenes with replacement; all 5 UAVs of a drawn scene enter with its
multiplicity. Differences are paired (same draws for both arms). Three kinds are reported:
1. **full AMOTA bootstrap** (1,000 draws): thresholds are recomputed on every resample, as the s0-revision plan
   specified;
2. **fixed-threshold AMOTA** (2,000 draws): thresholds are frozen at each arm's full-sample values, and the counts are
   resampled;
3. **threshold-free counts** (2,000 draws): every output track, no score threshold; IDS, FP, FN, FRAG and
   MOTA_all = 1 − (FN + IDS + FP)/GT.

Why 2 and 3 are added: the full bootstrap of an AMOTA *difference* is lumpy (see 4.3).

## 2a. Official per-UAV results, all 5 UAVs (09/12)

**What was run.** `runs/swarmwm/scripts/w1_official_resume.sh` restarted `w1_official.sh tuned` after the machine
shutdown. Log: `runs/swarmwm/logs/w1_official_resume.log` (parse the `OFFICIAL ...` and `POOLED ...` lines). Steps:
1. GT export from the trimmed val DB. It is again identical to the full-DB export (`True`, 27,663 GT boxes).
2. PubTracker pattern on the thresholded detections of each UAV (600 samples = 30 scenes x 20).
3. Official TrackingEval, one call per file, 30 val scenes: `pub`, `W1-0` and `W1-0d` for UAV0-4 (15 calls).
   Output: `runs/swarmwm/w1/official_val30.json`. Per-file metric details stay in WSL,
   `~/work/swarmwm/w1/official_val/<arm>_uav<k>/`.
4. **The second, shorter pass (120 samples) is the 6-scene subset**, `scenes_val_pub6.txt` (scene_0001, 0025, 0263,
   0501, 0525, 0763), UAV0 only, 6 x 20 = 120 samples and 5,739 GT boxes. It runs the same three arms again.
   The recall thresholds are recomputed on this smaller score set, so it checks the evaluator a second time on a
   different score distribution. It is not a separate result. Output: `runs/swarmwm/w1/official_val6.json`.
5. Official pooled TrackingEvaluation (each (scene, UAV) is its own accumulator) completed for W1-0 and PubTracker.
6. Both official-vs-fast cross-checks completed on 10/12. See §6 for pooled results and the recovered artifacts.

The official runs cover PubTracker, W1-0 (train-tuned max_miss 1) and W1-0d (train-tuned max_miss 2) only.
**No learned arm was run through the official evaluator.**

**Official numbers, val, 30 scenes.** Recall, IDS, FRAG, FP and FN are at the best-MOTA threshold, as in the official
summary. "eval" is the wall time of one official call.

| UAV | Arm | AMOTA | AMOTP (m) | MOTA | Recall | IDS | FRAG | FP | FN | eval (min) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | PubTracker | 0.7219 | 0.866 | 0.669 | 0.781 | 1441 | 301 | 1665 | 6055 | 13.1 |
| 0 | W1-0 (mm 1) | 0.7957 | 0.770 | 0.725 | 0.787 | 309 | 164 | 1417 | 5895 | 13.3 |
| 0 | W1-0d (mm 2) | 0.7827 | 0.803 | 0.730 | 0.787 | 330 | 172 | 1250 | 5884 | 12.5 |
| 1 | PubTracker | 0.6972 | 0.923 | 0.646 | 0.753 | 1331 | 302 | 1628 | 6822 | 13.5 |
| 1 | W1-0 (mm 1) | 0.7744 | 0.822 | 0.708 | 0.786 | 348 | 190 | 1810 | 5909 | 13.5 |
| 1 | W1-0d (mm 2) | 0.7739 | 0.821 | 0.704 | 0.786 | 348 | 213 | 1926 | 5913 | 13.4 |
| 2 | PubTracker | 0.6944 | 0.956 | 0.646 | 0.756 | 1392 | 328 | 1668 | 6744 | 14.6 |
| 2 | W1-0 (mm 1) | 0.7516 | 0.897 | 0.698 | 0.763 | 272 | 172 | 1509 | 6565 | 13.6 |
| 2 | W1-0d (mm 2) | 0.7527 | 0.896 | 0.694 | 0.762 | 287 | 203 | 1607 | 6584 | 10.9 |
| 3 | PubTracker | 0.6733 | 0.942 | 0.626 | 0.728 | 1257 | 337 | 1549 | 7533 | 9.4 |
| 3 | W1-0 (mm 1) | 0.7282 | 0.874 | 0.676 | 0.741 | 334 | 196 | 1468 | 7170 | 11.6 |
| 3 | W1-0d (mm 2) | 0.7299 | 0.874 | 0.675 | 0.741 | 344 | 202 | 1477 | 7172 | 13.1 |
| 4 | PubTracker | 0.6633 | 0.981 | 0.614 | 0.737 | 1509 | 394 | 1906 | 7262 | 11.5 |
| 4 | W1-0 (mm 1) | 0.7196 | 0.919 | 0.662 | 0.745 | 438 | 258 | 1872 | 7049 | 12.0 |
| 4 | W1-0d (mm 2) | 0.7209 | 0.919 | 0.659 | 0.720 | 368 | 228 | 1320 | 7732 | 11.6 |
| mean of 5 | PubTracker | 0.6900 | 0.934 | 0.640 | 0.751 | 1386 | 332 | 1683 | 6883 | |
| mean of 5 | W1-0 (mm 1) | 0.7539 | 0.856 | 0.694 | 0.764 | 340 | 196 | 1615 | 6518 | |
| mean of 5 | W1-0d (mm 2) | 0.7520 | 0.863 | 0.692 | 0.759 | 335 | 204 | 1516 | 6657 | |
| pooled, official | W1-0 (mm 1) | 0.7508 | 0.863 | 0.695 | 0.764 | 1684 | 977 | 7877 | 32613 | 158 |
| pooled, fast | PubTracker | 0.6932 | 0.927 | 0.641 | 0.757 | 7066 | 1714 | 8994 | 33632 | (running) |
| pooled, fast | W1-0d (mm 2) | 0.7521 | 0.863 | 0.693 | 0.764 | 1763 | 1055 | 8136 | 32603 | not run |

- "Mean of 5" averages the per-UAV values. "Pooled" uses one common set of thresholds over all 150 (scene, UAV)
  units. This is why pooled AMOTA (0.7508) and mean AMOTA (0.7539) of W1-0 differ.
- These per-UAV values are at the train-tuned max_miss (W1-0 at 1). Section 3.3 lists W1-0 per UAV at max_miss 2
  (0.785 / 0.780 / 0.755 / 0.736 / 0.708). The two sets are different operating points, not a discrepancy.
- W1-0 minus PubTracker, per UAV: AMOTA +0.074 / +0.077 / +0.057 / +0.055 / +0.056; IDS −1132 / −983 / −1120 /
  −923 / −1071 (−71% to −80%); FRAG −112 to −156. W1-0d minus W1-0 is −0.013 on UAV0 and between −0.001 and +0.002 on
  UAV1-4.

**6-scene subset (UAV0, 120 samples, official).**

| Arm | AMOTA | AMOTP (m) | MOTA | Recall | IDS | FRAG | FP | FN | eval (min) |
|---|---|---|---|---|---|---|---|---|---|
| PubTracker | 0.7187 | 0.866 | 0.668 | 0.774 | 246 | 69 | 366 | 1295 | 1.6 |
| W1-0 (mm 1) | 0.7911 | 0.769 | 0.712 | 0.789 | 60 | 40 | 379 | 1213 | 1.8 |
| W1-0d (mm 2) | 0.7819 | 0.802 | 0.719 | 0.812 | 79 | 47 | 453 | 1081 | 1.7 |

**Consistency with the fast evaluator.** The fast per-UAV values for the same files are in
`xcheck_partial_val30.json` (written on 08/12, before these official runs). Comparison over AMOTA, AMOTP, MOTA, MOTP,
recall, IDS, FRAG, TP, FP, FN and GT:
- W1-0 and W1-0d, all 5 UAVs: largest absolute difference ≤ 2.1e-13.
- PubTracker UAV0, 1, 3, 4: ≤ 2.7e-13.
- PubTracker UAV2: AMOTA differs by 1.2e-5 (official 0.694386, fast 0.694374). All counts at the best-MOTA
  threshold and AMOTP agree to ≤ 1.3e-13. The difference comes from one of the 40 recall thresholds (index 37):
  MOTAR is 0.98726 official vs 0.98678 fast. At that index the interpolated threshold equals a TP track score
  (0.8271196) to all printed digits, so one track sits exactly on the threshold. The most likely cause is a
  last-bit floating-point difference in the track-mean score. This was not traced further.
- Pooled W1-0: official vs fast ≤ 1.2e-13 on every metric (AMOTA 0.750844, IDS 1,684 in both).
- 6-scene subset (fast values computed here with `xcheck.py` into a scratch file, same arguments as the script):
  W1-0 and PubTracker ≤ 1.6e-13; W1-0d AMOTA 1.2e-7 and AMOTP 3.9e-7, again a threshold-tie effect of this size.

So the per-UAV official numbers agree with the earlier statement: the fast evaluator gives the official metric. The
only exceptions are threshold ties of size ≤ 1.2e-5 AMOTA, far below any difference discussed in this report.

**Latency.** PubTracker runs at 1.8-2.3 ms per frame (official env, log above). W1-0 runs at 6-9 ms per frame
(section 4.5 and the val runs). Both are far below the frame interval. The timing came from different processes
under different CPU load, so only the order of magnitude should be compared.

## 3. Results — val, pooled over 5 UAVs

**3.1 Matched max_miss = 2.** Point estimates use the official metric definitions (fast evaluator, validated above).
Recall, IDS and FRAG are at the best-MOTA threshold, as in the official summary. Latency comes from the post-hoc run.

| Arm | AMOTA | AMOTP (m) | MOTA | Recall | IDS | FRAG | ms/frame |
|---|---|---|---|---|---|---|---|
| W1-0d | 0.7521 | 0.863 | 0.693 | 0.764 | 1763 | 1055 | 5.9 |
| **W1-0** | **0.7555** | 0.832 | 0.672 | 0.764 | 1703 | 924 | 6.1 |
| W1-1 GRU coast | 0.7573 | 0.831 | 0.676 | 0.765 | 1604 | 941 | 12.2 |
| W1-2 OBJ-T coast | 0.7583 | 0.830 | 0.677 | 0.765 | 1586 | 919 | 13.2 |
| W1-3 OBJ-T assoc | 0.7609 | 0.831 | 0.683 | 0.786 | 1598 | 1035 | 17.1 |
| W1-3L (Laplace gate) | 0.7583 | 0.832 | 0.677 | 0.762 | 1433 | 871 | 16.9 |
| W1-4 (calibrated) | 0.7585 | 0.832 | 0.676 | 0.762 | 1419 | 892 | 18.6 |
| **W1-5 assoc + coast** | **0.7631** | 0.829 | 0.688 | 0.785 | 1523 | 1027 | 16.9 |

**3.2 Differences vs W1-0 (matched max_miss), 95% scene-bootstrap CI.**

| Arm | mm | ΔAMOTA, fixed thr | ΔIDS, all tracks | ΔFP / ΔFN, all tracks | ΔMOTA_all |
|---|---|---|---|---|---|
| W1-0d | 1 | +0.0039 [+0.0023, +0.0056] | −117 [−170, −62] | −6480 / +1791 | +0.035 [+0.026, +0.042] |
| W1-0d | 2 | −0.0034 [−0.0065, −0.0004] | −101 [−171, −32] | −11964 / +2512 | +0.069 [+0.054, +0.082] |
| W1-1 | 1 | +0.0006 [+0.0004, +0.0008] | −61 [−107, −17] | −86 / −86 | +0.002 [+0.001, +0.002] |
| W1-1 | 2 | +0.0017 [+0.0013, +0.0022] | −95 [−153, −26] | −179 / −179 | +0.003 [+0.002, +0.005] |
| W1-1 | 6 | +0.0051 [+0.0035, +0.0068] | −222 [−323, −120] | −440 / −474 | +0.008 [+0.006, +0.011] |
| W1-2 | 1 | +0.0008 [+0.0006, +0.0010] | −65 [−113, −15] | −113 / −113 | +0.002 [+0.001, +0.003] |
| W1-2 | 2 | +0.0028 [+0.0022, +0.0034] | −161 [−225, −99] | −301 / −301 | +0.006 [+0.004, +0.007] |
| W1-2 | 6 | +0.0079 [+0.0058, +0.0101] | −369 [−531, −232] | −734 / −765 | +0.014 [+0.010, +0.017] |
| W1-3 | 1 | +0.0181 [+0.0159, +0.0206] | −876 [−1341, −456] | −218 / −60 | +0.008 [+0.006, +0.011] |
| W1-3 | 2 | +0.0054 [+0.0035, +0.0072] | −1032 [−1577, −535] | −621 / −120 | +0.013 [+0.008, +0.017] |
| W1-3 | 6 | +0.0158 [+0.0120, +0.0195] | −1077 [−1746, −488] | −1121 / −253 | +0.018 [+0.008, +0.026] |
| W1-3L | 2 | +0.0028 [+0.0006, +0.0047] | −976 [−1547, −475] | −2094 / +67 | +0.022 [+0.012, +0.030] |
| W1-4 | 1 | +0.0165 [+0.0139, +0.0193] | −846 [−1332, −404] | −1198 / +143 | +0.014 [+0.008, +0.019] |
| W1-4 | 2 | +0.0030 [+0.0009, +0.0047] | −1003 [−1558, −503] | −2328 / +105 | +0.023 [+0.013, +0.032] |
| W1-4 | 6 | +0.0017 [−0.0048, +0.0077] | −1066 [−1698, −502] | −4757 / −95 | +0.043 [+0.022, +0.061] |
| W1-5 | 1 | +0.0193 [+0.0173, +0.0215] | −890 [−1356, −472] | −423 / −265 | +0.011 [+0.009, +0.014] |
| W1-5 | 2 | +0.0076 [+0.0052, +0.0098] | −1071 [−1630, −564] | −1053 / −551 | +0.019 [+0.014, +0.025] |
| W1-5 | 6 | +0.0220 [+0.0183, +0.0256] | −1138 [−1821, −543] | −1921 / −1078 | +0.030 [+0.019, +0.040] |

All-tracks totals for W1-0 (mm 2): 4,471 IDS, 54,328 FP, 20,400 FN, MOTA_all 0.427.

**3.3 Per UAV (mm 2, ΔAMOTA fixed thr vs W1-0).** The sign is the same on every UAV.

| Arm | UAV0 | UAV1 | UAV2 | UAV3 | UAV4 |
|---|---|---|---|---|---|
| W1-2 | +0.0026 | +0.0028 | +0.0028 | +0.0025 | +0.0032 |
| W1-3 | +0.0060 | +0.0057 | +0.0054 | +0.0050 | +0.0050 |
| W1-5 | +0.0079 | +0.0079 | +0.0074 | +0.0071 | +0.0075 |

- Every CI above excludes 0.
- Per-UAV AMOTA of W1-0: 0.785 / 0.780 / 0.755 / 0.736 / 0.708. UAVs 3 and 4 detect fewer objects (lower recall).

**3.4 Train-tuned max_miss (the pre-stated primary comparison).** W1-0 is at mm 1 here. The CIs come from the full
AMOTA bootstrap and are lumpy (see 4.3).

| Arm (mm) | AMOTA | ΔAMOTA vs W1-0 (mm 1), full bootstrap |
|---|---|---|
| W1-0 (1) | 0.7508 | — |
| W1-0d (2) | 0.7521 | +0.0013 [−0.0160, +0.0028] |
| W1-1 (1) | 0.7515 | +0.0006 [+0.0004, +0.0151] |
| W1-2 (1) | 0.7516 | +0.0008 [+0.0005, +0.0162] |
| W1-3 (2) | 0.7609 | +0.0101 [−0.0069, +0.0120] |
| W1-3L (1) | 0.7521 | +0.0013 [+0.0002, +0.0181] |
| W1-4 (1) | 0.7673 | +0.0165 [+0.0003, +0.0182] |
| W1-5 (2) | 0.7631 | +0.0122 [−0.0048, +0.0156] |

**3.5 Seed 1 (model seed) for the best arms, mm 2.**

| Arm | AMOTA s0 / s1 | ΔAMOTA fixed thr s1 | ΔIDS all tracks s1 |
|---|---|---|---|
| W1-3 | 0.7609 / 0.7604 | +0.0049 [+0.0031, +0.0066] | −1036 [−1618, −510] |
| W1-5 | 0.7631 / 0.7628 | +0.0073 [+0.0051, +0.0093] | −1062 [−1629, −552] |
| W1-2 (mm 1) | 0.7516 / 0.7517 | +0.0009 [+0.0007, +0.0010] | −74 [−123, −29] |

The two seeds agree to ≤ 0.0005 AMOTA.

## 4. Reading

**4.1 Learned association is the useful part, and it works on identity.**
- With the gate centred on the OBJ-T prediction, all-track ID switches fall from about 4,500 to about 3,450
  (−23%). This holds at max_miss 1, 2 and 6, for both seeds, and for all three gate variants (KF covariance,
  Laplace, calibrated Laplace).
- FRAG falls as well (−146 at mm 2 for W1-3).
- Mechanism: the KF predicts with constant velocity from a noisy short history. OBJ-T uses the neighbour context
  and the history (the W0 result), so after a turn or a missed detection the right detection falls inside the gate
  more often.
- The Laplace-scale gates (W1-3L / W1-4) cut more false positives (−2,100 to −2,300) but not FN. Their AMOTA gain is
  smaller than with the KF-covariance gate.
- Calibrating the scale (c = 1.13) changes almost nothing at matched max_miss (W1-4 vs W1-3L: +0.0002 AMOTA).

**4.2 Learned coasting is real but tiny.**
- At matched max_miss, coasting boxes are TP 24% → 29% of the time (GRU 28%, OBJ-T 29%) at mm 2. Their
  localisation error of matched coasting boxes falls from 1.05 m → 0.95 m (GRU) / 0.92 m (OBJ-T).
- But coasting boxes are only about 12% of all output boxes (21k of 170k at mm 2), and 71-76% of them are false
  positives in every arm.
- The usual cause of a missed detection is that the track is wrong or the object left the view. It is rarely an
  occluded object that moves on. A better motion model cannot fix that.
- Result: +0.002 to +0.003 AMOTA at mm 2, about 2x more at mm 6.

**4.3 Why the AMOTA CIs look odd.**
- AMOTA averages MOTAR over 40 recall levels spaced 0.023 apart. Levels above the arm's maximum recall count 0.
  One extra level reached adds about 0.7 / 40 ≈ 0.017 AMOTA.
- In the full bootstrap an arm reaches or misses one more level depending on the resample. So the difference
  distribution is a mixture of "same level" (≈ the small true difference) and "one level more or less" (± 0.017).
  This gives lopsided intervals such as +0.0006 [+0.0004, +0.0151].
- The +0.016 to +0.019 at mm 1 for W1-3 / W1-4 / W1-5 is equally large on every UAV. That pattern fits one extra recall
  level reached in the full sample, not a broad gain. So read the AMOTA size at mm 1 with care.
- The ID-switch and MOTA_all results are threshold-free and do not have this problem.

**4.4 Coasting output vs detected-only output.**
- W1-0d outputs no coasting boxes. The evaluator then fills gaps by interpolating between detections before and after
  the gap, which uses future information.
- W1-0d has far fewer FPs (MOTA_all +0.07 at mm 2). AMOTA is about equal (−0.003 at mm 2, +0.004 at mm 1).
- So in this evaluator causal coasting output buys nothing over "output detections only". Learned coasting only
  narrows the gap.
- A causal tracker that must report every frame (for example for a planner) would still want coasting. Then the
  learned coast is the better one.

**4.5 Compute.** Mean ms per frame per UAV, single-thread CPU, Python. Measured with 2-3 other jobs sharing the 6 WSL CPUs.

| | W1-0 / W1-0d | W1-1 GRU | W1-2 OBJ-T | W1-3 / W1-3L / W1-4 | W1-5 |
|---|---|---|---|---|---|
| ms/frame | 6.1 / 5.9 | 12.2 | 13.2 | 17.1 / 16.9 / 18.6 | 16.9 |

- The learned arms cost 2-3x more. Most of it is the per-track Python feature build plus one small torch call per
  frame.
- All arms stay far below the ~100-1,500 ms between UAV3D frames.

**4.6 G-W2 verdict.**
- Pre-stated in s0-revision R6: "downstream tracking or decision benefit at matched bits and compute".
- **Tracking benefit: yes, small.** Learned association cuts ID switches by about 20%, robustly. AMOTA rises by
  +0.005 to +0.008 at matched max_miss 2, with CIs excluding 0 and every UAV the same sign. This is below one AMOTA
  quantisation step.
- **Matched compute: no.** The learned arms use 2-3x CPU. No compute-matched KF variant (for example an IMM or a
  tuned multi-model KF) was tried.
- Bits do not enter here (per-UAV tracking, no link).
- **Reading:** "a better predictor gives a better tracker on identity". This is a modest downstream benefit, not
  a large one. The learned coasting route is not worth pursuing on its own.

**4.7 Two separate improvements: the classical tracker and the learned predictor (added 09/12 after review).**

W1-0 is the **classical** constant-velocity Kalman tracker with Hungarian / Mahalanobis association and a train-tuned
max_miss. It contains no learned component. Its margin over the PubTracker pattern is large:
- per UAV, official: AMOTA +0.055 to +0.077, IDS about 270-440 vs 1,260-1,510 (−71% to −80%);
- pooled: AMOTA 0.751 vs 0.693, IDS 1,684 vs 7,066 at the best-MOTA threshold.

This shows that the tracker baseline is strong. **It is not a contribution of OBJ-T or of any learned predictor.** It
comes from the classical design: Mahalanobis gating and Hungarian assignment instead of greedy centre matching, a
Kalman velocity estimate (the detector's own velocity is ≈ 0), and max_miss tuned on train scenes. PubTracker and W1-0
also differ in track management and in the matching rule. So this comparison is not a matched test of any one
component.

The learned-predictor effect must be read against W1-0 only, with max_miss matched, the same scoring protocol (fast
evaluator = official metric, same thresholds rule) and the same detector inputs. Section 3 does this. Restated, at
matched max_miss 2:

| Arm | Learned part | AMOTA | ΔAMOTA vs W1-0, fixed thr | IDS at best-MOTA thr | ΔIDS vs W1-0, all tracks (% of 4,471) | ms/frame (4.5) | mean / p95 ms, arm vs W1-0 in the same val run | ratio |
|---|---|---|---|---|---|---|---|---|
| **W1-0** | none (classical) | 0.7555 | — | 1703 | — | 6.1 | — | 1 |
| W1-1 | GRU coasting | 0.7573 | +0.0017 [+0.0013, +0.0022] | 1604 | −95 [−153, −26] (−2%) | 12.2 | 13.1 / 35 vs 8.9 / 24 | 1.5x |
| W1-2 | OBJ-T coasting | 0.7583 | +0.0028 [+0.0022, +0.0034] | 1586 | −161 [−225, −99] (−4%) | 13.2 | 18.9 / 50 vs 7.9 / 24 | 2.4x |
| W1-3 | OBJ-T association | 0.7609 | +0.0054 [+0.0035, +0.0072] | 1598 | −1032 [−1577, −535] (−23%) | 17.1 | 20.9 / 54 vs 7.9 / 24 | 2.6x |
| W1-4 | calibrated association (Laplace gate, c = 1.128) | 0.7585 | +0.0030 [+0.0009, +0.0047] | 1419 | −1003 [−1558, −503] (−22%) | 18.6 | 22.6 / 60 vs 7.7 / 22 | 2.9x |
| W1-5 | association + coasting | 0.7631 | +0.0076 [+0.0052, +0.0098] | 1523 | −1071 [−1630, −564] (−24%) | 16.9 | 17.2 / 46 vs 7.7 / 22 | 2.2x |

- The "ms/frame (4.5)" column is the post-hoc measurement from 4.5. The next two columns come from the `latency`
  field of `val_p{1,2,3}_s0.json`, where each learned arm and W1-0 ran in the same process. The ratio uses those
  same-run means. All timings were taken with 2-3 other jobs on the 6 WSL CPUs.
- **Conclusion.** Learned association improves identity consistency: all-track ID switches fall by about 23%
  (−1,000 of 4,471), with CIs far from 0, on both model seeds (3.5). The AMOTA gain is small, +0.005 to +0.008 for the
  association arms (W1-3, W1-5), below one AMOTA quantisation step. It costs 2-3x the inference time of W1-0. Learned
  coasting alone is small (+0.002 to +0.003 AMOTA, −2% to −4% IDS).
- At the best-MOTA threshold the IDS reduction is smaller (1703 → 1598 for W1-3, −6%; 1419 for W1-4, −17%) than over
  all tracks. This suggests that much of the all-track reduction involves tracks below that score threshold. It
  was not checked directly.
- **Do not merge these two results into one contribution.** "Our tracker beats PubTracker by +0.06 AMOTA" is a
  statement about the classical baseline. "A learned predictor improves the tracker" is supported only at the size of
  the learned-vs-W1-0 rows above: an identity gain of about −23% IDS, and an AMOTA gain roughly 8-10x smaller than
  the classical margin (+0.0054 to +0.0076 vs +0.058 pooled).

## 5. Limitations

- Per-UAV tracking only. No cross-UAV fusion and no link. Every UAV's GT is the whole ±102.4 m area around UAV0, as in
  the official per-agent convention.
- The learned models were trained on train-scene tracks from optimistic train detections (W0). max_miss was tuned on
  the same kind of data.
- The models were trained on anchors from the max_miss-2 tracker and are used here unchanged at max_miss 1-6.
- Coasting scores keep the last detection score. A decaying score was not tried, and it could shift the
  FP / threshold trade-off for all full-output arms.
- Only one detector (the fine-tuned per-UAV decoder) and one detection threshold (0.3).
- Latency was measured under CPU contention. Ratios between arms are more reliable than absolute ms.
- Official-evaluator cross-check: done per UAV for PubTracker, W1-0 and W1-0d (section 2a). The learned arms were
  scored only with the fast evaluator. It matches the official one on all 18 official files, up to threshold ties of
  ≤ 1.2e-5 AMOTA.

## 6. What is not done / next steps

- **Official baseline cross-check completed at 18:05 KST on 10/12.** The
  [pooled official results](../../../runs/swarmwm/w1/official_pooled.json) give W1-0 AMOTA **0.750844**
  and **1684** ID switches, versus PubTracker AMOTA **0.693222** and **7066** ID switches.
  The fast evaluator matches both pooled ID counts exactly and differs by at most 7.42e-7 in pooled AMOTA.
  The [30-scene](../../../runs/swarmwm/w1/xcheck_val30.json) and
  [6-scene](../../../runs/swarmwm/w1/xcheck_val6.json) cross-checks include the per-UAV numbers.
  The recovery script reused W1-0's logged scalars (its threshold arrays were lost at interruption)
  and evaluated PubTracker from saved predictions after the Q/C jobs released memory.
  - **official runs of the learned arms** (W1-1 ... W1-5). They were never part of `w1_official.sh`. Their numbers
    are fast-evaluator only. Given the agreement above this is the same metric, but if a paper table cites official
    numbers for learned arms, run at least W1-3 and W1-5 (mm 2) per UAV through `official.py eval` (~13 min per file).
  - the pooled official W1-0d run (not scheduled; fast pooled value only).
- W1-4 was done (train calibration). A **joint uncertainty-aware cost** (Mahalanobis with the learned scale plus the
  KF covariance) was not tried.
- A compute-matched classical baseline (IMM / CV + CT multi-model KF) is needed before any "matched compute" claim.
- Retrain the predictors on anchors from the tracker that uses them (max_miss 1-2, learned association), and with a
  "track is dead" output to suppress false coasting.
- The real lever for coasting is deciding when a missed track is still alive (existence probability), not where it is.

## Files

Code (`swarmbridge/experiments/swarmwm/w1/`):
- `tracker.py`: arms;
- `evalfast.py`: fast official-equivalent evaluator;
- `official.py`: legacy-env GT export, official eval, pooled eval, PubTracker;
- `trim_db.py`;
- `run_w1.py`: tune / val runs, bootstrap;
- `posthoc_w1.py`: fixed-threshold and threshold-free bootstrap, seed 1;
- `xcheck.py`;
- `test_w1.py`.

Results (`runs/swarmwm/w1/`):
- `tune_train.json`;
- `val_p{1,2,3}_s0.json` (all arms, mm tuned / 2 / 6, full bootstrap, per UAV, coasting diagnostics);
- `posthoc_p{1,2}.json`;
- `official_partial_val30.json`, `xcheck_partial_val30.json`;
- `official_val30.json` (official per-UAV, 15 files), `official_val6.json` (6-scene subset, UAV0),
  `official_pooled.json`, `xcheck_val30.json`, `xcheck_val6.json`;
- scene lists.
