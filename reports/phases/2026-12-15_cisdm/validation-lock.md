# Validation lock protocol for the UAV3D paper (DRAFT 2 of 30/12, not locked)

Status: protocol approved in the review of commit a5ff82e3; the configuration is not frozen yet (open items in section 6). No communication rule has been run on the validation scenes listed as fresh below. The run is refused by its driver until this file has a line `LOCKED <date> <commit> manifest <sha256>`. Test stays untouched.

## 1. Data

| set | scenes | history |
|---|---|---|
| official validation | 150 | 3 are v1.0-mini scenes used to fine-tune the detector heads and are excluded: 147 |
| **fresh** (rows 2-5) | 117 | detections, tracks and ground-truth tracks were built on 21/12; only detection-coverage and motion statistics were read. No communication rule, forecaster or receiver setting was evaluated or chosen on them |
| **exposed** (row 1) | 30 | used in December for the forecaster choice, coverage study, first planners and learned heads (uav3d-scene-usage.md). Not used for any A5 / PRM rule |

- Primary analysis: the 117 fresh scenes. The 30 exposed scenes and all 147 are reported separately and are descriptive.
- We will not write that validation was never accessed. The sentence for the paper: "30 of the 147 validation scenes were used in early prototypes; the primary analysis uses the 117 others."
- The detector was trained on the official training scenes, so validation detections are less clean than those of the 47 development scenes. The forecaster (row-1 training tracks) has not seen validation scenes. Its input statistics are stored with the model (9.11 of predictive-receiver-model.md).
- Scene names and their order (= seed) are in the manifest.

## 2. What is frozen

`lock_manifest.py build` writes one JSON file with: the scene lists; for every rule the exact arms (rule, threshold, receiver, channel) copied from its out-of-fold development run; SHA-256 of every model file, of all inputs (detections, ground truth, time base, forecaster and its statistics, existence and validity models, UAV positions) and of all code reachable from the simulator and the statistics; library versions; environment; the statistics call. `lock_val.sh` takes arms, models and environment only from this file. A draft for the 93-scene models exists (`runs/swarmwm/prm/lock/manifest_93_draft.json`).

| item | value |
|---|---|
| primary rule | inputs S + B + G, label U_ap (ABPRMgAp) |
| training scenes | **639, unless the 93-scene model has a resolved higher AP** (95% interval of the paired difference ABPRMgV2Ap - ABPRMgAp below 0; 35 out-of-fold scenes, R0, 0.12 kbit/s). Every learned rule of the main comparison (U_ap, count, scalar, no geometry, sender only, privileged) then uses the same training scenes. Not reconsidered after validation |
| thresholds | those of the development runs (5 to 7 nominal rates per rule, set on training scenes). No recalibration |
| receiver, codec | Rc0.1; 96-bit packets, decoded values |
| channel | R0 primary (delay U{0,1,2} frames, no loss); Li30 and Lb30 secondary. Random numbers keyed by scene position, frame and link |
| metric | AP, 2 m, pooled over receivers, frames and scenes. Secondary: F1, G4 recall at matched precision, additional far false positives |

**Rules**

| rule | role in the paper | reads private receiver data |
|---|---|---|
| ABPRMgAp | primary (provisional until the lock) | no |
| ABPRMg | count label; conservative alternative with few additional false positives | no |
| ABPRMgBt | scalar label; mandatory competitive baseline, in the main table | no |
| AB2Ap, S | no geometry block; sender track only | no |
| q3u-SLG110, q3uc-SLG110, greedy-SLG | planners, receiver set replaced by what the senders can know | no |
| existence, age, covariance, analytic lifetime | simple priorities | no |
| ETSI-style rule | selection and order of ETSI TS 103 324 V2.1.1, one object per frame | no |
| q3u, greedy | centralised planners | yes |
| SCAp | privileged reference | yes |
| no communication | floor | - |

HYB2Ap (predicted receiver state) is a development ablation and is not run on validation.

## 3. Confirmatory tests

Fixed sequence at the common rate, two-sided 95% intervals, each in the positive direction. Confirmatory claims stop at the first contrast whose interval is not above 0; the remaining contrasts are still reported, as descriptive.

1. **H1**: ABPRMgAp - ABPRMg (does the aligned label help with everything else equal).
2. **H2**: ABPRMgAp - the strongest non-learned rule without private receiver data. Candidates: the three planners with replaced receiver set (and their two variants with an empty or smaller set), the four simple priorities and the ETSI-style rule. The comparator is the candidate with the highest AP on the 35 out-of-fold scenes at 0.12 kbit/s; its name goes into the manifest before validation.
3. **H3**: ABPRMgAp - greedy (centralised planner).

**Not in the sequence, reported in the main table:** ABPRMgAp - ABPRMgBt with its 95% interval. We do not claim equivalence. TOST at 0.00025 and 0.0005 AP (90% intervals) is an exploratory sensitivity analysis.

**Statistics** (`lock_stats.py`, tests in `test_lock_stats.py`): 10,000 paired bootstrap replicates over scenes, the same draw for all rules. In each replicate AP *and* the realised rate of every threshold are recomputed and the curve is interpolated again at the target rate. The reports so far kept the rates of the full sample; the rehearsal on the out-of-fold scenes compares both.

**Common rate.** 0.12 kbit/s if every rule of H1-H3 covers it (inside its range of realised rates in the full sample and in at least 99% of the replicates); otherwise 0.10, then 0.15, for all three together. If no rate is common, each contrast is reported at its own first covered rate and none is confirmatory. Contrasts that are not covered are listed as such.

The rehearsal on the out-of-fold scenes found no common rate, because two rules had too few thresholds (10.13 of predictive-receiver-model.md). Every rule of H1-H3 therefore gets thresholds from about 0.03 kbit/s to its maximum before the lock. The added thresholds are quantiles on training scenes or fixed grid values, and the 99% rule stays. The manifest is built only when the rehearsal reports a common rate.

**Precision.** Half-widths on the 35 out-of-fold scenes: 0.0004 (H1), 0.0008 (H3). With 117 scenes of the same variance: about 0.0002 and 0.0004, against development estimates of +0.0008 and +0.0011. Validation scenes come from four more formation rows, so the variance may differ.

## 4. Accounting of overhead

The rate used for matching counts the 96-bit messages. Reported separately for every rule, never silently merged:

| cost | who needs it | how reported |
|---|---|---|
| acknowledgements (reverse link) | rules with B | bits per receiver and second; second table with acknowledgements charged to the rate |
| pose broadcast | rules with B or G, planners with replaced receiver set | bit rate of the pose stream for the pose period and resolution used; accuracy sensitivity from the development set |
| coordination (selecting one sender per receiver and frame) | every rule, including planners and simple priorities | bids: 32 bit per sender and decision, as a separate row; not part of the claim |
| receiver state | q3u, greedy, SCAp | marked centralised; the cost of the state is not estimated |

## 5. Conduct

- One run. Software failures are fixed and rerun with the same manifest content; every deviation is listed here.
- No rule, threshold, feature, rate or training set changes after the first validation number is read.
- All rules are reported, also if H1 fails.
- Before the lock, the driver must reproduce stored development records bit by bit for two thresholds of every rule (`lock_val.sh repro`).
- Cost: about 1.5 CPU-min per scene and threshold, 85 thresholds, 147 scenes: about 310 CPU-h for R0, one day on 13 processes. Li30 and Lb30 for the seven rules of the comparison: about the same again.
- After validation the same manifest (with the test scene list) is run once on the 147 test scenes. Test detections and tracks do not exist yet and are produced only at that point.

## 6. Open before the lock

| item | decided by | state |
|---|---|---|
| training scenes 93 / 639 | closed loops ABPRMgV2Ap, out-of-fold | running |
| models of ABPRMgBt, S, SCAp on 639 scenes | `prm_v2extra.py` (added 30/12, was missing in the plan) | queued |
| geometry block of the primary rule | matched U_ap ablation ABGoAp, ABGuAp; the block stays complete unless a smaller one is level, then this is stated in the text. The primary rule does not change | running |
| comparator of H2 | `lock_dev.sh oof`: q3uc with 110 m so far; repeated with the extra thresholds and the ETSI-style rule | provisional |
| common rate of H1-H3 | extra thresholds (`lock_rates.sh`), then the rehearsal again | queued |
| Li30, Lb30 arms | lossy closed loops | running |
| reproduction test of the driver | `lock_val.sh repro` | running |
