# Validation lock protocol for the UAV3D paper (DRAFT 30/12, not locked)

Status: draft for review. No communication rule has been run on the validation scenes listed as fresh below. Nothing in this file is final until the line "LOCKED <date> <commit>" is added. Test stays untouched.

## 1. Data

| set | scenes | history |
|---|---|---|
| official validation | 150 | 3 are v1.0-mini scenes used to fine-tune the detector heads and are excluded: 147 |
| **fresh** (rows 2-5) | 117 | detections, tracks and ground-truth tracks were built on 21/12; only detection-coverage and motion statistics were read. No communication rule, forecaster or receiver setting was evaluated or chosen on them |
| **exposed** (row 1) | 30 | used in December for the forecaster choice, coverage study, first planners and learned heads (uav3d-scene-usage.md). Not used for any A5 / PRM rule |

- Primary analysis on the 117 fresh scenes. All 147 scenes and the 30 exposed scenes are reported next to it.
- We will not write that validation was never accessed. The sentence for the paper: "30 of the 147 validation scenes were used in early prototypes; the primary analysis uses the 117 others."
- The detector was trained on the official training scenes, so validation detections are less clean than those of the 47 development scenes. The forecaster (row-1 training tracks) has not seen validation scenes. Its input statistics are stored with the model (9.11 of predictive-receiver-model.md).

## 2. What is locked before the first run

| item | proposal | open until |
|---|---|---|
| primary rule | inputs S + B + G, label U_ap (ABPRMgAp) | matched U_ap ablation (ABGoAp, ABGuAp) |
| training set | 93 or 639 scenes: the set with the higher AP on the 35 OOF scenes; if the interval of the difference contains 0, the 639-scene model (more towns and rows) | v2 closed loops |
| models, thresholds | files and SHA-256 listed here; 7 nominal rates (0.015 to 0.15 kbit/s); no refit, no recalibration on validation | - |
| receiver, channel, codec | as in the development runs (Rc0.1, 96-bit packets, common random numbers) | - |
| regimes | R0 primary; Li30, Lb30 secondary | lossy closed loops |
| rate | 0.12 kbit/s realised rate, linear interpolation between thresholds. If a rule of a primary contrast does not cover 0.12, the contrast uses the nearest of 0.10, 0.15 covered by both rules | - |
| metric | AP (2 m, pooled). Secondary: F1, G4 recall at matched precision, additional far false positives | - |

**Rules to run**

| rule | role | reads private receiver data |
|---|---|---|
| ABPRMgAp | primary | no |
| ABPRMg | count label, conservative variant | no |
| ABPRMgBt | scalar label, mandatory competitive baseline | no |
| AB2Ap | no geometry block | no |
| S | sender track only, count label | no |
| q3u-SLG110, greedy-SLG | planners with matched information access | no |
| existence, age, covariance, analytic lifetime | simple priorities (existing December rules) | no |
| ETSI-style inclusion rule (etsi_rule.py) | selection and priority of ETSI TS 103 324 V2.1.1, one object per frame (10.10 of predictive-receiver-model.md) | no |
| q3u, greedy | centralised planners | yes |
| SCAp | matched privileged reference | yes |
| no communication | floor | - |

HYB2Ap (predicted receiver state) is a development ablation and is not run on validation.

## 3. Tests

Fixed sequence, two-sided 5%, scene bootstrap with 10,000 resamples on the 117 fresh scenes. A test counts only if all earlier ones are passed.
1. ABPRMgAp - ABPRMg, AP (does the aligned label help).
2. ABPRMgAp - the better of q3u-SLG110 and greedy-SLG on the OOF scenes, AP (same information access).
3. ABPRMgAp - greedy, AP (centralised planner).

Everything else is descriptive with intervals: ABPRMgAp - ABPRMgBt (no superiority claim; equivalence is read against a margin of 0.0005 AP), SCAp - ABPRMgAp, G4, F1, far false positives, towns, rows, regimes.

Expected precision: the 95% half-width of contrast 1 was 0.0004 on 35 scenes, so about 0.0002 on 117.

## 4. Conduct

- One run. Failures of the software are fixed and rerun with the same models; every deviation is listed here.
- No rule, threshold, feature or rate is changed after the first validation number is read.
- All rules are reported, also if the primary contrast fails.
- Cost estimate from the OOF runs (about 1.4 CPU-min per scene and threshold for a learned rule): 147 scenes x 7 thresholds x 14 rules is about 340 CPU-h for R0, about one day on 14 CPUs. Fewer thresholds for descriptive rules reduce this.

## 5. After validation

The configuration (rule, training set, thresholds, regimes, tests) is locked again without change, then run once on the 147 test scenes. Test detections and tracks do not exist yet and are produced only at that point.
