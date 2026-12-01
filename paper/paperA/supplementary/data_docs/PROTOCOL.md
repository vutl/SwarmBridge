# Evaluation protocols (summary)

This file summarises the two evaluation protocols of the article "Predictive mode selection under wireless rate
uncertainty for multi-UAV semantic image offloading". The full pre-registration documents are in the public
repository `https://github.com/vutl/uav-selective-mpc` under `docs/protocol/`.

## 1. Common design

**Pairing.** Every block pairs all controllers on 100 environment seeds. Controllers share:
- image draws;
- deadlines and quality floors;
- survey layouts;
- the underlying fading draws.

**Return statistics.** Return differences use paired 95% *t* confidence intervals. Learned-policy results average three
training seeds (checkpoints); the CIs exclude training-seed uncertainty.

**Holm correction.** Holm correction is applied within each pre-registered family. Other contrasts are supporting and
are reported with unadjusted CIs. Post-hoc analyses are labelled as such.

**Recall.** System-level detection recall is the sum of true positives over on-time, compliant deliveries divided by
all eligible ground-truth objects of the episode. Its uncertainty is reported with:
- paired seed CIs;
- a sequence-cluster bootstrap (2,000 resamples).

**Integrity counters**, checked for every block:
- wrong task counts;
- seeds whose image draws differ between arms;
- deliveries outside the pool.

All were zero.

## 2. Earlier VisDrone evaluation (internal; 27,600 episodes)

**Data.** VisDrone2019-DET, capped at 30 frames per sequence, with sequence-disjoint pools:

| Pool | Frames | Sequences |
|---|---|---|
| RL training | 1,523 | 141 |
| Validation | 374 | 25 |
| TD (test-dev) | 582 | 61 |
| F (held-out DET-train sequences) | 168 | 18 |
| V (DET-val) | 548 | 76 |

**Exposure.** These pools are not untouched:
- DET-val and 49 of the 61 test-dev sequences (146 of 582 frames) were used during development;
- F was not used for method development but served for detector checkpoint selection.

**Blocks.**

| Block | Seeds | Content |
|---|---|---|
| Reference | TD 20000-20099, V 21000-21099, F 22000-22099, uncapped TD 20000-20099 | 6 arms; Holm family per pool: calibrated - H*, calibrated - guarded |
| Ablation | TD 24000-24099, V 25000-25099, F 26000-26099 | 8 arms; Holm family on TD: band only - nominal, gate only - nominal, H=4 - H=1, H=4 - H=0 |
| Network settings | TD 20000-20099 (confirmatory), F 22000-22099 | 6 settings x 4 arms; family of 12 |
| Learned incumbents | TD, F, V, uncapped TD (reference seeds) | PPO, QR-DQN, discrete SAC x 3 checkpoints x 4 arms; family of 6 on TD |

## 3. Independent evaluation (pre-registered; 10,200 episodes)

**Data:**
- **X1:** VisDrone2019-DET test-challenge (1,580 images, no public labels). Capped at 30 frames per sequence; one
  sequence was excluded as a near-duplicate of development data. Result: 631 frames, 52 sequences.
- **UAVDT:** official test split, 600 frames (20 sequences). Training: 780 frames (26 sequences). Validation: 120
  frames (4 sequences). Only annotated frames are used; frames are 1024x540 or 960x540.

**Overlap audit.** File-hash and perceptual-hash audits found no overlap between X1, UAVDT and the VisDrone pools.
Apart from the excluded sequence, there were no near-duplicates, and no UAVDT training frame matched a UAVDT test frame.

**Conditions:**
- **X1 (principal):** frozen artifacts of the earlier evaluation; return only.
- **UAVDT-F:** UAVDT test with the frozen artifacts.
- **UAVDT-R:** the full fitting procedure re-applied on UAVDT training and validation data:
  - controller state;
  - CPU encoding-time estimate;
  - heuristic H* tuning;
  - nine RL runs and checkpoint selection.

**Blocks.**

| Block | Episodes | Seeds |
|---|---|---|
| X1 reference / ablation | 600 / 800 | 30000-30099 / 30100-30199 |
| UAVDT-F reference / ablation | 600 / 800 | 31000-31099 / 31100-31199 |
| UAVDT-R reference / ablation | 600 / 800 | 32000-32099 / 32100-32199 |
| UAVDT-R network settings | 2,400 | 32200-32299 |
| UAVDT-R learned incumbents | 3,600 | 32000-32099 (paired with the UAVDT-R reference H* arm) |

**Holm families**, per condition:
- reference: calibrated - H*, calibrated - guarded;
- N family: nominal - H*, guarded - H*, calibrated - guarded;
- ablation: band only - nominal, gate only - nominal, H=4 - H=1, H=4 - H=0;
- network settings: 12 contrasts (UAVDT-R);
- learned incumbents: 6 contrasts (UAVDT-R).

**Principal finding**, fixed before execution: guarded - H* > 0 and band only - nominal > 0. Verdict rules, applied in
order within each condition:
1. not supported if either contrast is Holm-rejected with a negative sign;
2. supported if both are Holm-rejected with a positive sign;
3. partially supported if exactly one is;
4. not supported otherwise.

X1 is the principal condition. UAVDT-F and UAVDT-R share the same test images and are not counted as independent
replications.

**Recall on UAVDT.** The frozen YOLO11s detector trained on VisDrone is used with confidence 0.25, IoU 0.5 and greedy
one-to-one matching. Detections and ground-truth boxes at least 50% inside an ignore region are removed; all occlusion
and out-of-view levels count. Three mappings:
- **vehicle, class-agnostic (primary):** car, van, truck and bus predictions against car, truck and bus annotations;
- **car <- car/van:** supporting;
- **car only:** supporting.

**Lock (L2).** Before any test image was profiled, a lock file recorded the hashes of:
- the manifest;
- the training profile;
- the CPU estimate;
- both controller states;
- H*;
- the checkpoint selection;
- the nine checkpoints;
- 22 code files.

The test profiling and evaluation drivers refuse to run unless the lock verifies. After the lock, no data, arm,
parameter or analysis was changed.

**Results (registered verdicts):**

| Condition | Verdict |
|---|---|
| X1 | partially supported |
| UAVDT-F | supported |
| UAVDT-R | supported |

**Deviations.** None from the registered protocol. One operational event occurred: the first launch of the X1 stage
failed at start-up, before any X1 data was read, and was restarted.
