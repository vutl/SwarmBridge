# ISWM learned Q/C, phase 1 (design: iswm-lite-design.md Revision 2)

## 1. Offline head quality (r0, `runs/swarmwm/w0/qc_train_r0.json`)

**Data.**
- 852,762 candidate rows from 70 train scenes.
- Logging policies: Q0-N4, Q1-t2-N4 and Q3-N4, each at d1 and rd.
- 10% of whole link-frames were kept.
- Base rates: Y = 0.80, M|Y = 0.063, U = 0.051.

**Evaluation.** 5-fold scene-grouped cross-fit. All logging policies of a scene fall in the same fold.

| Head / score | AUC | Brier | NLL | ECE |
|---|---|---|---|---|
| C (LR / MLP) | 0.928 / 0.936 | 0.083 / 0.082 | 0.264 / 0.256 | 0.012 / 0.022 |
| Q on Y=1, M target (LR / MLP) | 0.807 / 0.815 | 0.054 / 0.054 | 0.197 / 0.197 | 0.005 / 0.011 |
| Q3 score, M target (Y=1) | 0.707 | | | |
| U direct (LR / MLP), U target | 0.723 / 0.757 | 0.047 / 0.046 | 0.186 / 0.180 | 0.003 / 0.009 |
| Q·C (LR / MLP), U target | 0.746 / 0.751 | 0.046 / 0.046 | 0.181 / 0.183 | 0.001 / 0.012 |
| Q3 score, U target | 0.676 | | | |
| Q1 deviation / staleness / Q2 ungated, U target | 0.608 / 0.600 / 0.602 | | | |

**Ranking within a link-frame (the scheduler's decision).** The target is U, a truly-missing valid object.
- P@1 and P@4 use link-frames with at least K candidates.
- hit@1 uses link-frames that contain at least one positive.

| Score | P@1 | P@4 | hit@1 |
|---|---|---|---|
| Q3 | 0.151 | 0.111 | 0.219 |
| Q only (LR / MLP) | 0.110 / 0.136 | 0.104 / 0.122 | 0.159 / 0.197 |
| Q·C (LR / MLP) | 0.176 / 0.195 | 0.141 / 0.148 | 0.256 / 0.282 |
| U direct (LR / MLP) | 0.144 / 0.198 | 0.122 / 0.150 | 0.209 / 0.288 |
| C only | 0.012 | 0.013 | 0.018 |
| Q1 deviation / staleness | 0.045 / 0.048 | 0.044 / 0.043 | 0.065 / 0.070 |

On the Y=1 subset with target M, Q reaches hit@1 0.38 against 0.31 for Q3.

**Leave-one-logging-policy-out.** Test rows come from the held-out policy and the held-out scene fold.

| Held-out policy | Q AUC (LR / MLP) | Q3 AUC |
|---|---|---|
| Q0 | 0.817 / 0.826 | 0.734 |
| Q1 | 0.816 / 0.820 | 0.731 |
| Q3 | 0.758 / 0.731 | 0.658 |

- The margin over Q3 holds under a policy shift.
- The hardest held-out policy is Q3 itself. Its logs contain only links where Q3 already decided well.

**Reading.**
- Offline, the learned knowledge head ranks truly-missing objects better than the causal Q3 rule:
  - Q|Y AUC +0.10;
  - P@1 on the U target +0.03 to +0.05 with Q·C or U.
- Reliability is needed for ranking. Q alone ranks below Q3 on the U target (Q3 implicitly penalises tracks no
  receiver report supports), while Q·C ranks above it.
- The MLP direct joint head U ties with the factorised Q·C. LR U is worse than LR Q·C.
- Offline quality is not closed-loop performance. The closed-loop val grid (`iswm_qc_val_r0.json`) and the DAgger
  round are running.

**Largest LR coefficients (standardised features).**
- Q: ever_sent +0.72, hits −0.68, Q3 distance +0.57, detection score −0.55, frames since last send +0.54.
- C: detection score +1.53, hits +1.44.

**Caveat.** OBJ-T is in-sample on train scenes, so the variance features are optimistic. Phase 2 adds a val
cross-fit.
