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

## 2. Closed loop on UAV3D val, heads r0 (`runs/swarmwm/w0/iswm_qc_val_r0.json`)

> **Correction pending (09/12 evening).** In this run, `family()` pooled the LR variants (`-mlr`) with the MLP arms of
> the same rule. As a result, the matched-rate curves for **Lq and Lqc** mixed LR and MLP points, and so did every
> contrast that involves Lq or Lqc, including the learned factorial.
>
> Not affected:
> - Lu, L3c and Lc0 (no LR variants);
> - all oracle arms (Q0, Q0g, Q3, Q7x, Q7xg);
> - the oracle factorial.
>
> The fix is in iswm.py. The re-analysis of the same predictions is in `iswm_qc_val_r0fix.json`.
> The historical table below is superseded for affected contrasts by the corrected results in §3.

**Setup.**
- 30 val scenes, 120 arms, 300 scene-bootstrap draws.
- P, the receiver and the codec are fixed.
- Contrasts are taken at matched actual rate, by linear interpolation on each family's (kbit/s, metric) curve.
- Only rates inside every compared family's range are reported. Q7xg saturates near 1.1 kbit/s, so contrasts
  involving it use 1.0 kbit/s only.
- Learned arms use the MLP heads unless marked LR.

| Contrast (matched rate) | d1, 1.0 kbit/s: AP | d1, 1.5 kbit/s: AP / F1 / G4@p | rd, 1.5 kbit/s: AP / G4@p |
|---|---|---|---|
| Lqc − Q3 (Q5+C vs causal rule) | +0.0001 [−0.0003, +0.0005] | +0.0002 n.s. / +0.0008 n.s. / −0.025 [−0.038, −0.011] | −0.0001 n.s. / −0.037 |
| Lqc − L3c (Q5+C vs Q3+C) | +0.0001 n.s. | +0.0004 n.s. / −0.0017 / −0.036 | +0.0003 n.s. / −0.046 |
| Lq − Q3 | −0.0005 | −0.0003 n.s. / −0.0023 / −0.069 | −0.0009 / −0.089 |
| Lu − Lqc (direct joint vs factorised) | +0.0004 | +0.0005 [+0.0003, +0.0009] / +0.0017 / +0.023 | +0.0004 / +0.025 |
| Lu − Q3 | +0.0005 [+0.0000, +0.0009] | +0.0008 [+0.0003, +0.0011] / +0.0025 / −0.002 n.s. | +0.0004 n.s. / −0.012 n.s. |
| Lqc − Lq (adding C) | +0.0006 | +0.0006 / +0.0031 / +0.044 | +0.0009 / +0.052 |
| L3c − Q3 (adding C to Q3) | +0.0000 | −0.0002 n.s. / +0.0025 / +0.010 | −0.0003 n.s. / +0.009 n.s. |
| Lc0 − Q0 (C on periodic) | +0.0001 | +0.0001 / +0.0005 / +0.003 | +0.0001 / +0.003 |
| Q7x − Q3 (oracle knowledge) | +0.0047 | +0.0060 / +0.0057 / +0.067 | +0.0074 / +0.093 |
| Q7x − Lq | +0.0051 | +0.0063 / +0.0081 / +0.136 | +0.0084 / +0.182 |
| Q7xg − Lqc (1.0 kbit/s) | +0.0071 / G4 +0.163 | | rd 1.0 kbit/s: +0.0103 / +0.238 |

**Factorial, AP at 1.0 kbit/s.** I = J_QC − J_Q − J_C + J_0, bootstrapped directly.
- Oracle (Q0, Q0g, Q7x, Q7xg):
  - d1: C only 0.0000, Q only +0.0074, both +0.0100, I = +0.0026 [+0.0017, +0.0037].
  - rd: I = +0.0045 [+0.0029, +0.0062].
- Learned (Q0, Lc0, Lq, Lqc):
  - d1: C only +0.0001, Q only +0.0023, both +0.0029, I = +0.0005 [+0.0002, +0.0011].
  - rd: I = +0.0007 [+0.0002, +0.0012].
  - At 3.0 kbit/s the learned I is n.s.

**Reading.**
1. **The offline gain does not transfer to the closed loop.** The best learned arm, direct U (MLP), beats Q3 by
   +0.0005 to +0.0008 AP at d1. That is about 13% of the oracle gap at 1.5 kbit/s (η descriptive: Lu ≈ 0.13 at d1,
   ≈ 0.05 at rd). Its G4 effect is n.s.
2. **Q5+C does not beat Q3+C.** Lqc − L3c is n.s. on AP and negative on F1 and G4. This is the review's case
   "all learned arms do not clearly beat Q3": check the training objective, distribution shift and message
   interactions.
3. **Direct U beats factorised Q×C in the closed loop** on AP, F1 and G4, at both delays. Offline they tied. No
   architectural advantage for factorisation is supported here.
4. **Reliability matters inside the learned family.** Lqc − Lq is +0.0006 to +0.0009 AP and +0.04 to +0.05 G4.
   The learned knowledge × reliability interaction is positive at low rate but about five times smaller than the
   oracle one. The oracle interaction is the clearer result: knowledge plus reliability is super-additive when
   both are exact.
5. **The oracle gap remains about 0.006 to 0.010 AP.** The learned heads recover very little of it.

**Diagnosis (hypotheses, not yet tested).**
- (a) Ranking precision is the bottleneck. With a base rate of 6% for M|Y, P@1 ≈ 0.2 means about 80% of the bits
  still go to objects the receiver already has. The oracle's P@1 is about 1. A 0.15 → 0.20 gain is too small to
  move AP.
- (b) The features carry no receiver geometry. Whether the receiver lacks an object depends mostly on where it
  looks, and the only receiver-side signal now is i's past reports to j, which depend on i's own sending policy.
  A charged receiver footprint or pose summary is the obvious missing input.
- (c) Target mismatch. U = Y·M ignores arrival delay, redundancy with other senders in the same frame, and
  localisation value. The review proposes a counterfactual send/no-send utility target as the next step.
- (d) On-policy shift. Heads are trained on Q0, Q1 and Q3 logs. The DAgger-inspired aggregation round r1 is
  running on train scenes.

The OBJ-T in-sample caveat also applies. The primary correction will use out-of-fold OBJ-T predictions within the
train split. A val cross-fit is at most a labelled diagnostic, not the protocol.

## 3. Corrected r0 and overnight continuation (09/12 KST)

The r0 re-analysis from the saved dump completed on 30 val scenes. Selected effects at **1.5 kbit/s actual rate**
from `runs/swarmwm/w0/iswm_qc_val_r0fix.json` follow.

| Contrast | d1 ΔAP [95% CI] | d1 ΔG4@p [95% CI] | rd ΔAP [95% CI] |
|---|---:|---:|---:|
| Lqc − L3c | +0.00061 [+0.00003, +0.00092] | −0.0303 [−0.0433, −0.0166] | +0.00034 [−0.00030, +0.00080] |
| Lq − Q3 | −0.00022 [−0.00096, +0.00020] | −0.0611 [−0.0745, −0.0441] | −0.00069 [−0.00153, −0.00017] |
| Lu − Q3 | +0.00076 [+0.00035, +0.00110] | −0.0021 [−0.0136, +0.0124] | +0.00035 [−0.00011, +0.00087] |
| Q7x − Lu | +0.00524 [+0.00405, +0.00636] | +0.0687 [+0.0429, +0.0950] | +0.00709 [+0.00571, +0.00863] |

The corrected d1 comparison shows a small positive AP effect for Q5+C versus Q3+C and a drop in G4@p.
The direct utility head still captures about 13% of the d1 Q7x–Q3 AP gap at this rate. These are validation
comparisons with scene-bootstrap intervals. The remaining gap motivates the existing 1b and 1c checks.

- **r1.** Aggregation succeeded. The first training attempt failed because it concatenated legacy 30-column
  logs and extended 35-column logs. The r1 loader now selects their shared 30 columns; 1b/1c still read all 35.
  Recovery reuses the two existing train logs (1,421,270 rows across 70 scenes). See
  `runs/swarmwm/logs/qc_r1_recover.log`, `qc_train_r1_recover.log` and `iswm_qc_val_r1_recover.log`.
  Validation starts after training succeeds. r1 uses one validation worker and lower CPU priority alongside 1b/1c.
- **1b and 1c.** The existing launchers continue from their current stages. Their three seeds apply to offline
  evaluation. The final heads exported to the val grids use the first seed, as implemented in `qc_train2.py`.
  1c uses train-only scene folds for OBJ-T feature generation. Official test stays outside these runs.

## 4. r1 validation (10/12)

The recovery finished at 07:38 KST. The [r1 validation output](../../../runs/swarmwm/w0/iswm_qc_val_r1.json)
contains 60 arms on 30 val scenes. At **1.5 kbit/s actual rate**, direct utility (Lu) has the following effects
against Q3. Intervals use the scene bootstrap.

| Delay | ΔAP [95% CI] | ΔG4@p [95% CI] |
|---|---:|---:|
| One frame | +0.00096 [+0.00055, +0.00126] | −0.0081 [−0.0169, +0.0031] |
| Random 0/1/2 frames | +0.00063 [+0.00014, +0.00113] | −0.0169 [−0.0284, −0.0009] |

The AP gains are small. Recall for objects never seen by the receiver (G4) drops under random delay,
and the Q7x oracle still exceeds Lu by +0.00504 AP at one-frame delay and +0.00682 AP at random delay.
The precision reference for G4 is 0.59425 in r1 and 0.59881 in corrected r0, so each G4 contrast should
be interpreted within its own run.

## 5. Phase 1b and 1c validation (10/12)

Both fit configurations finished for each phase. The 80-arm validation grids covered the same 30 scenes
and completed at 14:56 KST for [1b](../../../runs/swarmwm/w0/iswm_qc1b_val.json) and 16:50 KST for
[1c](../../../runs/swarmwm/w0/iswm_qc1c_val.json). The table uses 1.5 kbit/s actual rate under random
0/1/2-frame delay. Footprint bits are charged and intervals use the scene bootstrap. G4@p is recall
at matched precision for objects the receiver never saw locally.

| Phase and contrast | ΔAP [95% CI] | ΔG4@p [95% CI] |
|---|---:|---:|
| 1b, counterfactual utility without footprint − Q3 | +0.00074 [+0.00032, +0.00133] | −0.0156 [−0.0383, +0.0058] |
| 1b, counterfactual utility with footprint − Q3 | +0.00106 [+0.00046, +0.00159] | −0.0404 [−0.0580, −0.0254] |
| 1c, counterfactual utility without footprint − Q3 | +0.00079 [+0.00039, +0.00122] | −0.0099 [−0.0272, +0.0067] |
| 1c, counterfactual utility with footprint − Q3 | +0.00051 [−0.00001, +0.00090] | −0.0632 [−0.0819, −0.0464] |
| 1c, counterfactual utility − direct utility (both without footprint) | +0.00012 [−0.00035, +0.00064] | +0.0066 [−0.0071, +0.0170] |
| Q7x privileged receiver knowledge − Q3 | +0.00744 [+0.00611, +0.00875] | +0.0931 [+0.0674, +0.1234] |

The out-of-fold run retains a small AP gain from learned selection. At this operating point, the
counterfactual target has no clear advantage over direct utility and the footprint arms lose G4 recall.
The oracle still indicates room to improve receiver-knowledge estimation. Closed-loop results use one
training seed and the official test split remains untouched.
