# W0-Coverage v2: actual codec, association fusion, 2×2 factorial, matched-precision and time-to-event metrics

Date 08/12 (night). UAV3D val, 30 scenes × 5 UAVs × 20 frames; the test split is untouched. This answers the review
of 6abd9bb4 (§a metrics, §b message accounting, §c factorial, §d et1 operating point).
- Code: `swarmbridge/experiments/swarmwm/w0/coverage2.py`; tests in `test_coverage2.py` (5 pass); tables are printed
  by `cov2_tables.py`.
- Run script: `runs/swarmwm/scripts/cov2_full.sh`. Results: `runs/swarmwm/w0/coverage2_val.json`.
- Log: `runs/swarmwm/logs/coverage2.log`.

**v1 rates are nominal.** The v1 report (`w0-coverage.md`) charged 72 bits per track update. That count had no
variance, timestamp or quantization, so its rates are nominal and are superseded by the v2 actual-codec numbers
below.

## 1. What changed from v1

| Item | v1 | v2 |
|---|---|---|
| Message | (p, v) charged 72 b; variance and timestamp sent but not charged | **Actual codec**: encode / serialize / decode.<br>Header 27 b: sender 3, ms timestamp 16 (wrap-resolved), count 8.<br>Update 66 b: type 1, id 9 (mod 512), position 2 × 15 b at 0.05 m, velocity 2 × 9 b at 0.1 m/s, std 2 × 4 b on a log2 half-octave grid.<br>Delete 10 b.<br>The receiver uses the decoded values only. No ID collisions occurred in val |
| Fusion | nearest estimate within 2.5 m, then CI | **association**: sender by sender, Hungarian on Mahalanobis distance (χ²₂ 99%, ≤ 4 m, registration variance 0.5 m² per axis) against the set fused so far, then CI. The v1 rule is kept as `-nn` |
| Delay | fixed 0/1/2 frames | plus **random** {0, 1, 2} per packet (`rd`), with an OOSM-aware rule (keep the newest sender timestamp) vs naive overwrite |
| Design | content and receiver memory changed together | **full 2 × 2**: sender content {CV, OBJ-T} × receiver memory {CV, OBJ-T}, × policy {full, et1, et3} × delay {d0, d1, d2} |
| Metrics | recall at 2 m per group; precision | Estimates are scored by −log tr(Σ), greedy 2 m matching in score order. Reported:<br>– AP and micro P / R / F1 over **all** cars;<br>– **recall per group at matched precision** (p = 0.616, the precision of the own-view O-OBJT arm);<br>– **Kaplan–Meier** discovery and reacquisition curves (censored at scene end);<br>– actual kbit/s per receiver |

A fusion bug was caught in the smoke run. One-to-one Hungarian assignment against own estimates left copies of the
same car from 3 other senders as an extra duplicate. Precision on 2 scenes was 0.42, against 0.56 for the v1 rule.
Associating sender by sender fixed it (0.60). A unit test now covers four senders reporting one car.

## 2. Results

AP is low in absolute terms because the denominator includes every GT car, and 70% of cars are detected by nobody
(G5).

| Arm | kbit/s per rx | AP | P | F1 | R@P G2 / G3 / G4 | KM discovery by 0.5 / 1 / 2 s | KM reacquisition by 0.5 / 1 / 2 s |
|---|---|---|---|---|---|---|---|
| O-KF | 0 | 0.205 | 0.674 | 0.359 | 0.775 / 0.054 / 0.160 | 0.37 / 0.61 / 0.80 | 0.17 / 0.30 / 0.42 |
| O-CV (CV memory) | 0 | 0.209 | 0.595 | 0.353 | 0.780 / 0.288 / 0.168 | 0.37 / 0.61 / 0.81 | 0.57 / 0.66 / 0.73 |
| **O-OBJT** (OBJ-T memory) | 0 | 0.212 | 0.616 | 0.361 | 0.811 / 0.476 / 0.167 | 0.37 / 0.61 / 0.81 | 0.69 / 0.76 / 0.83 |
| S-CV-CV-full-d1 | 27.4 | 0.191 | 0.507 | 0.349 | 0.819 / 0.348 / 0.418 | 0.54 / 0.80 / 0.95 | 0.79 / 0.84 / 0.88 |
| S-OBJT-OBJT-full-d0 | 27.4 | 0.217 | 0.536 | 0.363 | 0.896 / 0.486 / **0.585** | 0.68 / 0.93 / 0.98 | 0.87 / 0.89 / 0.92 |
| **S-OBJT-OBJT-full-d1** | 27.4 | 0.214 | 0.537 | 0.359 | 0.883 / 0.506 / **0.448** | 0.54 / 0.81 / 0.96 | 0.86 / 0.90 / 0.93 |
| S-OBJT-OBJT-full-d2 | 27.4 | 0.210 | 0.532 | 0.355 | 0.859 / 0.521 / 0.349 | 0.39 / 0.71 / 0.91 | 0.84 / 0.89 / 0.93 |
| S-OBJT-OBJT-full-rd | 27.4 | 0.214 | 0.524 | 0.358 | 0.886 / 0.510 / 0.506 | 0.59 / 0.87 / 0.96 | 0.88 / 0.91 / 0.94 |
| S-OBJT-OBJT-et1-d1 | 9.9 | 0.211 | 0.534 | 0.357 | 0.834 / 0.404 / 0.382 | 0.53 / 0.81 / 0.96 | 0.85 / 0.89 / 0.93 |
| S-OBJT-OBJT-et3-d1 | 5.6 | 0.212 | 0.519 | 0.352 | 0.804 / 0.356 / 0.354 | 0.54 / 0.81 / 0.96 | 0.82 / 0.87 / 0.92 |
| S-OBJT-OBJT-full-d1-nn (v1 fusion) | 27.4 | 0.217 | 0.522 | 0.358 | 0.905 / 0.518 / 0.480 | 0.56 / 0.82 / 0.97 | 0.88 / 0.91 / 0.94 |
| S-OBJT-OBJT-full-d1-loss30 | 27.4 | 0.213 | 0.511 | 0.354 | 0.876 / 0.502 / 0.430 | 0.52 / 0.80 / 0.95 | 0.86 / 0.90 / 0.93 |

All 45 arms are in the json, and `cov2_tables.py` prints them.

**Actual rates.**
- Full sharing: 27.4 kbit/s per receiver, against the nominal v1 figure of 29.9.
- et1: 9.9 kbit/s with OBJ-T content, 10.5 with CV content.
- et3: 5.6 and 6.2.

**Paired contrasts** (scene bootstrap, 150 resamples, 95% CI):

| Contrast | AP | F1 | G3 @ p | G4 @ p |
|---|---|---|---|---|
| **S-OBJT-OBJT-full-d0 − O-OBJT** (ideal sharing) | +0.005 [+0.003, +0.008] | +0.003 [−0.002, +0.006] | +0.011 (n.s.) | **+0.418 [+0.212, +0.452]** |
| **S-OBJT-OBJT-full-d1 − O-OBJT** | +0.001 (n.s.) | −0.001 (n.s.) | +0.030 (n.s.) | **+0.281 [+0.142, +0.319]** |
| S-OBJT-OBJT-full-d2 − O-OBJT | −0.002 (n.s.) | −0.006 [−0.010, −0.002] | +0.045 (n.s.) | +0.182 [+0.090, +0.212] |
| S-OBJT-OBJT-et1-d1 − S-OBJT-OBJT-full-d1 | −0.002 [−0.005, −0.001] | −0.002 | −0.102 [−0.121, −0.033] | −0.066 [−0.091, −0.013] |
| S-OBJT-OBJT-et3-d1 − S-OBJT-OBJT-full-d1 | −0.002 | −0.007 | −0.150 [−0.178, −0.090] | −0.094 [−0.115, −0.043] |
| S-OBJT-OBJT-full-rd − same, naive OOSM | +0.000 | +0.000 | +0.003 (n.s.) | +0.003 (n.s.) |
| S-OBJT-OBJT-full-d1 assoc − nn | −0.004 [−0.005, −0.002] | +0.002 [+0.001, +0.003] | −0.012 (n.s.) | −0.032 [−0.068, −0.024] |

**2 × 2 factorial** (effects as half-differences, from the pooled point estimates; content = sender, memory =
receiver):

| Policy-delay | AP: content / memory / interaction | G3 @ p: content / memory / interaction | G4 @ p: content / memory / interaction |
|---|---|---|---|
| full-d0 | +0.008 / +0.001 / +0.002 | +0.060 / +0.066 / +0.040 | −0.017 / +0.001 / +0.003 |
| full-d1 | +0.022 / +0.002 / +0.002 | +0.098 / +0.060 / +0.026 | +0.028 / +0.002 / +0.002 |
| full-d2 | +0.021 / +0.002 / +0.001 | +0.125 / +0.085 / +0.033 | +0.042 / +0.003 / +0.001 |
| et1-d1 | +0.024 / +0.002 / +0.002 | +0.059 / +0.094 / +0.047 | +0.014 / +0.004 / +0.007 |
| et3-d1 | +0.016 / +0.003 / +0.001 | +0.036 / +0.120 / +0.064 | +0.009 / +0.008 / +0.007 |
| et3-d2 | +0.011 / +0.003 / +0.001 | +0.057 / +0.155 / +0.069 | +0.024 / +0.009 / +0.010 |

Single-factor contrasts with CIs are in the json. For example, at full-d1, OBJ-T content with CV memory minus CV/CV
gives AP +0.020 [+0.015, +0.026] and G3 +0.085 [+0.048, +0.116].

## 3. Reading

1. **Population level vs subgroup level.**
   - Over all cars, sharing adds almost nothing at the receiver: AP +0.005 at d0, +0.001 (n.s.) at d1, −0.002 at d2;
     F1 −0.006 to +0.003.
   - The large gain sits in the receiver-unobserved, teammate-observed subgroup. G4 recall at matched precision goes
     from 0.17 to 0.59 (d0), 0.45 (d1) and 0.35 (d2). KM discovery by 1 s goes from 0.61 to 0.93 (d0) and 0.81 (d1).
   - Received estimates add roughly as many false positives (stale, mis-associated or duplicate) as true positives.
     G4 is 2.8% of cases, and 70% of cars are seen by nobody.
   - The v1 statement "communication matters a lot on complementary views" holds **only for that subgroup** and for
     discovery latency. It does not hold for the receiver's overall picture. Any claim must name the population.
2. **Delay binds; OOSM handling and loss barely matter at these delays.**
   - Each frame of delay (≈ 0.42 s) costs about 0.10–0.14 of G4 recall at matched precision.
   - Random delay with OOSM-aware vs naive fusion: identical (+0.000). With ≤ 2 frames and whole-track messages, out
     of sequence arrivals are rare and nearly harmless.
   - 30% loss at d1 costs about 0.02 of G4.
3. **Sender content and receiver memory do different jobs, with a small positive interaction.**
   - OBJ-T content raises AP by about 0.02 at d ≥ 1 for every policy. The received extrapolations are more accurate,
     so fewer stale false positives. Its G4 effect grows with delay (+0.03 at d1, +0.04 at d2) and is slightly
     negative at d0.
   - OBJ-T receiver memory mainly raises G3 (reacquisition): +0.06 to +0.16 on top of the content effect.
   - The interaction on G3 is positive everywhere (+0.03 to +0.07). It is largest under event triggering, where the
     receiver must coast for longer between messages.
   - v1 confounded these two effects. They are now separated.
4. **The et1 / et3 operating points look worse at matched precision than in v1.**
   - Sending on 1 m (or 3 m) deviation cuts bits by 64% (80%).
   - It costs 0.07 (0.09) of G4 and 0.10 (0.15) of G3 recall at matched precision. That is about a quarter (a third)
     of the d1 sharing gain on G4.
   - The v1 reading "et3 keeps most of the gain at 6.1 kbit/s" was based on full-set recall. At matched precision the
     loss is visible. et1 is kept as the operating point, per the review.
5. **Association fusion is not better than the v1 rule on recall at matched precision.**
   - Association has higher full-set precision and F1 (+0.002).
   - It has lower AP (−0.004) and lower G4 at matched precision (−0.032). A likely mechanism, not yet
     tested: the Mahalanobis gate rejects some true cross-sender matches under delay, so both copies stay in the set
     with low scores, where the nn rule would merge them.
   - Neither rule is a strong tracker-level fusion. G-W2 (AMOTA) and the ISWM-lite arms use association; nn stays as
     a sensitivity arm.

## 4. Limitations

- Groups are defined from detections and GT ids. G4 means "not yet detected by the receiver", not geometrically
  occluded.
- Recall at matched precision is a step function of the score threshold. Its bootstrap CIs are wide and asymmetric,
  and some point estimates sit near a CI edge. AP and F1 are the smoother population statistics.
- Fixed delays are a sensitivity test. The random-delay arm is the closer stand-in for a link, but it is not a link
  simulation.
- Single OBJ-T seed. 150 bootstrap resamples. Factorial effects are computed from point estimates only.
- Bits are counted per unicast link. A broadcast would cost a quarter per sender.

## 5. Consequences

- **The value of communication on UAV3D is concentrated in discovery and reacquisition of receiver-unobserved cars.**
  For a receiver's whole picture it is about zero, because precision costs offset recall gains.
  - So a send rule should target the subgroup the receiver lacks, which is the ISWM / receiver-aware question.
  - It should also not inject low-quality estimates (precision).
- **ISWM-lite** (`iswm-lite-design.md`, `iswm.py`; 138-arm val grid queued) tests exactly this:
  - classical send rules (periodic, event trigger, DHD-style, DEC-COMM-like, delay-aware ledger) vs privileged
    knowledge oracles at matched bits;
  - first gate: oracle-current vs oracle-at-arrival;
  - a 1-scene smoke run already shows the at-arrival oracle at 1.5 kbit/s matching the AP of full sharing at
    27 kbit/s with higher precision.
- The precision side needs a false-track signal on the sender (the Q7g/Q8g oracles isolate that headroom) and a
  tracker-level check (G-W2).

## 6. Seed robustness and 500-draw factorial bootstrap (09/12)

**Runs.** `runs/swarmwm/scripts/resume_0912.sh` (after the machine shutdown), both via `cov2_run.sh`:
- `runs/swarmwm/w0/coverage2_val_b500.json`: OBJ-T seed 0 (`run1/objt_s0.pt`), all 45 arms, **500** scene-bootstrap
  draws. It adds `factorial_boot`: a direct scene bootstrap of the three factorial terms for AP, F1, G3 @ p and
  G4 @ p, for every policy x delay. Per-scene records are dumped to `~/work/swarmwm/w0/coverage2_val.pkl.gz` (WSL).
- `runs/swarmwm/w0/coverage2_val_s1.json`: OBJ-T **seed 1** (`run1/objt_s1.pt`), 19 arms: O-KF, O-CV, O-OBJT and
  S-{CV,OBJT}-{CV,OBJT}-{full,et1}-{d1,d2}, **300** draws.
- Logs: `runs/swarmwm/logs/coverage2_b500.log`, `coverage2_s1.log` (both `exit 0`).

Arm names are S-<sender content model>-<receiver memory model>-<policy>-<delay>. Factorial terms, as in
`coverage2.py`:
- sender = ½[(OBJT,CV) − (CV,CV) + (OBJT,OBJT) − (CV,OBJT)], i.e. OBJ-T vs CV content, averaged over the two
  receiver memories;
- receiver = the same with the roles swapped (OBJ-T vs CV memory);
- interaction = (OBJT,OBJT) − (OBJT,CV) − (CV,OBJT) + (CV,CV). This is the full double difference, not halved.

Every run draws its resamples from `default_rng(0)` over the same scene order. So the 150-draw run (section 2), the
500-draw run and the 300-draw seed-1 run use nested sets of the same scene resamples: the first 150 / 300 of the 500.

### 6.1 Factorial terms with 500-draw CIs (seed 0)

95% scene-bootstrap CI. **\*** marks a CI that excludes 0. The point estimates are identical to the 150-draw run and
to the point-estimate table in section 2 (same data; the bootstrap does not change them). That table had no CIs.

| Policy-delay | Term | AP | F1 | G3 @ p | G4 @ p |
|---|---|---|---|---|---|
| full-d0 | sender | +0.0076 [+0.0047, +0.0111] * | +0.0021 [+0.0015, +0.0026] * | +0.060 [+0.014, +0.072] * | -0.017 [-0.048, -0.003] * |
| full-d0 | receiver | +0.0009 [-0.0004, +0.0023] | +0.0053 [+0.0039, +0.0069] * | +0.066 [+0.036, +0.178] * | +0.001 [-0.007, +0.016] |
| full-d0 | interaction | +0.0023 [+0.0011, +0.0033] * | +0.0003 [+0.0000, +0.0007] * | +0.040 [-0.009, +0.053] | +0.003 [-0.002, +0.048] |
| full-d1 | sender | +0.0215 [+0.0155, +0.0268] * | +0.0058 [+0.0043, +0.0075] * | +0.098 [+0.059, +0.118] * | +0.028 [-0.007, +0.054] |
| full-d1 | receiver | +0.0016 [+0.0005, +0.0028] * | +0.0051 [+0.0037, +0.0068] * | +0.060 [+0.034, +0.154] * | +0.002 [-0.003, +0.009] |
| full-d1 | interaction | +0.0021 [+0.0010, +0.0031] * | +0.0002 [-0.0002, +0.0007] | +0.026 [-0.011, +0.049] | +0.002 [-0.004, +0.024] |
| full-d2 | sender | +0.0208 [+0.0131, +0.0275] * | +0.0092 [+0.0069, +0.0119] * | +0.125 [+0.092, +0.173] * | +0.042 [+0.021, +0.063] * |
| full-d2 | receiver | +0.0020 [+0.0007, +0.0033] * | +0.0050 [+0.0035, +0.0065] * | +0.085 [+0.044, +0.129] * | +0.003 [+0.000, +0.010] * |
| full-d2 | interaction | +0.0012 [+0.0003, +0.0023] * | -0.0001 [-0.0006, +0.0005] | +0.033 [-0.028, +0.055] | +0.001 [-0.004, +0.018] |
| et1-d0 | sender | +0.0187 [+0.0139, +0.0229] * | +0.0022 [+0.0013, +0.0031] * | +0.025 [-0.014, +0.041] | -0.048 [-0.074, +0.054] |
| et1-d0 | receiver | +0.0017 [+0.0002, +0.0033] * | +0.0056 [+0.0041, +0.0073] * | +0.085 [+0.054, +0.186] * | +0.005 [-0.002, +0.014] |
| et1-d0 | interaction | +0.0026 [+0.0013, +0.0036] * | +0.0005 [+0.0001, +0.0009] * | +0.053 [-0.005, +0.075] | +0.010 [-0.001, +0.035] |
| et1-d1 | sender | +0.0243 [+0.0169, +0.0307] * | +0.0064 [+0.0047, +0.0083] * | +0.059 [+0.031, +0.088] * | +0.014 [-0.010, +0.125] |
| et1-d1 | receiver | +0.0023 [+0.0009, +0.0038] * | +0.0056 [+0.0040, +0.0073] * | +0.094 [+0.059, +0.176] * | +0.004 [+0.001, +0.014] * |
| et1-d1 | interaction | +0.0016 [+0.0008, +0.0023] * | +0.0004 [-0.0001, +0.0010] | +0.047 [-0.023, +0.072] | +0.007 [-0.002, +0.018] |
| et1-d2 | sender | +0.0203 [+0.0121, +0.0253] * | +0.0094 [+0.0067, +0.0122] * | +0.072 [+0.052, +0.109] * | +0.034 [-0.008, +0.046] |
| et1-d2 | receiver | +0.0031 [+0.0017, +0.0047] * | +0.0057 [+0.0041, +0.0075] * | +0.142 [+0.077, +0.186] * | +0.012 [+0.002, +0.014] * |
| et1-d2 | interaction | +0.0006 [-0.0000, +0.0011] | +0.0002 [-0.0005, +0.0009] | +0.069 [-0.020, +0.083] | +0.013 [-0.005, +0.015] |
| et3-d0 | sender | +0.0154 [+0.0102, +0.0196] * | +0.0032 [+0.0020, +0.0045] * | +0.008 [-0.007, +0.029] | -0.040 [-0.113, -0.003] * |
| et3-d0 | receiver | +0.0027 [+0.0011, +0.0044] * | +0.0061 [+0.0045, +0.0080] * | +0.109 [+0.076, +0.216] * | +0.009 [+0.003, +0.028] * |
| et3-d0 | interaction | +0.0020 [+0.0010, +0.0028] * | +0.0007 [+0.0004, +0.0011] * | +0.061 [+0.011, +0.085] * | +0.011 [+0.000, +0.041] * |
| et3-d1 | sender | +0.0164 [+0.0106, +0.0201] * | +0.0078 [+0.0058, +0.0100] * | +0.036 [+0.023, +0.065] * | +0.009 [-0.041, +0.029] |
| et3-d1 | receiver | +0.0031 [+0.0015, +0.0048] * | +0.0059 [+0.0043, +0.0077] * | +0.120 [+0.081, +0.211] * | +0.008 [+0.002, +0.020] * |
| et3-d1 | interaction | +0.0009 [+0.0004, +0.0017] * | +0.0008 [+0.0003, +0.0014] * | +0.064 [+0.021, +0.087] * | +0.007 [-0.001, +0.025] |
| et3-d2 | sender | +0.0105 [+0.0062, +0.0134] * | +0.0112 [+0.0083, +0.0143] * | +0.057 [+0.031, +0.077] * | +0.024 [-0.019, +0.041] |
| et3-d2 | receiver | +0.0034 [+0.0017, +0.0052] * | +0.0058 [+0.0042, +0.0077] * | +0.155 [+0.096, +0.227] * | +0.009 [+0.002, +0.015] * |
| et3-d2 | interaction | +0.0006 [-0.0002, +0.0010] | +0.0007 [-0.0000, +0.0016] | +0.069 [+0.004, +0.081] * | +0.010 [-0.003, +0.019] |

What holds with CIs, and what changes against the reading in section 3, item 3:
- **Sender content (OBJ-T vs CV), AP: holds.** +0.010 to +0.024, the CI excludes 0 in all 9 cells. F1 +0.002 to
  +0.011, also 9 / 9. G3 @ p is positive in all 9 cells and excludes 0 in 7 (not et1-d0, et3-d0).
- **Sender content, G4 @ p: weaker than section 3, item 3 said.** The CI excludes 0 only at full-d2 (+0.042
  [+0.021, +0.063]). At full-d1 it is +0.028 [−0.007, +0.054], not significant. At d0 the effect is negative, and
  significantly so for full-d0 (−0.017 [−0.048, −0.003]) and et3-d0 (−0.040 [−0.113, −0.003]). So "its G4 effect
  grows with delay" is supported as a sign pattern (negative at d0, positive at d2), but at d1 the effect is not
  distinguishable from 0.
- **Receiver memory (OBJ-T vs CV), G3 @ p: holds.** +0.060 to +0.155, 9 / 9 CIs exclude 0. It is generally larger
  at longer delay and under event triggering (full 0.06-0.09, et1 0.09-0.14, et3 0.11-0.16). AP +0.001 to +0.003 (8 / 9, not full-d0). F1 +0.005 to +0.006 (9 / 9).
  G4 @ p +0.001 to +0.012 (6 / 9; not full-d0, full-d1, et1-d0).
- **Interaction, G3 @ p: only partly supported.** The point estimate is positive in all 9 cells (+0.026 to +0.069),
  as section 3, item 3 said. But the CI excludes 0 only for et3 (d0 +0.061, d1 +0.064, d2 +0.069). For full and et1 the CIs
  include 0. The statement "positive everywhere" should read "positive point estimate everywhere, significant only
  with et3", which is the policy with the longest receiver coasting between messages.
- **Interaction, AP:** small and positive (+0.0006 to +0.0026), CI excludes 0 in 7 / 9 (not et1-d2, et3-d2).
  **Interaction, G4 @ p:** +0.001 to +0.013, significant only at et3-d0 (+0.011 [+0.000, +0.041], at the CI edge).

**Paired contrasts, 500 vs 150 draws.** For all 40 contrasts and 4 metrics, the point estimates are unchanged. The
headline contrasts of section 2 keep their conclusions with 500 draws. Their 500-draw CIs:
- S-OBJT-OBJT-full-d0 − O-OBJT: AP +0.005 [+0.003, +0.008], G4 @ p +0.418 [+0.223, +0.459];
- S-OBJT-OBJT-full-d1 − O-OBJT: AP +0.001 [−0.000, +0.005], G4 @ p +0.281 [+0.151, +0.321];
- S-OBJT-OBJT-full-d2 − O-OBJT: F1 −0.006 [−0.010, −0.002], G4 @ p +0.182 [+0.100, +0.218];
- S-OBJT-OBJT-et1-d1 − S-OBJT-OBJT-full-d1: G3 @ p −0.102 [−0.120, −0.028], G4 @ p −0.066 [−0.092, −0.012];
- S-OBJT-OBJT-et3-d1 − S-OBJT-OBJT-full-d1: G3 @ p −0.150 [−0.182, −0.086], G4 @ p −0.094 [−0.113, −0.041];
- OOSM-aware − naive (rd): G3 / G4 @ p +0.003 (both n.s.);
- association − nn (full-d1): AP −0.004 [−0.005, −0.002], G4 @ p −0.032 [−0.068, −0.024].

Five of the 160 contrast x metric cells change significance between 150 and 500 draws. All five have a CI bound
within 0.005 of 0 at 500 draws. Only the first changes a statement of section 3 (item 3):
- S-OBJT-OBJT-full-d1 − S-CV-CV-full-d1, G4 @ p: +0.030 [+0.001, +0.148] → [−0.005, +0.056], now not significant;
- S-OBJT-CV-et1-d1 − S-CV-CV-et1-d1, G3 @ p: +0.036, now [+0.002, +0.082];
- S-OBJT-OBJT-et1-d2 − S-CV-CV-et1-d2, G4 @ p: +0.046, now [+0.000, +0.054];
- S-OBJT-OBJT-et1-d2 − O-OBJT, AP: −0.002, now [−0.004, +0.000];
- S-CV-OBJT-et3-d0 − S-CV-CV-et3-d0, AP: +0.002, now [+0.000, +0.003].

The 500-draw numbers supersede the 150-draw CIs in section 2 where they differ.

### 6.2 Seed 0 vs seed 1 (OBJ-T model seed)

Only the OBJ-T checkpoint changes. Detections, tracks, codec, scenes and the CV / KF models are the same. The matched
precision target p comes from O-OBJT, so it moves slightly (0.6164 → 0.6161).

**Arms.** Seed 0 from the 500-draw run, seed 1 from the seed-1 run.

| Arm | kbit/s s0 / s1 | AP s0 / s1 | F1 s0 / s1 | G3 @ p s0 / s1 | G4 @ p s0 / s1 |
|---|---|---|---|---|---|
| O-KF | 0.0 / 0.0 | 0.205 / 0.205 | 0.359 / 0.359 | 0.054 / 0.054 | 0.160 / 0.160 |
| O-CV | 0.0 / 0.0 | 0.209 / 0.209 | 0.353 / 0.353 | 0.288 / 0.288 | 0.168 / 0.168 |
| O-OBJT | 0.0 / 0.0 | 0.212 / 0.213 | 0.361 / 0.361 | 0.476 / 0.478 | 0.167 / 0.166 |
| S-CV-CV-full-d1 | 27.4 / 27.4 | 0.191 / 0.191 | 0.349 / 0.349 | 0.348 / 0.348 | 0.418 / 0.418 |
| S-CV-OBJT-full-d1 | 27.4 / 27.4 | 0.191 / 0.191 | 0.354 / 0.354 | 0.395 / 0.392 | 0.419 / 0.419 |
| S-OBJT-CV-full-d1 | 27.4 / 27.4 | 0.211 / 0.211 | 0.354 / 0.354 | 0.433 / 0.432 | 0.445 / 0.445 |
| S-OBJT-OBJT-full-d1 | 27.4 / 27.4 | 0.214 / 0.214 | 0.359 / 0.360 | 0.506 / 0.502 | 0.448 / 0.450 |
| S-CV-CV-full-d2 | 27.4 / 27.4 | 0.187 / 0.187 | 0.341 / 0.341 | 0.311 / 0.312 | 0.304 / 0.304 |
| S-CV-OBJT-full-d2 | 27.4 / 27.4 | 0.189 / 0.189 | 0.346 / 0.346 | 0.379 / 0.377 | 0.307 / 0.308 |
| S-OBJT-CV-full-d2 | 27.4 / 27.4 | 0.207 / 0.207 | 0.350 / 0.350 | 0.419 / 0.415 | 0.345 / 0.345 |
| S-OBJT-OBJT-full-d2 | 27.4 / 27.4 | 0.210 / 0.210 | 0.355 / 0.355 | 0.521 / 0.521 | 0.349 / 0.351 |
| S-CV-CV-et1-d1 | 10.5 / 10.5 | 0.185 / 0.185 | 0.345 / 0.345 | 0.251 / 0.251 | 0.364 / 0.364 |
| S-CV-OBJT-et1-d1 | 10.5 / 10.5 | 0.186 / 0.187 | 0.351 / 0.351 | 0.321 / 0.320 | 0.364 / 0.365 |
| S-OBJT-CV-et1-d1 | 9.9 / 9.9 | 0.208 / 0.208 | 0.351 / 0.351 | 0.287 / 0.285 | 0.375 / 0.376 |
| S-OBJT-OBJT-et1-d1 | 9.9 / 9.9 | 0.211 / 0.212 | 0.357 / 0.357 | 0.404 / 0.400 | 0.382 / 0.381 |
| S-CV-CV-et1-d2 | 10.5 / 10.5 | 0.187 / 0.187 | 0.337 / 0.337 | 0.204 / 0.204 | 0.261 / 0.261 |
| S-CV-OBJT-et1-d2 | 10.5 / 10.5 | 0.190 / 0.190 | 0.343 / 0.343 | 0.311 / 0.306 | 0.267 / 0.267 |
| S-OBJT-CV-et1-d2 | 9.9 / 9.9 | 0.207 / 0.207 | 0.346 / 0.346 | 0.241 / 0.243 | 0.288 / 0.291 |
| S-OBJT-OBJT-et1-d2 | 9.9 / 9.9 | 0.210 / 0.210 | 0.352 / 0.352 | 0.417 / 0.414 | 0.307 / 0.308 |

- Check: the arms without OBJ-T (O-KF, O-CV, S-CV-CV-*) have identical AP and F1 in the two runs. Their recall at
  matched precision moves by ≤ 0.001 only because p moved.
- Arms with OBJ-T content or memory: the largest seed difference is AP 0.0001, F1 0.0002, G3 @ p 0.005 and
  G4 @ p 0.003.

**Factorial terms, seed 0 (500 draws) vs seed 1 (300 draws).** **\*** = CI excludes 0.

| Policy-delay | Term | AP s0 | AP s1 | G3 @ p s0 | G3 @ p s1 | G4 @ p s0 | G4 @ p s1 |
|---|---|---|---|---|---|---|---|
| full-d1 | sender | +0.0215 [+0.0155, +0.0268] * | +0.0215 [+0.0162, +0.0268] * | +0.098 [+0.059, +0.118] * | +0.097 [+0.063, +0.122] * | +0.028 [-0.007, +0.054] | +0.029 [-0.005, +0.052] |
| full-d1 | receiver | +0.0016 [+0.0005, +0.0028] * | +0.0016 [+0.0007, +0.0026] * | +0.060 [+0.034, +0.154] * | +0.057 [+0.034, +0.147] * | +0.002 [-0.003, +0.009] | +0.003 [-0.002, +0.007] |
| full-d1 | interaction | +0.0021 [+0.0010, +0.0031] * | +0.0020 [+0.0009, +0.0029] * | +0.026 [-0.011, +0.049] | +0.027 [-0.010, +0.047] | +0.002 [-0.004, +0.024] | +0.004 [-0.003, +0.022] |
| full-d2 | sender | +0.0208 [+0.0131, +0.0275] * | +0.0208 [+0.0131, +0.0281] * | +0.125 [+0.092, +0.173] * | +0.124 [+0.089, +0.164] * | +0.042 [+0.021, +0.063] * | +0.042 [+0.019, +0.062] * |
| full-d2 | receiver | +0.0020 [+0.0007, +0.0033] * | +0.0022 [+0.0009, +0.0032] * | +0.085 [+0.044, +0.129] * | +0.085 [+0.047, +0.125] * | +0.003 [+0.000, +0.010] * | +0.005 [+0.001, +0.012] * |
| full-d2 | interaction | +0.0012 [+0.0003, +0.0023] * | +0.0012 [+0.0003, +0.0024] * | +0.033 [-0.028, +0.055] | +0.041 [-0.033, +0.057] | +0.001 [-0.004, +0.018] | +0.002 [-0.003, +0.018] |
| et1-d1 | sender | +0.0243 [+0.0169, +0.0307] * | +0.0242 [+0.0173, +0.0307] * | +0.059 [+0.031, +0.088] * | +0.057 [+0.020, +0.084] * | +0.014 [-0.010, +0.125] | +0.014 [-0.008, +0.113] |
| et1-d1 | receiver | +0.0023 [+0.0009, +0.0038] * | +0.0024 [+0.0011, +0.0038] * | +0.094 [+0.059, +0.176] * | +0.092 [+0.063, +0.173] * | +0.004 [+0.001, +0.014] * | +0.003 [+0.001, +0.012] * |
| et1-d1 | interaction | +0.0016 [+0.0008, +0.0023] * | +0.0016 [+0.0007, +0.0024] * | +0.047 [-0.023, +0.072] | +0.046 [-0.017, +0.082] | +0.007 [-0.002, +0.018] | +0.004 [-0.002, +0.016] |
| et1-d2 | sender | +0.0203 [+0.0121, +0.0253] * | +0.0202 [+0.0125, +0.0253] * | +0.072 [+0.052, +0.109] * | +0.074 [+0.047, +0.115] * | +0.034 [-0.008, +0.046] | +0.035 [-0.010, +0.046] |
| et1-d2 | receiver | +0.0031 [+0.0017, +0.0047] * | +0.0031 [+0.0019, +0.0045] * | +0.142 [+0.077, +0.186] * | +0.137 [+0.081, +0.177] * | +0.012 [+0.002, +0.014] * | +0.012 [+0.003, +0.014] * |
| et1-d2 | interaction | +0.0006 [-0.0000, +0.0011] | +0.0006 [-0.0000, +0.0011] | +0.069 [-0.020, +0.083] | +0.069 [-0.015, +0.089] | +0.013 [-0.005, +0.015] | +0.012 [-0.004, +0.017] |

F1 terms (same layout):

| Policy-delay | Term | F1 s0 | F1 s1 |
|---|---|---|---|
| full-d1 | sender | +0.0058 [+0.0043, +0.0075] * | +0.0060 [+0.0044, +0.0077] * |
| full-d1 | receiver | +0.0051 [+0.0037, +0.0068] * | +0.0051 [+0.0038, +0.0067] * |
| full-d1 | interaction | +0.0002 [-0.0002, +0.0007] | +0.0003 [-0.0001, +0.0008] |
| full-d2 | sender | +0.0092 [+0.0069, +0.0119] * | +0.0092 [+0.0068, +0.0118] * |
| full-d2 | receiver | +0.0050 [+0.0035, +0.0065] * | +0.0052 [+0.0038, +0.0068] * |
| full-d2 | interaction | -0.0001 [-0.0006, +0.0005] | +0.0000 [-0.0006, +0.0008] |
| et1-d1 | sender | +0.0064 [+0.0047, +0.0083] * | +0.0063 [+0.0045, +0.0081] * |
| et1-d1 | receiver | +0.0056 [+0.0040, +0.0073] * | +0.0057 [+0.0042, +0.0073] * |
| et1-d1 | interaction | +0.0004 [-0.0001, +0.0010] | +0.0006 [+0.0001, +0.0013] * |
| et1-d2 | sender | +0.0094 [+0.0067, +0.0122] * | +0.0094 [+0.0068, +0.0122] * |
| et1-d2 | receiver | +0.0057 [+0.0041, +0.0075] * | +0.0057 [+0.0042, +0.0074] * |
| et1-d2 | interaction | +0.0002 [-0.0005, +0.0009] | +0.0003 [-0.0004, +0.0011] |

**Key contrasts, both seeds.**

| Contrast | Seed | AP | F1 | G3 @ p | G4 @ p |
|---|---|---|---|---|---|
| O-OBJT − O-CV | 0 | +0.0038 [+0.0023, +0.0058] * | +0.0078 [+0.0057, +0.0100] * | +0.188 [+0.136, +0.273] * | -0.001 [-0.004, +0.003] |
| O-OBJT − O-CV | 1 | +0.0040 [+0.0023, +0.0059] * | +0.0078 [+0.0058, +0.0099] * | +0.190 [+0.137, +0.272] * | -0.002 [-0.006, +0.002] |
| S-OBJT-OBJT-full-d1 − O-OBJT | 0 | +0.0013 [-0.0003, +0.0045] | -0.0010 [-0.0054, +0.0026] | +0.030 [-0.006, +0.158] | +0.281 [+0.151, +0.321] * |
| S-OBJT-OBJT-full-d1 − O-OBJT | 1 | +0.0012 [-0.0005, +0.0043] | -0.0009 [-0.0052, +0.0030] | +0.024 [-0.011, +0.158] | +0.283 [+0.151, +0.324] * |
| S-OBJT-OBJT-full-d2 − O-OBJT | 0 | -0.0023 [-0.0036, +0.0009] | -0.0055 [-0.0099, -0.0019] * | +0.045 [-0.023, +0.136] | +0.182 [+0.100, +0.218] * |
| S-OBJT-OBJT-full-d2 − O-OBJT | 1 | -0.0024 [-0.0036, +0.0008] | -0.0054 [-0.0097, -0.0015] * | +0.043 [-0.024, +0.127] | +0.184 [+0.097, +0.218] * |
| S-OBJT-OBJT-et1-d1 − O-OBJT | 0 | -0.0009 [-0.0024, +0.0020] | -0.0033 [-0.0080, +0.0006] | -0.072 [-0.094, +0.119] | +0.215 [+0.077, +0.293] * |
| S-OBJT-OBJT-et1-d1 − O-OBJT | 1 | -0.0010 [-0.0024, +0.0021] | -0.0033 [-0.0080, +0.0007] | -0.078 [-0.102, +0.114] | +0.215 [+0.079, +0.293] * |
| S-OBJT-OBJT-et1-d2 − O-OBJT | 0 | -0.0023 [-0.0035, +0.0003] | -0.0083 [-0.0132, -0.0042] * | -0.058 [-0.110, +0.096] | +0.140 [+0.045, +0.194] * |
| S-OBJT-OBJT-et1-d2 − O-OBJT | 1 | -0.0025 [-0.0036, +0.0003] | -0.0082 [-0.0131, -0.0040] * | -0.064 [-0.113, +0.089] | +0.142 [+0.045, +0.191] * |
| S-OBJT-OBJT-et1-d1 − S-OBJT-OBJT-full-d1 | 0 | -0.0023 [-0.0044, -0.0007] * | -0.0022 [-0.0030, -0.0016] * | -0.102 [-0.120, -0.028] * | -0.066 [-0.092, -0.012] * |
| S-OBJT-OBJT-et1-d1 − S-OBJT-OBJT-full-d1 | 1 | -0.0023 [-0.0043, -0.0009] * | -0.0024 [-0.0031, -0.0018] * | -0.102 [-0.124, -0.031] * | -0.068 [-0.087, -0.017] * |

**Agreement.**
- Factorial: 48 term x metric cells (4 policy-delays x 3 terms x 4 metrics). Same sign in 47. The exception is the
  full-d2 F1 interaction (−0.00005 vs +0.00005), which is 0 in both seeds. Same significance in 47. The exception is
  the et1-d1 F1 interaction: +0.0004 [−0.0001, +0.0010] vs +0.0006 [+0.0001, +0.0013]. The largest point difference
  is AP 0.0001, F1 0.0002, G3 @ p 0.008 and G4 @ p 0.003. All 48 pairs of CIs overlap.
- Contrasts: 19 contrasts x 4 metrics = 76 cells. Same significance in 72. The 4 changes are all at a CI edge:
  S-OBJT-CV-et1-d1 − S-CV-CV-et1-d1 G3 @ p ([+0.002, +0.082] vs [−0.013, +0.071]),
  S-CV-OBJT-et1-d1 − S-CV-CV-et1-d1 AP ([−0.0001, +0.0031] vs [+0.0001, +0.0031]),
  S-OBJT-OBJT-et1-d1 − S-CV-CV-et1-d1 G4 @ p ([−0.002, +0.153] vs [+0.000, +0.133]) and
  S-OBJT-OBJT-et1-d2 − S-CV-CV-et1-d2 G4 @ p ([+0.000, +0.054] vs [−0.001, +0.055]).

**Seed-robust (same sign, overlapping CIs, same significance in both seeds):**
- sender content raises AP by about +0.02 and F1 by +0.006 to +0.009 at d1 and d2, for full and et1;
- sender content raises G3 @ p (+0.06 to +0.13), and G4 @ p at full-d2 (+0.042);
- receiver memory raises G3 @ p (+0.06 to +0.14) and F1 (+0.005), with small AP gains (+0.002 to +0.003);
- a small positive AP interaction at full-d1, full-d2 and et1-d1 (+0.001 to +0.002); not significant at et1-d2 in
  either seed;
- sharing vs the own view (O-OBJT): G4 @ p +0.28 (full-d1), +0.18 (full-d2), +0.22 (et1-d1), +0.14 (et1-d2), with
  AP within ±0.003 of 0 and F1 equal or lower;
- et1 vs full sharing at d1: G3 @ p −0.10, G4 @ p −0.07;
- own-view OBJ-T memory vs CV memory: G3 @ p +0.19.

**Not established in either seed (consistently not significant):**
- sender-content effect on G4 @ p at d1 (full and et1) and at et1-d2;
- G3 @ p interaction for full and et1 (positive points of +0.03 to +0.07 in both seeds, CIs include 0);
- F1 interaction (≤ 0.0006; the one seed-dependent significance flag is here).

**Not seed-robust:** only the cells listed under "Agreement" whose significance changes. All sit at a CI edge, and
none carries a conclusion of this report.

**Caveats.**
- Two model seeds give a sign check, not an estimate of seed variance. The CIs are scene-bootstrap CIs within a
  seed. Seed and draw count (300 vs 500) both change between the two columns; the resamples are nested, as noted above.
- Seed 1 was run only for full / et1 x d1 / d2. Seed robustness at d0, for et3, for random delay, loss and the nn rule
  is not checked.
- In every factorial cell the seed-to-seed difference is at most 0.37 of the smaller CI half-width (largest:
  et1-d1 F1 interaction), and at most 0.008 in absolute terms. The model seed is not the main source of uncertainty
  here; scene sampling is.
