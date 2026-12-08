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
