# ISWM-lite v2 on UAV3D val: receiver knowledge, knowledge at arrival, and track reliability (oracle study)

Date 09/12. UAV3D val, 30 scenes × 5 UAVs; the test split is untouched. Design and arm definitions:
`iswm-lite-design.md` (Revision 1).
- Code: `swarmwm/w0/iswm.py` (`ISWM_GRID=v2`). Results: `runs/swarmwm/w0/iswm2_val.json` (117 arms) and
  `iswm2_val_extra.json` (extra matched-rate contrasts, recomputed from the per-scene dump without re-simulation).
- Logs: `runs/swarmwm/logs/iswm2.log`, `iswm2_extra.log`.
- The first grid (`iswm_val.json`, old oracles with the defects listed in Revision 1) is exploratory only and is not
  used here.

Common setup:
- OBJ-T message content, OBJ-T receiver memory, actual codec, sender-by-sender association and CI fusion, OOSM-aware.
- Delay d1 (one frame) or rd (random 0/1/2 frames per packet). Precision target for matched-precision recall: 0.616.
- All comparisons are at matched **actual** rate. Each family's metric is interpolated on its Pareto curve, with
  scene-bootstrap 95% CIs (200 draws).
- AP is over all GT cars, so 70% of the population is invisible to every UAV and absolute differences look small. The
  span from own view to the best arm is 0.212 → 0.226.

## 1. Pareto summary (d1; rd is similar)

| Arm family | rate range (kbit/s per rx) | AP range | precision | G4 @ p |
|---|---|---|---|---|
| own view (O-OBJT) | 0 | 0.2124 | 0.616 | 0.167 |
| full sharing | 27.4 | 0.2138 | 0.537 | 0.448 |
| Q0 periodic (cap sweep) | 1.3 – 27.4 | 0.210 – 0.214 | 0.53 – 0.58 | 0.20 – 0.45 |
| Q1 send-on-delta (threshold sweep) | 4.6 – 14.3 | 0.211 – 0.213 | 0.49 – 0.54 | 0.35 – 0.41 |
| Q1r send-on-delta + refresh | 7.7 – 10.9 | 0.212 | 0.52 – 0.54 | 0.37 – 0.39 |
| Q2 DHD-style receiver-aware | 1.3 – 10.8 | 0.211 – 0.213 | 0.52 – 0.58 | 0.21 – 0.46 |
| Q4 delay-aware ledger | 1.3 – 8.1 | 0.211 – 0.213 | 0.52 – 0.58 | 0.21 – 0.45 |
| **Q3 DEC-COMM-like** (best causal rule) | 1.2 – 2.4 | 0.2134 – 0.2141 | 0.51 – 0.57 | 0.28 – 0.38 |
| Q7p previous-frame knowledge oracle | 1.0 – 3.5 | 0.217 – 0.220 | 0.54 – 0.58 | 0.31 – 0.42 |
| **Q7x exact current knowledge oracle** | 1.0 – 2.7 | 0.218 – 0.221 | 0.55 – 0.59 | 0.32 – 0.41 |
| Q8c knowledge at arrival, causal continuation | 1.0 – 2.5 | 0.219 – 0.222 | 0.55 – 0.58 | 0.33 – 0.43 |
| Q8x knowledge at arrival, privileged | 0.9 – 2.3 | 0.221 – 0.224 | 0.56 – 0.59 | 0.35 – 0.44 |
| Q0g / Q1g quality-only oracles | 1.3 – 22.3 / 3.4 – 10.9 | 0.210 – 0.214 / 0.211 – 0.212 | 0.56 – 0.60 / 0.55 – 0.60 | 0.20 – 0.46 / 0.41 – 0.45 |
| Q7xg / Q8xg knowledge + quality oracles | 0.7 – 1.1 / 0.6 – 0.9 | 0.220 – 0.221 / 0.223 – 0.225 | 0.615 / 0.625 | 0.36 – 0.44 / 0.40 – 0.47 |

- At about 1–2 kbit/s, every knowledge oracle beats full sharing at 27.4 kbit/s on AP, precision and G3.
- On G4 the knowledge oracles reach 0.41–0.44 at 2–2.7 kbit/s, close to full sharing's 0.448 at 27.4.
- Classical rules at the same low rates stay at about own-view AP.

## 2. Matched-rate contrasts

| Contrast | Rate | AP | F1 | G4 @ p |
|---|---|---|---|---|
| **Q7x − Q3** (current-knowledge oracle vs best causal rule) | d1 1.5 | **+0.0060 [+0.0049, +0.0071]** | +0.0057 | **+0.063 [+0.036, +0.090]** |
| | rd 1.5 | +0.0074 [+0.0062, +0.0087] | +0.0084 | +0.090 [+0.059, +0.121] |
| Q7x − Q2 (vs DHD-style) | d1 / rd 1.5 | +0.0088 / +0.0109 | +0.005 / +0.008 | +0.144 / +0.191 |
| Q7x − Q4 (vs ledger) | d1 / rd 1.5 | +0.0088 / +0.0109 | +0.005 / +0.008 | +0.143 / +0.191 |
| Q3 − Q0 (best causal vs periodic) | d1 / rd 1.5 | +0.0034 / +0.0041 | −0.001 / −0.000 | +0.089 / +0.113 |
| Q4 − Q2 | d1 1.5–6 | ≈ 0 | ≈ 0 | 0 … +0.02 |
| Q7x − Q7p (exact vs previous-frame knowledge) | d1 / rd 1.5 | +0.0016 / +0.0027 | +0.002 / +0.004 | +0.024 / +0.042 |
| **Q8c − Q7x** (knowledge at arrival, causal, vs current) | d1 1.5 | **+0.0007 [+0.0003, +0.0011]** | −0.0003 (n.s.) | +0.013 [+0.007, +0.021] |
| | rd 1.5 | **−0.0028 [−0.0035, −0.0022]** | −0.0048 | −0.041 |
| Q8x − Q8c (privileged future observations + realised delay) | d1 / rd 1.5 | +0.0030 / +0.0041 | +0.004 / +0.006 | +0.028 / +0.057 |
| Q0g − Q0 (reliability alone, periodic) | d1 1.5 / 3 / 6 | +0.0001 / +0.0005 / +0.0009 | +0.001 / +0.004 / +0.009 | +0.004 / +0.014 / +0.022 |
| Q1g − Q1 (reliability alone, send-on-delta) | d1 / rd 6 | −0.0004 (n.s.) | **+0.016 [+0.012, +0.022]** | +0.077 / +0.075 |
| **Q7xg − Q7x** (reliability on top of current knowledge) | d1 1.0 | **+0.0026 [+0.0018, +0.0038]** | +0.0087 | **+0.095 [+0.068, +0.110]** |
| | rd 1.0 | +0.0045 [+0.0030, +0.0065] | +0.0119 | +0.144 [+0.109, +0.169] |

Q8xg − Q8x and Q8xg − Q0g have no overlapping rate range (Q8xg ≤ 0.9 kbit/s), so they are not interpolated. At
about 0.9 kbit/s, Q8xg 0.2251 vs Q8x 0.2208.

## 3. Reading

1. **What the receiver currently knows is the main lever.**
   - The exact current-knowledge oracle beats the best causal rule (Q3) by +0.006–0.009 AP and +0.05–0.09 G4 at
     matched rate.
   - It beats the DHD-style and ledger rules by about +0.01 AP and +0.14–0.20 G4.
   - At 1–2 kbit/s it is better on AP than sending everything at 27 kbit/s. Most of what full sharing sends is
     redundant for the receiver, and part of it is harmful (stale or false estimates).
2. **The classical receiver-aware rules hardly extract this knowledge.**
   - The DHD-style rule (Q2) infers the receiver's coverage from the receiver's own reports. The delay-aware ledger
     (Q4) adds extrapolation-failure probabilities. Both are indistinguishable from periodic sending at low rates
     (Q4 − Q2 ≈ 0).
   - The DEC-COMM-like rule (Q3) simulates the receiver's belief: what was sent and what the receiver reported. It is
     the best causal rule (+0.003–0.004 AP, +0.09–0.11 G4 over periodic).
   - About half of the Q7x − Q0 gap remains between Q3 and Q7x. **That remaining gap is the target for a learned
     current-knowledge head (Q5).**
3. **Predicting knowledge at arrival time does not add value without privileged information. The pre-declared gate
   fails for the delay-aware head.**
   - Under a causal continuation (no future own observations, only the delay distribution known), Q8c is only
     +0.0007 AP over the exact current-knowledge oracle at d1. Under random delay it is worse (−0.0028), because
     averaging over possible delays makes it send items that are only possibly missing.
   - The extra value of knowledge at arrival comes from privileged future observations and the realised delay
     (Q8x − Q8c = +0.003–0.004 AP), which a sender cannot have.
   - By the rule in the design doc (Q8c must beat Q7x at matched rate), **the delay-aware knowledge head Q6 is not
     supported on UAV3D at these delays.** The ISWM claim narrows to current-knowledge estimation.
4. **Reliability and knowledge interact.**
   - Removing false sender tracks without receiver awareness mostly improves F1 and precision. The AP gain is tiny
     (Q0g − Q0 ≤ +0.001 AP; Q1g − Q1 +0.016 F1, AP n.s.).
   - On top of current knowledge, the same filter adds +0.003–0.005 AP, +0.009–0.012 F1 and +0.10–0.14 G4 at
     1 kbit/s.
   - When only a few items are sent, a false track that the receiver "lacks" takes the place of a real missing car.
     Knowledge-only selection is drawn to exactly those tracks, because no receiver ever confirms them.
   - This is the reviewer's third case: the knowledge × reliability interaction is real. The P–Q–C framing is
     supported, with C mattering most inside a knowledge-aware selector.
   - Caveat: the reliability-alone and reliability-on-knowledge contrasts are at different rates (1.5–6 vs
     1.0 kbit/s), because the GT-filtered knowledge oracles never exceed about 1.1 kbit/s.
5. **Previous-frame vs exact current knowledge** (Q7x − Q7p: +0.002–0.003 AP) is small. A one-frame-old
   receiver-knowledge estimate is almost as good as an exact one, which is encouraging for a causal estimator that
   can only see delayed reports.

## 4. What this means for the method

- **Target:** a learned head that estimates, from sender-side causal information, (Q) whether the receiver currently
  covers a car and (C) whether the sender's track is real. Messages are ranked by q · c under the rate budget.
- **Bar to clear:** Q3 at matched rate. The oracle headroom over Q3 is +0.006–0.009 AP (Q only) and up to
  +0.010–0.013 AP (Q and C, from Q7xg, interpolated against Q3 at about 1 kbit/s, not tested formally).
- **Q6 (delay-aware knowledge at arrival) is dropped** as a mechanism on UAV3D at ≤ 2 frames of delay. It can be
  revisited only where delays are longer relative to the receiver's own revisit time.
- **Labels for training:** Q label = the receiver's exact fused-set coverage at f (or f − 1). C label = GT match of
  the sender track. Inputs: sender track features, OBJ-T embedding, the send log, delayed receiver reports and
  receiver pose. GT and the receiver belief are used only as supervision.

## 5. Limitations

- Privileged oracles are diagnostics, not certified upper bounds. The q · c ranking under a per-link cap is one
  choice, not optimal selection.
- Senders decide in order j = 0..4 within a frame. A sender's oracle sees lower-j packets of the same frame.
- Single OBJ-T seed for this grid (seed-1 factorial run queued). 200 bootstrap draws. Interpolation between Pareto
  points is linear.
- Matched-precision recall is a step statistic, so G4 CIs are wide and asymmetric. AP and F1 are the smoother
  statistics.
- The UAV3D val population includes G5 (70% unseen by anyone). The mission-region and fleet-observed populations
  requested by the review are not yet implemented.
