# ISWM-lite on UAV3D: design (pre-implementation, 08/12)

This is the design the review of 6abd9bb4 asked for (§e, §i): a send decision based on what the receiver is predicted
to know, compared with strong classical and privileged arms at matched total bits. It is built on the coverage2
harness (`swarmwm/w0/coverage2.py`: actual codec, sender-by-sender association + CI fusion, OOSM rule, random delay,
PR/AP, recall at matched precision, KM curves). Data: UAV3D train for learning, 20 reserved train scenes (ids `[::7]`)
for calibration and threshold matching, val for evaluation. The test split stays untouched.

## 1. Decision problem

At every frame f, sender j holds confirmed tracks k and decides for every receiver i whether to send an update of k.
The message format, the channel (delay D ∈ {d1, d2, rd}, optional loss) and the receiver (memory + fusion) are fixed.
Only the selection rule changes. A per-frame cost is the actual codec bits; arms are compared on **Pareto frontiers**
(tracking quality vs actual kbit/s) and at **matched total bits** (thresholds matched on the reserved scenes, then
frozen for val).

**Value of a send.** The value of sending k to i is the improvement in i's knowledge of the car at arrival time
f + D, relative to not sending. Operational target: whether i's fused set, at arrival, covers the car within 2 m
(binary), plus the localisation error when covered. A send is wasted if i already covers the car (own view, memory or
another teammate's message), or if the message arrives too late to matter.

## 2. Arms

All arms use the same codec, receiver and channel. Inputs at execution time are **causal and sender-side only**:
j's own tracks and detections, j's log of what it sent to i and when, and what j received from i (i's tracks,
delayed). GT and the exact receiver belief are used only as supervision targets or in the privileged arms Q7/Q8.

| Arm | Rule | Knowledge model |
|---|---|---|
| Q0 periodic | send every track every P frames (P sweeps the rate) | none |
| Q1 event-triggered | send-on-delta of the receiver's extrapolation of the last sent message (the coverage2 `et-k` policy; k sweeps the rate) | own message history only |
| Q2 DHD-style receiver-aware | send k iff i is not believed to observe it: I_j(k)·(1 − Î_i(k)), where Î_i(k) = 1 if a track from i's latest received report lies within the association gate of k | i's reported tracks (delayed) |
| Q3 DEC-COMM-inspired | send iff the expected change of i's estimate exceeds a cost: ‖x̂_j(k) − x̂_i^{pred}(k)‖ weighted by Σ, where x̂_i^{pred} is the sender's simulation of i's belief (last sent message, extrapolated, or i's own report) | explicit simulated receiver belief |
| Q4 classical ledger | per (j, i, k) ledger: last sent state and time, last report from i near k, delay prior; predicted P(i lacks k at f + D) from a hand-built rule (extrapolation error of the last sent message under the KF covariance, and i's own coverage evidence) | hand-built, delay-aware |
| Q5 recurrent current-knowledge Q | learned head q̂_now(j, i, k) = P(i does not cover k now), from a GRU over the per-(j, i, k) ledger features and the OBJ-T track embedding | learned, current |
| Q6 predictive Q | learned head q̂_arr(j, i, k) = P(i does not cover k at arrival time f + D, if j does not send), from the same features plus the delay estimate; it must model ageing of i's estimate, i's own future observations, and other teammates' messages | learned, at arrival |
| Q7 oracle current | true indicator: i does not cover k now (exact receiver set) | privileged |
| Q8 oracle future | true indicator: i would not cover k at f + D without this message (no-send continuation) | privileged |

The send rule for Q2–Q8 is the same: rank (j, i, k) by score s = q · c(k), where c(k) is j's track confidence
(hits, covariance), and send the top items under the per-frame budget, or all items above a threshold matched to the
budget. Q0/Q1 have their own rate knob.

**Key contrasts** (paired, scene bootstrap, matched total bits):
- Q5 − Q4: does learning the knowledge model beat the classical ledger?
- Q6 − Q5: does predicting knowledge at arrival time (delay-aware) beat current knowledge?
- best proposed − max(Q1, Q2, Q3, Q4): does the proposal beat the strongest baseline at matched bits?
- Q7, Q8 − proposed: how much of the oracle headroom is recovered.
- Q8 − Q7 (oracle-level): how much delay-awareness can be worth at all. **This is the first gate**: if Q8 ≈ Q7 on
  val at d1/d2/rd, Q6 has nothing to learn and the delay-aware claim is dropped.

## 3. Learning targets and data

- **Logging policy.** Labels depend on what was sent. Training data is logged on train scenes under a randomised
  send policy (each (j, i, k) sent with probability p ∈ {0.1, 0.3, 0.6, 1.0}, plus the Q1 policy at several k) so
  the heads see the full range of receiver states. The send decision taken at logging time is a feature.
- **Labels.**
  - Q5: y_now = 1 if i's fused set at f has no estimate within 2 m of the car (GT-associated through the sender
    track's matched GT id; tracks without a GT match are labelled as false tracks and excluded from the coverage head,
    but kept for a separate "is this a false track" head, which also helps precision).
  - Q6: y_arr = 1 if, in the no-send continuation, i has no estimate within 2 m at f + D. The no-send continuation
    is computed exactly for the label by replaying the receiver at f + D with this one update removed.
- **Features (causal, sender-side).** Track state and covariance, hits, age, OBJ-T embedding; time since last sent
  to i, extrapolation error of the last sent message under KF covariance; distance from k to the nearest track in i's
  latest report and that report's age; i's pose and view footprint as reported (UAV3D gives poses); the delay
  estimate (frame gap of recent packets from i); count of other teammates whose latest reports cover k.
- **Calibration.** Reliability diagrams and ECE per delay regime on the reserved scenes; temperature scaling only.

## 4. Evaluation (per review §a)

Reported separately, so a good head with a bad decision rule (or vice versa) can be told apart:
1. **Head quality:** Brier, log-loss, AUC, ECE of q̂ vs y (Q4/Q5/Q6), per delay regime and per group (G1–G4 from the
   receiver's point of view).
2. **Decision quality:** at matched bits, the fraction of sends that are useful (Q8 label = 1) and the fraction of
   useful items that were sent.
3. **Downstream:** AP and micro F1 of the receiver sets, G3/G4 recall at matched precision, KM discovery and
   reacquisition curves, all vs actual kbit/s (Pareto). AMOTA/HOTA through the G-W2 harness for the final arms.
4. Recall per bit is a secondary diagnostic only.

## 5. Novelty audit before any claim

| Element | Prior art | What would be new |
|---|---|---|
| Receiver-aware selection | DHD I_j(1 − I_k) (ideal channel, dense BEV) | object tracks, delayed reports, measured codec bits |
| Send iff the teammate's action/estimate would change | Roth DEC-COMM (perfect channel, one step) | delay and loss, learned knowledge model |
| Planning with delivery probability | Spaan 2008 (exact, small) | — (not claimed here) |
| CI + event trigger | DRL-DCMPC (single target) | multi-object, association, delay compensation (classical) |
| Learned prediction of the receiver's knowledge at arrival time (Q6) | not found in the four reads or r1 | **the candidate contribution**, only if Q6 > Q5 > Q4 at matched bits and Q8 − Q7 > 0 |

## 6. Order of work

1. Privileged diagnostics first: Q7 and Q8 on val at d1, d2, rd (no learning). Gate: is Q8 − Q7 > 0, and is
   Q7 − max(Q1, Q2) > 0 at matched bits?
2. Classical arms Q0–Q4 with rate sweeps; Pareto frontiers.
3. Logging on train scenes; Q5/Q6 training; calibration on reserved scenes; head-quality metrics.
4. Downstream evaluation at matched bits; contrasts; AMOTA for the final arms.
