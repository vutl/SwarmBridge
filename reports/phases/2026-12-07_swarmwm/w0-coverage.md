# W0-Coverage: what does a receiver UAV know about all cars, and what do teammates and a learned predictor add?

Date 08/12. UAV3D val (30 scenes, 5 UAVs, 20 frames each); the test split is untouched. This answers review §4.1 of
4d9add81: W0-X measured only cars the receiver already tracks, i.e. refinement on redundant views.
- Code: `swarmbridge/experiments/swarmwm/w0/coverage.py`. Run script: `runs/swarmwm/scripts/cov_run.sh`.
- Results: `runs/swarmwm/w0/coverage_val.json`. Log: `runs/swarmwm/logs/coverage.log`.

## 1. Design

**Population.** Every GT car present at frame f, for every receiver UAV i and every frame. Dataset glitch objects are
excluded, as in W0. That is 488,110 (receiver, car, frame) cases.

**Groups.** Causal per (i, car, f), defined from detections only. GT ids are used only to label groups.

| Group | Definition | Cases |
|---|---|---|
| G1 | detected by i at f | 102,906 |
| G2 | i has a live track of it, but missed it at f | 17,827 |
| G3 | i detected it before f, but has no live track (deleted after 2 misses) | 9,879 |
| G4 | never detected by i up to f; detected by a teammate at or before f ("receiver-unobserved, teammate-observed") | 13,733 |
| G5 | no UAV has detected it up to f | 343,765 (70%) |

UAV3D has no visibility labels, so G4 means "not yet detected by i". It does not mean geometrically occluded.

**Receiver knowledge.** The receiver's knowledge is a set of position estimates, matched to the population by Hungarian
assignment with a 2 m threshold (4 m also reported). Metrics:
- recall per group;
- localisation error of matched cars;
- precision of the whole estimate set (stale or duplicate estimates count as false positives);
- discovery latency: for every (receiver, car) first detected by a teammate before the receiver, the time from that
  first teammate detection until the receiver's set covers the car (2 m). Censored at scene end, so "never" is
  reported.

**Arms.** Every arm uses the same causal per-UAV CV-Kalman trackers and the same detections as W0. The OBJ-T is the
section-3 model (seed 0).

*Own view only:*
- O-KF: own live tracks.
- O-KF-mem: plus deleted own tracks kept up to 5 s and extrapolated at constant velocity. A memory estimate is
  suppressed if it lies within 2.5 m of a live own track.
- O-OBJT-mem: the same, but coasting and deleted tracks are extrapolated by OBJ-T from their last detected snapshot.

*Sharing:* each of the other 4 UAVs sends its confirmed tracks, arriving D frames late (0.42 s per frame on average);
with -loss30, each (sender → receiver, frame) packet is lost with probability 0.3.
- Content CV: the sender's KF (p, v). Content OBJT: a (p, v) least-squares fit of the sender's OBJ-T prediction over
  the next 0–1 s (the H-A3 A3-1 message).
- Policy full: every track every frame. Policy et-k: event-triggered send-on-delta; a track is sent when it is new, or
  when the receiver's extrapolation of the last sent message is more than k m off. No ACKs, so a lost update is not
  resent until the next trigger.
- The receiver keeps each sender track up to 5 s after its last message (constant-velocity extrapolation) and drops
  it on a delete message.
- A received estimate within 2.5 m of an existing one is fused by covariance intersection (diagonal covariances).
- Sharing arms use own KF-mem with CV content and own OBJT-mem with OBJT content. The content comparison therefore
  also changes the receiver's own memory model.

**Bits.** 72 per track update (2 × 16 position, 2 × 16 velocity, 8 id), 16 per delete, 16 header per packet. Counted
per link (unicast to 4 receivers) and reported per receiver. A broadcast would cost a quarter of that per sender.

**CIs.** Recall differences carry a scene-bootstrap 95% CI (30 scenes, 2,000 resamples).

## 2. Results

**Recall at 2 m by group, and other metrics:**

| Arm | kbit/s per receiver | G1 | G2 | G3 | G4 | Precision | Estimates per UAV-frame | Discovery: median / ≤ 1 s / never |
|---|---|---|---|---|---|---|---|---|
| O-KF | 0 | 0.995 | 0.775 | 0.054 | 0.160 | 0.674 | 59 | 0.80 s / 57% / 19% |
| O-KF-mem | 0 | 0.995 | 0.781 | 0.331 | 0.169 | 0.595 | 69 | 0.80 s / 57% / 19% |
| **O-OBJT-mem** | 0 | 0.996 | 0.811 | **0.476** | 0.168 | 0.617 | 67 | 0.80 s / 56% / 19% |
| S-CV-full-d0 | 29.9 | 0.992 | 0.946 | 0.549 | 0.656 | 0.497 | 90 | 0.25 s / 92% / 5% |
| S-CV-full-d1 | 29.9 | 0.995 | 0.910 | 0.541 | 0.495 | 0.481 | 91 | 0.45 s / 76% / 9% |
| S-CV-full-d1-loss30 | 29.9 | 0.995 | 0.905 | 0.559 | 0.486 | 0.439 | 100 | 0.45 s / 74% / 10% |
| **S-OBJT-full-d0** | 29.9 | 0.998 | 0.938 | 0.652 | **0.641** | 0.527 | 86 | 0.25 s / 91% / 5% |
| S-OBJT-full-d1 | 29.9 | 0.998 | 0.923 | 0.652 | 0.504 | 0.522 | 85 | 0.45 s / 77% / 9% |
| S-OBJT-full-d2 | 29.9 | 0.997 | 0.907 | 0.645 | 0.405 | 0.506 | 86 | 0.65 s / 66% / 12% |
| S-OBJT-full-d1-loss30 | 29.9 | 0.998 | 0.921 | 0.681 | 0.499 | 0.493 | 90 | 0.50 s / 75% / 10% |
| S-OBJT-et1-d1 | 10.8 | 0.997 | 0.915 | 0.641 | 0.496 | 0.516 | 86 | 0.45 s / 77% / 9% |
| **S-OBJT-et3-d1** | **6.1** | 0.997 | 0.906 | 0.620 | 0.485 | 0.466 | 95 | 0.45 s / 76% / 9% |
| S-CV-et3-d1 | 6.8 | 0.995 | 0.885 | 0.497 | 0.463 | 0.409 | 106 | 0.45 s / 75% / 9% |

- G5 recall is 0.001–0.002 in every arm (chance matches): nobody has information about these cars.
- With a 4 m threshold the pattern is the same. For example, G4 is 0.317 (O-KF), 0.756 (S-CV-full-d0) and 0.65
  (d1 arms).

**Recall differences (2 m), scene-bootstrap 95% CI:**

| Contrast | G2 | G3 | G4 |
|---|---|---|---|
| O-KF-mem − O-KF (constant-velocity memory) | +0.006 [+0.005, +0.008] | +0.277 [+0.239, +0.310] | +0.009 |
| O-OBJT-mem − O-KF-mem (learned memory) | +0.030 [+0.022, +0.042] | **+0.145 [+0.123, +0.166]** | −0.002 (n.s.) |
| S-OBJT-full-d0 − O-OBJT-mem (ideal sharing) | +0.127 [+0.112, +0.150] | +0.175 [+0.144, +0.216] | **+0.474 [+0.444, +0.500]** |
| S-OBJT-full-d1 − O-OBJT-mem | +0.112 | +0.176 | +0.337 [+0.303, +0.364] |
| S-OBJT-full-d2 − O-OBJT-mem | +0.095 | +0.169 | +0.237 [+0.207, +0.262] |
| S-OBJT-et3-d1 − O-OBJT-mem (6.1 kbit/s) | +0.094 | +0.144 | +0.318 [+0.286, +0.343] |
| S-CV-et3-d1 − O-OBJT-mem (6.8 kbit/s) | +0.073 | +0.021 (n.s.) | +0.295 [+0.261, +0.321] |

## 3. Reading

1. **On complementary views, communication matters a lot.** For cars the receiver has never detected but a teammate
   has (G4, 2.8% of all cases, 9% of the cars anyone has seen), recall goes from 0.17 to 0.64–0.66 with ideal sharing
   and to ≈ 0.50 with a one-frame delay. Discovery latency drops from a median of 0.8 s (19% never found) to 0.25 s
   (5% never).
   - This is a different regime from W0-X (redundant views, ≤ 13% error reduction), and the W0-X reading must not be
     generalised to cooperative perception as a whole.
2. **Delay is the binding impairment, not bits.**
   - G4 recall falls from 0.64 (ideal) to 0.50 (0.42 s) and 0.41 (0.84 s): two frames of delay lose half of the
     sharing gain on G4.
   - 30% loss at one-frame delay costs ≤ 0.01. Missed updates are covered by the receiver's 5 s memory.
   - Full sharing needs about 30 kbit/s per receiver (7.5 kbit/s per sender if broadcast). That is well below the R7
     capacity, so rate does not bind at 1 MHz.
3. **The learned predictor matters most for memory and for sparse messaging.**
   - Own-view memory of deleted tracks: CV memory raises G3 recall from 0.05 to 0.33, and OBJ-T memory to 0.48
     (+0.145 over CV).
   - With sharing, OBJ-T content plus OBJ-T memory keeps G3 at 0.65 vs 0.54 with CV.
   - Event-triggered sending with OBJ-T content at 6.1 kbit/s (−80% bits) keeps most of the full-sharing gain: G4
     0.485 vs 0.504, G3 0.62 vs 0.65.
   - With CV content at a similar rate (6.8 kbit/s), G3 drops to 0.50 and G2 to 0.885.
   - A better predictor makes the receiver's extrapolation of old messages valid for longer, so fewer messages are
     needed. This is the H-A3 "send the learned prediction" effect, now measured in recall per bit.
4. **The recall gains cost precision.** Precision falls from 0.62–0.67 (own) to 0.47–0.53 (sharing): stale and
   duplicate estimates. Recall alone over-states the benefit. A tracking-level score (AMOTA/MOTA, G-W2 harness) or
   recall at matched precision is needed before any claim. Better duplicate fusion (CI on association rather than
   nearest-within-2.5 m) is an obvious improvement.

## 4. Limitations

- Groups use detections and GT ids. "Never detected by i" includes cars inside i's view that the detector missed.
- The content comparison (CV vs OBJT) changes the receiver's own memory model at the same time. A content-only
  ablation (OBJT content with KF-mem receiver) is still to run.
- Fusion is nearest-neighbour within 2.5 m with CI. OOSM-aware fusion and a DHD-style receiver-aware selection rule
  (send what the receiver lacks) are not yet implemented.
- Single OBJ-T seed. Recall CIs cover scene sampling only.
- Bits are counted per unicast link. A broadcast medium changes the absolute rate, not the ranking.

## 5. Consequences for the decision matrix

- Direction A should be framed on **complementary views under delay**: discovery and reacquisition of
  receiver-unobserved cars. Refinement of already-tracked cars (W0-X) is not where the value is.
- The ISWM questions become concrete on real data:
  - **what to send:** event-triggered vs receiver-aware (send what the receiver is likely to lack: Roth's DEC-COMM
    rule, DHD's I_j(1 − I_k));
  - **when to send:** delay-aware triggering;
  - **what the receiver knows:** teammate-knowledge estimate.
- The metric is recall and precision per bit and discovery latency, scored against an AMOTA-level check.
- The learned predictor's role is the memory and message model. Its value shows up as recall per bit (−80% bits at
  similar recall), not only as metres of error.
