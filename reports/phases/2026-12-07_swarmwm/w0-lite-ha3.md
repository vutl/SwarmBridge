# W0-lite (first learned motion predictors) and the H-A3 headroom test — UAV3D val

Date 08/12. The test split is untouched. Code: `swarmbridge/experiments/swarmwm/w0/`. Run scripts:
`runs/swarmwm/scripts/w0_*.sh` and `ha3_run.sh`. Results: `runs/swarmwm/w0/`.

## 1. Data: causal detection tracks

**Detections.** Per UAV j, the fine-tuned per-UAV decoder `agentft{j}`, score ≥ 0.3, positions in the global frame.
The detector's velocity output is ≈ 0 (camera-only, untrained), so velocity comes from tracking only.
- Detection position error against GT (matched ≤ 2 m): median 0.50 m, p90 1.18 m on val.
- On train: median 0.49 m, p90 1.17 m.
- The train-scene optimism is therefore small at this level.

**Tracker** (causal; never sees GT):
- constant-velocity Kalman filter per UAV, on the reconstructed time axis (irregular steps);
- Hungarian association on Mahalanobis distance (χ² 99%, capped at 6 m);
- birth from unmatched detections; deletion after 2 consecutive misses;
- q = 1.5 m/s², r = 0.8 m, grid-tuned on 20 train scenes (9 configurations) for prediction error. Nothing was tuned
  on val.

**Labels** (GT only here):
- per frame, detections are matched to GT objects (Hungarian, ≤ 2 m);
- a track takes the GT instance of its latest matched detection;
- targets = that instance's GT positions at every later frame.

**Cleaning**, the same for every method: GT objects with any step faster than 30 m/s are dataset glitches (jumps up
to km) and are excluded as targets. That is 128 train objects (0.5%) and 37 val objects (0.7%).

**Anchors.** Every (track, frame) with a label, at least 2 hits and at least one later GT frame. This includes
coasting anchors (detection missed at t). Train: 532,165 anchors (140 scenes). Val: 111,907 anchors (30 scenes).

## 2. Arms and protocol

**Physical baselines:**
- hold: current KF position;
- KF-CV: KF position + velocity × Δ, with KF predicted covariance;
- CA: constant acceleration from the last 3 detected points;
- CT: constant turn rate from the last 3 detected points.

**Learned models** predict a residual over KF-CV, so zero output = KF, with a per-axis Laplace scale (robust to
residual label noise). Inputs are causal only: the last 6 frames of track history (detection offset from the current
KF position, time offset, detected flag, score), the KF state and covariance, track age, misses, and for OBJ-T the 8
nearest tracks of the same UAV. Δ is an input.
- MLP: 2 × 128.
- GRU: 64, over the history sequence, plus a head.
- OBJ-T: 2-layer Transformer, d = 64, over the ego and neighbour tokens.

Training: train scenes, 8 epochs, AdamW + one-cycle, 2 seeds. No selection on val.

**Linear controls.** These test whether the learned gain is only a better linear estimator:
- LS-k, a fixed-lag line fit over the last k detections (k = 4, chosen on train);
- closed-form ridge on the same inputs with Δ interactions (λ chosen on a train-scene hold-out);
- a linear layer trained with the same inputs and the same Laplace loss.

**Ablations** (1 seed, added after the first results): OBJ-T with every neighbour token masked; MLP with the
distance-sorted neighbour list flattened into its input.

**Metrics** per horizon bin (0.5, 1, 2, 3, 5 s ± 25%):
- mean, median, p90, p99 error;
- Laplace NLL;
- 90% interval coverage.

**Subsets:**
- manoeuvring: the future GT path turns by more than 20°;
- missed detection at t or t−1;
- young track (age ≤ 3).

Differences against KF-CV carry a **scene bootstrap 95% CI** (30 val scenes; the scene is the independent unit).

**Pre-stated reading (G-W1-lite).** A learned arm counts as better than KF only if its mean-error CI excludes 0 at
≥ 1 s, for both seeds. Downstream tracking (G-W2) is not part of this round.

## 3. W0-lite results

962,738 val (anchor, future-frame) pairs. Training: 532,165 train anchors. Full numbers:
- `runs/swarmwm/w0/w0_results_run1.json` (physical, MLP, GRU, OBJ-T, 2 seeds);
- `w0_results_lin.json` (matched linear control);
- `w0_results_abl.json` (ablations);
- `w0_linear.json` (closed-form linear controls);
- `probe_nb_objt_s0.json` (neighbour probe).

**3.1 Mean / p90 position error (m), all val pairs.** Seeds agree to ≤ 0.03 m; seed 0 shown.

| Arm | 0.5 s | 1 s | 2 s | 3 s | 5 s |
|---|---|---|---|---|---|
| hold | 2.23 / 3.85 | 3.68 / 6.21 | 7.02 / 11.58 | 10.69 / 16.86 | 18.67 / 27.63 |
| **KF-CV** | 1.84 / 4.13 | 2.62 / 5.88 | 4.02 / 8.72 | 5.36 / 11.57 | 8.84 / 19.13 |
| CA (3 pts) | 3.06 / 7.33 | 8.79 / 21.78 | 23.53 / 61.02 | 31.18 / 76.16 | 42.02 / 95.59 |
| CT (3 pts) | 1.85 / 4.11 | 2.72 / 5.84 | 4.68 / 8.99 | 6.98 / 13.29 | 12.94 / 25.01 |
| LS-4 line fit | 1.97 / – | 2.89 / – | 4.51 / – | 5.98 / – | 9.29 / – |
| ridge (closed form) | 1.82 / – | 2.53 / – | 3.92 / – | 5.36 / – | 8.76 / – |
| linear (same inputs, Laplace loss) | 1.72 / 3.91 | 2.45 / 5.43 | 3.79 / 8.02 | 5.11 / 10.79 | 8.43 / 18.20 |
| MLP | 1.44 / 3.36 | 1.99 / 4.68 | 3.19 / 7.37 | 4.53 / 10.47 | 7.93 / 18.05 |
| **GRU** | 1.40 / 3.30 | 1.93 / 4.62 | 3.00 / 7.24 | 4.23 / 10.17 | 7.42 / 17.27 |
| **OBJ-T** | **1.20 / 2.67** | **1.55 / 3.57** | **2.34 / 5.65** | **3.24 / 7.94** | **5.60 / 13.96** |
| ablation: OBJ-T, neighbours masked | 1.40 / 3.29 | 1.93 / 4.67 | 3.02 / 7.36 | 4.23 / 10.29 | 7.38 / 17.27 |
| ablation: MLP + flattened neighbours | 1.39 / 3.20 | 1.91 / 4.38 | 3.03 / 6.96 | 4.30 / 9.91 | 7.51 / 17.08 |

**3.2 Mean-error difference vs KF-CV (m), scene-bootstrap 95% CI.**

| Arm | 0.5 s | 1 s | 2 s | 3 s | 5 s |
|---|---|---|---|---|---|
| linear (s0) | −0.12 [−0.15, −0.09] | −0.17 [−0.22, −0.12] | −0.23 [−0.30, −0.16] | −0.24 [−0.30, −0.19] | −0.41 [−0.51, −0.27] |
| MLP s0 / s1 | −0.40 / −0.40 | −0.63 / −0.63 [−0.79, −0.45] | −0.84 / −0.83 | −0.82 / −0.81 | −0.91 / −0.88 [−1.00, −0.75] |
| GRU s0 / s1 | −0.44 / −0.44 | −0.70 / −0.70 [−0.86, −0.51] | −1.02 / −1.02 | −1.12 / −1.13 | −1.41 / −1.44 [−1.62, −1.23] |
| OBJ-T s0 / s1 | −0.64 / −0.65 | −1.07 / −1.08 [−1.29, −0.79] | −1.68 / −1.69 | −2.11 / −2.11 | −3.23 / −3.23 [−3.42, −2.99] |
| OBJ-T, no neighbours | −0.44 | −0.69 [−0.85, −0.51] | −1.00 | −1.12 | −1.46 [−1.60, −1.30] |
| MLP + neighbours | −0.45 | −0.72 [−0.89, −0.52] | −1.00 | −1.06 | −1.33 [−1.43, −1.22] |
| CT | +0.01 | +0.10 | +0.66 | +1.62 | +4.10 |

**G-W1-lite: PASS** for MLP, GRU and OBJ-T. Every learned arm, in both seeds, has a CI excluding 0 at every horizon
≥ 1 s, and in fact at all horizons.

**3.3 Subsets (OBJ-T s0 / GRU s0 vs KF, m; CI excludes 0 unless noted).** Sizes at 1 s: 154,918 all; 1,330 turning;
19,651 missed; 40,050 young.

| Subset | 1 s | 3 s | 5 s |
|---|---|---|---|
| turning (future path turns > 20°) | −0.95 / −0.60 | −2.38 / −0.97 | −4.39 / −1.64 |
| missed detection at t or t−1 | −2.65 / −1.68 | −3.97 / −2.33 | −4.92 / −2.42 |
| young track (age ≤ 3) | −1.18 / −0.71 | −2.54 / −1.29 | −3.46 / −1.36 |

At 0.5 s the turning subset is too small for a significant result (CIs include 0).

**3.4 Calibration (Laplace NLL / 90% interval coverage).**

| Arm | 0.5 s | 1 s | 2 s | 3 s | 5 s |
|---|---|---|---|---|---|
| KF-CV | 3.68 / 0.73 | 4.28 / 0.75 | 5.16 / 0.86 | 5.96 / 0.94 | 7.34 / 0.99 |
| GRU | 2.27 / 0.84 | 2.89 / 0.83 | 3.88 / 0.81 | 4.68 / 0.79 | 5.94 / 0.78 |
| OBJ-T | 2.03 / 0.83 | 2.50 / 0.81 | 3.28 / 0.80 | 3.93 / 0.80 | 5.03 / 0.79 |

- The learned heads have much better NLL than KF.
- They **under-cover by 7–12 points** (nominal 90%): the Laplace factorisation per axis is too narrow in the tails.
- KF covariances under-cover at short horizons and over-cover at long horizons.
- A post-hoc scale calibration on a train hold-out is needed before any downstream use of the uncertainties
  (planning, message triggering).

**3.5 Where the OBJ-T gain comes from.** Probe on val with the trained OBJ-T s0 model, inputs edited at inference, no
retraining. Mean error, with the difference vs KF.

| Inference condition | 1 s | 3 s | 5 s |
|---|---|---|---|
| as trained | 1.55 (−1.07) | 3.24 (−2.11) | 5.60 (−3.23) |
| neighbours closer than 3 m masked | 1.56 (−1.06) | 3.25 (−2.11) | 5.61 (−3.22) |
| duplicate tracks of the same GT car masked | 1.56 (−1.07) | 3.25 (−2.11) | 5.61 (−3.22) |
| neighbour sets shuffled across anchors | 2.67 (+0.05) | 6.66 (+1.31) | 11.16 (+2.33) |

- 11% of anchors have a duplicate track of the same car, and 11% have a neighbour within 3 m (median nearest-neighbour
  distance 4.9 m). Masking these changes nothing.
- The gain holds at every nearest-neighbour distance. At 2–3 s the error goes from 8.38 to 4.48 m (KF → OBJ-T) when
  the neighbour is under 3 m, 4.53 → 2.69 at 3–10 m, 4.01 → 2.55 at 10–30 m, and 3.59 → 2.26 beyond 30 m.
- With unrelated neighbours the model is worse than KF. It relies on the relation between the ego track and the
  surrounding vehicles.
- The architecture alone (OBJ-T with neighbours masked) equals the GRU. Neighbour information without attention (MLP
  over a distance-sorted flat list) is only as good as the GRU.

**So the extra ≈ 1.8 m at 5 s comes from relational traffic context (other vehicles' positions and velocities: queues,
lanes, flow), read through permutation-invariant attention.** Neither duplicate tracks nor model size explain it.

**Not yet checked:**
- G-W2: downstream tracking AMOTA with the learned predictor inside the tracker.
- Whether neighbours seen by *other* UAVs (which needs communication) add to own-view neighbours. This is the step
  that ties W0 to direction A.
- The same numbers on the held-out test split, untouched until the protocol lock.

## 4. H-A3 headroom test

**Setup.**
- One sender UAV's track message is received after an age a drawn from a regime density: short U[0.2, 1],
  medium U[0.5, 3], long U[1, 5], heavy-tailed exp(1.5) ≤ 5 s.
- The receiver extrapolates linearly.
- The message is 4 numbers (p, v) with uniform quantisers (unquantised, 32 bits, 28 bits); the evaluation uses the
  actual future frames weighted by the density.

**Arms at equal bits:**
- A3-0: KF state.
- A3-1: learned, link-unaware (fitted 0.1–1 s).
- A3-2: learned, fixed mean delay (line through the 0.1 s and mean-age predictions).
- A3-3: learned, delay-distribution-weighted least squares.
- CEIL: receiver runs the learned model, unquantised.

**Sufficiency logic.** With a linear model, A3-3 equals A3-0 exactly. A3-3 − A3-0 therefore measures what the
sender's learned model adds; CEIL − A3-3 measures what linear messages lose. A KF bit-split sweep at 32 bits measures
the delay-weighted rate allocation.

Model: W0-lite GRU, seed 0 (trained on train scenes). 111,907 val anchors. Mean receiver error in m, with the difference
vs A3-0 and its scene-bootstrap 95% CI. Full numbers: `runs/swarmwm/w0/ha3_gru_s0.json`.

**Unquantised:**

| Message | short (0.6 s) | medium (1.7 s) | long (3.0 s) | heavy-tail (1.4 s) |
|---|---|---|---|---|
| A3-0 KF state | 1.771 | 3.133 | 4.439 | 2.594 |
| A3-1 learned, link-unaware | 1.381 (−0.389 [−0.471, −0.307]) | 2.417 (−0.716 [−0.858, −0.570]) | 3.519 (−0.920 [−1.085, −0.773]) | 2.043 (−0.551 [−0.638, −0.458]) |
| A3-2 learned, mean delay | 1.446 (−0.325) | 2.453 (−0.680) | 3.521 (−0.918) | 2.089 (−0.505) |
| A3-3 learned, delay-distribution | 1.382 (−0.389 [−0.469, −0.306]) | 2.409 (−0.725 [−0.864, −0.581]) | 3.485 (−0.954 [−1.114, −0.805]) | 2.046 (−0.548 [−0.626, −0.466]) |
| CEIL learned at receiver | 1.381 (−0.389) | 2.406 (−0.727) | 3.474 (−0.965) | 2.031 (−0.563) |

**32 bits (p11 / v5):**

| Message | short | medium | long | heavy-tail |
|---|---|---|---|---|
| A3-0 KF state | 1.824 | 3.267 | 4.648 | 2.697 |
| A3-1 learned, link-unaware | 1.454 (−0.371) | 2.600 (−0.668) | 3.797 (−0.851) | 2.181 (−0.516) |
| A3-3 learned, delay-distribution | 1.454 (−0.370) | 2.592 (−0.675) | 3.767 (−0.882) | 2.184 (−0.513) |

The 28-bit results follow the same pattern (A3-3 − A3-0 from −0.34 to −0.80 m; A3-3 − A3-1 between −0.03 and +0.00 m).

**KF bit-split sweep at 32 bits** (mean error, m):

| Split | short | medium | long | heavy-tail |
|---|---|---|---|---|
| p9 / v7 | 2.006 | 3.305 | 4.578 | 2.795 |
| p10 / v6 | 1.846 | **3.212** | **4.528** | **2.673** |
| p11 / v5 | **1.824** | 3.267 | 4.648 | 2.697 |
| p12 / v4 | 1.916 | 3.562 | 5.117 | 2.910 |

**Robustness: OBJ-T (seed 0) as the sender model** (`runs/swarmwm/w0/ha3_objt_s0.json`). Mean receiver error in m,
with the difference vs A3-0.

| Message | short | medium | long | heavy-tail |
|---|---|---|---|---|
| A3-0 KF state | 1.771 | 3.133 | 4.439 | 2.594 |
| A3-1 learned, link-unaware | 1.201 (−0.569) | 1.969 (−1.164) | 2.831 (−1.609) | 1.711 (−0.883) |
| A3-3 learned, delay-distribution | 1.202 (−0.569) | 1.954 (−1.179) | 2.748 (−1.691 [−1.863, −1.528]) | 1.709 (−0.885) |
| CEIL | 1.201 | 1.949 | 2.722 | 1.686 |
| 32 bits: A3-1 / A3-3 | 1.279 / 1.279 | 2.176 / 2.164 | 3.152 / 3.078 | 1.866 / 1.865 |

- With the stronger model, content gains grow to 32–39%.
- The H-A3 effect (A3-3 − A3-1) stays at 0.000 / −0.015 / −0.082 / −0.002 m unquantised and −0.074 m at 32 bits in the
  long regime. That is at most ≈ 3%, and only when the mean age is 3 s.

**Reading.**
1. **Sending the learned prediction instead of the KF state cuts the receiver error by ≈ 21–23% in every regime**
   (−0.39 to −0.95 m, all CIs far from 0). This is the sender's better estimator, from its own history (channels (a)
   and (b) of the sufficiency argument).
2. **The H-A3 mechanism itself adds almost nothing.** Delay-distribution-aware content (A3-3) beats link-unaware
   learned content (A3-1) by at most 0.034 m unquantised (≤ 1%) and at most 0.031 m at 32 bits. It equals the
   ceiling within 0.01 m. Mean-delay fitting (A3-2) is slightly worse than both.
3. **Delay-weighted bit allocation is small.** The optimal split moves from p11/v5 (short) to p10/v6 (≥ 1.4 s mean
   age), worth 0.02–0.12 m (≤ 2.6%), as rate–cost theory predicts.
4. **Verdict H-A3:** NO-GO as a mechanism on UAV3D tracks, for both GRU and OBJ-T senders. The large effect is a W0 effect (a better learned
   predictor/estimator), not delay-robust representation learning.

## 5. Conclusions

1. **First world-model training: G-W1-lite PASS.** Causal learned predictors on noisy detection tracks beat a tuned
   KF on UAV3D val at every horizon, in both seeds. At 5 s the error drops from 8.84 m (KF) to 7.42 m (GRU) and 5.60 m
   (OBJ-T).
   - A matched linear model captures only a fifth of the GRU gain (−0.41 m at 5 s). The gain is therefore nonlinear.
   - The gains are largest where they matter for communication: missed detections (−4.9 m at 5 s for OBJ-T), young
     tracks and turning vehicles.
2. **The largest effect is relational context, not sequence modelling.**
   - Neighbours read through attention remove another 1.8 m at 5 s on top of the GRU-level model.
   - Without neighbours, or with neighbours but no attention, every model sits at GRU level.
   - Shuffled neighbours make it worse than KF.
   - This is the first evidence that an *object-set* world model has real headroom over per-object filters on this
     data.
3. **H-A3 is closed.**
   - Delay-distribution-aware message content adds ≤ 1% (GRU) and ≤ 3% (OBJ-T, mean age 3 s only).
   - Delay-weighted bit allocation adds ≤ 2.6%.
   - The value is in *what the sender knows* (a better predictor), not in shaping the message to the delay.
4. **Uncertainty is not usable as is.** 90% intervals cover 78–84%, so they need calibration before driving triggers or
   planning.
5. **What this means for the directions** (feeds the day-7 matrix):
   - For A, the natural next test is a cross-UAV context ablation: does OBJ-T improve when its neighbour set includes
     tracks received from other UAVs over the simulated uplink (ideal / bits / delay / loss) rather than own-view only?
     That is a communication-dependency test on real data, in the A1 protocol.
   - The first step of C (a learned predictor inside the planner) now has a measured predictor-quality gap to plug in.
   - Neither H-A3 nor delay-aware content is a contribution.

## 6. W0-X: cross-UAV context (communication dependency of the world model on real data)

**Question.** Does the OBJ-T predictor of a UAV improve when its neighbour set also holds the tracks of the other 4
UAVs, received over the link? How much survives delay and loss?

**Setup.**
- Code: `w0/tracks_fleet.py`, `w0/train_fleet.py`. Results: `runs/swarmwm/w0/fleet_results.json` (seed 0) and
  `fleet_results_s1.json` (seed 1, key arms).
- Same anchors as W0-lite (verified identical features and own-view neighbours).
- Every other UAV sends its whole confirmed track list (mean 41.5 tracks per UAV-frame ≈ 2.7 kbit per frame at 64
  bits per track). That is far below link capacity (R7), so bits are not the binding constraint; delay and loss are.
- The receiver extrapolates each received track from the send frame to the current time at constant velocity.
- Fleet tokens: the 8 nearest received tracks (dx, dy, vx, vy, age, is-fleet), added to the 8 own-view tokens.

**Arms** (OBJ-T, same recipe, seed 0; seed 1 repeated for own / d0 / d1 / ctx):
- own: no communication;
- fleet-d0: ideal;
- fleet-d1, fleet-d2: 1 or 2 frames late, 0.42 / 0.84 s on average;
- fleet-d1-loss30: 30% message loss per (source → receiver, frame);
- fleet-d0-ctx (diagnostic): tokens that are the same physical car (GT id) masked in training and evaluation. This
  measures cross-UAV context without a second measurement of the ego car.
- fuse-dD: classical baseline that averages the ego KF state with received tracks within 2 m (no covariances), then
  extrapolates at constant velocity.

46% of received tokens are the same car seen by another UAV, and 99% of anchors have at least one.

**Difference vs own (m), scene-bootstrap 95% CI, seed 0, all val pairs** (own = 1.20 / 1.55 / 2.35 / 3.25 / 5.61 m):

| Arm | 0.5 s | 1 s | 2 s | 3 s | 5 s |
|---|---|---|---|---|---|
| fleet-d0 (ideal) | −0.162 [−0.18, −0.14] | −0.179 [−0.21, −0.15] | −0.182 [−0.23, −0.14] | −0.166 [−0.22, −0.12] | −0.034 [−0.13, +0.07] |
| fleet-d1 | −0.104 | −0.115 | −0.107 | −0.068 [−0.11, −0.03] | +0.041 (n.s.) |
| fleet-d2 | −0.068 | −0.079 | −0.065 | −0.028 (n.s.) | +0.025 (n.s.) |
| fleet-d1-loss30 | −0.081 | −0.091 | −0.081 | −0.047 [−0.08, −0.01] | −0.000 (n.s.) |
| fleet-d0-ctx (same car masked) | −0.055 | −0.053 | −0.045 | −0.046 [−0.08, −0.01] | −0.056 (n.s.) |
| fuse-d0 (classical) | +0.365 | +0.658 | +1.109 | +1.519 | +2.683 |

Classical fusion is worse than the no-comm learned model, but it does improve on KF: 1.57 vs 1.84 m at 0.5 s and 8.30
vs 8.84 m at 5 s. With delay it falls back to KF level.

**Missed-detection subset** (own = 2.73 / 3.33 / 4.86 / 6.81 / 11.65 m):

| Arm | 0.5 s | 1 s | 2 s | 3 s | 5 s |
|---|---|---|---|---|---|
| fleet-d0 | −0.42 | −0.53 | −0.74 | −0.97 [−1.25, −0.73] | −1.23 [−1.79, −0.66] |
| fleet-d1 | −0.33 | −0.43 | −0.63 | −0.72 | −0.64 |
| fleet-d0-ctx | −0.20 | −0.20 | −0.19 | −0.15 (n.s.) | 0.00 (n.s.) |

**Seed 1** (difference of means vs own seed 1, m; own s1 = 1.20 / 1.55 / 2.34 / 3.25 / 5.62 m):

| Arm | 0.5 s | 1 s | 2 s | 3 s | 5 s |
|---|---|---|---|---|---|
| fleet-d0 (all) | -0.164 | -0.183 | -0.180 | -0.150 | -0.012 |
| fleet-d0 (missed) | -0.426 | -0.553 | -0.746 | -0.962 | -1.252 |
| fleet-d1 (all) | -0.106 | -0.124 | -0.110 | -0.056 | +0.091 |
| fleet-d1 (missed) | -0.331 | -0.447 | -0.549 | -0.607 | -0.534 |
| fleet-d0-ctx (all) | -0.057 | -0.057 | -0.046 | -0.037 | -0.058 |
| fleet-d0-ctx (missed) | -0.196 | -0.205 | -0.189 | -0.192 | -0.135 |

Seed 1 reproduces seed 0 within 0.05 m on all pairs and within 0.12 m on the missed-detection subset (fleet-d1 at 3–5 s).

**Reading.**
1. **Communication value for prediction is real but small on objects the UAV already tracks.**
   - Ideal fleet information cuts the error by 13% at 0.5 s, 12% at 1 s and 5% at 3 s, and does nothing measurable at
     5 s.
   - For comparison, the no-comm learned model (OBJ-T) already gains 35–40% over KF.
   - Under the A1 logic this task is weakly communication-dependent: ΔV is about 25% (0.5 s), 8% (3 s) and 1% (5 s) of the KF → OBJ-T range,
     so it shrinks with the horizon.
2. **Most of it is a second view of the same car**, i.e. measurement fusion. Cross-UAV context alone (same car
   masked) gives a quarter to a third of the ideal gain at ≤ 2 s.
3. **The value is concentrated where the own view fails.** On missed detections, ideal fleet information cuts 15–16%
   at 0.5–1 s and 11–14% at 3–5 s.
4. **It is fragile to delay.**
   - One frame (0.42 s) keeps about 60% of the gain at ≤ 2 s and 40% at 3 s.
   - Two frames keep about 40% and 17%.
   - 30% loss on top of a one-frame delay keeps 70–80% of the delayed gain.
   - A delay-aware receiver (age as an input) was already used, so this is not a naive-staleness artefact.
5. **Scope caveat.** Anchors are tracks the receiving UAV already has. The value of communication for objects outside
   its own view (coverage) is not measured here. That is classical cooperative perception, and "prediction" there is
   bounded by what the sender sends.

**Implication for direction A.**
- On UAV3D the world model's benefit from communication is a refinement concentrated on missed detections and short
  horizons, and it decays with delay.
- A defensible A contribution has to come from (i) settings where views are complementary rather than redundant, or
  (ii) decisions (what to send, when, to whom) that change task outcomes.
- Prediction accuracy on shared objects does not provide it. This supports running the A1-0 communication-dependency
  screen on benchmark tasks before building any new architecture.

## 7. W0 round 2 (review of 4d9add81): matched relational controls and calibration on reserved scenes

**Setup.**
- Code `w0/train_w0b.py`; results `runs/swarmwm/w0/w0b_results.json`; GPU; 2 seeds.
- Training uses 120 of the 140 train scenes. 20 scenes (every 7th scene id) are reserved *before* training and are
  used only to fit calibration.
- Same inputs, loss and recipe as OBJ-T (section 2).
- The OBJ-T numbers in this section are retrained on 120 scenes, so they are slightly worse than the 140-scene run in
  section 3.

**Relational controls.** Mean error (m) and difference vs KF; difference vs OBJ-T of the same seed with
scene-bootstrap 95% CI.

| Model (params) | 1 s | 3 s | 5 s | vs OBJ-T at 5 s (s0 / s1) |
|---|---|---|---|---|
| OBJ-T attention, d 64 (79k) | 1.57 (−1.06) | 3.30 (−2.06) | **5.78 (−3.05)** | — |
| OBJ-T attention, d 40 (42k) | 1.62 (−1.00) | 3.46 (−1.89) | 6.03 (−2.80) | +0.25 [+0.15, +0.36] / +0.26 [+0.17, +0.37] |
| GNN, 2 rounds ego↔neighbour message passing (104k) | 1.60 (−1.02) | 3.42 (−1.94) | 6.02 (−2.81) | +0.24 [+0.12, +0.34] / +0.19 [+0.11, +0.26] |
| Deep Sets, mean+max pooling (49k) | 1.64 (−0.98) | 3.59 (−1.77) | 6.35 (−2.49) | +0.56 [+0.42, +0.71] / +0.52 [+0.42, +0.63] |
| (section 3) GRU, no neighbours, 140 scenes | 1.93 | 4.23 | 7.42 | — |

- **Every permutation-invariant set model that sees the neighbours is far better than the GRU.** The neighbour
  information is the main effect, as section 3.5 found.
- **Attention is the best aggregator at every horizon.**
  - It beats a GNN with more parameters by 0.19–0.24 m at 5 s.
  - At matched size (42k vs 49k) it beats Deep Sets by about 0.3 m at 5 s.
  - The differences are significant in both seeds, but small next to the neighbour effect (≈ 1.4 m over the GRU at
    5 s).
- So "relational context helps" is established; "attention is necessary" is not. A GNN gets 92% of the OBJ-T gain over
  KF at 5 s.

**Calibration** (OBJ-T s0). One multiplicative factor on the Laplace scale per horizon bin, fitted on the 20 reserved
train scenes: 1.20 / 1.25 / 1.33 / 1.40 / 1.54 for 0.5–5 s. 90% interval coverage on val, raw → calibrated:

| Subset | 0.5 s | 1 s | 2 s | 3 s | 5 s |
|---|---|---|---|---|---|
| all | 0.82 → 0.89 | 0.81 → 0.89 | 0.80 → 0.89 | 0.79 → 0.89 | 0.78 → 0.90 |
| missed detection | 0.83 → 0.89 | 0.83 → 0.90 | 0.82 → 0.90 | 0.81 → 0.89 | 0.81 → 0.91 |
| young track | 0.84 → 0.91 | 0.83 → 0.91 | 0.83 → 0.91 | 0.81 → 0.91 | 0.79 → 0.90 |
| turning (n = 1.3k at 1 s, 33k at 5 s) | 0.19 → 0.26 (n = 47) | 0.52 → 0.66 | 0.58 → 0.71 | 0.61 → 0.75 | 0.64 → 0.80 |

- A per-horizon scale, fitted on scenes never used for training, gives nominal coverage overall, on missed detections
  and on young tracks. The other models give the same picture (`w0b_results.json`).
- **Turning vehicles stay badly under-covered** (0.66–0.80). The predictive distribution is too narrow or unimodal
  exactly where the future is multimodal. A turn-conditional scale or a 2–3 component mixture head is the next step;
  a stochastic RSSM is not needed for this.

**Correction (08/12 night, `w0-uncertainty.md`).** The coverage above requires both per-axis 90% intervals to hold
at once. That box has nominal coverage 0.81 for independent axes, not 0.90, so the raw numbers are not under-coverage.
- With the proper joint 90% HPD region, the raw Laplace covers 0.85–0.90 overall, and the reserved-scene factor is
  0.99–1.21, not 1.20–1.54.
- The turning under-coverage holds under the correct region: 0.65 at 1 s, 0.75 at 3 s, 0.79 at 5 s.
- The follow-up study traces it to manoeuvre ambiguity (the turn is not predictable from causal inputs). No head
  (mixture, Student-t, MTP) and no context calibration fixes it.
- Not done: calibration in an unseen town (the town of each scene has not been checked yet).
