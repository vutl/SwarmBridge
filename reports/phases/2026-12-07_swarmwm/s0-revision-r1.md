# S0 revision 1: response to the external review of 38363a83 (R1–R9)

Date: 08/12. Status of each item:
- **done**: the change is made, or the fact is verified by a run;
- **pending**: work is running and the result is not in yet;
- **design**: a decision, recorded before any run.

Two findings in this revision change earlier assumptions:
1. **UAV3D frames are not 0.2 s apart (R6, verified).** The step between annotated frames is irregular: 0.1–1.55 s,
   median about 0.5 s. A scene lasts 3.8–17.5 s (median 10 s), not 4 s. The README "verified facts" table and the
   Exp 0 spec were wrong on this; both are corrected. The 05/11 UAV3D tracking pilots used a fixed tracker step of
   0.2 s (`TRACK_DT=0.2`, protocol v1), so their AMOTA values rest on a wrong time step. All arms were affected
   alike, but those numbers are not reused.
2. **Object-level messages may not load the uplink (R7, check pending).** Near the BS, the Paper A air-to-ground link
   runs at the top CQI. Full object sharing is tens of kbit per UAV per frame, against hundreds of kbit of capacity
   per frame. A communication-constrained regime must be shown from data, not assumed (as in review #25, Songdo).

---

## R1. Additional novelty audit — pending

The reads are running: MAMBA, Zeng et al. RLC 2025, multiprocess AoI remote estimation, Communicating Plans Not
Percepts, DMAWM, MACT, MARIE, MABL, Ornee & Sun, multi-user AoII, the multi-UAV active-tracking cognitive-MPC paper,
and the H-A3 / APBS neighbourhood (latency-compensating V2X perception such as FFNet and CoBEVFlow, packetized
predictive control, out-of-sequence measurement filtering). The output will be `novelty-addendum-r1.md`.

Claims narrowed now, before the addendum:
- **Direction A.** "Learned decentralised world models that communicate" is not open: MAMBA shares latent states
  between local world models. The remaining candidate is the behaviour and training of such models under
  **stochastic, delayed, lossy and asynchronous delivery**, at a charged rate.
- **Direction B.** "Multi-sensor contention with random transmission time" is not open as a scheduling problem
  (multiprocess remote estimation). What could remain is the multi-object perception belief and its task risk, and
  even that only as a combination.

## R2. Centralized vs distributed experiments — design

**A0, centralized message representation (unchanged scope, relabelled).**
- One ground BS fuses messages from all five UAVs.
- Question: which message type is best per bit? Candidates: detections, Kalman belief, predicted belief, a learned
  message.
- A0 results are never called decentralized or MARL.

**A1, distributed predictive models (new).**
- Each UAV keeps a causal local belief and a predictive model, and receives the other UAVs' messages delayed, lossy,
  quantized and timestamped.
- Topology T1, relay: uplink to the BS, then a broadcast downlink. The downlink is charged in airtime and bits.
- Topology T2, direct: air-to-air broadcast on a shared channel. The air-to-air channel model is to be specified.
- Information at execution time: own detections, received messages with their creation time, and own ACK history.
- Every relay, metadata, feedback and downlink bit is counted.
- Metric: each agent's belief error, and the disagreement between agents' beliefs on the same objects.

**Matched learned pilot in A0.** A small MLP / GRU message encoder and decoder at the same bits as the Kalman
message.

**Revised G-A1:**
- Kalman belief beats detections: evidence for predictive sharing.
- Kalman belief does not beat detections: the learned pilot is still run.
- The hypothesis stops only when a **privileged** predictive message also brings no gain at equal bits. That message
  is a future GT-derived track summary, labelled privileged.

## R3. H-A3 (delay-robust predictive representation) and APBS — design, informed by R6/R7 data

Both are added as hypotheses: H-A3 to direction A, APBS to A1. The arms A3-0 to A3-4 follow the review:
1. A3-0: current state;
2. A3-1: future prediction;
3. A3-2: fixed mean delay;
4. A3-3: stochastic delay;
5. A3-4: stochastic delay plus receiver conditioning.

All arms share the backbone, the training budget and actual serialized bits.

Two data facts reshape them:
1. **Which delay matters.** PHY delivery times are 10–200 ms, shorter than one frame step (0.2–1.5 s).
   - Inside one frame step, an arrival changes the receiver only when it crosses a tracking update. Value as a
     function of PHY arrival time is therefore piecewise constant, with jumps at update times and at the deadline.
   - What gives predictive content a role is the **age of the receiver's information about an object**: seconds,
     caused by losses, outages, deferred transmissions and occlusion hand-offs between UAVs.
   - H-A3 is therefore tested over **information-age distributions of 0.5–5 s**, not over PHY latency alone. The
     network regimes that produce such ages are part of R7's constrained-regime check.
2. **Where prediction has headroom.** On GT tracks (train and val, horizons in seconds on the reconstructed time
   axis), constant velocity from two frames gives:

   | Horizon | Median error | p90 error | p99 error |
   |---|---|---|---|
   | 0.5 s | 0.04 m | 0.65 m | 1.8–1.9 m |
   | 1 s | 0.15–0.16 m | 1.8 m | — |
   | 2 s | 0.6–0.7 m | 4.6–4.9 m | — |
   | 3 s | 1.4–1.6 m | 8.0–8.3 m | — |
   | 5 s | 3.7–4.1 m | 15.3–15.6 m | — |

   - Hold-last is far worse (p50 1.9 m at 0.5 s).
   - Constant acceleration is mixed at 1 s (lower median, higher p90) and worse from 2 s on.
   - The error tail comes from manoeuvres: the heading change between consecutive frames has p99 ≈ 0.5–0.56 rad
     (median ≈ 0).
   - Learned or multimodal prediction can therefore only help at **≥ 1–2 s** and in the tail. At sub-second ages a
     position + velocity message is close to sufficient on GT. With detector noise, velocity from detections is
     noisier, so the gap must be re-measured on detections (pending, val detections).

**APBS (asynchronous predictive belief sharing).**
- Delayed and out-of-order messages are applied by **re-propagation from the message creation time**. This is exact
  for linear-Gaussian beliefs (out-of-sequence measurement retrodiction) and approximate for learned beliefs.
- Belief divergence is measured as the distance between two agents' beliefs on the same objects; uncertainty is
  checked by calibration.
- The baselines to beat are an OOSM Kalman filter and covariance intersection.
- The novelty check is in R1.

## R4. Direction B formulation — corrected (design)

A joint message set A = {m_1, …, m_J} has arrival times **τ = (τ_1, …, τ_J)**, with τ_j = ∞ for a message lost
before its deadline. The τ_j are drawn jointly: contention, queueing and interference correlate them.

**Event-driven receiver.** Let D_{t+k} be the set of messages delivered in (t+k−1, t+k]. Each message carries its
creation time and is applied by out-of-sequence update:

  b_{t+k} = U(F(b_{t+k−1}), o^R_{t+k}, D_{t+k})

**Value of a communication action sequence:**

  J(A) = E_ω [ Σ_{k=1..H} γ^{k−1} (R_k^base − R_k^A) − λ C(A, ω) ]

where ω collects scene evolution, observations and channel. The two branches share ω through **common random
numbers**: pre-drawn fading, LoS innovations, report noise and outcome uniforms per (block, UAV). Delivery outcomes
remain action-dependent, because who transmits changes interference and queues. `swarmwm/link/uplink.py` implements
exactly this CRN structure, and is tested.

**P6 / P6m / P6a with one delivery probability.** Per message, p_s = P(τ ≤ D):
- P6, send time: p_s · V(0).
- P6m, mean delay: p_s · V(E[τ | τ ≤ D]).
- P6a, full distribution: p_s · E[V(τ) | τ ≤ D].
- P6a-joint: the Monte Carlo value of the **set** under the joint law of τ.
- P6a-ind: the sum of per-message P6a values.

**Diagnostics before any neural training (on val):**
1. Nonlinearity index |E V(τ) − V(E τ)| / |E V(τ)| per candidate message.
2. Decision disagreement rates among P6, P6m and P6a.
3. Rank reversals (Kendall τ between message rankings).
4. Joint-minus-independent value gap.

**Expected outcome, stated before running.** V(τ) is piecewise constant between receiver updates (R3), so P6m and
P6a should disagree only when the mean delay and the distribution fall on different sides of an update time or the
deadline. If disagreement is below 1%, the valuation-mechanism claim of B is dropped, per the review.

**References.** The privileged best-found reference includes all causal policies among its candidates. Certified
bounds are reported separately, only where enumeration is exhaustive.

## R5. Set-LeWM revision — design

| Issue | Decision |
|---|---|
| Variable cardinality | Object tokens with a padding mask. Attention over objects without positional encoding (permutation-equivariant). Scene-level outputs pooled (invariant). |
| Correspondence | Runtime inputs are causal tracker tracks (PubTracker IDs from detections, with the reconstructed time step); slots follow those IDs. Training targets are matched to predictions by Hungarian assignment on position. **GT instance IDs only in losses and evaluation**, never as runtime association. A test asserts that no GT field reaches the model input. |
| Birth / death / existence | GT has **no births** after frame 0 and 4.3% exits (R6). Receiver-side births and deaths come from visibility and detector misses. Existence target = "detected by at least one UAV at t" (matched within 2 m). UAV3D has no visibility labels (all empty), so this label is derived and is called that. |
| Padding and SIGReg | SIGReg on valid object tokens only. Each scene weighted 1/N_objects so dense scenes do not dominate. Effective rank reported per scene. Identity-shortcut check: a probe from token to object ID must not beat chance by more than the motion probe. |
| Multi-step rollout | Autoregressive training losses at horizons of 1, 2, 4 and 8 frames (variable seconds, from the time axis). Window counts in R6. |
| Probabilistic heads | Per object: Gaussian (μ, Cholesky Σ) and p_exist, decoded from the latent. Loss L_JEPA + λ_s L_SIGReg + λ_p L_NLL + λ_e L_exist. **SIGReg is not an uncertainty estimate.** Calibration: NLL, 50/90% ellipse coverage, existence ECE. Deep ensemble of 5 as an optional uncertainty arm. |
| Identical heads | Every objective arm (JEPA-SIGReg, JEPA-EMA, generative, contrastive, supervised) uses the same heads, so the latent objective is isolated. |
| Out-of-sequence messages | Re-propagation from the message time over a stored belief history (at most 20 frames). |
| Factorization | Scene model S (action-free object dynamics) and receiver update U (delivered messages with age and source). Communication never enters S. Ablation: monolithic vs factorized vs factorized + async vs factorized + JEPA. |
| Time step | Variable. Δt is an input (a time-encoding token), because steps range 0.2–1.5 s. |

**Initial shortlist** (per the review): CV / Kalman; MLP / GRU; object Transformer (supervised); Set-LeWM; factorized
stochastic world model.
- C-SWM, MABL, Dreamer and MARIE are added only when a hypothesis needs them.
- A small matched pilot (2 objectives × 1 size × 2 seeds) runs before the full matrix.

## R6. Data and statistics — done, except the AMOTA bootstrap code

**Splits and detector provenance (verified):**
- The manifest's 140 / 30 / 30 scenes are exactly the **official** UAV3D train / val / test (sample tokens checked
  against `uav3d_infos_{train,val,test}.pkl`).
- `lowerbound.pth` was trained with `nuscenes_infos_train.pkl` (official train; checkpoint log), so val and test are
  unseen.
- **Train-scene detections are optimistic:** the detector was trained on those scenes. That is a train–deployment
  shift for any world model trained on detections. Mitigations, to choose in W0:
  1. train on GT plus a noise / miss model calibrated on val detections;
  2. train on train detections and report the shift;
  3. hold out part of val.
- The fine-tuned decoder (ego_s2, cap 500) was fit on v1.0-mini = scenes 0850–0869, which are excluded everywhere.

**Train detection cache.** A GPU job is queued right after val: 140 train scenes in 7 chunks.

**GT structure** (`runs/swarmwm/data_audit/windows.json`, all splits):

| Fact | Value |
|---|---|
| Frames per scene | 20 (all 200 scenes) |
| Instances per scene | about 166–170 |
| Instances present in all 20 frames | 95.7% |
| Births after frame 0 | 0 |
| Exits before the last frame | 4.3% |
| Gaps inside a track | none |
| Visibility labels | none (`visibility_token` empty in all 663,386 annotations) |

**Time base (new finding).**
- Sample timestamps are renderer wall-clock, about 2.7 s apart.
- The simulated step is recovered from the annotations: for steady movers, displacement over mean annotated speed
  is identical for every object in a frame pair (within-pair IQR 0.000), quantized at 0.05 s.
- Reconstructed steps: 0.1–1.55 s, mostly 0.2 / 0.4 / 0.6 / 0.7 / 0.8 s; the first interval is about 0.75 s.
- Rounding residual p99 is 0.02 s.
- Per-scene time axes: `runs/swarmwm/data_audit/timebase_trainval.json` (test is not touched).
- From now on, trackers and world models use these times.

**Valid windows** (context C frames, horizon H frames). Scenes are never concatenated. The independent unit is the
scene; object windows inside a scene are correlated.

| C, H | Train scene windows | Train object windows | Val scene windows | Val object windows |
|---|---|---|---|---|
| 2, 1 | 2,520 | 417,471 | 540 | 88,406 |
| 5, 1 | 2,100 | 347,016 | 450 | 73,484 |
| 5, 5 | 1,540 | 253,076 | 330 | 53,588 |
| 5, 10 | 840 | 136,413 | 180 | 28,901 |
| 5, 15 | 140 | 22,467 | 30 | 4,769 |

At C=5, H=15 each scene gives exactly **one** window.

**AMOTA bootstrap.**
- The official evaluator (nuScenes `TrackingEvaluation`, used by UAV3D) merges per-scene accumulators and picks the
  recall thresholds from **pooled** TP scores. AMOTA is therefore a pooled metric, not a mean of per-scene AMOTA.
- Method: cache per-scene event counts on a fine score grid. Counts are additive across scenes at a fixed score
  threshold. For each bootstrap resample of scenes, sum the counts and recompute the pooled thresholds and AMOTA.
  Resampled duplicate scenes stay independent accumulators.
- Validation, required before use: the full-sample estimate must reproduce the official AMOTA to the grid
  resolution.
- Channel seeds, frames and objects are never treated as independent units.

**Gates.**
- **G-W1**: prediction accuracy and calibration beat tuned Kalman beyond the scene-bootstrap CI at ≥ 2 frames
  (≥ 1 s).
- **G-W2**: downstream tracking or decision benefit at matched bits and compute.
- Passing only G-W1 is reported as "a better predictor", not as a SemCom result.

## R7. Wireless integration — design + code done; binding-constraint check pending

**Receiver: a ground BS** (primary).
- All five UAVs pay the uplink, UAV0 included: no free ego observations.
- A UAV0-receiver air-to-air variant is a later sensitivity case. In that variant UAV0's own observations are free,
  and the variant is labelled as such.

**Code:** `swarmbridge/experiments/swarmwm/link/uplink.py` with `test_uplink.py`, 13 tests passing (including irregular UAV3D frame times).
- Coverage: equality with Paper A `bler` / `cqi_for`; causal delivery; multi-block fragmentation; atomic-codeword
  ARQ; expiry with airtime charged; out-of-order arrival; controller latency delaying activation; CRN determinism
  and cancellation; interference; accounting identities; causal `observe()`.

**Timing for 10 ms blocks, re-derived in physical units** (assumptions marked in the code header):

| Quantity | Paper A (100 ms blocks) | SwarmWM (10 ms blocks) | Basis |
|---|---|---|---|
| Small-scale fading | per 1 s slot, or per block | redrawn every block | 2.4 GHz, 5–15 m/s → Doppler 40–120 Hz → coherence 3.5–10 ms ≈ 1 block |
| LoS / NLoS | i.i.d. per slot (default) | AR(1) in travelled distance, 30 m decorrelation, per frame | i.i.d. per frame would flip LoS every frame step |
| CQI delay | 2 blocks = 200 ms | 1 block = 10 ms | NR CSI reporting is a few ms; conservative |
| ARQ | next block, no combining | next block, no combining | NR HARQ RTT < 10 ms |
| OLLA | per block | per block, step 0.5 dB, target 10% | — |
| Deadline | image deadline 4–12 s | per-message expiry (≈ next receiver update or information-age limit) | — |
| Controller latency | reported only | shifts activation to the first block ≥ t + latency | review R7 |

**Air-to-ground link budget** (statistical SNR, 0.2 W, 1 MHz split over 2 channels, UAV at 60 m, BS at 25 m):

| Horizontal distance | 60 m | 200 m | 500 m | 800 m | 1.2 km | 2 km |
|---|---|---|---|---|---|---|
| SNR | 53.8 dB | 36.2 dB | 25.2 dB | 20.4 dB | 16.5 dB | 11.7 dB |

Within about 500 m the link sits at the top CQI (≈ 2.8 Mbit/s per 500 kHz channel, ≈ 27.7 kbit per block). Errors
then come from NLoS and fading only.

**Binding-constraint check (pending, on val detections).**
- Bits per UAV per frame for detections (≈ 98 bit), tracks (≈ 114 bit) and Kalman beliefs (≈ 194 bit), plus a
  48-bit header, against capacity per frame step for bandwidth 50 kHz – 1 MHz and BS distance near – 2 km.
- The constrained regimes are those where demand exceeds capacity. They are reported with their physical
  justification: shared spectrum, more UAVs, richer messages, or range.
- If none is plausible, communication constraints on UAV3D object messages are reported as weak, and H-A3 / B move
  to regimes with longer information ages (intermittent links) or to C0.

## R8. C0 in parallel — pending

Started without conditions. The work covers:
- a lightweight closed-loop 2D multi-UAV simulator: moving targets, occlusion, FoV, range-dependent detection, a
  pose-dependent link, limited messages;
- decoupled, causal-joint and privileged-joint planners;
- easy-to-hard regimes, including negative controls;
- paired seeds;
- a survey of VMAS / OmniDrones / gym-pybullet-drones.

The output will be `c0-headroom.md`.

## R9. Sprint execution — revised plan

See `research-sprint-plan.md` (updated).
- Parallel now: literature (R1), GPU detections (val, then train), the A0/B0 harness (uplink done, receiver next),
  C0, and lightweight correctness pilots.
- No full architecture × objective × size × seed matrix before a matched pilot.
- Decision days unchanged: day 7 for direction, day 14 for architecture.
