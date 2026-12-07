# Experimental protocol v0 (S0, 08/12): draft for review, nothing run

> **Revised 08/12 by `s0-revision-r1.md` (review of 38363a83, R1–R9).** Where the two differ, the revision governs.

The experiments are cheap and come before any expensive training. Each one tests a specific hypothesis. A failure
rejects only that hypothesis, never a whole direction.

Conventions:
- Every comparison reports effect size with a CI: scene-bootstrap over held-out scenes, plus seeds.
- Bits, metadata, feedback, retransmissions, airtime and controller latency are always counted.
- Test scenes (UAV3D v1.0 manifest `runs/swarmwm/uav3d_v1_manifest.json`, 30 test scenes) are untouched until a
  protocol is locked. Development uses the 30 val scenes. Scenes 0850–0869 (v1.0-mini) are excluded everywhere.

## Shared infrastructure (directions A and B)

1. **Per-UAV detections** on UAV3D v1.0 val (lowerbound checkpoint). Two decoders: raw, and the earlier fine-tuned
   ego_s2 with cap 500. GPU job queued.
2. **Ground-truth tracks:** v1.0 annotations carry instance tokens (167,750 instances, 19.8 annotations each), so
   track-level metrics and supervised targets are available.
3. **Uplink simulator:**
   - Paper A's link adaptation (`env_la.bler`, `cqi_for`, `LinkAdapter`) on UAV3D geometry;
   - 10 ms blocks inside each frame step (irregular, 0.1–1.55 s; R6); delayed CQI; OLLA; ARQ to the deadline;
   - M channels with co-channel interference;
   - output: a per-packet random completion time.
4. **Receiver:** causal ledger, Kalman forecast by age, noisy-OR fusion. Scoring: PubTracker AMOTA plus per-frame
   tracking risk.

## Exp B0: scheduling headroom and the valuation ablation (direction B)

Policies P0–P7 and R1–R3 (see `exp0-harness-spec.md`):
- **P6** is send-time valuation with delivery probability (WorldGT-style).
- **P6m** is valuation at the **mean** delay (control arm, added per review).
- **P6a** is valuation over the full arrival distribution.
- **R1–R3** are remote-estimation baselines.

**References:**
- **Privileged best-found references**, not bounds:
  - O-ch: future channel known;
  - O-sem: future semantic evidence known;
  - O-both: both known, with beam / exhaustive search over message subsets.

  O-both must be at least every causal policy on every scene; otherwise its search is too weak. It is reported as a
  best-found reference, **never** as a certified upper bound.
- A **certified bound** exists only where exhaustive enumeration is feasible (small subsets, short horizons, small
  scenes). It is reported separately, with its scope.

**Measures:**
- AMOTA and per-frame risk, at matched airtime;
- decision difference rates (how often P6a and P6/P6m choose differently);
- value lost to message age.

**Gates:**
- **G-B1, engineering gate:** O-both or O-sem minus the best of P2–P6, with scene-bootstrap CI, at least 0.01 AMOTA,
  under at least one realistic configuration.
- **G-B2, mechanism gate:** P6a − P6 > 0 and P6a − P6m > 0, each with effect size and CI excluding 0, and P6a beats
  R1–R3.

**If G-B1 fails:** reject "scheduling headroom on UAV3D under this link"; directions A and C remain open.

## Exp A0: what to share (direction A)

Same detections, tracks and uplink as B0. Message types at **equal bits**:
- perception (detections);
- Kalman belief (track mean + covariance, CI fusion at the receiver);
- predicted belief (k-step forecasts);
- later, a learned latent from a small object-set world model.

**Measures:**
- team / receiver prediction error at horizons 1–10;
- AMOTA;
- robustness to loss and delay drawn from the uplink.

**Gate G-A1:** belief or predicted-belief messages beat perception messages per bit, with CI, on val. If the Kalman
belief already wins, the learned-latent arm (A1) must beat Kalman belief to justify a learned model.

## Exp W0: world-model benchmark (A and B; learned models start here)

Inputs are object tokens, from UAV3D train scenes (140), with val for selection. Arms:
- constant velocity, tuned Kalman, hold-last;
- GRU; object Transformer;
- Set-LeWM (JEPA + SIGReg); JEPA + EMA; generative object-set; contrastive; supervised.

Matched-control rules are in `world-model-architecture-comparison.md`. Measures: ADE/FDE, existence / visibility at k,
calibration (NLL / Brier), downstream tracking after fusion.

**Gate G-W:** a learned model beats tuned Kalman at useful horizons (≥ 2 frames) beyond the CI. JEPA is credited only
under the matched-control decision rule.

## Exp C0: embodied headroom (direction C; simulator first)

1. **Simulator selection.** Verify VMAS, OmniDrones and gym-pybullet-drones (multi-agent, speed, licence, comms
   support) against a custom abstract simulator:
   - N UAVs; moving targets;
   - FoV, occlusion and a range-dependent detection probability, calibrated on UAV3D statistics;
   - position-dependent link.
2. **Headroom.** Compare decoupled planning (coverage flight + greedy communication) with privileged joint planning
   (true model, flight + communication) on tracking risk at equal bits.

**Gate G-C1:** joint minus decoupled has CI excluding 0 and is practically meaningful. If not, stop before any
photorealistic simulator.

3. **Only after G-C1.** Model-based multi-agent RL (MABL / MARIE / Dreamer-lite in imagination) vs MAPPO at equal
   samples.

## Accounting and reproducibility (all experiments)

- Seeds and scene lists are fixed before each run.
- Every run writes a manifest hash.
- No test-scene statistic exists before a lock file, as in Paper A's L2 procedure.
- Controller latency is measured and reported. Compute budgets are logged per arm.
