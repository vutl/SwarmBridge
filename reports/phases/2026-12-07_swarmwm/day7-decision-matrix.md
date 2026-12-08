# Day-7 decision matrix (updated 08/12: C0, C1, W0-lite, H-A3, W0-X; revision 1 after W0-Coverage and prior-art r2)

**Inputs:**
- `c0-headroom.md` (with §7 corrections);
- `c1-prediction-headroom.md`;
- `w0-lite-ha3.md` (W0-lite, H-A3, W0-X);
- `a1-benchmark-protocol.md`;
- `novelty-addendum-r1.md`.

All results are on UAV3D val or simulator seeds; the UAV3D test split is untouched. The external reviewer's effort
split (A1 45%, W0 25%, C1 20%, H-A3/B 10%) and the original gates and thresholds are kept.

## 0. Revision 1 (08/12 evening, after the review of 4d9add81)

**New evidence:**

| Item | Result | Effect on the matrix |
|---|---|---|
| **W0-Coverage** (`w0-coverage.md`): all GT cars per receiver, causal groups G1–G5 | Receiver-unobserved, teammate-observed cars (G4): recall 0.17 own → 0.64 with ideal sharing, 0.50 at 1 frame, 0.41 at 2 frames of delay. Discovery median 0.8 → 0.25 s. OBJ-T memory of deleted tracks: G3 recall 0.05 (KF) → 0.33 (CV memory) → 0.48 (OBJ-T memory). Event-triggered OBJ-T content at 6.1 kbit/s keeps most of the 30 kbit/s full-sharing gain. Precision drops 0.62 → 0.47–0.53 | **Communication value is large on complementary views.** Delay binds; rate does not. The W0-X reading holds only for redundant views. Precision cost needs a tracking-level check (G-W2) |
| W0 round 2 (`w0-lite-ha3.md` §7) | All set models ≫ GRU. Attention best: GNN +0.19..0.24 m at 5 s; parameter-matched attention beats Deep Sets by ~0.3 m. Calibration on 20 reserved train scenes gives 0.89–0.91 coverage, but turning vehicles stay at 0.66–0.80 | relational context established; "attention necessary" not claimed; a mixture head is needed for turns |
| Prior art r2 (`novelty-reads-r2.md`) | Level 2 (delivery-aware planning) = Spaan 2008; Level 3 (teammate-knowledge send rule) = Roth 2005; DHD = scene-level coverage gain on an ideal channel, receiver-aware selection | ISWM claim narrowed to the learned, pairwise and asymmetric combination under delay. New mandatory baselines: DEC-COMM rule, Q_SD-style planning, KF + CI, event-triggered, receiver-aware selection |
| A1-0 Predator-Prey screen; G-W2 tracking | running | — |

**Updated direction A:** cooperative perception and world modelling on **complementary views under delay**. The
questions are what to send, when, and what the receiver already knows. The metric is recall and precision per bit
plus discovery latency, checked by AMOTA. The learned predictor serves as the memory and message model.
- Redundant-view refinement (W0-X) is no longer a target.
- Rivals: KF + CI with event-triggered sending (classical), DHD-style receiver-aware selection, and Roth's DEC-COMM
  rule.

## 1. Evidence per hypothesis

| Hypothesis / gate | Test | Result | Status |
|---|---|---|---|
| **G-C1-strict** (C: communication-aware planning beats perception-aware planning by ≥ 10%) | C0, 11 regimes × 30 paired episodes | +0.025..+0.082 in 5 hard regimes (3.7–9.0%), 0 in controls | **FAIL by rule** (kept as is) |
| C0 privileged headroom | C0 | +0.02..+0.17 | large but mostly non-causal (see C1) |
| **C1** (does a learned target predictor recover the privileged margin?) | 7 regimes × 30 episodes, arms C1-0..C1-6 | G5 (perfect prediction of observed targets) = 32–66% of G6. Known-OU predictors close 8–73% of G5. Learned MLP not better than known-model arms in any regime | **Neural predictor not justified in C0.** Remaining gap is aleatoric or non-causal |
| **H-A3** (delay-robust message content) | UAV3D val, equal bits, 4 age regimes, GRU and OBJ-T senders | delay-aware content ≤ 1% (GRU), ≤ 3% (OBJ-T, 3 s age); bit split ≤ 2.6% | **NO-GO**, closed |
| **G-W1-lite** (learned predictor beats tuned KF at ≥ 1 s, both seeds) | UAV3D val, 962k pairs, scene bootstrap | 5 s: KF 8.84 → GRU 7.42 → OBJ-T 5.60 m; CIs exclude 0 at all horizons | **PASS** |
| W0 mechanism | ablations + inference probe | OBJ-T gain beyond GRU = relational neighbour context (not duplicates, not size) | established |
| **W0-X** (does cross-UAV context help the object-set WM; communication dependency on real data) | own vs fleet d0/d1/d2/loss30, context-only diagnostic, fusion baseline | ideal fleet info −13% (0.5 s), −5% (3 s), 0 (5 s) vs own-view OBJ-T; about 2/3 is a second view of the same car; missed detections −11..−16%; 1-frame delay keeps 40–60%, 2 frames 17–40%; classical fusion < no-comm learned model | **weak communication dependency** for prediction of already-tracked objects; coverage value not measured |
| R7 link binding | uplink simulator, val detections | object messages 15–80× below capacity at 1 MHz; binds at ~20–150 kHz | bits are not the constraint; delay/loss/topology are |
| B (age / scheduling) | R1 audit | old gap closed (Ornee & Sun Whittle); B-mechanism not run | diagnostic only |
| APBS | R1 audit | no-go standalone | closed |

## 2. Direction scores

| Direction | Scientific merit now | Evidence for headroom | Main risk | Decision |
|---|---|---|---|---|
| **A**: learned decentralised object-set world model with the link in the loop | open, but narrower after W0-X: on redundant views the communication value is small; the contribution must come from complementary views or from send decisions. MAMBA / CoDreamer have no link model; Kalman+CI is the classical rival | W0 PASS on real data; W0-X: communication helps the WM only modestly (≤ 13%) and decays with delay on UAV3D, because views are redundant | novelty vs Spaan 2008 / Roth 2005 / MAMBA+link; A1 benchmark tasks still unscreened (D1 rule) | **PRIMARY** |
| **C**: closed-loop planning with prediction | weak in C0 | G-C1-strict FAIL; C1: no learnable predictor value | headroom is non-causal in the abstract sim | **secondary**; only as a downstream use of A's world model (does a better WM change actions?) |
| **B**: age / scheduling | gap closed in the literature | none measured | no defensible contribution | **dropped** as a direction; kept as a baseline family inside A1 |
| H-A3 / APBS | — | NO-GO | — | **closed** |

## 3. Next 7 days (proposal)

1. **A1-0 screen (45%).**
   - Predator-Prey vision-0 and VMAS Discovery, with the communication-dependency regimes R0–R6.
   - D1 / D2 rules exactly as pre-registered.
   - The first output is "does the task depend on communication at all", before any new architecture.
2. **W0 → W1 (25%).**
   - Calibrate the Laplace scales (train hold-out).
   - Run G-W2: downstream tracking AMOTA with OBJ-T inside the tracker.
   - W0-X follow-up only if A1-0 picks a task with complementary views; otherwise W0-X closes as "refinement, not a contribution".
3. **C (20%).**
   - Stop predictor work in the abstract simulator.
   - The one remaining C question is whether OBJ-T predictions change CA-MPC decisions on UAV3D-like targets. It
     waits for G-W2.
4. **B (10%).** Only as baselines (Whittle/AoI schedulers) inside the A1 regimes.

**Day-14 gates unchanged:** JEPA, stochastic latents and model-based RL stay off until W1 and A1-0 justify them.
