# Research sprint plan (21 days, from 08/12), revision 1

The target is experimental evidence for one strong hypothesis in three weeks, not a finished Q1 paper. Phases advance
only through gates. A failed gate closes a hypothesis, not a direction. Revised after the external review of 38363a83
(`s0-revision-r1.md`, R9): C0 runs in parallel from day 1, and pilots come before matrices.

| Days | Work | Output / gate | Status (08/12 01:00) |
|---|---|---|---|
| 1–3 | Novelty audit and the six S0 deliverables | this folder | done; review: approve with revisions |
| 1–3 | S0 revision 1 (R1–R9) | `s0-revision-r1.md` | written; R1 and R8 parts pending |
| 1–3 | R1 reads: MAMBA, Zeng RLC 2025, multiprocess AoI, Plans-not-Percepts, DMAWM, MACT, MARIE, MABL, Ornee & Sun, AoII, multi-UAV active tracking; H-A3 / APBS neighbourhood (FFNet, CoBEVFlow, packetized predictive control, OOSM) | `novelty-addendum-r1.md` | running |
| 1–3 | Data: 4 rows extracted (zips verified and deleted); official-split check; GT audit; **time-base reconstruction** (frames are 0.1–1.55 s apart, not 0.2 s); val detections; train detections (7 chunks) | `runs/swarmwm/data_audit/`; detections | val near done; train queued |
| 1–4 | Uplink simulator (10 ms blocks, CRN, ARQ, expiry, latency in the timeline, irregular frames) | `swarmwm/link/uplink.py`, 13 tests | done |
| 2–4 | R7 binding-constraint check: bits per UAV per frame vs capacity over bandwidth × BS distance | constrained regimes or "weak constraint" | next (after val detections) |
| 1–7 | **C0** in parallel: abstract closed-loop simulator, decoupled vs causal-joint vs privileged-joint, regimes incl. negative controls; simulator survey | `c0-headroom.md`, G-C1 | running |
| 3–5 | Receiver / tracking harness: PubTracker with reconstructed time steps, Kalman + OOSM re-propagation, ledger; AMOTA scene-bootstrap via per-scene counts (validated against the official evaluator) | harness + validation | — |
| 4–6 | R4 diagnostics on val: V(τ) nonlinearity, P6/P6m/P6a disagreement, rank reversals, joint-vs-independent gap; Exp B0 headroom (G-B1) | G-B1, B-mechanism go / no-go | — |
| 4–7 | Exp A0 message types at equal bits (detections, Kalman belief, predicted belief, matched MLP/GRU pilot, privileged predictive message); A1 topology spec | G-A1 (revised) | — |
| 5–7 | H-A3 pilot: information-age distributions 0.5–5 s; arms A3-0..A3-4 at equal serialized bits, small models | H-A3 go / no-go for W0 | — |
| 8–14 | W0 matched pilot (2 objectives × 1 size × 2 seeds), then confirmatory matrix only if justified; factorized vs monolithic; probabilistic heads and calibration | G-W1, G-W2, G-JEPA | — |
| 15–21 | Closed-loop evaluation of the selected direction; ablations; robustness; lock and test on the 30 test scenes; research draft | locked results | — |

**Decision points:**
- **Day 7:** choose the primary direction from G-B1 / B-mechanism, G-A1 / H-A3 pilot and G-C1 evidence. Scientific
  merit over asset reuse.
- **Day 14:** keep or drop JEPA, stochastic latents and model-based RL by their gates.

**Resources:**
- One shared GPU through the lock: detections now (val ~45 min, train ~3.5 h), world-model training later.
- CPU (6 WSL cores): uplink simulation, scheduling, Kalman baselines, C0.
- Disk: C: ~320 GB free after deleting the verified UAV3D zips; UAV3D v1.0 extracted in WSL (75 GB).

**Open items:**
- More UAV3D rows if val / test size limits CIs (each row ≈ 18 GB, ~7–8 val scenes).
- Access to U2UData (HF 401) if longer sequences are needed.
- Closed-loop simulator for C beyond the abstract one (decided from C0).
- Air-to-air channel model for topology A1-T2.
