# Research sprint plan (21 days, from 08/12)

The target is experimental evidence for one strong hypothesis in three weeks, not a finished Q1 paper. Phases advance
only through gates. A failed gate closes a hypothesis, not a direction.

| Days | Work | Output / gate | Status |
|---|---|---|---|
| 1–3 | Novelty audit (21 papers in full) and the six S0 deliverables | this folder | **done** (08/12), awaiting review |
| 1–3 | Data: UAV3D v1.0 4 rows (200 scenes; 140 / 30 / 30), mini-contamination rule, val detections on GPU | manifest; detections | extraction and GPU running |
| 2–4 | Read MAMBA, DMAWM, MARIE / MABL details (A); Ornee & Sun, multi-user AoII (B); multi-UAV active tracking with cognitive MPC (C) | addendum to the novelty audit | next |
| 2–4 | Verify simulators for C (VMAS, OmniDrones, gym-pybullet-drones; abstract-simulator spec) | simulator note | next |
| 4–7 | Shared infrastructure: uplink simulator on UAV3D, receiver / tracking harness, val detections; Exp B0 and Exp A0 on val | G-B1, G-B2, G-A1 | — |
| 4–7 | Exp C0 headroom in the abstract simulator (if chosen) | G-C1 | — |
| 8–14 | Exp W0 world-model benchmark (object-set models, matched JEPA control) on the train scenes; integrate the winning model into B or A | G-W, G-JEPA | — |
| 15–21 | Closed-loop evaluation of the selected direction: decision model (greedy / MPC / model-based RL), ablations, robustness, lock and test on the 30 test scenes; research draft | locked results | — |

**Decision points:**
- **Day 7:** choose the primary direction from G-B1/B2, G-A1 and G-C1 evidence. Do not choose it by asset reuse.
- **Day 14:** keep or drop JEPA and RL by their gates.

**Resources:**
- One shared GPU through the lock: detection and world-model training.
- CPU (6 WSL cores): uplink simulation, scheduling, Kalman baselines.
- Disk: WSL has ~850 GB free; C: ~300 GB.

**Open items for the authors:**
- More UAV3D rows if val/test size limits CIs (each row ≈ 18 GB, ~7–8 val scenes).
- Access to U2UData (HF 401) if longer sequences are needed.
- Choice of a closed-loop simulator for C.
