# Literature evidence map (S0, 08/12)

**Status legend:**
- **F**: full text read by us (details in `novelty-fulltext.md` or `world-model-architecture-comparison.md`);
- **M**: method sections read;
- **A**: abstract / system model only;
- **K**: general knowledge, not re-checked;
- **U**: unread or inaccessible.

"Covers" names the elements of our candidate ideas each paper already occupies. 2026 items are mostly preprints and
not peer-reviewed.

## 1. World model × communication / cooperative perception (novelty-critical)

| Paper | Status | Setting | Covers |
|---|---|---|---|
| WorldGT, Guess and Send (arXiv 2610.29587) | F | 1 camera link (KITTI, VisDrone UAV video) | receiver twin (ACK-synced), shared world model, counterfactual task-output packet value, value × LDPC loss probability with joint selection + protection; no ARQ/queue/multi-frame delay |
| WM-CDT (arXiv 2605.16547, Saad group) | F | 1 UAV navigation, AirSim + Sionna | RSSM at the edge, per-token counterfactual long-horizon value (CIV), token selection + control by imagination; no delay model |
| Mirror-JEPA, Fresh Not Full (arXiv 2611.36561) | F | CooperScene, 3 CAV + RSU | exact sender mirror of receiver features, hold/predict/clear, JEPA predictor (no non-JEPA control); fixed per-condition delay |
| MirrorComm (arXiv 2611.02405) | F | OPV2V | mirrored predictors, top-k discrepancy corrections; no wireless model |
| Agentic LinkDreamer (arXiv 2610.39258) | F | V2X-Real, 1 ego + 1 collaborator | world model + per-action detection-risk estimate (hold / imagine / refresh); binary outages |
| World4V2X (IJCAI 2026) | F | OPV2V / V2XSet | receiver belief + diffusion refinement; fixed 200 ms delay; no decisions |
| V2X-INCOP (T-IV 2024) | F | V2X-Sim, OPV2V, DAIR | receiver-side recovery under i.i.d. drops |
| Jiang et al., SemCom with world models (TCOM 2026; arXiv v1 read) | F | 1 camera uplink | WFM prediction at BS, depth-feedback trigger, LLM transmission timing |
| How2comm (NeurIPS 2023) | M | V2X | flow-guided delay compensation |
| SchedCP (arXiv 2502.10456) | F | V2X-Sim, 4 collaborators | DDQN scheduling from CSI + receiver confidence; Shannon rate |
| GOSC (arXiv 2609.39477) | F | 6–10 agents, grid SAR | value-priced typed messages vs common knowledge; HARQ/FBL; shared-uplink price; one-shot success weighting; finds precise valuation unnecessary |
| LocMW, Update the unseen only (arXiv 2607.20967) | F | BS downlink broadcast | Max-Weight AoI with state predicted across a fixed delay |
| TWIST (arXiv 2605.27205); PSC (arXiv 2602.10542) | F | single link | token synchronisation; conceptual predictive state under fixed delay |
| CoDS (IEEE 2026) | U (IEEE page inaccessible; arXiv 2512.22513 is OPV2V only) | V2X | digital SemCom for cooperative perception |

## 2. Remote estimation / AoI (antecedents of arrival-time valuation)

| Paper | Status | Covers |
|---|---|---|
| Sun, Polyanskiy, Uysal, IEEE TIT 2020 | F (proofs skimmed) | sampling threshold from signal variation over random service time (Wiener, single link) |
| Chen, Ephremides, IEEE/ACM ToN 2024 | F | AoII with a random-delay PMF (binary Markov, single link) |
| Huang et al., HARQ remote estimation (arXiv 1903.12472) | F | retransmit-vs-new by expected MSE over multi-slot HARQ delivery (Kalman, single sensor) |
| Chen et al., SE-DRL (arXiv 2212.12704) | F | N Kalman sensors, M < N fading channels; per-slot success only |
| Liu/Vucetic multi-sensor (arXiv 2205.11861, 2109.12562) | A | multi-sensor channel scheduling; single-slot only |
| Finite-rate belief sharing for tracking (arXiv 2610.40010) | F | value of communication per bit for quantised track posteriors (ideal channel) |
| Tran et al. (arXiv 2601.21482) | F | PPO sensor scheduling with sample-age delays, reliable links |
| Ornee & Sun (ToN 2021); multi-user AoII | U | to read before claiming multi-agent arrival-time valuation |

## 3. World-model algorithms

| Paper | Status | Note |
|---|---|---|
| LeWorldModel (arXiv 2603.19312) | M | JEPA + SIGReg, ~15M, CEM; MIT code |
| DreamerV3 (Nature 2025) | M | RSSM, imagination actor-critic; MIT (JAX) |
| TD-MPC2 (ICLR 2024) | M | decoder-free, MPPI; MIT |
| DINO-WM (ICML 2025) | M | frozen DINOv2 tokens; 53 s/plan |
| Dyn-O (NeurIPS 2025) | M | object slots, attention + per-slot Mamba; no licence file |
| C-SWM (ICLR 2020) | M | object GNN, contrastive; MIT |
| World Models 2018, PlaNet, Dreamer V1, MuZero, I-JEPA, V-JEPA, V-JEPA 2 | K | background |

## 4. Multi-agent world models / MARL

| Paper | Status | Note |
|---|---|---|
| MA-JEPA (arXiv 2609.33563) | F | per-agent JEPA world models, training-time joint predictor, SMAC, no communication at execution |
| MABL (AAMAS 2024) | M | bi-level RSSM (global / agent), MAPPO in imagination; code URL not found |
| MARIE (TMLR) | M | per-agent VQ tokens + Perceiver aggregation; MIT |
| MAMBA (AAMAS 2022) | U | **communication inside Dreamer-style multi-agent world models: must read (most dangerous for A)** |
| DMAWM, MATWM, MACT, Disentangled MA world model (ICML 2026), Communicating Plans Not Percepts, Counterfactual semantic-social WM, ToM2C | U | Direction A reading list |

## 5. World model × UAV / embodied

| Paper | Status | Note |
|---|---|---|
| CommDreamer (arXiv 2611.24244) | F | single UAV, DreamerV3 for SINR-aware trajectory on Sionna RT; AeroCity-RT public (MIT) |
| AirDreamer (arXiv 2606.03252) | M | single drone, Isaac Sim / OmniDrones, 38 h on 2x RTX 4090; no dataset |
| DayDreamer, SkyDreamer, Flying on Imagination, aerial image-goal WM, WorldVLN, DuoWM, Tiny Dreamer | U | Direction C reading list |
| Multi-UAV tracking with DRL + distributed cognitive MPC (IEEE Access 2026) | U | Direction C prior art |

## 6. Datasets / simulators (multi-UAV)

| Name | Status | Key facts for us |
|---|---|---|
| UAV3D | F + local | 5 UAVs, 1,000 × 20 frames (4 s), 3D boxes, **instance tokens verified** (167,750 instances, 19.8 annotations each); recorded trajectories |
| U2UData (ACM MM 2024) | M | 3 UAVs, 700 × 15 s, LiDAR 10 Hz; HF returned 401; frame-random split |
| U2UData+ / U2USim+ (AAAI 2026) | M | 15 UAVs, 600 s traces, 3.62 TB (252 GB public); **closed-loop multi-UAV simulator** (UE5.2, ROS 2); annotation coverage unclear |
| Air-Co-Pred (NeurIPS 2024) | M | 4 static drones, ~20 s at 2 Hz, nuScenes format |
| AirV2X-Perception (NeurIPS 2025) | A | 3–5 drones + vehicles/RSUs, 5 Hz, MOT labels |
| Griffin (AAAI 2026) | M | 1 drone + 1 car, persistent track IDs |
| CoPerception-UAVs | M | samples ~4 s apart, no sequences: unsuitable |
| MCOP (ICCV 2025) | M | no new data (occupancy labels on UAV3D / Air-Co-Pred / GauUScene) |
| AeroCity-RT | M | single UAV, Sionna RT, closed loop, MIT |
| VMAS, OmniDrones, gym-pybullet-drones, PettingZoo MPE, SMACv2, MAMuJoCo, AirSim/Colosseum | K | **to verify** as fast multi-agent / multi-drone simulators for directions A and C |
