# SwarmWM sprint: kickoff and preparation (07/12)

**Direction (ChatGPT, approved by the user):** receiver-centric world model for multi-UAV cooperative perception. The
model predicts the task value of each semantic message at the time it arrives over the wireless link, and chooses what
to send.
- **Paper 2:** recorded UAV3D trajectories, no flight control.
- **Paper 3:** flight actions.

This file checks the proposal against the repository, lists what is already known, and sets the compressed sprint plan.
No experiment has been run for SwarmWM yet.

## 1. Facts verified against the repository

| Claim in the proposal | Check | Source |
|---|---|---|
| Ego AMOTA 0.542; cooperative KF sync 0.690; loss 50% 0.635; delay 1 frame 0.631; delay 2 frames 0.529 | Correct (3 dev scenes, 60 frames, no CI) | `2026-11-04_uav3d/uav3d-proto-box-results-2026-11-04.md` |
| "+14.8 AMOTA from cooperation" | Correct as kf_nor sync minus ego, but **mostly not delay compensation**: velocity in the message alone gives +0.07 at zero delay (KF-0 0.622 → KF-V 0.690). Box messages without velocity give 0.594 (+5.2). | `uav3d-proto-v1.1-budget-queue-2026-11-04.md` §1 |
| Kalman not tuned | Partly outdated: sensitivity was run (sigma_a × gate). At 2-frame delay the retained mAP gain rises only from 28% to 33%. | same, §1 |
| "Receiver-aware message selection already tried" | Correct, and the results are specific:<br>• "send only what the receiver lacks" is **wrong for tracking**: it drops AMOTA below ego, because messages mainly confirm tracks;<br>• receiver feedback with its bits charged ≈ helper-redundancy rule;<br>• progressive messages with deadline ≈ channel oracle;<br>• content/order headroom +0.025…0.044 AMOTA over the best heuristic was **not** captured by two simple causal estimators. | `2026-11-18_design-reset/swarmbridge-design-review-2026-11-18.md` §5c |
| Runtime "129–224 ms" | Superseded: across all 60 independent MPC arms with H ≥ 1, p99 is 105–227 ms and 47–83% of slots exceed 50 ms | `paperA_ix/paper/ix_levels_all.csv` |
| Reusable modules | `boxcodec.py`, `kalman.py`, `ledger.py`, `budget_proto.py`, `queue_proto.py` (UAV3D) and `env.py`, `env_la.py`, `ja_sched.py`, `a9_mpc.py`, `offpolicy_train.py` (wireless) exist. Also present: `value_curve.py`, `c_track*.py`, `kalman_sens.py` | `swarmbridge/experiments/uav3d_comm/proto/`, `uav_semcom/` |

## 2. Gate G0 (dataset): blocking constraints

| Item | Status |
|---|---|
| UAV3D local data | **v1.0-mini only**: 20 scenes, all Town10; 16 train and 4 val in the infos pkl; 7.1 GB. Earlier work used 3 dev scenes (scene_11, 13, 15). |
| Scene length | **20 frames at 0.2 s = 4 s per scene**, also in the full dataset (1,000 scenes × 20 frames, 5 UAVs, CARLA + AirSim). A "long horizon" means at most a few seconds, so world-model horizons are 1–10 frames. |
| Full dataset | About 350 GB (extrapolated from the mini: 7.1 GB per 400 samples). Official val is 150 scenes (~50 GB of images). Free space: WSL ext4 835 GB, C: 248 GB, so it fits in WSL. Source: project page `https://huiyegit.github.io/UAV3D_Benchmark/` (Google Drive; the earlier gdown quota problem may recur). |
| Detector | UAV3D collaborative checkpoints exist locally (`external/uav3d_ckpt/`: lower-bound, upper-bound, V2VNet, DiscoNet). They were trained on the official train split: **detections on train scenes are optimistic**. World-model training data must account for this, for example by using noisy GT-derived detections or a held-out split. |
| Licence / terms | To be read on the project page before download; results stay outside public git if the terms require it. |

## 3. Prior art (verified to exist; full texts not yet read)

| Paper | Overlap |
|---|---|
| Mirror-JEPA, "Fresh, Not Full" (arXiv 2611.36561, 26/11/2026) | Very high: the sender mirrors the receiver's latent state over real C-V2X links. Reports ×4.5 less communication. Confidence-based selection recovers < 5% of the delay loss. |
| MirrorComm (arXiv 2611.02405) | Very high: mirrored world models for communication-efficient cooperative perception (found during this check) |
| Agentic LinkDreamer (arXiv 2610.39258) | High: world-model decision making for intermittent V2X cooperative perception (found during this check) |
| World4V2X (IJCAI 2026, paper 195) | High: consistency-driven world model for V2X cooperative perception |
| Measuring the Value of Communication in Multi-Agent Tracking (arXiv 2610.40010) | High: finite-rate belief sharing, CI fusion |
| SchedCP (arXiv 2502.10456); How2comm (NeurIPS 2023) | RL scheduling with semantic and channel information; delay compensation |

The claim "first to combine JEPA / world model / cooperative semantic communication" is excluded.

The remaining candidate gap must be checked against the first four papers above. It is:
- arrival-time-conditioned task value of each message;
- obtained by counterfactual receiver-belief rollouts;
- for **multiple UAVs competing for link-adapted uplink resources** (CQI delay, MCS, ARQ, co-channel interference).

Real wireless contention is the part the V2X papers model least.

## 4. Compressed sprint plan

The plan advances only when a gate passes. The roadmap (16 weeks) is compressed by running steps in parallel.

| Step | Content | Gate |
|---|---|---|
| S0 (now) | Read the full texts of Mirror-JEPA, MirrorComm, LinkDreamer and World4V2X; write the gap statement. Decide the UAV3D download (val first, ~50 GB; then train). Build the Exp 0 harness on the mini data. | G0 |
| S1 | **Exp 0 headroom audit** on UAV3D with the link-adapted channel of Paper A (5 UAVs, few channels, interference). Policies P0–P8 of the proposal, mapped to the existing code. The privileged planner is split into a future-channel oracle and a future-semantic-evidence oracle. Matched airtime. Metrics: AMOTA, mAP. | G1: predictive headroom clearly above P6/P7 (Kalman greedy / MPC) |
| S2 | Dynamics and belief models: CV, tuned KF, GRU, object Transformer, JEPA-style matched pair. Measures: ADE/FDE, visibility and existence, calibration, downstream tracking. | G2, G3 |
| S3 | Decision: learned value, world model + MPC, model-based RL vs strong heuristics at equal budget; unseen scenes. | G4, G5 |

**Exp 0 must re-measure what failed before**, not assume it. The earlier negatives were obtained with:
- a synthetic channel (independent links, no LA, no interference);
- simple estimators trained on 2 scenes;
- 3 dev scenes.

The questions still open are listed in design review §5c:
1. realistic LA contention;
2. stronger estimators trained on enough scenes;
3. longer dependencies;
4. test with CI.

## 5. Decisions needed from the user

1. Download UAV3D official val (~50 GB) now, and later train (~300 GB)? This requires accepting the dataset terms.
2. GPU time for detector inference on the downloaded scenes (UAV3D checkpoints, existing `infer_agents.py`), through
   the GPU lock.
