# SwarmWM sprint: kickoff and preparation (07/12)

**Direction (ChatGPT, approved by the user):** receiver-centric world model for multi-UAV cooperative perception. The
model predicts the task value of each semantic message at the time it arrives over the wireless link, and chooses what
to send.
- **Paper 2:** recorded UAV3D trajectories, no flight control.
- **Paper 3:** flight actions.

This file records the 07/12 kickoff and the original sprint plan.

**Tiến độ 10/12.** Nhánh A-P kiểm tra chọn gói track theo trạng thái của bên nhận trên UAV3D. OBJ-T dự đoán
chuyển động (P), còn Q ước lượng bên nhận thiếu gì và C ước lượng track từ bên gửi có đáng tin hay không.
Kết quả hiện tại và trạng thái bàn giao nằm trong [ISWM learned Q/C](iswm-qc-phase1.md) và
[G-W2 tracking](w1-gw2-tracking.md). Nhánh A-D đo mức phụ thuộc vào truyền thông khi tác tử phải ra
quyết định trong môi trường tương tác. Validation Q/C r1, 1b, 1c, đối chiếu G-W2 và 12 lượt Discovery-lite
80M đã hoàn tất. Kết quả 80M được phân tích riêng trong [A1-1 screen](a1-1-screen.md).

**Bước tiếp ngày 11/12.** [Pilot horizon](multistep-planning-pilot.md) kiểm tra các chuỗi gửi 1/3/5/10 bước
trên bốn scene train, với bộ lập lịch tập trung, codec và receiver Coverage2. Đã hoàn tất 68/68 cặp scene–arm
và [bảng kết quả](../../../runs/swarmwm/planning/pilot_summary.md). Thiết kế có phần đuôi hai frame để H1 tính cả gói
đến trễ. Đây là chẩn đoán ban đầu cho phép thử multi-step đầy đủ.

## 1. Facts verified against the repository

| Claim in the proposal | Check | Source |
|---|---|---|
| Ego AMOTA 0.542; cooperative KF sync 0.690; loss 50% 0.635; delay 1 frame 0.631; delay 2 frames 0.529 | Correct (3 dev scenes, 60 frames, no CI) | `2026-11-04_uav3d/uav3d-proto-box-results-2026-11-04.md` |
| "+14.8 AMOTA from cooperation" | Correct as kf_nor sync minus ego, but **mostly not delay compensation**: velocity in the message alone gives +0.07 at zero delay (KF-0 0.622 → KF-V 0.690). Box messages without velocity give 0.594 (+5.2). | `uav3d-proto-v1.1-budget-queue-2026-11-04.md` §1 |
| Kalman not tuned | Partly outdated: sensitivity was run (sigma_a × gate). At 2-frame delay the retained mAP gain rises only from 28% to 33%. | same, §1 |
| "Receiver-aware message selection already tried" | Correct, and the results are specific:<br>• "send only what the receiver lacks" is **wrong for tracking**: it drops AMOTA below ego, because messages mainly confirm tracks;<br>• receiver feedback with its bits charged ≈ helper-redundancy rule;<br>• progressive messages with deadline ≈ channel oracle;<br>• content/order headroom +0.025…0.044 AMOTA over the best heuristic was **not** captured by two simple causal estimators. | `2026-11-18_design-reset/swarmbridge-design-review-2026-11-18.md` §5c |
| Runtime "129–224 ms" | Superseded: across all 60 independent MPC arms with H ≥ 1, p99 is 105–227 ms and 47–83% of slots exceed 50 ms | `paperA_ix/paper/ix_levels_all.csv` |
| (not in the proposal) Scheduling on UAV3D was already piloted with a real channel trace | 05/11, mmWave ray-tracing trace (Munich), beam management + per-frame scheduling, real KF-PV packet sizes, 3 dev scenes:<br>• causal greedy beats round-robin by +0.011 AMOTA;<br>• the best causal heuristic is 0.008 below the channel-oracle greedy (0.621 vs 0.629);<br>• the diagnostic planner was worse than greedy, so **no true upper bound** existed;<br>• even sending everything at age 1 frame loses 0.059 AMOTA vs age 0. | `reports/wireless-abc.md` §C v2; `uav3d_comm/proto/c_track2.py` |
| Reusable modules | `boxcodec.py`, `kalman.py`, `ledger.py`, `budget_proto.py`, `queue_proto.py` (UAV3D) and `env.py`, `env_la.py`, `ja_sched.py`, `a9_mpc.py`, `offpolicy_train.py` (wireless) exist. Also present: `value_curve.py`, `c_track*.py`, `kalman_sens.py` | `swarmbridge/experiments/uav3d_comm/proto/`, `uav_semcom/` |

## 2. Gate G0 (dataset): blocking constraints

| Item | Status |
|---|---|
| UAV3D local data | **v1.0-mini only**: 20 scenes, all Town10; 16 train and 4 val in the infos pkl; 7.1 GB. Earlier work used 3 dev scenes (scene_11, 13, 15). |
| Scene length | 20 frames per scene (1,000 scenes, 5 UAVs, CARLA + AirSim). **Corrected 08/12 (s0-revision-r1.md, R6):** the frames are NOT 0.2 s apart. The simulated step is irregular, 0.1–1.55 s (median ≈ 0.5 s), recovered from the annotations; a scene lasts 3.8–17.5 s (median 10 s). Sample timestamps are renderer wall-clock (≈ 2.7 s apart). |
| Full dataset | About 350 GB (extrapolated from the mini: 7.1 GB per 400 samples). Official val is 150 scenes (~50 GB of images). Free space: WSL ext4 835 GB, C: 248 GB, so it fits in WSL. Source: project page `https://huiyegit.github.io/UAV3D_Benchmark/` (Google Drive; the earlier gdown quota problem may recur). |
| Detector | UAV3D collaborative checkpoints exist locally (`external/uav3d_ckpt/`: lower-bound, upper-bound, V2VNet, DiscoNet). They were trained on the official train split: **detections on train scenes are optimistic**. World-model training data must account for this, for example by using noisy GT-derived detections or a held-out split. |
| Downloaded (07/12, browser) | v1.0 metadata + town03/06/07/10 row1 (72 GB; extracted to WSL `~/data/uav3d/v1.0`, segmentation images skipped). The 4 rows hold **200 scenes: 30 val, 30 test, 140 train** (official splits.py). |
| Contamination check | v1.0-mini = v1.0 scenes **0850–0869** (all 400 sample tokens match).<br>• The old dev scenes 11/13/15 are v1.0 **val** 0861/0863/0865.<br>• The box-decoder fine-tune set (mini_train) contains v1.0 **test** 0853/0855.<br>Rule: scenes 0850–0869 are excluded from any evaluation. They lie in town10_row3, which is not downloaded, so the 4 downloaded rows are clean. |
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

**Full-text read (07/12, `novelty-fulltext.md`):**
- None of the six papers models a per-message delay distribution. Delays are fixed (Mirror-JEPA, World4V2X), binary
  outages (LinkDreamer), absent (MirrorComm, finite-rate tracking), or slot-wise Shannon capacity (SchedCP).
- Already covered, so not claimed:
  - a sender mirroring the receiver state with residual updates;
  - world models in cooperative perception;
  - per-action risk-based choice among hold, predict and refresh (LinkDreamer Eq. 38);
  - DRL scheduling from CSI plus semantic state (SchedCP);
  - value of communication per bit for track sharing.
- Plausibly novel: per-message value at the random arrival time, integrated over a link-adapted delay distribution; a
  stochastic receiver belief (an exact mirror breaks under random delivery); multi-UAV track messages with channel
  contention.
- Mandatory comparisons:
  - track Change / mirror (send-on-delta);
  - top-k discrepancy;
  - per-action risk evaluated at send time;
  - SchedCP-style DDQN;
  - an AoI scheduler;
  - **our own method valued at send time or at the mean delay**, the ablation that tests the novel element.
- **Second pass (WorldGT, LocMW, Jiang et al., V2X-INCOP): WorldGT (arXiv 2610.29587) is the closest paper.**
  - It covers a single link, evaluated on KITTI and VisDrone UAV video.
  - An ACK-synchronised receiver twin and a shared world model give counterfactual task values (all-refresh vs.
    prediction only).
  - Each value is weighted by the codeword failure probability on 5G NR LDPC links under Rayleigh fading, and selection
    and protection are chosen jointly (Eq. 13).
  - There is no ARQ, no queue and no multi-frame delay.
- Covered after the second pass:
  - receiver twins;
  - counterfactual task scoring;
  - loss-probability weighting;
  - state prediction across a fixed delay (LocMW).
- Remaining delta, narrowed: arrival-time valuation over a multi-slot delay distribution (ARQ, queues,
  delayed-CQI/OLLA, contention), a track-state belief, and multi-UAV uplink contention.
- Strongest baseline: a WorldGT-style twin with delivery probability but no arrival time.
- **Third pass (TWIST, PSC, remote estimation / AoII with random delay): arrival-time valuation alone is NOT novel.**
  - Sun–Polyanskiy–Uysal (IEEE TIT 2020): Wiener source over a random-delay queue.
  - Chen–Ephremides (IEEE/ACM ToN 2024): AoII with a random-delay PMF.
  - Huang et al.: Kalman state over multi-slot HARQ delivery.
  - Chen et al. SE-DRL: N Kalman sensors on M fading channels, with contention; per-slot success only.
- **Defensible claim, only as a combination:**
  - perception-level multi-object tracks from several UAVs (birth/death, misses, association, task risk);
  - a link-adapted uplink with multi-slot random arrival (ARQ, queues, delayed-CQI MCS with OLLA, interference);
  - multi-UAV contention;
  - arrival-time valuation driving the scheduling.
- The paper must cite those antecedents and use their policies as baselines: AoI/AoII threshold, SE-DRL-style
  AoI × channel scheduler, HARQ-aware MSE per track.
- It must show that the track state and the link realism change decisions relative to Gauss–Markov abstractions.
- Unread, and could narrow the gap further: Liu/Vucetic multi-sensor HARQ papers (2205.11861, 2109.12562); Ornee & Sun
  (OU through queues); multi-user AoII.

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

**Exp 0 design consequence of the 05/11 pilot.** Scheduling headroom over greedy was small there: 0.008 to the channel
oracle, with no real upper bound. Exp 0 must therefore:
- build a true upper reference (exhaustive or beam search over message sets with future knowledge, per oracle type);
- use the link-adapted channel (contention, ARQ, random delay), where Paper A found conclusions change.

If the gap to greedy stays below about 0.01 AMOTA, G1 fails.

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
