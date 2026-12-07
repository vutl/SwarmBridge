# Exp 0 harness: specification (draft, 07/12)

Goal: measure, before any learning, whether predictive message valuation has headroom on UAV3D cooperative tracking
under a link-adapted uplink. Gate G1 fails if the best predictive/oracle reference is less than about 0.01 AMOTA above
the best causal heuristic.

## Data
- **Development:** UAV3D v1.0-mini dev scenes 11, 13 and 15 (60 frames), the only mini scenes with per-UAV detections
  (`runs/uav3d_comm/agents_ft_cap500`). The other mini scenes were used to fine-tune the box decoder.
- **Evaluation:** new UAV3D v1.0 scenes once downloaded. Per-UAV detections come from GPU inference with the same
  decoder (`uav3d_comm/infer_agents.py`, through the GPU lock). Official val/test scene lists are in
  `collaborative_perception/bevfusion/projects/splits.py`. Detector checkpoints were trained on train, so evaluation
  uses val/test scenes only.
- The UAV3D code is reused read-only; SwarmWM code lives in `swarmbridge/experiments/swarmwm/`.

## Pipeline (reused)
Per frame (corrected 08/12: the frame step is irregular, 0.1–1.55 s, median ≈ 0.5 s; use the reconstructed time axis `runs/swarmwm/data_audit/timebase_trainval.json`, see s0-revision-r1.md R6):
1. Helper UAVs 1–4 run a sender-side CV-Kalman (`proto/kalman.py`) and form KF-PV candidates. The codec is
   `boxcodec` (87 bit per box, 132-bit header).
2. A scheduler/policy chooses the message content per helper (subset, order).
3. The uplink returns per-packet completion times.
4. The receiver (UAV0 / BS) applies the causal ledger rule: it uses the newest arrived packet, max age 3. It forecasts
   each box by its age, fuses with noisy-OR and caps at 500 boxes (`box_proto` kf_nor).
5. The PubTracker (dt = reconstructed step per frame pair) computes AMOTA; mAP is computed separately.

## Uplink (new; Paper A link adaptation reused)
- Import `env_la.bler`, `env_la.cqi_for` and `env_la.LinkAdapter`, plus the LTE CQI tables from `env.py`. Paper A's
  and SwarmWM's link adaptation are therefore the same code.
- **Geometry:** UAV positions from UAV3D ego poses. The BS position is fixed per scene; its placement rule is set
  before any results. Air-to-ground path loss with Al-Hourani LoS probability and Rician fading uses Paper A's urban
  parameters.
- **Time:** blocks of `tb` seconds inside each (irregular) frame step (candidate 10 ms). One MCS per block, chosen from a CQI
  report `d` blocks old with 1 dB error. The BLER is logistic in the worst in-block SINR. OLLA targets 10% BLER.
  ARQ retransmits until the packet deadline.
- **Contention:** M channels shared by 4 helpers. Co-scheduled helpers on the same channel interfere. The per-block
  channel assignment comes from the policy or a fixed rule (round-robin, max-rate, or JA as in Paper A).
- **Output:** per packet, the completion time, giving a random arrival time and therefore a random message age at the
  receiver. Packets that miss their deadline are dropped.
- Configurations: M ∈ {1, 2}; bandwidth such that sending every KF-PV box is infeasible in a share of frames (set from
  the payload distribution before results).

## Policies
| ID | Policy |
|---|---|
| P0 | ego only |
| P1 | send all (no channel limit, age 0): reference |
| P2 | round-robin helper per block, all boxes |
| P3 | confidence order, progressive within deadline |
| P4 | helper-redundancy suppression (best earlier heuristic) |
| P5 | AoI + queue + CQI scheduling |
| P6 | Kalman belief-aware greedy, valued at send time (WorldGT/LinkDreamer-style: delivery probability, no arrival time) |
| P6a | same, valued at the **arrival-time distribution** (the novel element; computed analytically with the KF-propagated belief) |
| P7 | P6a with a short receding horizon (MPC) |
| R1 | remote-estimation baseline: AoI/AoII-threshold per track (Sun / Chen–Ephremides style) |
| R2 | SE-DRL-style AoI × channel-state scheduler (Chen et al.; heuristic threshold form first) |
| R3 | HARQ-aware expected-MSE policy per track (Huang et al. style), Gauss–Markov abstraction of the track |
| O-ch | P6a with oracle future channel (realised block SINR / ACKs) |
| O-sem | P6a with oracle future semantic evidence (future GT / detections) |
| P6m | P6 valued at the mean delay (control arm: separates distribution-awareness from delay-awareness) |
| O-both | both oracles, with beam / exhaustive search over message subsets: a **privileged best-found reference**, not a certified upper bound (certified bounds only where exhaustive enumeration is feasible, reported separately) |

The earlier 05/11 pilot had no true upper bound, because its planner was worse than greedy. O-both must be checked to
be ≥ every causal policy on every scene; otherwise its search is too weak.

## Measures
- AMOTA (primary) and mAP, at matched airtime (and matched delivered bits).
- Per-message diagnostics: age at use, drop rate, delay distribution, and the share of value lost to age.
- Seeds: 3 channel seeds per scene in development; evaluation seeds and scenes are fixed before results.

## Gate G1 (engineering gate, not a scientific conclusion)
G1 passes if both hold, under at least one realistic configuration:
- the gap between O-both (or O-sem) and the best of P2–P6 is at least 0.01 AMOTA;
- P6a − P6 > 0 and P6a − P6m > 0, each with effect size and scene-bootstrap CI excluding 0 (the arrival-distribution element matters);
- P6a beats R1–R3, i.e. the perception-level track state and link realism change decisions relative to the
  remote-estimation abstractions (required by the third-pass prior-art result).

Otherwise, report the result. Failure rejects only the UAV3D scheduling hypothesis for direction B; it does not close directions A or C (see experimental-protocol-v0.md).
