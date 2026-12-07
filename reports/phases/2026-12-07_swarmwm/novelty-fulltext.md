# Prior-art full-text read: world-model / value-of-communication papers vs. the SwarmWM candidate gap

Date: 2026-12-07. All six papers were read in **full text**: the five arXiv papers through the arXiv HTML pages, converted locally to text, and World4V2X through the IJCAI proceedings PDF, extracted with pdftotext. Nothing below comes from abstracts alone. Section, table and equation numbers refer to each paper's own numbering. Where a field says "not stated", I searched the full text and found nothing. I also checked each paper's text and arXiv abstract page for a code or repository link; none of the six papers gives one.

Candidate-gap elements used for the overlap assessment:
- **E1** Multi-UAV (aerial) cooperative perception or tracking, with a central receiver (base station). Dataset: UAV3D, 5 UAVs.
- **E2** Semantic object-level messages: detections, or Kalman track states with velocity.
- **E3** A realistic link-adapted uplink: delayed CQI, MCS, BLER, OLLA, ARQ, co-channel interference, several UAVs contending for few channels, queues and deadlines. The result is a **random arrival time**.
- **E4** A receiver-centric world model that predicts the receiver's future belief under **counterfactual communication actions** (send A, send B, or send nothing).
- **E5** A message's value is the expected task-risk reduction **at its random arrival time, integrated over the delay distribution**.
- **E6** Decisions about which UAV sends which message (scheduling and selection), made by greedy search, MPC or model-based RL.
- **E7** A JEPA objective (optional).

---

## 1. Mirror-JEPA: "Fresh, Not Full: Closed-Loop Latent Prediction for Cooperative Perception over Real C-V2X Links"
Y. Yang, N. Xu, J. J. Yang (University of Georgia). arXiv 2611.36561v1, 26 Nov 2026. https://arxiv.org/abs/2611.36561, full text at https://arxiv.org/html/2611.36561v1

**Task, data and agents.** The task is LiDAR 3D object detection with intermediate (BEV-feature) fusion. The detector is the frozen CoSDH checkpoint (PointPillars, 0.4 m voxels), and the dataset is CooperScene: 3 connected vehicles (CAVs) plus 1 RSU, 10 Hz, 14 public scenes (Sec. 3.1). Each of the three CAVs takes a turn as receiver ("query"). The RSU only sends. A query has up to 3 collaborators, 2.5 on average. The test set has 2 scenes and 3,936 queries; the DEV set has 2 scenes and 2,406 queries (Sec. 3.1, "Data splits").

**What is sent and what is predicted.** Senders transmit sparse BEV feature cells at three scales: 12, 20 or 36 B per cell including a 4-byte index. They also send a per-cell mode map with four modes, hold / pred / clear / send. In the keyframe protocol, a full native message goes out every 10 frames (Sec. 4.3, 4.4, App. A). Each sender keeps an **exact mirror of the receiver's feature state** M(t). This works because the receiver's update is deterministic once the messages and their arrival frames are known (Sec. 4.1). The mirror matched the receiver with zero error over 95,446 test link-frames (Sec. 4.1, App. G). A shared predictor W, of about 0.65 M parameters and trained "JEPA-style" in the latent space of the frozen encoder, transports held features along a learned displacement field. Both ends run it on the same mirrored state (Sec. 4.2, App. E). The prediction target is the collaborator's **current latent feature**. The paper does not predict a task-level belief, a track state or a link state.

**Wireless model** (Sec. 3.1, App. A, Eq. S1). The paper uses **no per-message trace**. It takes the benchmark's reported mean message size (178.5 KB) and throughput (1.6 Mbps) and derives a delay of D = floor(8.925·r) frames, where r is the stream's mean byte ratio. D is "fixed for each condition based on its mean message size, rather than computed separately for each message" (Sec. 3.1). Native messages and keyframes have D = 8. Increments with r < 11.2% have D = 0. Requests are usable at frame g + 1 + floor(b/20,000). The delays contain "no measured computation time and no queueing" (App. A). There is **no MCS, BLER, ARQ, link adaptation, interference or channel contention**. The only loss tested is 20% i.i.d. packet loss on the every-frame protocol (Tab. S3), and the keyframe protocols were not evaluated under loss (Limitations). Under loss, the sender keeps its old reference "because it does not know which packets arrived" (App. A), so the exact mirror depends on deterministic delivery.

**Decision mechanism** (Sec. 4.3). For each link and frame, the sender computes three reconstruction errors against its current feature: hold (d^h), predict (d^w) and clear (d^0), each a mean absolute difference over channels. A cell is marked pred if d^w < 0.9·min(d^h, d^0), clear if d^0 < 0.9·min(d^h, d^w), and hold otherwise. The sender then adds send cells in decreasing order of remaining error until a **constant per-link byte budget** is used up. This is a greedy, threshold-based rule over a feature distance. It is counterfactual in the narrow sense that the sender compares the receiver's alternative reconstructions on its mirror. It is **not task-risk-based and not evaluated at an arrival time**: increments are assumed to arrive within the frame they describe. Each link has its own budget, so there is **no cross-agent scheduling**. One relevant finding is a size-to-delay coupling: a delta stream at 11.3% of the bytes arrives one frame late and scores 5.4 points below a stream at 6.1% (Sec. 3.2, Tab. S2). Proposition 1 (Sec. 3.3) argues that cell selection belongs to the sender, because the receiver lacks z_k(t). Filling unsent cells open-loop at the receiver lowered AP by 6.7 points (App. C).

**Baselines and results.**
- Every-frame protocol (Tab. 2, Tab. S3). Change-ranked cells recover 78.5 to 81.9% of the loss caused by the 8-frame delay, using 5.79% of the bytes. Where2comm-style Confidence ranking recovers at most 4.5% and Random at most 8.1%. Under 20% loss, Change still recovers 62.5 to 64.7%.
- Keyframe protocol at equal bytes (Tab. 3, test set), Mirror-JEPA minus Change-KF (the CoST-style baseline): +2.98 BEV AP@0.5, +2.21 BEV AP@0.7, +3.97 3D AP@0.5, +0.54 3D AP@0.7 (primary metric).
- The closed loop alone (Change-M) accounts for 75 to 94% of that gain. The predictor adds +0.30 / +0.54 / +0.73 / +0.03, and the last of these has a CI that includes 0.
- Against streaming full messages every frame, Mirror-JEPA uses 4.5x fewer bytes and scores higher on 3 of 4 metrics (3D AP@0.7 is -0.65). Ghost false positives at vacated positions drop by about 90% (Sec. 5.3, Tab. S6).
- The CooperTrim-style Ego-Temporal criterion and the receiver-side "JEPA error" criterion were tested only on a 128-query diagnostic subset (Tab. S2).
- Criteria were preregistered (App. G). One DEV criterion failed (Tab. S10).

**Code.** Not stated.

**Limitations stated by the authors** ("Limitations", Sec. 6, and App. A):
- The link model follows the benchmark's stream-level latency accounting, and the 8-frame delay is kept for every query even though the replay's messages are smaller.
- Computation time is excluded, pose exchange is assumed instantaneous, and contention between keyframes and increments is not modelled. The downlink exceeds 20 KB per frame in 34% of receiver frames.
- Bytes are counted per cell, although the decoder needs a 5x5 neighbourhood, which would raise the delta cost about sixfold.
- There is no matched non-JEPA predictor, so the JEPA objective's contribution is not isolated.
- One detector and one dataset; the test set has 2 scenes. The 3D AP@0.7 gain comes from one scene, with a block-bootstrap CI of [-0.08, 1.27].
- No comparison with retrained latency-compensation methods, and no packet-loss test for the keyframe protocols.
- The reference cell-selection code takes 126 ms per link-frame, which exceeds the 100 ms frame interval (Sec. 5.4).

---

## 2. MirrorComm: "A Communication-Efficient Cooperative Perception Framework via Mirrored World Models"
S. Luo, Y. Xu, C. Zhang, Y. Wang, Y. Cao, Z. Xiao, W. Zhang (SJTU / Unisoc). arXiv 2611.02405v1, 2 Nov 2026. https://arxiv.org/abs/2611.02405, full text at https://arxiv.org/html/2611.02405v1

**Task, data and agents.** Two tasks on OPV2V (CARLA/OpenCDA, simulated, 10 Hz): LiDAR 3D object detection and BEV semantic segmentation (vehicle, road, lane). The splits have 6,374 / 1,980 / 2,170 frames (Sec. IV-A). The agents are vehicles. The problem formulation (Sec. II) allows N agents, but the experiments do not state the number of collaborators. Fusion uses CoMamba's module.

**What is sent and what is predicted.** Mirrored world models at transmitter and receiver predict the **transmitter's current BEV feature** from a shared four-frame history of reconstructed features (Eq. 3, 6). The predictor is a multiscale causal spatio-temporal attention model that outputs a residual. The transmitter sends RVQ-encoded features (4 stages) plus positions **only at the locations with the largest L2 discrepancy** between its current feature and the shared prediction, within a per-link byte budget of 256 to 4,096 B (Eq. 7, 8, 11, 12). Both ends apply the same update, so their histories stay identical. When nothing is sent, both ends advance their history on prediction alone (Sec. III-C2). Training unrolls the prediction, communication and update loop, using truncated BPTT over 20 steps (Sec. III-C3).

**Wireless model.** None. Communication is a byte budget per link (Eq. 1, Sec. III-D), and bandwidth is computed as bytes × frame rate (Eq. 13). "Intermittent communication" means update intervals that are either fixed at 2 to 5 frames or drawn at random from 2 to 5 frames (Sec. IV-D). The paper models no delay, MCS, BLER, ARQ, interference or contention.

**Decision mechanism.** Top-k positions by prediction discrepancy, under a per-link budget (Sec. III-C2). This is a deterministic threshold or top-k rule. It does not choose which agent sends or when (update timing is imposed externally), it does not model task risk, and it has no notion of arrival time. The paper states that the transmitter can identify receiver-side prediction errors "without prediction-quality feedback" (Sec. I).

**Baselines and results.** Baselines: V2VNet, F-Cooper, V2X-ViT, CoMamba, DiffCP, ERMVP, Where2comm, CoST, and an object-level baseline with no bandwidth cap (Sec. IV-B).
- At a 1,024-byte budget (0.159 Mbps): 96.84% AP50 and 92.15% AP70, against CoST's 95.78 / 92.24 at 10.497 Mbps. The paper calls this about 66x less bandwidth.
- Segmentation: 75.51% mIoU, against CoST's best of 74.62%.
- The object-level baseline reaches 81.15% AP70 at 0.043 Mbps.
- Ablation (Tab. I): the world model adds +3.08 mIoU with RVQ.
- Intermittent updates (Tab. II): at random 2 to 5 frame intervals, AP70 is 83.54 against CoMamba's 78.01.
- There is an internal inconsistency: the text gives 96.84% AP50, but Tab. I gives 97.14 for the full model at the same budget. Both numbers are reported as printed.

**Code.** Not stated.

**Limitations stated by the authors.** The paper has no limitations section, and none are stated. It is evaluated on one simulated dataset.

---

## 3. Agentic LinkDreamer: "Adaptive Neuro-Fuzzy World-Model Decision Making for Intermittent V2X Cooperative Perception"
Z. Liu, D. Wang, L. Cao, J. Cai, K. Fang, S. I. Ahmed, A. M. Mostafa. arXiv 2610.39258v1, 29 Oct 2026, cs.NI. The arXiv comment says "submitted to Elsevier". https://arxiv.org/abs/2610.39258, full text at https://arxiv.org/html/2610.39258v1

**Task, data and agents.** LiDAR 3D object detection with intermediate fusion and a PointPillars backbone. Dataset: the real-world V2X-Real V2V split. The system is **one ego vehicle plus one collaborator** (Sec. 3), split into train, validation and test at scenario level (Sec. 5.1.1). Extending the method to multiple collaborators is listed as future work (Sec. 6).

**What is sent and what is predicted.** The collaborator can send either a low-rate compact temporal summary S_t (a ConvGRU hidden state) or a high-rate BEV feature (Eq. 47, 48). A receiver-side, relative-motion-conditioned ConvGRU world model predicts the **missing collaborator BEV feature** during outages (Eq. 26 to 29). The model also produces a predictive variance map, an MC-dropout epistemic term, and a calibrated scalar uncertainty u_t (Eq. 31 to 34). A complementarity score g_t is trained against the relative loss reduction of cooperative over ego-only detection (Eq. 35, 36). The paper's most relevant element for us is an **action-dependent detection-risk estimator**, L̂_det(a) = softplus(D_r([r_t, s_t, e_a])) (Eq. 38), which gives an estimated detection loss for each candidate action. It is supervised offline by actually evaluating every feasible action on the same scene (Eq. 58). After a link recovers, a "reflection" step updates a calibration statistic from the prediction error (Eq. 54, 55).

**Wireless model** (Sec. 3.1, Sec. 5.1.2, Eq. 64). The authors state that V2X-Real has no physical-layer or packet traces. They therefore build a **geometry-derived proxy**: q_t = σ((d0 − d_t)/s_d)·exp(−o_t/o0), from inter-agent distance and LiDAR-point blockage density along the line of sight. A hysteresis rule turns q_t into a binary link state ℓ_t. Latency is deterministic, T_tx = B(a)/R_t (Eq. 19), with a hard constraint T_per + T_tx ≤ T_max (C3). There is a per-frame residual budget b_t and a long-term average-bit constraint (C2). The paper models **no MCS, BLER, ARQ, link adaptation, interference or multi-agent contention, and no random delay distribution**. Messages are either available in the frame or lost to an outage.

**Decision mechanism** (Sec. 3.2 to 4.4, 4.6). At each frame the ego chooses one of five modes: ego-only, hold (motion-compensated reuse), imagine (world-model prediction), refresh-low, or refresh-high. The choice is made by a differentiable **Takagi–Sugeno neuro-fuzzy controller** over 8 state variables: q, Δq, summary age, feature age, outage depth, u, g, b (Eq. 13, 39 to 46). A feasibility and admissibility mask rules out refresh during an outage, latency violations, and imagination when u > u_max (Eq. 17, 44). Training minimizes the expected stage cost: estimated detection risk plus bits, latency, uncertainty and switching costs (Eq. 23), over a finite horizon, with a cost-to-go Q̂ (Eq. 60) and a dual variable for the bit budget (Eq. 61, 62). The decision is counterfactual and risk-based, because each action's detection loss is estimated. It is made by the **receiver** for a **single link**, the value is **evaluated at the current frame**, and there is **no arrival-time or delay-distribution integration**. There is no choice among agents.

**Baselines and results** (Tab. 1 to 3, Fig. 3). Baselines: cooperative upper reference, ego-only, degraded cooperation, relative-motion warp, always-imagine, fixed periodic refresh, and an MLP policy (ablation).
- Outage frames (Tab. 1): 90.95 AP@0.5 and 73.31 AP@0.7, recovering 92.9% of the gap at λ_B = 0.02. Fixed refresh with T = 1 gives 89.10 / 72.47; always-imagine gives 86.45 / 62.70; the upper reference is 91.60 / 77.44.
- By outage depth (Tab. 2): 91.20 → 89.40 AP@0.5 from short to long outages.
- Trade-off (Fig. 3, Sec. 5.4): about 89.25 AP at about 0.09 MB/frame, against 86.60 for fixed refresh with T = 5. About 31% fewer bytes than full communication (0.62 against 0.90 MB/frame).
- Ablation (Tab. 3): the MLP policy reaches 89.60; without detector adaptation, 84.45.
- The number of independent runs is not stated. Tables 1 to 3 report point values without CIs; Fig. 3 has error bars.

**Code.** Not stated.

**Limitations stated by the authors.** No explicit limitations section. Sec. 1, 5.1.2 and 6 say the geometric protocol is not a radio-accurate trace, and future work is to extend to multiple heterogeneous collaborators and use measured V2X traces.

---

## 4. World4V2X: "A Consistency-driven World Model for Robust V2X Cooperative Perception"
R. Wang, S. Wang, X. Qin, Z. Yu, X. Tan (Sun Yat-sen University). IJCAI-26 proceedings, pp. 1749–1757. https://www.ijcai.org/proceedings/2026/0195.pdf, full PDF read.

**Task, data and agents.** LiDAR 3D vehicle detection on OPV2V and V2XSet, both CARLA-based and simulated. The communication range is 70 m and at most 5 connected vehicles take part (Sec. 4.1). The agents are vehicles; V2XSet also includes infrastructure, though the paper does not detail that.

**What is sent and what is predicted.** Each agent masks its BEV feature with a soft "observability" confidence map (SOM, Eq. 1, 2), and that masked feature is what it sends. At the receiver, the aggregated features form a "world representation". A temporal belief memory (gated conv plus spatial GRU, Eq. 4, 5) produces a temporal-consistency belief. A deterministic DDIM-style conditional denoiser with S = 2 steps then refines the representation: observation-driven in observed regions, belief-driven in unobserved ones (Eq. 6 to 9). Training is end-to-end with CenterPoint detection losses (Sec. 3.4). The model predicts and refines the **current fused scene representation**. It does not predict the future under alternative communication actions.

**Wireless model** (Sec. 4.1, "Implementation details"). In sync mode there is no delay. In async mode, the **fixed** transmission delay is 200 ms, plus 10 ms backbone latency and Gaussian pose noise with σ = 0.2. The paper models no random delay, MCS, BLER, ARQ, interference or contention.

**Decision mechanism.** None. The paper does not decide what, when or who sends. Selection is soft feature masking only.

**Baselines and results.** Baselines: single car, V2X-ViT, Where2comm, Select2Col, ERMVP, CoST, Confidence-V2X (Sec. 4.1).
- Tab. 1, OPV2V sync / async AP@50/70: World4V2X 96.9 / 92.8 and 95.6 / 85.3. The best baselines are CoST at 93.4 / 88.9 (sync) and 92.3 AP@50 (async), and ERMVP at 82.1 AP@70 (async).
- Tab. 1, V2XSet sync / async: 92.1 / 84.7 and 91.6 / 78.7.
- Ablation (Tab. 2, V2XSet): removing TCE and CDR drops async AP@70 to 63.3.
- Fig. 4 shows robustness to pose noise.
- Table 1's columns are misaligned in the PDF text extraction. I matched the values using the paper's own statements of the second-best scores.

**Code.** Not stated.

**Limitations stated by the authors.** No limitations section. Future work (Sec. 5) covers downstream planning and "real-world deployments implemented under varying communication bandwidths".

---

## 5a. "Measuring the Value of Communication in Multi-Agent Tracking Under Finite-Rate Belief Sharing"
D. Dehghani, M. Lübke, Z. Seifaei, N. Franchi (FAU Erlangen). arXiv 2610.40010v1, 29 Oct 2026. https://arxiv.org/abs/2610.40010, full text at https://arxiv.org/html/2610.40010v1

**Task, data and agents.** Simulated 2D tracking of **a single target**, using a constant-velocity model with σ_a = 0.4 m/s². **Three stationary sensing agents** take range and bearing measurements, over a 500 × 500 m area, Δt = 1 s, T = 120 s, with 100 Monte Carlo runs (Sec. II, Tab. I).

**What is sent and what is predicted.** Each agent runs a local EKF. Every step it sends a **quantized posterior state mean**: the correction relative to the prediction is uniformly quantized with b bits per component, clipped at ±4σ of the predicted covariance. Alongside, it sends a covariance inflated by the quantization noise (Eq. 19 to 25). Agents fuse with sequential covariance intersection (Eq. 28 to 32). Nothing is predicted beyond the KF.

**Wireless model.** An ideal channel. Rate is the only constraint: R = 4b bit/step per agent, b from 1 to 8 (Tab. I). Sec. IV-E states that "a non-ideal channel would ... reduce the realized gain". The paper models no delay, loss, MCS, ARQ or contention.

**Decision mechanism.** None. Every agent broadcasts at a fixed rate. The contribution is an **offline VoC metric**: distortion reduction per bit, V_i(R) = (D_no,i − D_comm(R))/R (Eq. 42), plus the gap to a centralized oracle, the gap to a "CI-perfect" (unquantized) reference, and a log-det information gain (Sec. III).

**Results** (Tab. II, III). RMSE is 13.93 m at 4 bit/s (worse than no communication, which the paper calls "harmful"), 6.35 m at 12 bit/s (the knee), and 5.93 m at 32 bit/s, where the remaining gap is limited by CI fusion. VoC per bit peaks at 12 bit/s, highest for the weakest agent (4.90 m²/bit).

**Code.** Not stated.

**Limitations stated by the authors** (Sec. IV-E): stationary agents and a smooth target; results do not transfer to mobile settings; conservative fusion, no adaptive quantization, and a non-ideal channel would change the gain. The measured VoC is described as an upper reference. Future work: adaptive policies and mobility- and channel-aware models.

## 5b. SchedCP: "Deep Reinforcement Learning-Based User Scheduling for Collaborative Perception"
Y. Liu, G. Liu, L. Liang, H. Ye, C. Guo, S. Jin (Southeast Univ. et al.). arXiv 2502.10456v1, 12 Feb 2025. https://arxiv.org/abs/2502.10456, full text at https://arxiv.org/html/2502.10456

**Task, data and agents.** LiDAR 3D detection on V2X-Sim (CARLA+SUMO) with DiscoNet fusion. **One ego receiver and 4 collaborators** (CAVs and an RSU) at an intersection (Sec. II-A, Tab. II).

**What is sent.** Collaborators send BEV feature grids, selected by a heuristic TOPK of τ_j² · (1 − τ_e⁰), where τ_j is the collaborator's confidence and τ_e⁰ is the ego's initial confidence (Eq. 13). Already-sent grids are masked out (Eq. 11). The ego's confidence map is regenerated after each slot (Eq. 11). Nothing is predicted.

**Wireless model** (Sec. II-A, Tab. II). A 200 ms sensor interval is divided into scheduling slots of 5 ms, each made of 1 ms sub-slots. Path loss follows WINNER+ B1 LOS, shadowing is log-normal (3 dB), and small-scale fading is a first-order Gauss–Markov process with Jakes correlation (Eq. 5, 6). The carrier is 5.9 GHz, power 23 dBm, bandwidth 200 to 600 kHz. Rate is **Shannon capacity** (Eq. 7), and **only one link is active per slot**, so contention appears as single-channel scheduling (Eq. 10c). The simulator follows 3GPP TR 38.885. The paper models no MCS table, BLER, ARQ, OLLA or co-channel interference (only one link is active). CSI enters the state as h at the start of the slot, and CQI delay is not modelled. The deadline is implicit, at the end of the 200 ms interval (also 20/50/100 ms in Fig. 10). Delivered content is whatever capacity allows within the slot, so there is no random arrival time per message.

**Decision mechanism** (Sec. III-B to III-D). The ego-side scheduler decides which collaborator gets the channel in each slot. The policy is DDQN. The state holds the sum and max of the remaining squared relevance per collaborator plus large- and small-scale fading (Eq. 15). Two rewards are used: a label-based one, rate + Δ detection loss (Eq. 16), and a label-free one, rate + the count or magnitude of confidence changes in the ego map (Eq. 22). This is receiver-state-aware, since the state includes the ego's updated confidence. It is a **learned Q-value** with no explicit counterfactual world model and no delay distribution.

**Baselines and results** (Fig. 7 to 10, Tab. IV). Baselines: Nearest, Round-Robin, Max-Rate. At 300 kHz, SchedCP beats Nearest by +12.9% AP@0.5 and +16.3% AP@0.7, and SchedCP-wl beats Max-Rate by +2.9% and +4.0%, even though it achieves a lower throughput than Max-Rate (Tab. IV).

**Code.** Not stated.

**Limitations stated by the authors.** The label-free utility deviates from AP at high bandwidth, because it is derived only from classification loss (Sec. IV-B). The objective transformation rests on empirical "Observations" III.1 to III.3 (Tab. I).

---

## Addendum (second pass, 2026-12-07): four further papers, read in full

The coordinator asked for these after the first pass. I read each one the same way as above: arXiv HTML converted locally to text, read in full. None of the four gives a code link; the only GitHub links in the HTML pages belong to the arXiv/LaTeXML page template.

## 5c. WorldGT: "Guess and Send: World-Model-Guided Semantic Packet Transmission for Robust Video Perception"
Y. Gong, Z. Chu, W. K. Chai, H. M. Pandey, J. Zhang, J. Hou, M. Zhang, Y. Li, P. Xiao (Bournemouth et al.). arXiv 2610.29587v2, 29 Oct 2026, cs.MM. https://arxiv.org/abs/2610.29587, full text at https://arxiv.org/html/2610.29587

**Task, data and agents.** Video perception over **one camera-to-receiver link**. The primary task is semi-supervised video object segmentation, tracking up to K = 10 objects from first-frame masks, scored by J&F. A secondary experiment does detection with a CenterNet-style head (Sec. VI-G). Datasets: KITTI-MOTS (driving) and **VisDrone2019-MOT (UAV video)**. On VisDrone, filled boxes stand in for masks. Evaluation uses 32-frame clips at about 10 fps (Sec. V-A). There is one sender and one receiver; no multi-agent setting.

**What is sent and what is predicted.** The sender transmits DINOv2 ViT-S/14 patch features, reduced by PCA to 128 dimensions and quantized to 3 bits, packed as 2x2-tile packets. It also sends quantized affine motion parameters and a per-tile verification mask, repeated in every codeword (Sec. III-B, IV-D). A shared feature-space world model (affine warp plus a factorized spatio-temporal transformer with residual displacement and gate heads, 4.68 M parameters) predicts the **receiver's feature cache** at the current frame (Sec. IV-B).

The sender keeps an **ACK-synchronized receiver twin**: codeword decoding outcomes are fed back, so the twin reproduces the receiver's cache and task memory (Sec. IV-A). The twin runs **two counterfactual task-head evaluations** per frame: Y^all, with every cell refreshed, and Y^none, with prediction only. The packet score v_p is the summed absolute difference in object probabilities over the cells of packet p (Eq. 4). This is a task-output-level, receiver-relative counterfactual value.

**Wireless model** (Sec. III-C). QPSK with 5G NR LDPC codes: 3,072-bit payload plus CRC, rates {1/3, 1/2, 2/3, 3/4}. AWGN codeword error rates are calibrated by Monte Carlo in Sionna, and Rayleigh block fading is handled by averaging over |h|² (Eq. 2). The channel is simulated at the codeword level as success or erasure. The **sender has no instantaneous CSI** and uses average-SNR error rates. There is **no retransmission within the 100 ms frame** and no ARQ, queue, multi-frame delay or arrival-time model. Delivery is binary per codeword within the frame. There is no interference or multi-user contention.

**Decision mechanism** (Sec. IV-E). Each packet chooses skip or one of the LDPC rates. The objective is a multiple-choice knapsack minimizing Σ_p v_p·ε_j(γ̄) under a per-frame channel-unit budget (Eq. 13), solved by Lagrangian bisection plus greedy upgrades and whole-codeword packing. This is an **expected task-impact loss under erasure probability**: each packet's counterfactual task value is weighted by its delivery-failure probability. It is per frame, myopic, for a single link, with delivery assumed within the frame. Tile verification (Eq. 11) is the same hold-versus-predict test as Mirror-JEPA. When no codeword arrives, deterministic fallback rules keep the twin synchronized (Sec. IV-F).

**Baselines and results.** Baselines: H.264/H.265 + LDPC, DeepJSCC, feature-change, sender-confidence, frame trigger + WM, cyclic, periodic, random, and EEP at 100% budget (Sec. V-B).
- KITTI, Rayleigh, 4.13% budget: 47.5% J&F at 0 dB, +11.3 pp over H.264 (abstract and Sec. VI-A; H.264 is about 36.2 by subtraction). Feature-change gives 28.2 and sender-confidence 30.3 (Tab. III).
- World-model ablation: +8.7 pp at −5 dB (Tab. III).
- VisDrone, Rayleigh, 0 dB, 4.13%: 39.8 against 34.1 for H.264; feature-change 22.4, sender-confidence 23.5 (Sec. VI-B).
- At high SNR (20 dB) it is within 2.6 to 2.9 pp of the best baseline.
- Each operating point uses one channel realization per clip (Sec. V-A).

**Code.** Not stated.

**Limitations stated by the authors.** No limitations section. Several things are excluded from the reported forward budget: affine coefficients, packet identifiers and ACK traffic (Sec. IV-D). The profiled components take 93.2 ms per frame, excluding feature extraction, coding and transport (Sec. VI-F). Future work (Sec. VII): adaptive payload precision, hybrid digital-analog transmission, feedback-aware refresh, **longer-horizon packet selection**, and predicting newly visible content.

## 5d. "Update the Unseen Only: Minimizing AoI for Collaborative Perception through Online Learning" (LocMW)
Y. Ma, Z. Zhao, Z. Fang, H. An, X. Chen, Y. Fang (CityU HK / HKU). arXiv 2607.20967v1, 23 Jul 2026, cs.NI. https://arxiv.org/abs/2607.20967, full text at https://arxiv.org/html/2607.20967

**Task, data and agents.** Infrastructure-assisted cooperative perception on the **downlink**: a base station that senses the whole region broadcasts per-area sensor updates to vehicles (Sec. III-A, Fig. 2). AoI is evaluated on the pNEUMA trajectories (drone-recorded vehicle trajectories, Athens; 543 areas) and on FLUID (201 areas), with 0.1 s slots. Detection mAP is evaluated on V2X-Sim, using 10 scenes, PointPillars, and 400 grids of 1 KB each (Sec. VIII-A). The vehicles are receivers and the base station is the single source.

**What is sent and what is predicted.** The base station broadcasts sensor or feature data for at most K areas per slot (Eq. 2b). The objective is a **local-sensing-aware AoI**: a user's AoI for an area resets to 0 when it sees the area itself, drops to 1 when it receives a base-station update, and otherwise increases by 1 (Sec. III-A, Fig. 3). Demand, meaning the number of users interested in an area but unable to see it, follows an INAR(1) process (Eq. 1). The base station **predicts the current demand and aggregate AoI across a d-slot observation delay** by certainty-equivalent propagation of estimated dynamics (Eq. 30), with ridge-regression estimates of the parameters (Eq. 27 to 29).

**Wireless model.** Users' status reports reach the base station with a **constant delay of d slots** (Sec. III-A). A broadcast is assumed to reach every interested user "by adopting appropriate modulation and coding schemes" (Sec. III-A). Bandwidth is a cap of K areas per slot. The paper models no fading, MCS, BLER, ARQ, random delay or interference. Contention appears only as the K-area cap.

**Decision mechanism.** Max-Weight scheduling: broadcast the K areas with the largest index ρ̂_b·Â_b / (1 − ρ̂_b + ρ̂_b·η̂_b^R) (Eq. 35). The index comes from one-slot Lyapunov drift weighted by the optimal stationary randomized policy (Eq. 16, 34). The value is AoI reduction, not task risk. It uses predicted state across a known fixed delay, not over a delay distribution. Theory: the optimal randomized policy is within 2x of a mean-field lower bound (Thm. 3), and the paper states sublinear cumulative excess AoI for LocMW.

**Baselines and results.** Baselines: LocMW with perfect estimates, Max-Demand, Traditional Max-Weight (not local-sensing-aware), Traditional Max-Demand, the stationary randomized policy, the mean-field lower bound, and No Update (Sec. VIII-A). The abstract reports up to 31.6% lower AoI and up to 16.3% higher mAP against Traditional Max-Demand (Sec. VIII-B, C). The contributions list in Sec. I instead says "up to a 37.5% reduction in AoI and a 6.79% gain in mAP"; the paper is internally inconsistent here, and both figures are reported as printed. Results are shown in figures only, without tables.

**Code.** Not stated.

**Limitations stated by the authors.** No limitations section. The lower bound rests on a mean-field concentration assumption, "asymptotically accurate for large unobserving populations" (Assumption 1, Sec. V).

## 5e. Jiang et al., "Semantic Communications with World Models"
P. Jiang, J. Guo, C.-K. Wen, S. Jin, J. Zhang. arXiv 2510.24785v1, 27 Oct 2025. https://arxiv.org/abs/2510.24785, full text at https://arxiv.org/html/2510.24785v1. **Caveat:** I read the arXiv v1 preprint. I did not access the IEEE TCOM 2026 published version, which other papers cite as vol. 74, pp. 11613–11627, and it may differ.

**Task, data and agents.** Semantic video transmission from **one moving camera to a base station** (uplink). The main metrics are reconstruction quality (LPIPS, SSIM, DreamSim); mIoU and depth metrics are secondary. Dataset: KITTI frames cropped to 256x128, in 20-frame sets with 0.5 s timeslots (Sec. IV-A, IV-B). A single agent.

**What is sent and what is predicted.** Three options per slot: the full frame (FullTr, a CNN JSCC-style codec, 2 KB per frame); a SAM segmentation mask (PartTr, 0.5 KB), which a conditional diffusion model at the base station uses to repair the predicted frame; or nothing. The base station runs a world foundation model (pretrained CogVideoX), prompted with the camera state as text, to **predict future frames** (Sec. III-B). The base station feeds back a depth map of its next predicted frame (0.1 KB). The camera compares it with the depth of the true frame and triggers a transmission if the error crosses a threshold (Eq. 20, σ = 0.3) (Sec. III-D).

**Wireless model** (Sec. II-A). OFDM with 16-QAM and a configurable SNR. In mobility scenarios: two base stations, COST-231 Hata path loss, SNR computed from distance and handover, plus a "sudden interference" case with LoS blocked (Sec. IV-D). The paper models no per-packet delay, ARQ (HARQ is only discussed as a contrast, Sec. III-A), MCS adaptation or multi-user contention.

**Decision mechanism.** A threshold on depth feedback decides when to transmit (passive). An "active" strategy feeds the predicted SNR sequence, derived from the known trajectory, and an average prediction-degradation curve to an **LLM**, which recommends transmission timeslots before the channel worsens (Sec. III-E, Eq. 21, 22). This is anticipatory timing based on a predicted channel. There is no explicit counterfactual task-value computation and no choice among agents.

**Baselines and results.** Baselines: AV1 + LDPC, H.264/H.265, and a diffusion-model predictor without world knowledge (ablation).
- Tab. I, with the depth monitor: PartTr at 10 / 5 / 0 dB uses 4 / 5 / 7 KB per 20 frames.
- Tab. II(a): Active uses 10 KB with LPIPS 0.248; Passive(PartTr) 8 KB, 0.313; Passive(FullTr) 30 KB, 0.221.
- Tab. III: AV1 + LDPC fails at 0 dB or below.
- WFM prediction takes 15 GB of GPU memory and 3.6 s (Tab. IV).

**Code.** Not stated.

**Limitations stated by the authors.** The depth monitor is unstable and incompatible with FullTr (Sec. IV-C). The WFM's computational cost is high (Sec. IV-E). Prediction errors accumulate over time (abstract).

## 5f. V2X-INCOP: "Interruption-Aware Cooperative Perception for V2X Communication-Aided Autonomous Driving"
S. Ren, Z. Lei, Z. Wang, M. Dianati, Y. Wang, S. Chen, W. Zhang. arXiv 2304.11821v2 (rev. 28 Feb 2024); IEEE T-IV 9(4):4698–4714, 2024. https://arxiv.org/abs/2304.11821, full text at https://arxiv.org/html/2304.11821v2

**Task, data and agents.** LiDAR 3D detection with intermediate fusion, PointPillars backbone. Datasets: V2X-Sim (2 to 5 vehicles + 1 RSU), OPV2V (2 to 7 vehicles), and DAIR-V2X-C (1 vehicle + 1 RSU, real) (Sec. V-A).

**What is sent and what is predicted.** Agents send BEV features. The receiver fuses them with a spatial-attention model (SAFF). When messages are missing, a receiver-side multi-scale spatio-temporal model predicts a recovered feature from the fused features of the past k = 3 steps. That feature joins the fusion as a "pseudo cooperation node" (Sec. IV-A, IV-B). Training uses knowledge distillation from an interruption-free teacher plus curriculum learning on the drop rate (Sec. IV-B3, IV-C).

**Wireless model** (Sec. III). An **i.i.d. packet-drop probability p** per link and timestep, with PDR from 0 to 90%. The paper models no delay, MCS, ARQ, interference or contention. Communication delays are explicitly left to future work (Sec. VI).

**Decision mechanism.** None; the method only recovers missing information at the receiver.

**Baselines and results.** Baselines: individual perception, V2VNet, DiscoNet, F-Cooper, V2X-ViT, Where2comm, and a **Kalman-filter output-domain recovery baseline** (tracking with Hungarian association) (Sec. V-C). Averaged over drop rates, the gain over individual perception is up to 13.9% (V2X-Sim), 14.06% (OPV2V) and 12.07% (DAIR-V2X) (Sec. V-C1). Results are shown in figures.

**Code.** Not stated.

**Limitations stated by the authors.** Future work: communication delays and attacks (Sec. VI). Sec. V-G1 argues for recovery in the feature domain over the output domain.

## 6. Overlap assessment against the candidate gap

| Element | Mirror-JEPA | MirrorComm | LinkDreamer | World4V2X | VoC-tracking | SchedCP |
|---|---|---|---|---|---|---|
| E1 multi-UAV, BS receiver | **Low**: 3 CAVs + RSU, each CAV is a receiver, ground LiDAR | **Low**: vehicles, OPV2V | **Low**: 1 ego + 1 collaborator vehicle | **Low**: ≤5 vehicles | **Low**: 3 stationary sensors, 1 target, ideal | **Low**: vehicles + RSU to ego vehicle, ground |
| E2 object/track-level messages | **Low**: BEV feature cells | **Low**: RVQ BEV features | **Low**: BEV features / ConvGRU summary | **Low**: BEV features | **High**: quantized EKF posterior mean + covariance, i.e. track-state sharing (one target, no velocity-specific study) | **Low**: BEV feature grids |
| E3 link-adapted uplink, random arrival | **Low**: deterministic per-condition floor(8.925r) delay, no MCS/BLER/ARQ/contention (authors list missing contention) | **Low**: byte budget only; fixed or random update intervals | **Low/Med**: geometric link-quality proxy + hysteresis outages; deterministic B/R latency constraint; no MCS/BLER/ARQ/contention | **Low**: fixed 200 ms delay + pose noise | **Low**: ideal channel, stated as such | **Medium**: fading channel, Shannon rate, one channel shared by 4 collaborators per 5 ms slot; no MCS/BLER/ARQ/OLLA/interference, no CQI delay |
| E4 receiver-centric world model, counterfactual comm actions | **Medium/High**: sender holds an exact mirror of the receiver state and compares the receiver's hold/pred/clear reconstructions; exactness relies on deterministic delivery and the comparison is at the feature level | **Medium**: identical mirrored predictor; sender sends corrections where the receiver's prediction errs | **Medium/High**: receiver-side world model + learned per-action detection-risk estimate L̂_det(a) for 5 actions (incl. send-low / send-high / nothing) | **Low/Med**: receiver-side temporal belief and reconstruction, no counterfactual actions | **Low** | **Low/Med**: state includes the receiver's updated confidence map; learned Q, no model of counterfactual futures |
| E5 value = expected risk reduction at random arrival time, integrated over delay | **Low**: value is feature L1 distance at the frame it describes; increments assumed on time; only the deterministic size-to-delay penalty is shown | **Low** | **Low/Med**: per-action expected detection loss at the current frame plus a latency cost; no delay distribution, no arrival-time evaluation | **Low** | **Low**: offline distortion-per-bit, not per message | **Low**: reward is Δloss or Δconfidence after the slot; no delay distribution |
| E6 cross-agent scheduling / selection | **Low**: per-cell greedy selection inside a fixed per-link budget; no choice of agent | **Low**: top-k positions per link | **Low**: mode selection for one link | **None** | **None** | **High**: DDQN picks which collaborator transmits each slot (CSI + semantic state) |
| E7 JEPA | **Medium**: JEPA-style latent predictor, gain over Change-M +0.03 to +0.73, no non-JEPA control (authors' admission) | **Low** | **Low** | **Low** (diffusion refinement) | **None** | **None** |

---

### 6b. Overlap of the second-pass papers (same E1–E7 definitions)

| Element | WorldGT (2610.29587) | LocMW / AoI (2607.20967) | Jiang et al. WFM-SemCom (2510.24785 v1) | V2X-INCOP (2304.11821) |
|---|---|---|---|---|
| E1 multi-UAV, BS receiver | **Low/Med**: single link, but evaluated on VisDrone UAV video and motivated by UAVs; no multi-agent | **Low/Med**: BS-centric, but downlink broadcast to vehicles, not uplink from UAVs; drone data are only trajectory traces | **Low/Med**: single moving camera uplink to a BS; vehicle camera | **Low**: vehicles/RSU, ego receiver |
| E2 object/track-level messages | **Low**: DINOv2 feature tiles (but the task is multi-object segmentation tracking) | **Low**: per-area sensor/feature broadcast | **Low**: frames / segmentation masks | **Low**: BEV features; uses a KF track-prediction baseline only |
| E3 link-adapted uplink, random arrival | **Medium**: 5G NR LDPC rate choice, Sionna-calibrated codeword error rates, Rayleigh fading; but no ARQ within frame, no queue or delay distribution, average-SNR only, single link | **Low/Med**: constant d-slot feedback delay; K-area cap; no PHY model | **Low/Med**: OFDM/16-QAM SNR, path loss, handover, blockage; no ARQ, queue or delay | **Low**: i.i.d. packet drop only |
| E4 receiver-centric world model, counterfactual comm actions | **High**: ACK-synchronized receiver twin + shared world model; counterfactual task outputs (all-refresh vs. none) at the receiver | **Medium**: BS predicts receivers' AoI and demand state across the delay window under its own past actions (scalar state, no perception model) | **Medium**: receiver-side WFM predicts future frames; feedback lets the sender monitor receiver prediction; no explicit counterfactual comparison | **Low/Med**: receiver-side recovery of missing features; no counterfactual actions |
| E5 value = expected risk reduction at random arrival, integrated over delay | **Medium**: expected task-impact loss = counterfactual task value × codeword failure probability (Eq. 13), i.e. integrated over delivery success; but delivery is within-frame binary, no arrival-time or delay distribution, myopic | **Low/Med**: expected AoI reduction using a state predicted across a known constant delay; not task risk, no delay distribution | **Low/Med**: active timing anticipates future SNR along a known trajectory (by LLM); no expected-value computation | **None** |
| E6 cross-agent scheduling / selection | **Low**: per-packet selection + UEP on one link | **High**: which K areas the BS broadcasts per slot (Max-Weight), multi-receiver | **Low**: when and what one camera sends | **None** |
| E7 JEPA | **Low/Med**: world model trained in a frozen-encoder (DINOv2) feature space with variance-normalized MSE; not called JEPA | **None** | **None** (pixel-space WFM, diffusion) | **None** |

## 7. Conclusion (revised after the second pass; its E5 claim is qualified by Section 8, third pass)

**Already covered (do not claim):**
- A sender-side twin or mirror of the receiver's state, synchronized by ACKs or deterministic updates, with verified shared prediction: WorldGT, Mirror-JEPA, MirrorComm.
- **Counterfactual task-output valuation of what to send relative to the receiver's predicted state**: WorldGT Eq. 4, with all-versus-none twin evaluations. LinkDreamer's per-action risk estimate is similar in spirit.
- **Weighting that value by the probability that the packet is lost**, combined with a joint choice of selection and LDPC protection: WorldGT Eq. 13.
- World models for cooperative perception or semantic communication at the receiver: LinkDreamer, World4V2X, V2X-INCOP, Jiang et al.
- Base-station scheduling across several receivers that predicts state across a known constant delay: LocMW.
- DRL scheduling of which collaborator transmits, from channel state and semantic state: SchedCP.
- Anticipatory transmission timing from a predicted channel: Jiang et al.
- Value-of-communication per bit for track sharing: the VoC-tracking paper.
- UAV video as an evaluation domain for receiver-relative transmission: WorldGT on VisDrone.

**Narrowed but still plausibly novel (within these ten papers):**
- (a) Valuing a message at its **random arrival time**: the expected reduction in task risk, integrated over a **multi-slot delay distribution** produced by HARQ/ARQ retransmissions, queues, delayed-CQI MCS selection with OLLA, interference and contention. The closest paper, WorldGT, handles only **in-frame erasure probability** with no retransmission and no multi-frame delay. LocMW and Mirror-JEPA use **fixed** delays.
- (b) A receiver belief over **object or track states** (Kalman-type, with velocity) rather than feature caches, so the risk of a late arrival can be evaluated analytically by propagating the state to the arrival time.
- (c) **Multi-UAV uplink contention** for a few channels, deciding which UAV sends which track message. SchedCP covers this only with Shannon-rate BEV features to an ego vehicle; LocMW covers BS downlink areas.
- (d) The combination of (a) to (c) with greedy, MPC or model-based RL scheduling.

The defensible delta is therefore the **delay-distribution-aware (arrival-time) valuation under a realistic link-adapted multi-UAV uplink with track messages**. It is **not** receiver twins, counterfactual task scoring, or loss-probability weighting; WorldGT already does those for a single link.

**Required comparisons (updated):**
1. A **WorldGT-style policy**: an ACK-synchronized receiver twin, counterfactual send-versus-skip task value, weighted by the per-message delivery probability within the deadline and ignoring arrival time. This is the strongest prior-art baseline. Our gain over it is exactly what the arrival-time element contributes.
2. A Mirror-JEPA / MirrorComm-style change or discrepancy rule adapted to tracks (send-on-delta).
3. A LinkDreamer-style per-action risk estimate computed at send time.
4. SchedCP-style DDQN (channel state + receiver semantic state) and Max-Rate, Round-Robin and Nearest.
5. LocMW-style Max-Weight and local-sensing-aware AoI scheduling across UAVs.
6. Reporting of value-of-communication per bit against no-communication and oracle references.
7. An internal ablation: send-time valuation, mean-delay valuation, and full delay-distribution valuation.

**Remaining unread items worth checking:** the published TCOM version of Jiang et al. (I read only arXiv v1); TWIST and "predictive-state communication under delay", which WorldGT cites as refs [13] and [25] and which may touch on delay-aware innovation; AoII / age-of-incorrect-information and AoCI scheduling, which LocMW cites and which relate to receiver-estimate-error-based scheduling; CooperTrim; and CoST.

---

### Appendix: original first-pass conclusion (superseded by Section 7 above)

#### First-pass conclusion: what remains plausibly novel, what is covered, and what we must compare against

**Already covered (do not claim).**
- (i) A sender that keeps a mirror or replica of the receiver's state and transmits only what the receiver cannot reconstruct: Mirror-JEPA, MirrorComm, and WorldGT, which Mirror-JEPA cites. This is also classical DPCM and send-on-delta.
- (ii) A world model inside cooperative perception that predicts missing or stale collaborator information: LinkDreamer, MirrorComm, Mirror-JEPA, World4V2X.
- (iii) Receiver-side choice among hold / predict / ego-only / request-refresh, driven by a learned **per-action detection-risk estimate** with bit and latency costs: LinkDreamer, Eq. 23 and 38. This is the closest prior art to "counterfactual action valuation".
- (iv) DRL scheduling of which collaborator uses a shared channel, from CSI plus the receiver's semantic state: SchedCP.
- (v) Value-of-communication per bit for track-state sharing: VoC-tracking.
- (vi) The observation that more bytes can hurt by adding delay, with freshness beating fullness: Mirror-JEPA, Sec. 3.2.

**Plausibly still novel (within these six papers only).**
- (a) Valuing each message by expected task-risk reduction **evaluated at its random arrival time and integrated over the delay distribution**. That distribution would come from a link-adapted uplink with delayed CQI, MCS/BLER, OLLA, HARQ/ARQ, queues and deadlines. None of the six models a per-message delay distribution: delays are fixed (Mirror-JEPA, World4V2X), binary outages (LinkDreamer), absent (MirrorComm, VoC), or slot-wise Shannon capacity (SchedCP).
- (b) A receiver-belief model that has to stay **stochastic** because delivery is random. Mirror-JEPA's exact mirror explicitly depends on deterministic delivery and breaks under loss (App. A).
- (c) **Object- or track-level messages from several UAVs to a base station**, with cross-UAV contention for a few channels. All five perception papers use BEV features on ground vehicles; the tracking paper uses an ideal channel and stationary sensors.
- (d) Combining (a) to (c) with cross-agent scheduling through greedy search, MPC or model-based RL.

Novelty therefore rests on the **arrival-time / delay-distribution element combined with a realistic link and multi-UAV track messages**, not on "world model for cooperative perception" or "mirror of receiver state". These conclusions are limited to the six papers read here. Papers that were cited by them but not read include WorldGT / "Guess and send" (arXiv 2610.29587), "Update the unseen only" (AoI scheduling, arXiv 2607.20967), CooperTrim, CoST, V2X-JEPA, Jiang et al. "Semantic communications with world models" (IEEE TCOM 2026), and Ren et al. "Interruption-aware CP" (V2X-INCOP). These should be checked before a novelty claim, especially WorldGT and the AoI paper.

**Required comparisons.**
1. A **Change / mirror baseline adapted to tracks**: send a track when its deviation from the receiver's predicted track exceeds a threshold, mirror-based (Mirror-JEPA's Change-M analog, and send-on-delta / event-triggered KF).
2. **MirrorComm-style top-k by prediction discrepancy** under a byte budget.
3. A **LinkDreamer-style learned per-action risk estimator evaluated at send time** (no delay integration).
4. **SchedCP-style DDQN** with CSI and receiver-semantic state, plus Max-Rate, Round-Robin and Nearest.
5. An **AoI / freshness scheduler**.
6. **VoC-per-bit** reporting relative to no-communication and centralized-oracle references.
7. Most important, an **ablation of our own method in which value is computed at send time (or with the mean delay) instead of integrated over the arrival-time distribution**. Without it, the claimed novel element cannot be shown to matter.

---

# Third pass (2026-12-07): is E5 already covered?

**Scope and method.** I read the full text of two papers cited by WorldGT, TWIST (its ref. [25]) and Predictive-State Communication (its ref. [13]), from arXiv HTML. I also read five remote-estimation / AoII papers that involve random delay or retransmissions, from arXiv PDFs via pdftotext. I picked them by web search, preferring journal versions.

For **5g, 5h and 5l** I read every section. For **5i, 5j and 5k**, which are long and theory-heavy, I read the introduction, system model, problem formulation, main theorems, numerical sections and conclusion in full, and only skimmed the appendices with proofs.

None of the seven gives a code link.

## 5g. TWIST: "Closed-Loop Token Synchronization for Application-Aware Wireless Digital Twins"
S. Liu, K. Wang (Brunel). arXiv 2605.27205v1, 26 May 2026. https://arxiv.org/abs/2605.27205

- **Task and state.** A single camera-to-twin link on KITTI frames. Each frame becomes a VQ token grid of 24x24 tokens (codebook K = 1024). Twin-side traffic-state inference: car present, pedestrian/cyclist present, density class (Sec. III, VI-A).
- **Link.** Group-wise LDPC (rates 1/2 to 5/6), 16-QAM, AWGN or Rayleigh block fading with one realization per frame. The receiver has CSI (Sec. III-C, VI-A).
- **Decision.** At frame level, choose a low / medium / high synchronization mode (2,048 / 4,096 / 8,192 channel uses). The rule is a threshold on a validation-calibrated linear risk score combining channel quality, erasure ratio, semantic drift and an exogenous priority input (Eq. 25, 26). Within a frame, token groups get unequal protection by gradient-based utility (Eq. 17 to 22). Low-confidence tokens become erasures and are filled in by a completion model (Eq. 9 to 12).
- **On E5.** **No delay model at all.** Each frame is delivered or erased within its slot. There are no retransmissions and no arrival-time valuation. The paper says its mode controller "is not intended to be an optimal control law" (Sec. IV-D).
- **Agents and contention.** Single agent, no contention.
- **Results.** Figures only. TWIST "approaches the high-mode performance" at lower average cost than Static-High (Sec. VI-C).
- **Stated limitations.** The priority signal is an oracle or exogenous input when derived from labels (Sec. III-F).

## 5h. Predictive-State Communication (PSC): "Innovation Coding and Reconciliation under Delay"
O. Ercetin, M. Chraiti (Sabanci). arXiv 2602.10542v1, 11 Feb 2026, cs.IT. https://arxiv.org/abs/2602.10542

- **What it is.** A conceptual protocol paper. In its own words: "it does not claim new coding theorems", and its example "is illustrative, not evaluative" (Sec. I, IV).
- **Mechanism.** Both ends keep a shared predictive state, for example an LLM. The channel carries "innovation" patches. The receiver acts on provisional output during the delay and reconciles it later using anchors and bounded rollback (Sec. II, III).
- **On E5.** Delay is a single **fixed effective one-way delay L**, which enters only through speculation and starvation cost functions that define a feasible rate band (Eq. 7, 13 to 15). There is **no random delay distribution and no per-message valuation or scheduling**. Patch scheduling under capacity fluctuations is listed as an open problem (Sec. V-B).
- **Agents and state.** Single link. The state is a token stream; it is not a Kalman or perception state.

## 5i. Sun, Polyanskiy, Uysal: "Sampling of the Wiener Process for Remote Estimation over a Channel with Random Delay"
IEEE Trans. Inf. Theory 66(2), 2020. arXiv 1707.02531v7. https://arxiv.org/abs/1707.02531

- **State model.** A **scalar Wiener process**.
- **Delay model.** One sampler sends to one MMSE estimator over a **FIFO queue with i.i.d. random service time Y**, with ACKs fed back at zero delay (Sec. III). The authors motivate the service time as caused by "fading, interference, collisions, retransmissions" (Sec. I).
- **Decision.** When to sample, under a rate constraint. The optimal policy is a threshold on the instantaneous error |W_t − Ŵ_t|, disabled while the server is busy. **The optimal threshold is set by the distribution of W_Y, the signal variation accumulated over the random service time** (Thm. 1, Eq. 15, 16). So the value of an update is explicitly computed against the **random delivery time** and integrated over the delay distribution. For signal-ignorant sampling the MSE reduces to the average age of information (Thm. 2).
- **On E5.** **Covered for a scalar Gauss–Markov (Wiener) source with a single link.**
- **Agents and contention.** Single source; no multi-agent contention.
- **Stated limitations.** The analysis depends on Wiener-process properties; extending it to more general signal models is an "important future direction" (footnote 1). The follow-up on the Ornstein–Uhlenbeck process is cited as [18]; I did not read it.

## 5j. Chen, Ephremides: "Minimizing Age of Incorrect Information over a Channel with Random Delay"
IEEE/ACM Trans. Netw. 32(4):2752–2764, 2024. arXiv 2301.06150v3. https://arxiv.org/abs/2301.06150

- **State model.** A **two-state symmetric Markov source**; the receiver uses the last received update as its estimate (Sec. II-A).
- **Delay model.** A slotted, error-free channel with **i.i.d. random delay T with PMF p_t**. ACK/NACK feedback is instantaneous, so the transmitter knows the receiver's estimate. Two cases are studied: a bounded transmission time, and updates discarded after a timeout (abstract, Sec. II).
- **Decision.** Transmit or stay idle when the channel is free. The objective is AoII (the age of the receiver's incorrect estimate). The MDP state is (AoII, elapsed transmission time, whether the update in flight differs from the receiver's estimate), and its transitions integrate over p_t. The paper computes the expected AoII of threshold policies exactly and proves the optimal policy is threshold-type with threshold 1 under a verifiable condition (abstract, Sec. III to V).
- **On E5.** **Covered for a discrete Markov source with a single link.** The value of a transmission is evaluated over the random delivery time.
- **Agents and contention.** Single pair. The introduction cites base-station scheduling of AoII with multiple users (refs. [10], [11]), but those papers do not model random delay.
- **Stated limitations.** Not discussed beyond the scope implied by the model.

## 5k. Huang, Liu, Shirvanimoghaddam, Li, Vucetic: "Real-Time Remote Estimation with Hybrid ARQ in Wireless Networked Control"
arXiv 1903.12472v1 (journal extension of IEEE ICC 2019, "To retransmit or not"). https://arxiv.org/abs/1903.12472

- **State model.** An **LTI process with a Kalman filter at the sensor**. The remote estimator propagates the last received estimate: x̂_k = A^{q_k} x̂^s, with error covariance f^{q_k}(P̄), where q_k is the AoI (Eq. 6 to 9).
- **Link model.** A static or finite-state Markov fading channel with CSI at both ends. Packet error probability comes from a finite-blocklength approximation, with CC-HARQ or IR-HARQ combining across l attempts (Eq. 4, 5). ACK/NACK is instantaneous.
- **Decision.** After a NACK, either **retransmit the old measurement** (more reliable thanks to HARQ combining) or **send a new one** (fresher but less reliable). The MDP over (AoI, retransmission count, channel history) minimizes long-term MSE (Sec. III). The result is a switching-type optimal policy and a stability condition (Sec. IV, V).
- **On E5.** This is the closest to E5 that I found. The value of a message (old versus new) is evaluated through the **expected MSE given how many slots the delivery will take** under HARQ, so it effectively integrates over a **multi-slot delivery-time distribution** shaped by HARQ and fading. It does not model MCS selection, OLLA, queues or interference.
- **Agents and contention.** Single sensor; no multi-agent contention.

## 5l. Chen, Liu, Quevedo, Khosravirad, Li, Vucetic: "Structure-Enhanced DRL for Optimal Transmission Scheduling"
arXiv 2212.12704v1 (journal version of ICC 2023 work). https://arxiv.org/abs/2212.12704

- **State model.** **N LTI processes, each with a Kalman filter at its sensor.** The remote MSE is a monotone function of each sensor's AoI (Eq. 1 to 9).
- **Link and contention.** **M < N channels** with i.i.d. block fading per sensor-channel pair. Quantized channel states are known at the estimator, and each state has a packet-drop probability (Sec. II-B).
- **Decision.** **Which sensor gets which channel** in each slot, to minimize the discounted sum MSE (Problem 1). The paper proves the optimal policy has threshold structure in AoI and channel state, and solves it with structure-enhanced DQN/DDPG. The reported gains are 10 to 25% lower MSE and 50% less training time than standard DRL (abstract, Sec. VI).
- **On E5.** The MDP value integrates over **per-slot success probabilities**, so over a geometric-type delivery time. Each transmission still occupies exactly one slot; there is no HARQ combining, queue or multi-slot transmission delay. Value is computed per sensor AoI, not per message at an arrival time.
- **Agents and contention.** **Multi-agent with channel contention: yes.** This line of work (Liu, Vucetic, Quevedo et al.; also NOMA and distributed variants, arXiv 2205.11861 and 2109.12562, **not read**) covers Kalman-state, multi-sensor, multi-channel fading scheduling.

## (Also checked) Tran, Mahmood, Gidlund: "Learning-Based Sensor Scheduling for Delay-Aware and Stable Remote State Estimation"
arXiv 2601.21482v1, Jan 2026 (6 pages, read in full). https://arxiv.org/abs/2601.21482

- **Setup.** M = 20 heterogeneous sensors observe a 5-dimensional LTI process, and one sensor per slot gets the shared channel. Delayed measurements are fused by a posterior-fusion approximation of the delayed Kalman update (Sec. III). A PPO scheduler uses a state of log covariance diagonal plus recent (sensor, delay) pairs, with a reward of −normalized trace(P) − normalized energy (Sec. IV-C).
- **On E5.** The "delay" is the **age of a sensor's latest stochastically generated sample** when it is scheduled. Links are set so that "all scheduled packets are reliably received" (Sec. V-A). There is no channel-induced random delay or retransmission, and value is not integrated over a delay distribution; PPO learns the trade-off implicitly. This is weak evidence for E5.

---

## 6c. Third-pass overlap focused on E5 (plus contention and state model)

| Paper | Value computed at random arrival / integrated over delay distribution? | Multi-agent with contention? | State model | Link realism |
|---|---|---|---|---|
| TWIST (2605.27205) | **No**: no delay; in-slot erasure only | No | VQ image tokens → traffic-state classes | LDPC + 16-QAM, block fading |
| PSC (2602.10542) | **No**: fixed delay L; feasibility band only | No | token stream (LLM) | capacity abstraction |
| Sun–Polyanskiy–Uysal (TIT 2020) | **Yes**: threshold depends on the signal variation over the i.i.d. random service time | No | scalar Wiener | FIFO queue, i.i.d. service time |
| Chen–Ephremides (ToN 2024) | **Yes**: MDP transitions integrate the delay PMF p_t (with timeout variant) | No | binary Markov source (AoII) | error-free channel, random delay |
| Huang et al. HARQ (1903.12472) | **Yes, implicitly**: retransmit/new choice by expected MSE over multi-slot HARQ delivery | No | LTI + Kalman (AoI-indexed covariance) | fading + finite-blocklength HARQ (CC/IR), CSI known |
| Chen et al. SE-DRL (2212.12704) | **Partly**: per-slot success probability (geometric delivery), no multi-slot transmission | **Yes**: N sensors, M fading channels | N LTI + Kalman | i.i.d. block fading, quantized CSI |
| Tran et al. (2601.21482) | **No** (delay = sample age; reliable links) | Yes: one channel shared | LTI + Kalman (delayed fusion) | Friis, reliable delivery |

## 8. Conclusion of the third pass: is E5 still novel on its own?

**No.** Element E5 as a principle is already established in the remote-estimation and AoI/AoII literature: value an update by the expected estimation error at its random delivery time, integrated over the delay or service-time distribution.
- For a **scalar Wiener source over a random-delay queue**: Sun et al., TIT 2020.
- For a **Markov source under AoII with a random-delay PMF**: Chen and Ephremides, ToN 2024.
- For a **Kalman/LTI state over multi-slot HARQ delivery on fading channels**: Huang et al.
- **Multi-sensor Kalman scheduling with channel contention and fading** also exists (Chen et al. SE-DRL and the Liu/Vucetic/Quevedo line). There, the value integrates per-slot success probabilities, but there is no multi-slot or HARQ delay.
- TWIST and PSC do not cover E5.

In the papers I read, the following has **not been combined**: per-message value at a random arrival time over a **multi-slot delay distribution** (HARQ/ARQ, queues, delayed-CQI MCS with OLLA, co-channel interference) **together with** multi-agent contention **and** a **perception-derived multi-object track state**. Such a state has birth and death, missed detections, data association and view-dependent detection quality, and its value is task risk (for example tracking or detection error), not a single-process MSE or AoI.

The defensible claim is therefore **the combination**:
- (i) perception-level multi-object tracks from several UAVs;
- (ii) a realistic link-adapted uplink producing a multi-slot random arrival time;
- (iii) multi-UAV contention for few channels;
- (iv) a receiver-belief model that values each candidate message at its arrival-time distribution and drives the scheduling.

Novelty cannot rest on E5 by itself.

The paper must:
- **cite** Sun et al. (TIT 2020), Chen and Ephremides (ToN 2024), Huang et al. (HARQ), and Chen et al. SE-DRL / the Liu–Vucetic–Quevedo multi-sensor line as the theoretical antecedents of arrival-time valuation;
- **include baselines from them**: an AoI- or AoII-threshold policy, an SE-DRL-style AoI × channel-state scheduler, and a HARQ-aware MSE policy applied per track;
- **show** that the perception-level track state and the realistic link layer change decisions relative to these Gauss–Markov abstractions. Otherwise reviewers can reduce the method to known remote-estimation scheduling.

**Caveats.** This was a targeted search, not a systematic review. Not read, but possibly relevant:
- Ornee and Sun on OU processes through queues (ToN 2021);
- multi-sensor HARQ or remote-estimation scheduling from the Liu/Vucetic group (for example arXiv 2205.11861 and 2109.12562);
- Schenato (TAC 2008) on Kalman estimation under random delay and packet drop, which is estimator design rather than scheduling;
- AoII scheduling with multiple users (Chen–Ephremides refs. [10], [11]).

A multi-sensor paper with multi-slot random delay would remove part (ii)+(iii) of the remaining combination, so these should be checked before submission.

---

# Fourth pass (2026-12-07): world-model / agentic semantic-communication papers and directions A/B/C

**Method.** I read the full text of four papers from arXiv HTML (2605.16547, 2609.33563v3, 2609.39477, 2611.24244). For each I read every section, including the appendices that were present. In a few places, table cells holding numbers were lost in the HTML-to-text conversion; I note this where it matters. For the two Liu/Vucetic papers (2205.11861, 2109.12562) I did a targeted read of the abstract, introduction and system/channel model only, to answer one question: is there a multi-slot random delay?

**Code and simulators** (repositories checked through the GitHub API):
- GOSC: https://github.com/frezazadeh/gosc-agentic-teams. Public, Python, MIT license, last push 2026-09-30, about 23 MB. The paper says "non-commercial use", which conflicts with the MIT license on the repository.
- CommDreamer's simulator AeroCity-RT: https://github.com/ppppyq/AeroCity-RT. Public, Python, MIT license, created 2026-11-09, last push 2026-11-18, about 2.4 MB. I did not check whether it includes the CommDreamer training code, or only the simulator.
- WM-CDT: no code or simulator link in the paper.
- MA-JEPA: the paper links only to baseline repositories (DMAWM, MAT, pymarl2, on-policy). I found no link to its own code.

## 5m. WM-CDT: "World Model-Enabled Causal Digital Twins for Semantic Communications in Physical AI Systems"
L. Wang, T. Shui, W. Saad (Virginia Tech), P. Adjakple (InterDigital). arXiv 2605.16547v1, 15 May 2026. https://arxiv.org/abs/2605.16547

- **What is controlled, and the agents.** **One UAV** (the physical AI agent) does navigation with obstacle avoidance in a 200 m x 200 m AirSim environment: start at the centre, goal on a 70 m circle, success within 5 m, failure on collision, horizon T = 200. An **edge server** next to the base station keeps the world model and computes continuous control commands (forward, vertical and angular velocity), which it sends back on the downlink (Sec. III-A, V-B). **Single agent.** The architecture is described as CTDE (agent-side encoder and selector, server-side model and policy), not as multiple agents.
- **What is sent.** Each slot the UAV extracts N = 32 candidate "semantic tokens" from its RGB image: 64-dimensional embeddings, VQ-quantized to **8 bits each**. The paper describes them as object hypotheses, spatial relations, event cues or uncertainty indicators (Sec. III-A, V-B). A selector picks a subset under a **per-slot bit budget** U_t of 64 to 192 bits per slot. The encoder is trained with an action-conditioned TD latent-prediction objective plus a value head, not by reconstruction (Sec. IV-C).
- **Per-token counterfactual semantic value (CIV).** CIV_{t,n} is the expected long-horizon discounted return with do(b_{t,n} = 1) minus the return with do(b_{t,n} = 0), with the rest of the subset unchanged (Def. 1, Eq. 5). It is **estimated by imagined rollouts in the server-side RSSM** under the current control policy (Eq. 17, 18), then normalized by bits (CIV-per-bit, Eq. 19) and priced with a Dinkelbach multiplier (Eq. 20).
  - Selection starts from a top-M proposal from a gate network. A **counterfactual reverse-pruning** step then repeatedly removes the token with the lowest priced marginal CIV until the budget holds and every remaining token has positive priced contribution (Eq. 21 to 23). The gate network is trained to imitate the pruned set (Eq. 24).
  - **Counterfactual pruning happens only at training time.** At execution, the agent runs one gate forward pass (Sec. IV-F).
  - Objective: return per bit (Eq. 4), turned into an additive priced reward through Dinkelbach (Thm. 1).
- **Channel model.** Sionna generates the uplink channel from UAV-receiver geometry: path loss, fading, multipath, noise (Sec. V-A), synchronized with AirSim per slot. The paper gives **no MCS, code-rate, BLER, HARQ or link-adaptation details**. Communication cost is counted as token bits (ℓ(c_t) = 8|B_t|). Robustness is tested by sweeping a **packet error rate** up to 20% (Fig. 7).
- **On delay.** **No delay model.** One closed-loop round equals one slot. Tokens are received (or lost) within the slot. There is no random or multi-slot delay and no arrival-time valuation. The "long-horizon" value comes from the effect on future control, not from when a token arrives.
- **Compute** (Tab. II). 8.6 M parameters; 28.4 ms per training step; 6.4 ms per slot online latency, against 5.1 to 6.2 ms for the baselines. Training complexity is O(I(L + H + N²H)) because of the counterfactual pruning (Sec. IV-F). Hardware is not stated in the text.
- **Baselines and results.** Baselines: AC-RRL (the authors' earlier model-free recurrent actor-critic), MBPO, feed-forward AC, PPO.
  - Return per kbit is up to 17.3 / 55.4 / 30.7 / 33.7% higher, and success rate up to 9.6 / 26.3 / 16.1 / 18.0% higher (Sec. V-E).
  - It reaches 1 return per kbit at 79k environment steps, against 126k for MBPO and 144k for AC-RRL (Sec. V-C).
  - At 20% packet error rate, the return-per-kbit gain is up to 19.6% over AC-RRL.
  - CIV correlates better with the "true counterfactual return gain" than myopic VoI, saliency or confidence (Fig. 8).
  - Ablations: the CIV selector beats "w/o CIV" by 12.9% and myopic VoI by 14.9% at H = 10 (Fig. 11).
  - Most numeric values in Table I (hyperparameters, number of seeds) were lost in the HTML conversion. Results are mainly shown in figures.
- **Stated limitations.** None explicit. Training-time uplink overhead is the full token set, 256 bits per slot (Sec. IV-F). The adaptive price clipping is called "an implementation heuristic".

## 5n. MA-JEPA: "Joint-Embedding World Models for Multi-Agent Reinforcement Learning"
B. G. Kaplowitz, O. J. Obahor, C. Schroeder de Witt (Oxford). arXiv 2609.33563v3, 28 Nov 2026 (NeurIPS 2026 PhysUnderstand workshop). https://arxiv.org/abs/2609.33563

- **Setting.** Cooperative Dec-POMDP under CTDE, evaluated on **8 SMAC v1 maps** (StarCraft II), at 100k / 200k / 400k environment steps, 3 seeds, NVIDIA A100 (Sec. 6.1, Tab. 1).
- **Model.** Each agent keeps an **independent local world model** with shared parameters: an observation encoder, a causal Transformer history h_t, and a categorical stochastic latent z_t. It is trained with **JEPA objectives**: predict the EMA-target observation embedding from the full local state (P_post) and from history alone (P_dyn), with SIGReg against collapse, and **no reconstruction** (Sec. 5.1).
  - During training only, a **joint predictor** takes all agents' local states and the joint action and predicts each agent's next observation embedding. That prediction is fed through the same local posterior to build imagined actor states. A centralized critic is used (Sec. 5.2).
  - Theory: a whitened JEPA loss identifies the physical state up to an orthogonal transform in an action-conditioned linear-Gaussian model (Thm. 4.1).
- **Communication.** **None at execution.** "Only agent-specific information is used during execution" (Sec. 1). Inter-agent information enters only through the training-time joint predictor. There is no wireless model, message choice or bandwidth.
- **Results.** Matches or beats the best comparator mean win rate on 4 of 8 maps, and beats the best model-free baseline on 7 of 8 (abstract, Sec. 6.2). It is weaker and high-variance on 3s_vs_4z and 3s_vs_5z ("kiting" maps). Baselines: DMAWM, MAPPO, QMIX, MAT.
- **Stated limitations / future work.** Task-dependent performance and seed variance on kiting maps. Future work: understand what the representations encode, and extend to continuous-control and heterogeneous settings (Sec. 6.2, 7).

## 5o. GOSC: "Resource-Efficient Semantic Communication for Heterogeneous Agentic Teams"
F. Rezazadeh, H. Chergui, L. Liu, M. Debbah. arXiv 2609.39477v1, 30 Sep 2026. https://arxiv.org/abs/2609.39477

- **Agents and task.** **K = 6 agents (10 in one setting)** on a 32x32 grid search-and-rescue task with V = 8 survivors. Detection has p_d = 0.85 and p_fa = 0.05 per footprint cell, and beliefs are log-odds maps (Sec. III-A, Tab. III). An edge coordinator at the base station fuses received records and **broadcasts the fused common knowledge**. Each agent's belief equals the edge map plus its own undelivered records (Prop. 1). In Sec. V-G the planner core of some agents is replaced by an LLM (Qwen2.5-3B/7B, Llama-3.2-3B).
- **What is sent.** Typed semantic messages: Confirm (18 bits), Intent (18 bits), and Evidence (a lossless run-length record of detections). A relevance filter passes only records that move the team belief by at least ε expected survivors (Sec. IV-A).
- **Message value.** Pluggable (Sec. IV-B): (i) a theory-of-mind VoI, the change in teammates' expected utility when modelled as Boltzmann-rational planners on the common knowledge; (ii) belief divergence; (iii) throughput (payload size); (iv) AoI.
  - Key empirical finding: **precise valuation is not needed**. The ToM value is not significantly better than the throughput or AoI values (Tab. VI). A counterfactual diagnostic shows a single message changed a teammate's next target in only 6 to 12% of 914 decisions (Sec. V-D).
- **Decisions: what, when, how reliably.** Each slot is a **multiple-choice knapsack**. Per message, the options are rates R with expected value V·P_s(R; γ̄) and cost in channel uses. The decision is value minus price λ times channel uses, solved by Lagrangian bisection (Sec. IV-C). Results:
  - Thm. 1: send iff V > λ·c*(γ̄), the price of a successful delivery; the chosen rate is non-increasing in V (unequal error protection follows from value).
  - Thm. 2: the relaxation is exact when the budget is slack, which held in 95% of logged instances.
- **Wireless model.** Orthogonal W channel uses per agent per 1 s slot. Log-distance path loss with Rayleigh block fading; the transmitter knows only the mean SNR. Outage or finite-blocklength (FBL) error models. A finite rate set, conventional link adaptation (BLER ≤ 10%), and fragmentation of large packets, retransmitted until decoded, with reliable HARQ ACKs. Optional 16 to 64 bit header overhead (Sec. III-C).
  - **Shared-uplink variant:** all agents compete for B channel uses per slot. The base station broadcasts a **shadow price** μ_t and grants requests by value density (Sec. IV-F).
  - The downlink broadcast can be lossy or delayed (Sec. V-F3).
- **On E5.** Value is weighted by the **one-shot success probability** P_s(R). The valuation does not use the multi-slot delivery time created by fragmentation and retransmission. The scheduler is **myopic per slot** (Sec. III-E: "We do not solve (3); each agent uses a myopic value-versus-cost surrogate").
- **Results.** With frozen operating points on fresh seeds 3000–3099, GOSC reaches the same mission targets as the most frugal of **38 tuned periodic semantic schedules** with **1.2 to 8.5 times fewer uplink channel uses** (Tab. IV), and up to 16.6 times with overheads (abstract). Gains persist with a shared uplink in the rescue task, but in the search task only at the largest shared budget. Periodic reporting is as good or better at 15 to 20 dB. Decision time is 2.0 ms on an Apple M1 (Sec. IV complexity).
- **Stated limitations.** Advantage holds only under constrained resources; in the search task with a shared uplink it is significant only at the largest budget; LLM completion-time gains depend on the model (abstract, Sec. V-B, V-F).

## 5p. CommDreamer: "Radio-Geometric World Models for Mapless Cellular-Connected UAV Trajectory Planning"
Y. Ping, T. Liang, T. Zhang (HIT Shenzhen / Peng Cheng Lab). arXiv 2611.24244v1, 18 Nov 2026, cs.RO. https://arxiv.org/abs/2611.24244

- **Setting.** **One cellular-connected UAV** at constant altitude navigates to a goal in procedurally generated 3D cities, using only onboard 3D LiDAR, multicell RSRP/SINR reports (the 6 strongest sectors) and relative kinematics: no prior map or channel knowledge map (Sec. II).
  - Objective: reach the goal fast while minimizing **downlink SINR outage** time (SINR below γ_min) and control effort, without collisions (P1).
  - Co-channel interference comes from all non-serving sectors under universal frequency reuse, scaled by load (Sec. II-A).
- **Model.** A DreamerV3 categorical RSSM fusing a CNN on the spherical LiDAR image with MLPs on symlog-encoded radio and kinematic vectors. The actor-critic is trained in latent imagination with horizon H = 38 (7.6 s). Execution is a 5 Hz policy over a 20 Hz attitude controller (Sec. III).
- **Simulator.** **AeroCity-RT**: procedural cities, 3GPP UMa tri-sector sites, **Sionna RT** ray tracing (depth 5, 2x10^6 rays per sector). It is released open-source on GitHub; see the repository check above.
- **Communication.** The UAV **sends no messages**. Communication enters only as link quality (SINR) to be kept high along the trajectory. The paper models no message scheduling, delay, MCS/HARQ or multi-agent behaviour.
- **Results.** After 150 training episodes over 8 cities, zero-shot on 2 unseen city types: 100% success with zero collisions, route SINR 7.69 dB, effective outage 12.0%. Model-free PPO reaches 0% success; a radio-blind Geometry-only world model has 24.2% effective outage, and reactive LiDAR APF 24.8% (Tab. II, Sec. IV-B). Only 8 missions per test city type.
- **Stated limitations / future work.** Primal-dual hard safety constraints and 3D altitude manoeuvres (Sec. V).

## 5q. Liu/Vucetic multi-sensor remote-estimation scheduling: any multi-slot random delay?
Targeted read of the abstract, introduction and system/channel model only.
- **Pang, Liu, Li, Vucetic, "DRL for Radio Resource Allocation in NOMA-based Remote State Estimation"** (arXiv 2205.11861). N sensors, M channels, NOMA, finite-state **Markov block fading** with CSI at the estimator. The MDP state is (channel state, per-sensor AoI). Each transmission is a single-slot success or failure. **No multi-slot transmission delay, HARQ or queue.**
- **Pang, Huang, Quevedo, Vucetic, Li, Liu, "DRL for Wireless Scheduling in Distributed Networked Control"** (IEEE Trans. Cybernetics; arXiv 2109.12562). N plants share M < 2N frequencies for both uplink and downlink. Each link has an **i.i.d. packet dropout** with frequency-dependent success probabilities; ACK feedback. **No multi-slot random delay.**
- **Conclusion.** Neither combines multi-sensor contention with multi-slot random delay. The gap noted in Section 8 (multi-agent contention combined with multi-slot or HARQ delay in the valuation) **remains open in what I read**.

---

## 6d. Fourth-pass overlap: E1–E7 and directions A/B/C

| Paper | E1 multi-UAV→BS | E2 obj/track msgs | E3 link-adapted uplink, random arrival | E4 receiver WM, counterfactual comm actions | E5 value at random arrival | E6 cross-agent scheduling | E7 JEPA |
|---|---|---|---|---|---|---|---|
| WM-CDT | **Low/Med**: one UAV → edge/BS uplink | **Medium**: "semantic-entity tokens" (object hypotheses etc.) as learned 8-bit VQ codes, not explicit tracks | **Low/Med**: Sionna channel; no MCS/HARQ/delay; PER sweep | **High**: server-side RSSM + counterfactual do(send/not) per token, long-horizon | **Low**: no delay; value over future return, not arrival time | **Low**: per-token subset for one agent | **Low/Med**: TD latent-prediction encoder, not JEPA |
| MA-JEPA | **Low** | **None** | **None** (no communication) | **Low**: agent-local WMs + training-time joint predictor; no comm actions | **None** | **None** | **High** (JEPA multi-agent world model) |
| GOSC | **Medium**: 6–10 agents (UAV-motivated) → BS/edge with common-knowledge broadcast; grid world | **High**: typed semantic records (detections, intents, confirmations) | **Medium/High**: Rayleigh, FBL, link adaptation with BLER target, fragmentation + HARQ retransmissions, shared uplink with price; but value uses one-shot P_s | **Medium**: sender values messages against teammates' known belief (common knowledge, ToM), no learned predictive WM | **Low/Med**: success-probability-weighted value; multi-slot delivery not valued | **High**: shared-uplink price coordination across agents | **None** |
| CommDreamer | **Low/Med**: one UAV, cellular downlink | **None** | **Medium**: Sionna-RT SINR, co-channel interference; no messages | **Low**: WM predicts SINR/clearance, not receiver belief | **None** | **None** | **None** |
| Liu/Vucetic (2205.11861, 2109.12562) | Low (sensors/plants) | Low (Kalman estimates) | Medium (fading/NOMA, packet drops; single slot) | Low/Med (AoI-indexed MSE model) | Partly (per-slot success) | **High** (multi-sensor channel/power allocation) | None |

**Against the three candidate directions:**

| Paper | A: comm-aware decentralized multi-agent world models | B: object-centric predictive WM for cooperative semantic perception (UAV3D tracks) | C: joint active sensing + comm + control with model-based RL |
|---|---|---|---|
| WM-CDT | Medium: world model + learned comm selection, but **single agent** and centralized server model | Medium: counterfactual semantic-token value, UAV, Sionna; but navigation task, single agent, no tracks or delay | **High**: comm (token selection) + control (UAV navigation) jointly with RSSM imagination; sensing is passive (RGB→tokens), not active |
| MA-JEPA | **Medium/High** on the world-model side (decentralized local WMs, joint training predictor), **zero** on communication | Low | Low/Med (MBRL for multi-agent control, no comm or sensing choice) |
| GOSC | **High** on the communication side (multi-agent, decentralized value-priced messages, common-knowledge belief, shared uplink, HARQ/FBL), but **no learned world model** (hand-built log-odds belief + planner/LLM) | Medium: cooperative detection beliefs and typed messages; grid detections, not multi-object tracking | Medium: agents move to search (implicit active sensing) + comm, but planner is hand-designed, not MBRL |
| CommDreamer | Low | Low | **Medium/High**: MBRL (DreamerV3) jointly for control and link quality (comm-aware trajectory), single UAV, no messages or active sensing for perception |
| Liu/Vucetic line | Low/Med (multi-sensor comm scheduling by DRL, no world model) | Low | Low |

## 9. Conclusion of the fourth pass: which direction keeps a defensible algorithmic gap?

**A. Communication-aware decentralized multi-agent world models.**
- The world-model half is crowded. MA-JEPA has JEPA-based decentralized local world models. It cites MAMBA, DMAWM, MATWM, MARIE and MABL; MAMBA uses inter-agent communication inside Dreamer-style world models. I did **not read** MAMBA or DMAWM.
- The communication half is well covered by GOSC: decentralized value-priced message selection against common knowledge, link adaptation, HARQ and a shared uplink.
- What remains is a *learned* decentralized world model in which messages are chosen by their predicted value under a *realistic stochastic link*. That is a combination of GOSC-style scheduling with MA-JEPA/MAMBA-style models, which may read as incremental.
- **Most dangerous prior art among the papers read: GOSC (2609.39477).** It is closest on multi-agent message value, timing and reliability, and its code is public. Its empirical finding that "precise valuation is not needed" directly undercuts a claim that a world model's value estimate is what matters. **Must still read: MAMBA** (Egorov & Shpilman, AAMAS 2022), the likely closest on the world-model side.

**B. Object-centric predictive world model for cooperative semantic perception (the UAV3D track-level plan).**
- Covered so far:
  - receiver twin plus counterfactual task-value scoring plus loss-probability weighting on one link (WorldGT);
  - counterfactual per-token long-horizon value from an RSSM at the base station with a Sionna channel for a UAV (WM-CDT);
  - multi-agent value-priced semantic messages over a shared uplink with HARQ (GOSC);
  - arrival-time valuation for Gauss–Markov or Kalman sources (Section 8).
- Still open in the 21 papers read: a **multi-UAV, object/track-level** receiver belief (multi-object, with data association and view-dependent detection quality), used to value each candidate message **at its multi-slot random arrival time** under a **link-adapted contended uplink**, and driving **cross-UAV** scheduling for a **perception/tracking** objective.
- This is a defensible *combination*, narrower than "world model for semantic communication". Its algorithmic core is arrival-time-integrated counterfactual valuation on a track-level belief, with multi-agent contention. It must be shown to change decisions compared with WorldGT/GOSC-style scoring that uses delivery probability but ignores arrival time.
- **Most dangerous prior art: WorldGT (2610.29587)**: ACK-synchronized receiver twin, counterfactual task-impact scores, loss-probability-weighted knapsack with LDPC rates, evaluated on VisDrone UAV video. **WM-CDT** is a close second, as reviewers may see a track-level CIV as an application of it.

**C. Joint active sensing + communication + control with model-based RL.**
- Covered so far:
  - joint semantic communication (token selection under a bit budget) and UAV control trained with RSSM imagination plus counterfactual token value, on AirSim-Sionna (WM-CDT);
  - comm-aware UAV trajectory control with a DreamerV3 world model on Sionna RT, with an open simulator (CommDreamer);
  - movement plus communication in a team with value-priced messages (GOSC, non-learned planner).
- What remains is the *active-sensing* component: choosing viewpoints to improve others' perception, jointly with message scheduling, in a *multi-agent* MBRL setting. It is the least developed in what I read, but also the hardest to evaluate convincingly. The MBRL machinery itself (RSSM imagination, Dinkelbach-priced communication) is already published.
- **Most dangerous prior art: WM-CDT (2605.16547)**, with CommDreamer second for comm-aware UAV control with world models.

**Overall.** **B has the most defensible algorithmic gap**, as a combination; WorldGT and WM-CDT must be cited and beaten. A's gap depends on MAMBA (unread) and is weakened by GOSC's "coarse value suffices" finding. C's gap is mainly the active-sensing and multi-agent extension of WM-CDT; it is the weakest algorithmically.

**Not read:** MAMBA, DMAWM, MATWM, MARIE and MABL (multi-agent world models cited by MA-JEPA); ToM2C (cited by GOSC); and the authors' earlier AC-RRL paper (WM-CDT ref. [20]).
