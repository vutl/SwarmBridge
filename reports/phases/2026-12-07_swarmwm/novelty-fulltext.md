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

## 7. Conclusion (revised after the second pass)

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
