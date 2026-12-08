# Novelty addendum R1 (08/12): reviewer reads, H-A3 and APBS

Scope: the papers the reviewer asked for (R1), the reads still owed from `novelty-audit.md` §4, and a check of two new
hypotheses. **H-A3** is a delay-robust predictive message representation. **APBS** is asynchronous predictive belief
sharing.

This is a targeted search, not a systematic review. IEEE Xplore full texts were not available.

Claim tags:
- **F**: full text read.
- **M**: method / system-model sections read.
- **A**: abstract only.
- **K**: textbook knowledge, not re-checked.
- **U**: unread or inaccessible.

Who read what:
- **Read by the main R1 reader (an agent of the 08/12 session):** MAMBA, Zeng et al., Plans-not-Percepts (local PDFs) and FFNet (arXiv PDF).
- **Read in four delegated reading passes, each with the same tag rules:** all other entries. These carry †.
- **Spot-checks of † entries against the source text:** Ornee & Sun Whittle (model assumptions), CoBEVFlow and SyncNet
  (latency model and training), CDCMA (message content and delay model).
- **PDFs during the R1 reading pass** were kept in the session scratchpad. The 08/12 library follow-up brought
  copies into [pdf/world-models](../../../pdf/world-models/) and recorded their sources and checksums in
  [manifest.json](../../../pdf/world-models/manifest.json). The reading tags below describe the original pass.

The library now includes the [Sun, Dán, Gross & Cao author manuscript](<../../../pdf/world-models/Sun Dan Gross Cao - AoI-Based Optimal Transmission Scheduling for Multiprocess Remote Estimation.pdf>),
the [Spaan, Oliehoek & Vlassis ICAPS paper](<../../../pdf/world-models/Spaan Oliehoek Vlassis - Multiagent Planning with Stochastic Communication Delays.pdf>),
and the [MAMBA preprint with appendix](<../../../pdf/world-models/MAMBA - arXiv version with appendix.pdf>).
The Sun manuscript's Definition 1 (PDF p. 5) specifies the greedy rule as selecting the sensor with the
highest instantaneous error cost. Its Theorem 1 separates sensor selection from the waiting-time policy
under the paper's model.

[DRL-DCMPC](https://doi.org/10.1109/ACCESS.2026.3693737) is open access, but IEEE blocked the automated PDF
downloads. The exact [Roth et al. AAMAS 2005 paper](https://doi.org/10.1145/1082473.1082593) is also still
missing as a local PDF. A [related 2005 full text by the same authors](<../../../pdf/world-models/Roth Simmons Veloso - Decentralized Communication Strategies for Coordinated Multi-Agent Policies.pdf>)
is available locally under its own title.

---

## 1. Per-paper findings

### 1a. Reads the reviewer asked for

| Paper | Tag | Exact detail that matters |
|---|---|---|
| **MAMBA**, Egorov & Shpilman, AAMAS 2022 (arXiv 2205.15023) | F (main paper; appendix not read) | **Content:** each agent broadcasts only its DreamerV2 stochastic state z (32 categoricals × 32 classes, "32 log 32 = 160 bits per message"). Agents are assumed to observe the others' actions a_{t-1}.<br>**Timing:** messages are **previous-step** (z_{t-1}, a_{t-1}). A 3-layer Transformer "communication block" turns them into e_t, which updates each agent's own RSSM h_t. The same block runs in imagination on predicted ẑ.<br>**Learning:** messages are learned through the world-model ELBO ("reward-agnostic communication", §3.3), not through reward. They are discrete by construction (straight-through gradients).<br>**Locality:** neighbours only, by attention masking (Flatland).<br>**Channel:** ideal. Synchronous, lossless, always delivered, one fixed step of lag. The dropout p = 0.1 is regularisation, not a channel model. There is no rate budget beyond the fixed 160 bits.<br>**Execution:** communication is needed at execution to keep each agent's world model running (Fig. 2).<br>**Benchmarks:** SMAC, Flatland. |
| **Zeng & Zhang**, "Efficient Information Sharing for Training Decentralized MA World Models", RLC 2025 | F (main text) | Sharing happens **at training time only**: experiences for the RSSM and predictors (Alg. 1), or imagined rollouts for the actor-critic (Alg. 2). Execution is fully decentralized, with no messages.<br>**Bandwidth:** a fraction β of samples, chosen by a normalised-loss Gaussian threshold L ≥ μ + cσ with 1 − Φ(c) = β (§4.2).<br>**Not modelled:** delay, loss, bits per sample.<br>**Benchmark:** SMAC (4 maps). Built on MAMBA's code.<br>Note: it describes MAMBA as sharing local observations, which contradicts MAMBA's own text (z_{t-1}, a_{t-1}). |
| **Sun, Dán, Gross, Cao**, "AoI-Based Optimal Transmission Scheduling for Multiprocess Remote Estimation", IEEE TAC 70(11), 2025 † | **A** (paywalled; no preprint found on arXiv; KTH DiVA lists it as not OA) | **From the abstract:**<br>- several processes share **one channel**, with one transmission at a time and uncertain (random) transmission times;<br>- joint sampling and scheduling reduces to an optimal-waiting-time problem;<br>- **greedy sensor selection is optimal and independent of the waiting decision**;<br>- for homogeneous processes there is an explicit waiting policy; for heterogeneous ones, only a structural result.<br>**Unknown without the full text:** the greedy criterion (most likely largest age penalty / MSE, as in Bedewy et al.), whether delivery is slotted multi-slot or continuous, whether processes are Gauss-Markov with Kalman/MSE value (citing papers say "linear systems, covariance-based error", which is inference), preemption, and ACK.<br>**Not to be cited for details beyond the abstract.** |
| **Communicating Plans, Not Percepts**, Hill et al., NeurIPS 2025 workshops (arXiv 2508.02912) | F | **Setting:** 2 agents in a grid world (6×6 to 15×15), partially observable.<br>**What is sent ("Intention Communication"):** each agent rolls out its own policy for H = 3 steps in a small feed-forward latent model (ITGM). An attention module (MGN) compresses the imagined trajectory into a discrete message of N_comp = 8 symbols over N_sym = 8 (24 bits).<br>**Training:** end-to-end with A2C only; there is no separate dynamics loss.<br>**Timing:** the message is used at t+1.<br>**Channel:** none modelled. Deterministic one-step lag, no loss, no delay distribution.<br>**Result:** 96.5% vs 12.2% success (learned 1-bit messages) on 15×15.<br>**Coverage:** the principle "send predicted plans rather than percepts", in a toy setting. |

### 1b. Reads still owed from the audit

| Paper | Tag | Exact detail that matters |
|---|---|---|
| **DMAWM**, Xue et al., "Learning Disentangled MA World Model for Decentralized Control", ICML 2026 † | M | Decentralized RSSM. The cross-agent "interaction predictor" is used only in imagination. **No execution-time communication.** The paper calls the latent broadcasting of MAMBA, CoDreamer and MAG a violation of CTDE, and probing shows MAMBA latents leak teammate information. |
| **MACT**, Kich et al., "Action-Conditioned Transformers for Decentralized MA World Models", TMLR 2026 † | M | MARIE backbone plus an action-conditioned multi-step contrastive objective (predicts teammates' future Perceiver context). The actor uses only its own observation, so there is **no execution-time communication**. No link model. |
| **MARIE**, Zhang et al., TMLR 2025 (arXiv 2406.15836) † | M | VQ tokens per agent plus Perceiver aggregation "plays a similar role to communication", but **only inside the world model in training**. The actor uses only its own observation. |
| **MABL**, Venugopal et al., AAMAS 2024 † | M | Global latent used only in training; agents act on lower-level latents alone. Criticises communicating world models (MAMBA) for latency and failure susceptibility. |
| **MATWM**, Deihim et al., arXiv 2506.18537 † | M | A teammate predictor replaces communication entirely. This is a natural **zero-message baseline**. |
| **CoDreamer**, Toledo & Prorok, arXiv 2406.13600 † | M | GNN messages inside the world model and actor-critic at execution: continuous, same step, over a distance graph, ideal channel. |
| **Ornee & Sun**, OU sampling through queues, ToN 2021 (arXiv 1902.03552) † | F (body; proofs not read) | **Model:** a single OU source over an FCFS queue with i.i.d. general service times and zero-delay ACK.<br>**Optimal sampling:** a threshold on the instantaneous error \|X_t − X̂_t\| ≥ v(β). v depends on the delay distribution through E[1 − e^{−2θY}].<br>**Signal-agnostic version:** a threshold on the expected error at the next delivery.<br>No multi-source extension in this paper. |
| **Ornee & Sun**, "Remote Estimation of Gauss-Markov Processes over Multiple Channels: A Whittle Index Policy", MobiHoc 2023 / IEEE Trans. Netw. 2026 (arXiv 2305.04809) † (assumptions spot-checked) | M | **Model:** N heterogeneous scalar Gauss-Markov sources (OU, Wiener, unstable OU) and L parallel channels. **i.i.d. random transmission times with general distribution**, non-preemptive, error-free, immediate ACK. Objective: weighted time-average MSE.<br>**Policy:** proves indexability. The closed-form Whittle index is built from the expected error over the random delivery interval; a negative index means wait.<br>**Results:** up to 1.65× over MAF zero-wait, up to 8.6× for unstable sources.<br>**Not modelled:** policy-dependent delay (payload, MCS, HARQ), losses, correlated or overlapping sources, vector or multi-object states, task-risk value. |
| **Bedewy, Sun, Kompella, Shroff**, multi-source sampling and scheduling, TIT 2021 (arXiv 2001.09863) † | M | M sources, one FCFS channel, i.i.d. random discrete service times, homogeneous age penalty g(·), which can encode MSE when signal-agnostic.<br>**Separation principle:** Maximum-Age-First (MAF) scheduling is optimal for any sampler.<br>**Optimal pairs:** MAF + zero-wait for the age penalty averaged at delivery times; MAF + a threshold sampler for the time-average penalty.<br>Probable template for the greedy result in Sun-Dán-Gross-Cao. |
| **Kriouile & Assaad**, AoII for Markov sources, ISIT 2021 (arXiv 2102.03245) † | M | Multi-user AoII. Single-slot Bernoulli success; a POMDP belief over source state; Whittle index. **No random multi-slot delay.** |
| Chen & Ephremides, multi-user AoII, Entropy 2021 † | A | Multi-user, single-slot, Whittle / indexed priority. |
| Sun & Pappas, arXiv 2609.07563 (MobiHoc 2026), 2612.03916 † | M | Multiple Markov sources observed by K **overlapping** sensors on a TDMA uplink; joint source-sensor choice; task-weighted asymmetric cost. Delay is fixed d_k ∈ {0,1}, Bernoulli loss. **Overlap is covered, random multi-slot delay is not.** |
| **DRL-DCMPC**, Liu, Xie, Wang, "Trajectory Planning and Tracking for Multi-UAV Target Tracking With DRL and Distributed Cognitive MPC", IEEE Access 2026 (CC BY) † | **A** (full-text fetch blocked in the delegated pass; open access, so it can be read later) | **Architecture:** 5 UAVs, ADMM distributed MPC. Belief-space target estimation with **covariance-intersection fusion under asynchronous links**. **Event-triggered** communication bounds bandwidth (8.2 kbps per UAV) under packet loss. SAC only meta-tunes the weights and trigger thresholds.<br>**Viewpoint objective:** visibility, uncertainty and communication.<br>**Not covered:** no learned world model; delay model unknown from the abstract. |

Note 08/12: the DRL-DCMPC row above is superseded by a full-text read (single target, CI with adaptive ω, fixed 80 ms latency without time alignment, sender-local trigger, no link term in the MPC); see [novelty-reads-r2.md](novelty-reads-r2.md) §2.

### 1c. H-A3 prior art (delay-robust predictive content)

| Paper | Tag | Exact detail that matters |
|---|---|---|
| **FFNet**, Yu et al., "Flow-Based Feature Fusion for Vehicle-Infrastructure Cooperative 3D Detection", NeurIPS 2023 (arXiv 2311.01682) | F (main text + App. F) | **What is sent:** the infrastructure sends a **predictive representation**: the current BEV feature plus a learned first-order derivative F′ ("feature flow"), computed from its two latest raw frames (§3.2, Eq. 2). It goes out with a timestamp, compressed (conv, attention mask on dynamic regions, b-bit quantisation; transmission cost in bytes, about 1/100 of raw).<br>**Receiver:** evaluates F + (t_v − t_i)·F′ **at whatever latency the packet actually has**. The latency is explicitly "uncertain before receiving", and one broadcast serves many receivers.<br>**Training:** the derivative generator is **self-supervised with the delay sampled**: k uniform in {1,2} frames, cosine loss to the true future feature (§3.3, §4.1). One model is evaluated at 100–500 ms.<br>**Sender vs receiver ablation (App. F, Tab. 4):** FFNet beats receiver-side flow extraction from received features **at equal transmission cost** by more than 3 mAP@BEV at 300 ms. The sender has raw frames; the receiver's method breaks when frames are dropped.<br>**Limits:** one sender (an RSU); first-order (linear) only; no loss model; no rate–content trade-off; the delay is not tied to message size. |
| **CoBEVFlow**, Wei et al., NeurIPS 2023 (arXiv 2309.16940) † (latency model spot-checked) | M | **What is sent:** sparse current ROI features plus ROI sets.<br>**Receiver:** greedily associates the sender's last k ROI sets into tracklets. A timestamp-encoded attention model predicts each ROI's pose at the receiver time and warps the features.<br>**Asynchrony model:** irregular, frame intervals drawn from a binomial; flow is trained with MSE.<br>**Bandwidth:** Where2comm-style volume accounting.<br>**Not covered:** sender-side prediction, loss model, content choice. |
| **SyncNet**, Lei et al., ECCV 2022 (arXiv 2207.08560) † (spot-checked) | M | **What is sent:** current features.<br>**Receiver:** a Conv-LSTM predicts current features and attention from history; "time modulation" mixes raw and predicted features by latency.<br>**Training:** a curriculum up to 10 frames, then **latency drawn from an exponential with mean 5 frames**. |
| How2comm, NeurIPS 2023 † | M | **What is sent:** the sender computes flow O and scale S from its own history and sends them with a sparse feature.<br>**Receiver:** warps by (t − t₀)·O.<br>**Delay:** fixed 100 ms default, sweep up to 400 ms; random-delay training not described. |
| V2X-ViT, ECCV 2022 † | M | Receiver-side delay-aware positional encoding. Fine-tuned under noisy delay (size/rate + U(0, 200) ms in one experiment). |
| Temporal Residual Bottleneck (TRB), ACCV 2026 (arXiv 2610.10090) † | M | Receiver-side Δt-conditioned xLSTM. **Trained with random binomial delays.** No clear gain over LRCP or CoDynTrust. |
| LRCP, WACV 2025 † | A | Receiver-side flow; robust to 500 ms. |
| **CDCMA**, Gao et al., "Communication Gain and Delay Cost Under Cross-Timestep Delays in Cooperative MARL", arXiv 2604.03785 v3 † (spot-checked) | M | **What is sent:** the sender builds one message from its history **plus predicted future observations over horizon H** (best H = d_max = 5).<br>**Delay:** integer delays d ∈ {1..5}, drawn per ordered pair and per send step from difficulty-indexed PMFs. Trained under the "easy" regime, tested zero-shot on harder regimes.<br>**Receiver:** requests messages only when predicted gain exceeds delay cost.<br>**Not covered:** **no bit budget** (stated as future work); no loss model.<br>**Benchmarks:** MPE, SMAC. **Closest MARL prior art to H-A3.** |
| CoDe, AAAI 2025 (arXiv 2501.05207) † | M | Latent "intent" decoded to the sender's next K actions; age-decayed attention. **Trained at zero delay**; random delays only at test. |
| DACOM (AAAI 2023), VIL2C (arXiv 2511.19146) † | M | Current-observation messages. Delay = size / rate; learned waiting (DACOM) or value-of-information resource allocation (VIL2C). No predicted content. |
| **Packetized predictive control**, Quevedo, Østergaard, Nešić, IEEE TAC 2011 † | F (preprint) | **What is sent:** a quantised sequence of N future controls; the actuator buffer plays it out across i.i.d. dropouts. Delay is treated as loss.<br>**Rate:** an entropy-coded lattice VQ under a bit-rate limit.<br>**Result:** **at low bit rates shorter horizons may be preferable**. This is the analytic rate-versus-horizon trade-off at the heart of H-A3. |
| Networked predictive control, G.P. Liu et al., CDC-ECC 2005 † | M | A time-stamped prediction sequence sized to the **worst-case** delay bound; the actuator picks the prediction for the current time. No rate constraint. |
| HR3L, Talli et al., arXiv 2508.07722 † | M | Single link. Learned state latent, punctured to a bit cap by largest prediction error; a receiver-side latent transition rolls delayed latents forward. **Trained under the deployment channel:** trace-driven 5G delay plus Gilbert-Elliott loss. |
| DTCP (Diao, PhD thesis Glasgow 2025, Ch. 5) † | M | Rate-constrained task-oriented joint source-channel coding (JSCC); the receiver predicts commands over a horizon and picks by measured delay. Fixed 1 s delay in the results. |

### 1d. APBS prior art (asynchronous belief sharing and reconciliation)

| Paper | Tag | Exact detail that matters |
|---|---|---|
| Bar-Shalom, OOSM exact solution, TAES 2002; Bar-Shalom, Chen & Mallick, TAES 2004 † | U / K (secondary accounts M) | Exact retrodiction update for out-of-sequence measurements (1-step lag exact, then arbitrary lag), linear Gaussian, known timestamps. |
| Rheaume & Benaskeur, forward-prediction OOSM, CDC 2008 † | M | Forward-prediction alternative with equal MSE and less storage. Baselines: drop the OOSM, or buffer and re-filter (optimal). |
| **García-Fernández & Yi**, multi-target tracking with OOSM, TSP 2021 (arXiv 2106.04898) † | F | **Bayes-optimal multi-object OOS update** (trajectory PMBM): retrodiction with birth, death and association, including targets seen only in the out-of-sequence scan. Central node, known timestamps. MATLAB code public. |
| Koch; Govaers & Koch, exact track-to-track fusion at arbitrary rates, TAES 2012 † | U (via Reinhardt et al. FUSION 2012, M) | Exact distributed Kalman filter / out-of-sequence track fusion at any communication rate, **if every node knows every other node's measurement models**. Biased otherwise. |
| **Schenato**, optimal estimation with random delay and packet drop, TAC 2008 † | F | Timestamped reordering; loss treated as infinite delay. Optimal re-filtering with a finite buffer if and only if the maximum delay is finite.<br>**Sec. VI:** a "smart sensor" sends its local Kalman estimate and the receiver forward-predicts the newest packet. This **provably beats** the optimal measurement-based estimator and needs no arrival statistics. This is predictive belief sharing over a random-delay, lossy link (one sender, one target). |
| Fantacci, Vo, Vo, Battistelli, Chisci, consensus labelled RFS, arXiv 1501.01579 † | M | Distributed multi-object tracking with labelled GCI / KLA consensus. Synchronous; no delay or loss. |
| Li, Yi, Hoseinnezhad, Battistelli et al., robust labelled-RFS fusion, TSP 2018 † | A | Label inconsistency between nodes breaks labelled GCI; fix by marginalise, fuse, relabel. This is "belief divergence" in the multi-object case. |
| Julier–Uhlmann CI; Durrant-Whyte channel filters; Sinopoli intermittent observations; event-triggered estimation | K | Consistent fusion under unknown correlation; decentralised data fusion; critical loss rate; rate versus MSE for when to send. |
| Gao et al., asynchronous collaborative localization, ICRA 2022 (arXiv 2111.03751) † | M | Per-object Kalman estimates are shared. The receiver's GNN predicts each delayed estimate forward by ΔT and outputs added uncertainty; fusion by inverse covariance. Ignores cross-correlation; association given; no loss. |
| CoDynTrust, ICRA 2025 (arXiv 2502.08169) † | A | Learned per-ROI aleatoric and epistemic "trust" gates stale features. |
| Mednikov & Gal, decoupled delay compensation, arXiv 2605.26286 † | M | A GRU transition model inside a per-neighbour recursive Kalman filter, with random delay plus loss. Assumes **in-order delivery** per pair. |

---

## 2. Updated element table

Rows extend `novelty-audit.md` §1. ★ marks rows changed by this addendum.

| Element | Status | Occupied by |
|---|---|---|
| ★ Execution-time learned (discrete) latent messages inside a multi-agent world model | **covered** (ideal channel, previous step, 160 bits) | MAMBA; CoDreamer (continuous, graph neural network) |
| ★ Bandwidth-limited sharing for decentralized multi-agent world models | **covered at training time only** | Zeng & Zhang (β-fraction of samples) |
| ★ Communicating predicted futures / plans from a learned model instead of percepts | **covered** (toy, ideal channel; MARL with random delay) | Plans-not-Percepts; CDCMA; CoDe (intent) |
| ★ Messages with predicted future content, **trained under random delay** | **covered** (MARL, no bit budget) | CDCMA |
| ★ Sender-side predictive representation valid over an **uncertain arrival time**, delay sampled in the training loss, compressed, sender vs receiver ablation at equal bytes | **covered** (one sender, first-order, k ∈ {1,2}) | **FFNet** |
| ★ Receiver-side latency compensation trained with random latency | **covered** | SyncNet (exponential), CoBEVFlow (binomial, irregular), TRB |
| ★ Rate versus prediction-horizon trade-off for predictive packets | **covered analytically** (LTI, dropouts) | Quevedo et al. PPC 2011 |
| ★ Multi-source, shared or parallel channels, **random general transmission time**, MSE-value scheduling | **covered** | **Ornee & Sun Whittle (2023/2026)**; Bedewy et al. (MAF separation); Sun-Dán-Gross-Cao (A) |
| ★ Overlapping sensors on shared sources with a task-weighted cost | covered (fixed delay {0,1}) | Sun & Pappas |
| ★ Multi-source AoII with random multi-slot delay | not found (thin: the Gauss-Markov MSE version exists) | n/a |
| ★ Exact out-of-sequence updates (single and multi-object) | **covered** | Bar-Shalom; García-Fernández & Yi; Govaers & Koch |
| ★ Sharing beliefs rather than measurements under random delay and loss | **covered** (single sender, linear Gaussian) | Schenato 2008 §VI |
| ★ Fusion under unknown correlation; multi-object GCI; label divergence | **covered** | CI / GCI (K); Fantacci et al.; Li et al. |
| ★ Learned predict-forward plus uncertainty inflation for stale estimates | **covered** (feature or single-state level) | Gao et al. 2022; CoDynTrust; Mednikov & Gal |
| ★ Multi-UAV belief sharing with CI over asynchronous lossy links, event-triggered bandwidth, viewpoint MPC | **covered at abstract level** (full text owed) | DRL-DCMPC |
| Value at random arrival time integrated over a delay distribution | covered as a principle, **now also multi-source** | Sun 2020, Chen–Ephremides 2024, Ornee & Sun (both) |

**Still open: narrow combinations, none a principle.**
- **O1. Content allocation under explicit bits.** A learned allocation among current state, predicted horizon, latent
  and belief under an **explicit bit budget**. Distortion is measured **at the arrival time**, with the arrival
  distribution sampled in the loss. That distribution is **decision-dependent**: a bigger message takes more airtime and
  arrives later, through link adaptation and ARQ. There are **several senders contending**.
  - FFNet fixes the content type and has one sender.
  - CDCMA has no bit budget.
  - PPC is analytic and has a uniform VQ.
- **O2. Policy-dependent delivery-time distributions in multi-source estimation scheduling.** The delivery time depends
  on payload, MCS and HARQ, and contention couples the senders. Ornee & Sun assume i.i.d. transmission times that do not
  depend on the policy or the signal.
- **O3. Peer-to-peer multi-object posterior exchange.** Random delay, loss and true out-of-order arrival, fused by GCI
  with label mismatch, with a rate-aware choice of which object beliefs to send. Each part has a classical solution.
- **O4. Learned multi-agent world models trained with a lossy, random-delay, rate-limited link sampled in the loop.**
  - MAMBA and CoDreamer use an ideal channel.
  - CDCMA has random delay but no loss and no rate limit, and it is not a Dreamer-style world model.
  - HR3L has the link in the loop but a single link.

---

## 3. Verdicts

### H-A3: delay-robust predictive representation

**Covered.**
- **The principle is FFNet's.** FFNet sends a predictive message (state plus derivative) that serves any arrival time.
  Its generator is trained with the delay sampled. It is compressed and byte-counted. It shows that sender-side
  prediction beats receiver-side prediction at equal bytes.
- **MARL:** CDCMA sends predicted futures under random per-pair delays.
- **Analytic antecedent:** PPC, including the rate-versus-horizon trade-off.
- **Receiver-side variants trained with random latency:** SyncNet, CoBEVFlow, TRB.
- **Single link with the deployment channel in the loop:** HR3L.

**Why the gap is thin: a sufficiency argument.** For a Markov state with a known model, the sender's current
posterior plus its timestamp is a sufficient statistic for every future prediction. Sending a predicted future is a
deterministic function of what the receiver could compute itself, as Schenato's smart-sensor result shows. Sender-side
prediction can therefore only help through one of three channels:
- (a) the sender has information the receiver lacks: raw history (FFNet's App. F gain), its own planned motion or
  controls (CDCMA, PPC, Plans-not-Percepts), or packets the receiver lost;
- (b) the sender has a better model;
- (c) under a bit budget, the encoder spends bits on the components that matter at t+τ rather than at t. For example,
  velocity is worth more than position when τ is large. This is a **delay-weighted rate–distortion** objective,
  min E_τ[d(x_{t+τ}, x̂_{t+τ}(m))] s.t. R ≤ B.

**Narrow gap that may remain.** Channel (c) combined with O1:
- the encoder chooses the message content and bit allocation;
- the arrival distribution depends on the message's own size and the contending senders;
- the setting is object-level, multi-UAV.

Caveat: quantised-estimation-with-delay theory (for example Kostina–Hassibi rate–cost, zero-delay coding) was not
read. In the linear-Gaussian MSE case it may already give the optimum (reverse water-filling on the predicted error
covariance at t+τ). The learned version must beat that analytic allocation.

**What must be shown for a contribution:**
1. **Headroom first.** On UAV3D tracks, sender-side prediction from the same posterior should give ≈ 0 gain if
   sufficiency holds. Measure how much each of channels (a)–(c) adds before building anything.
2. **Training ablation.** Training with the matched arrival distribution beats training with a fixed delay, the mean
   delay, or no delay, at equal bits and tested under the true link.
3. **Decision change.** The optimal content or bit allocation shifts with the delay distribution's spread or tail and
   with the budget. Removing the size → delay coupling removes part of the gain.
4. **Effect sizes with CIs** on held-out scenes.

**Closest baselines:**
- FFNet-style state plus first-order derivative, quantised, trained with random k;
- current Kalman posterior plus timestamp with receiver-side prediction (Schenato smart sensor);
- receiver-side extrapolation from cached history (CoBEVFlow / SyncNet-style);
- a CDCMA-style predicted trajectory under the same bit cap;
- a PPC-style quantised prediction sequence with a tuned horizon.

**Verdict: mostly covered.** At most a narrow mechanism claim (delay-weighted rate allocation with decision-dependent
delay). It is GO only if step 1 shows headroom.

### APBS: asynchronous predictive belief sharing

**Covered (classical, mostly exact):**
- out-of-sequence updates: OOSM, multi-object TPMBM out-of-sequence, out-of-sequence track fusion at arbitrary rates;
- belief-over-measurement sharing under random delay and loss (Schenato);
- fusion under unknown correlation and divergence: CI / GCI, labelled multi-object GCI, label inconsistency;
- event-triggered choice of what and when to send;
- learned predict-forward plus uncertainty inflation (Gao et al., CoDynTrust, Mednikov & Gal);
- multi-UAV CI fusion over asynchronous lossy links with event triggering (DRL-DCMPC, abstract).

**Narrow gap that may remain:**
- **O3 as a system.** Peer-to-peer exchange of multi-object posteriors, true out-of-order arrival, GCI with label
  mismatch, and rate-aware selection.
- **Out-of-sequence handling for learned latent beliefs.** Retrodiction is not defined classically for a non-Gaussian
  learned latent. But buffer-and-refilter is exact and cheap at object level, so a learned retrodiction only matters if
  re-running the model is too expensive or the history is not stored.

**What must be shown for a contribution:**
1. Under correctly specified models, match the exact classical stack.
2. Beat it under model mismatch, or through effects specific to multiple objects: ghost or duplicate tracks from stale
   beliefs, births and deaths seen by only one UAV, label conflicts. Report effect size per effect.
3. Show where the gain comes from by removing in turn: reconciliation, uncertainty inflation, rate-aware selection.

**Closest baseline:**
- a timestamped buffer with per-track exact OOSM retrodiction or re-filtering, newest-belief forward prediction
  (Schenato), GCI / CI after retrodiction with label matching, and event-triggered sending at the same rate;
- for multiple objects, the TPMBM out-of-sequence filter (public code).

**Verdict: covered as a principle; NO-GO as a standalone contribution.** At most a component inside B or C, or a
systems combination (O3), which on its own would read as incremental.

---

## 4. Consequences

**Direction A (MAMBA has now been read).**
- MAMBA occupies "communication inside a multi-agent world model at execution": learned, discrete, previous-step
  latents. It uses an ideal channel.
- DMAWM and MABL argue that communication is a defect. A must justify messages with a realistic link, where MAMBA's
  synchronous assumption fails.
- **H-A1 is not novel as a principle.** "Belief or latent messages beat perception messages" is Schenato's result for
  linear-Gaussian, single-sender systems, and the Plans-not-Percepts claim in a toy setting. H-A1 is an expected
  outcome. It can only be a quantification on multi-object UAV tracks against Kalman plus CI.
- **Open item 3 narrows to O4.** That is: a learned decentralized world model trained with a lossy, random-delay,
  rate-limited link sampled in the loop, which beats a MAMBA-style latent broadcast with the same link injected and
  beats Kalman plus CI.
- Still not found, but it is a combination. Its mechanism would have to be H-A2 (link-aware training changes what the
  agents send and how they fuse it), with the H-A3 sufficiency caveat.

**Direction B (multi-process, random transmission time).**
- **The "multi-agent, multi-slot random delay" gap in its old form is closed.** Ornee & Sun's Whittle index already
  schedules many Gauss-Markov sources over parallel channels with general random transmission times, valuing each
  update by its expected error over the random delivery interval. Bedewy et al. give MAF optimality for one channel, and
  Sun-Dán-Gross-Cao (abstract only) give greedy optimality for one channel with uncertain transmission times.
- **H-B2 (full distribution beats mean delay beats send time) is an expected replication**, not a novelty. In Ornee &
  Sun the optimal threshold already depends on the full delay distribution.
- **What remains for B:**
  - **O2:** policy-dependent, contention-coupled delivery-time distributions (payload, MCS, OLLA, ARQ / HARQ);
  - multi-object track beliefs with overlapping UAV views and association (Sun & Pappas only handle overlap with fixed
    delay);
  - task-risk value instead of MSE;
  - learned predictors.
- `novelty-audit.md` §2 item 1 must be rewritten as O2. B's gap moves from narrow to **narrow-to-thin**.
- **Before continuing:** read the full text of Sun-Dán-Gross-Cao (paywalled; try the authors or the library).

**Direction C.**
- DRL-DCMPC (abstract) is the closest prior art: multi-UAV viewpoint MPC with CI belief sharing over lossy asynchronous
  links and an event-triggered kbps budget, without a learned world model.
- Its full text (CC BY) must be read before any C claim.

**Mandatory baselines.** These are added to `novelty-audit.md` §4.

| # | Baseline | For |
|---|---|---|
| 1 | Ornee & Sun Whittle index per track (per-track MSE, measured delivery-time distribution) | B |
| 2 | MAF / zero-wait (Bedewy et al.); greedy selection (Sun-Dán-Gross-Cao) | B |
| 3 | Smart-sensor newest-belief forward prediction (Schenato) | A, H-A3, APBS |
| 4 | Timestamped buffer + OOSM retrodiction / re-filter + CI / GCI with label matching; TPMBM out-of-sequence if feasible | A, APBS |
| 5 | FFNet-style state + first-order derivative, quantised, trained with random delay | H-A3 |
| 6 | Receiver-side extrapolation from cached history (CoBEVFlow / SyncNet-style; Kalman on tracks) | H-A3, A |
| 7 | CDCMA-style predicted-trajectory message under the same bit cap | H-A3, A |
| 8 | MAMBA-style previous-step discrete latent broadcast (160 bits) with the link injected | A |
| 9 | MATWM-style teammate predictor (no messages) | A |
| 10 | PPC-style quantised prediction sequence (tuned horizon) | H-A3 |
| 11 | Event-triggered send-on-delta / covariance threshold at equal rate | all |
| (kept) | WorldGT twin; GOSC knapsack; SchedCP DDQN; AoI / AoII threshold; SE-DRL; HARQ-aware MSE; Mirror / send-on-delta | per §4 of the audit |

**Reads still owed before any claim:**
- Sun-Dán-Gross-Cao full text;
- **Done 08/12 in [novelty-reads-r2.md](novelty-reads-r2.md):**
  - DRL-DCMPC full text (F, from the user-supplied PDF);
  - DHD (Drones Help Drones, F);
  - Spaan, Oliehoek & Vlassis 2008 (F);
  - Roth, Simmons & Veloso 2005: DEC-COMM read in two same-author full texts. The local PDF is the 2005 chapter
    "Decentralized Communication Strategies...", not the AAMAS paper. The exact AAMAS PDF is still missing (low
    priority);
- LRCP;
- quantised estimation / rate–cost with delay (Kostina–Hassibi; zero-delay coding);
- Bar-Shalom & Chen out-of-sequence track fusion primaries;
- MAMBA appendix (ablations).
