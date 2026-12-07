# World-model architectures and multi-UAV datasets/simulators: technical comparison

Prepared 2026-12-07 for the SwarmWM sprint (UAV3D: 5 UAVs, 1,000 scenes x 20 frames at 0.2 s, object-level messages, one shared consumer GPU, 6 WSL cores, about 3 weeks).

Sources: arXiv HTML/PDF method sections, official repositories, and local copies of papers in `pdf/` (U2UData, U2UData+, MCOP, Where2comm, How2comm, CoDS, UAV3D, Drones-Help-Drones). Each claim is tagged:
- **[V]**: verified in the paper's text or the official repository.
- **[D]**: derived by arithmetic from verified numbers.
- **[U]**: unverified or not stated.
- **[M]**: from general knowledge, not re-checked today.

---

## Part 1: World-model architectures

### 1.1 LeWorldModel (LeWM): arXiv 2603.19312 (v3, 3 Jun 2026)
- Links: https://arxiv.org/abs/2603.19312, https://arxiv.org/html/2603.19312v3, code at https://github.com/lucas-maes/le-wm, project page https://le-wm.github.io.
- **Inputs:** raw pixels at 224x224, with frame skip 5. [V]
- **Encoder:** ViT-Tiny with patch 14, 12 layers, 3 heads and width 192, about 5M parameters. The embedding is the [CLS] token followed by a 1-layer MLP projector with BatchNorm. [V]
- **Predictor:** causal transformer with 6 layers, 16 heads, 10% dropout, about 10M parameters. History is 3 frames (1 on TwoRoom). Total model size is about 15M. [V] (Appendix D calls the predictor "ViT-S", which conflicts with Section 3.1.)
- **Latent:** deterministic, one 192-dimensional vector per frame. No stochastic latent. [V]
- **Objective:** `L = L_pred + λ·SIGReg(Z)`.
  - `L_pred` is the L2 next-embedding prediction error.
  - SIGReg (Sketched Isotropic Gaussian Regularizer) applies Epps-Pulley normality tests on M=1024 random 1-D projections, with λ=0.1.
  - This leaves one tunable loss weight, against six in PLDM. [V]
- **Anti-collapse:** SIGReg only. The paper explicitly uses no EMA, no stop-gradient, no pretrained encoder and no reconstruction. [V]
- **Action conditioning:** AdaLN in every predictor layer, zero-initialised. [V]
- **Planning:**
  - CEM in latent space; the cost is the squared distance between the terminal predicted embedding and the goal embedding. H=5 (25 environment steps), 300 samples, 30 elites, 10-30 iterations. [V]
  - Planning takes under 1 s and is up to 48x faster than DINO-WM, with about 200x fewer tokens. [V]
  - No reward or value function: the method is goal-conditioned and reward-free. [V]
- **Data:** offline trajectories only: TwoRoom 10k episodes, PushT 20k, OGBench-Cube 10k, Reacher 10k. [V]
- **Compute:** "about 15M params, trainable on a single GPU in a few hours". The paper names no GPU model and gives no exact hours. [V for the claim, U for specifics]
- **Multi-agent / object-centric support:** none. [V]
- **Code:** MIT licence. Depends on `stable-worldmodel` and `stable-pretraining`, plus Hydra and WandB. Checkpoints are on Hugging Face; data is HDF5. [V]
- **Results:** +18% success over PLDM on PushT. Competitive with DINO-WM, slightly worse on OGBench-Cube, and worse than both PLDM and DINO-WM on TwoRoom. [V]

### 1.2 DreamerV3: Hafner et al., Nature 2025 (arXiv 2301.04104)
- Links: https://arxiv.org/abs/2301.04104, code at https://github.com/danijar/dreamerv3.
- **Inputs:** images through a CNN, vectors through an MLP with symlog. [V]
- **Latent:**
  - RSSM with a deterministic recurrent state h (GRU) and a stochastic z made of categorical distributions (straight-through gradients, 1% unimix). [V]
  - The usual 32x32 categoricals are [M]. Downstream reimplementations (AirDreamer, CommDreamer, below) use 32x48 and 32x32.
- **Objective:**
  - Prediction loss: reconstruction of inputs (symlog MSE), reward, and a continue flag. [V]
  - Dynamics loss `max(1, KL[sg(q)||p])` with β_dyn=1, and representation loss `max(1, KL[q||sg(p)])` with β_rep=0.1. Free bits are 1 nat. [V]
  - Reward and critic use twohot over symexp-spaced bins. [V]
- **Anti-collapse:** reconstruction anchors the latent. KL is controlled by free bits plus the stop-gradient split. [V]
- **Rollouts / planning:** actor-critic in imagination with horizon T=16, γ=0.997 and λ-returns. Returns are normalised by the EMA of the 5-95 percentile range, and entropy weight is 3e-4. No online planner. [V]
- **Action conditioning:** the action enters the GRU input. [V]
- **Multi-agent support:** none. [V]
- **Compute:**
  - Six sizes from 12M to 400M parameters. [V] The intermediate sizes 25/50/100/200M are [M].
  - Each agent runs on one A100. Minecraft diamonds took 1 GPU for 9 days. [V]
  - Atari / DMC GPU-days were not found in the accessible text. [U]
- **Code:** JAX, Python ≥3.11, MIT licence. [V]
- **Sprint relevance:** online RL with a reconstruction world model; needs reward and continue signals.

### 1.3 TD-MPC2: Hansen et al., ICLR 2024 (arXiv 2310.16828)
- Links: https://arxiv.org/abs/2310.16828, https://tdmpc2.com, code at https://github.com/nicklashansen/tdmpc2.
- **Inputs:** mainly state vectors. A pixel variant uses a 4-layer CNN at 64x64. [V]
- **Latent:** deterministic and decoder-free. SimNorm projects the latent onto groups of simplices (V=8, softmax). [V]
- **Objective (no reconstruction):**
  - Joint-embedding latent consistency, `||d(z,a) - sg(h(s'))||²`, weight 20.
  - Reward cross-entropy over 101 bins, weight 0.1.
  - TD value cross-entropy, weight 0.1.
  - Temporal discount λ=0.5. [V]
- **Anti-collapse:** stop-gradient target, SimNorm, EMA target Q (0.99), a 5-member Q ensemble, and reward/value grounding. [V] Calling these "anti-collapse" is our interpretation; the paper does not frame them that way.
- **Planning:** MPPI with H=3, 512 samples (24 of them from the policy prior), 64 elites and 6 iterations. A terminal Q bootstrap closes the horizon, the plan is warm-started from the previous step, and only the first action is executed. [V]
- **Action conditioning:** the action is a direct input to the dynamics, reward and Q networks. A learnable task embedding (dimension 96) supports multitask. [V]
- **Multi-agent support:** none; multitask is not the same as multi-agent. [V]
- **Compute:**
  - Sizes 1/5/19/48/317M; the default is 5M (5.39M actual). [V]
  - On one RTX 3090, 80-task offline training took 3.7 / 4.2 / 5.3 / 12 / 33 GPU-days by size. [V]
  - Per-run single-task cost is not stated. [U]
  - Repo hardware notes: at least 12 GB RAM and an 8 GB GPU for single-task; a 24 GB GPU for 317M. [V]
- **Code:** MIT licence, PyTorch. [V for MIT; PyTorch is M]

### 1.4 DINO-WM: Zhou et al., ICML 2025 (arXiv 2411.04983)
- Links: https://arxiv.org/abs/2411.04983, code at https://github.com/gaoyuezhou/dino_wm.
- **Inputs:** pixels encoded by a frozen DINOv2 into 14x14 patch tokens of dimension 384. These dimensions match ViT-S/14, but the variant is not named in the text. Optional proprioception. [V]
- **Predictor:** ViT with depth 6, 16 heads, MLP dimension 2048, about 19M parameters, and frame-level causal attention. History is 1-3 frames. [V]
- **Action conditioning:** an MLP maps the action to a 10-dimensional embedding that is concatenated to every patch token. [V]
- **Objective:** teacher-forced L2 latent prediction. A pixel decoder is trained separately and is not used for planning; backpropagating the decoder loss into the predictor hurt PushT success (0.92 to 0.80). [V]
- **Anti-collapse:** none is discussed beyond the frozen encoder, which removes the trivial-collapse route. [V]
- **Planning:**
  - CEM-MPC with 100 samples x 10 iterations and a goal-latent distance cost. [V]
  - Gradient-based planning is much worse (PointMaze 0.22 vs 0.80). [V]
  - About 53 s per plan on an A6000. [V]
- **Reward / value:** none. [V]
- **Multi-agent support:** none. [V]
- **Compute:** training cost not reported. [U]
- **Code:** MIT licence; data and checkpoints on OSF. [V]
- **Sprint relevance:** low. The value of DINO-WM is the pretrained pixel encoder, which object-level inputs do not use.

### 1.5 Dyn-O: Wang, Wang, Zhao, Stone, Bian, NeurIPS 2025 (arXiv 2507.03298)
- Links: https://arxiv.org/abs/2507.03298, code at https://github.com/wangzizhao/dyn-O.
- **Inputs:** pixels at 224x224 through a frozen Cosmos tokenizer (16x16 patches), then slot attention. SAM2 masks guide slot attention during encoder training only; a mask-dropout schedule removes that need by the end of training. [V]
- **Latent:**
  - K slots of dimension 256, with K = 31/47/63 depending on the environment. [V]
  - Each slot is split into a static part (time-invariant) and a dynamic part. [V]
  - The latent is deterministic. [V]
- **Dynamics:**
  - A 1-layer self-attention block over slots plus an action token, with no positional encoding so the model stays permutation-equivariant. [V]
  - A shared per-slot Mamba SSM (2 layers, model width 512) updates each slot's hidden state. [V]
  - Heads predict next-slot features; query tokens with cross-attention predict reward and termination. [V]
- **Objective:**
  - Encoder: feature and pixel reconstruction.
  - Dynamics: next-slot MSE, reward MSE and termination cross-entropy.
  - Static features: time-invariance L2 plus InfoNCE.
  - Dynamic features: slot reconstruction plus an adversarial (Wasserstein, LeCam-regularised) disentanglement term. [V]
- **Anti-collapse:** InfoNCE on static features plus the adversarial separation term. [V]
- **Rollouts / planning:**
  - The paper only evaluates 20-step rollouts; no policy learning or planning is reported. [V]
  - Data: 1M transitions collected with a PPG policy. [V]
- **Variable cardinality:** handled with a fixed K and unused slots. [V]
- **Results (averaged over 7 Procgen games):** Dyn-O vs DreamerV3 gives LPIPS 0.33 vs 0.42 and FVD 361 vs 693. [V]
- **Multi-agent support:** none. [V]
- **Compute:** GPU type, hours and parameter counts are not reported. [U]
- **Code:** PyTorch 2.4. No LICENSE file is visible in the repository, so the default is all rights reserved. [V]
- **Sprint relevance:** the dynamics block (attention over objects plus a per-object SSM) is directly reusable on detection or track sets. The pixel-to-slot front end is not needed.

### 1.6 C-SWM: Kipf, van der Pol, Welling, ICLR 2020 (arXiv 1911.12247)
- Links: https://arxiv.org/abs/1911.12247, code at https://github.com/tkipf/c-swm.
- **Inputs:** pixels. A CNN object extractor produces K feature maps (masks), and an MLP encodes each one into a K-slot state with dimension 2-4 per object. [V]
- **Transition:** a GNN with edge and node MLPs over the slots (one round of message passing). The transition is additive: z' = z + T(z, a). [V]
- **Action:** factorised per object as one-hot (zeros if the object receives no action); it can also be copied to all slots (`--copy-action`) or ignored (`--ignore-action`, used for 3-body physics). [V]
- **Objective:** energy-based hinge loss (TransE-style):
  - `d(z+T(z,a), z') + max(0, γ - d(z~, z'))`, where z~ is the encoding of a random buffer state and γ=1.
  - No decoder. [V]
- **Anti-collapse:** the negative-sample hinge term. [V]
- **Evaluation:** Hits@1 and MRR of the predicted latent against encoded reference states at 1/5/10 steps. [V]
- **Training:** 100 epochs (200 on Atari), Adam at 5e-4, batch 1024; offline buffers of about 1k episodes. [V]
- **Compute:** not stated; the models are very small. [U]
- **Stated limitations:** cannot separate identical object instances; deterministic; Markov assumption; fixed K. [V]
- **Planning:** none.
- **Multi-agent support:** none. [V]
- **Code:** MIT licence, PyTorch 1.2. [V]

### 1.7 MABL: Venugopal, Milani, Fang, Ravindran, AAMAS 2024 (arXiv 2304.06011)
- Links: https://arxiv.org/abs/2304.06011, https://www.ifaamas.org/Proceedings/aamas2024/pdfs/p1865.pdf.
- **Inputs:** per-agent observations. The environments use vector observations (SMAC, Flatland, MAMuJoCo). [V]
- **Latent:** bi-level RSSM, with model parameters shared across agents. [V]
  - For each agent, a global recurrent state and a global categorical latent are trained with global information.
  - An agent recurrent state and an agent categorical latent are conditioned on the global latent and computed from that agent's own observation.
  - Latents are 32 categoricals x 32 classes; hidden width is 400 (Flatland) or 256. [V]
- **Objective:**
  - ELBO: observation reconstruction plus two KL terms (global and agent) with KL balancing 0.8/0.2. [V]
  - Auxiliary heads predict reward, termination, available actions, and reconstruct actions. [V]
- **Anti-collapse:** reconstruction and the KL terms. [V]
- **Rollouts:** MAPPO trained purely on imagined latent trajectories with horizon 15. The critic is centralised (global plus agent latent). [V]
- **Execution:** decentralised (CTDE); each agent uses only its own lower-level latent. [V]
- **Action conditioning:** the joint action enters the global recurrent model; the agent's own action enters the agent model. [V]
- **Compute:** one RTX A6000 (SMAC, MAMuJoCo) or one A100 (Flatland). Hours and parameter counts not stated. [V/U]
- **Code:** the paper says code is available "here", but no repository URL was recoverable from the PDF text or from search. [U]

### 1.8 MARIE: Zhang et al., TMLR (arXiv 2406.15836, v2 Sep 2025)
- Links: https://arxiv.org/abs/2406.15836, code at https://github.com/breez3young/MARIE.
- **Inputs:** per-agent vector observations (SMAC). [V]
- **Tokenizer:** a shared per-agent VQ-VAE (3-layer MLPs) with a 512-entry codebook of 128-dimensional codes; each observation becomes K=16 tokens. Commitment β=10, with EMA codebook updates against collapse. [V]
- **Dynamics:**
  - Decentralised: one GPT-style transformer shared by all agents (10 layers, width 256, 4 heads) autoregressively predicts each agent's next observation tokens, reward and discount. [V]
  - Centralised aggregation: a Perceiver (8 heads, 2 layers) uses cross-attention to compress all agents' observation-action embeddings into one latent per agent, which is inserted into that agent's sequence. [V]
  - Continuous actions are discretised into 256 bins. [V]
- **Objective:** VQ reconstruction/codebook/commitment losses, plus next-token cross-entropy, reward (smooth-L1) and discount (Bernoulli). [V]
- **Rollouts:** MAPPO-style actor-critic in imagination; H = 15/8/5 depending on agent count. [V]
- **Scale tested:** 2-7 agents. [V]
- **Compute:** single RTX 3090; parameter file about 55 MB. Hours not stated. [V/U]
- **Code:** MIT licence; PyTorch plus Ray, built on MAMBA. [V]

### 1.9 Summary table

| Model | Input | Latent | Objective | Anti-collapse | Use of model | Action cond. | Multi-agent | Size / compute | Code, licence |
|---|---|---|---|---|---|---|---|---|---|
| LeWM | pixels | deterministic 192-d vector | latent prediction (JEPA) + SIGReg | SIGReg only | CEM goal-reaching, no reward | AdaLN | no | 15M, "few hours, 1 GPU" | yes, MIT |
| DreamerV3 | pixels/vectors | RSSM (GRU + categorical) | reconstruction + reward + continue + KL | reconstruction, free bits | actor-critic in imagination | GRU input | no | 12M-400M; A100 | yes, MIT (JAX) |
| TD-MPC2 | states (pixels optional) | deterministic, SimNorm | latent consistency + reward + TD value | stop-grad, SimNorm, EMA Q | MPPI + policy prior + Q | MLP input | no | 1-317M; 5M default; RTX 3090 | yes, MIT |
| DINO-WM | pixels via frozen DINOv2 | 196 patch tokens | teacher-forced latent L2 | frozen encoder | CEM, about 53 s/plan | action concatenated to tokens | no | 19M predictor + encoder | yes, MIT |
| Dyn-O | pixels via Cosmos + slots | K slots (static/dynamic) | reconstruction + next-slot MSE + InfoNCE + adversarial | InfoNCE, adversarial | rollouts only | action token in slot attention | no | not reported | yes, no licence file |
| C-SWM | pixels via CNN masks | K object vectors (GNN) | contrastive hinge (TransE) | negative samples | none (H@1/MRR) | per-object one-hot | no | tiny | yes, MIT |
| MABL | per-agent vectors | bi-level RSSM (global/agent) | ELBO + reward/termination | reconstruction + KL | MAPPO in imagination, CTDE | joint/own action | yes | A6000/A100 | URL not found |
| MARIE | per-agent vectors | VQ tokens + Perceiver | token cross-entropy + reward/discount | EMA codebook | MAPPO in imagination | own-action token | yes (2-7 agents) | RTX 3090 | yes, MIT |

### 1.10 Recommendations for SwarmWM

Constraints: inputs are sets of object states (detections or Kalman tracks) with variable size; scene dynamics are action-free; communication actions change only the receiver's belief; small compute. Note that no surveyed model was built for any of these three properties.

| Need | Best-fitting design elements | Why | Avoid |
|---|---|---|---|
| (a) Object sets, variable cardinality | Feed objects in directly as tokens with a padding mask (no pixel front end). Use Dyn-O-style dynamics (attention over objects without positional encoding, then a per-object recurrent update) or a C-SWM-style GNN over objects. | Both are permutation-equivariant per-object transition models. Dyn-O's fixed K becomes a mask; C-SWM's instance-disambiguation limitation disappears because track IDs or matching come from the data. | DINO-WM, LeWM or Dreamer pixel encoders: not needed and costly. |
| (b) Action-free scene dynamics plus action-conditioned communication effect on a receiver belief | Two levels in the MABL style: a global (scene) latent rolled out without actions, and a per-receiver belief latent updated by what was actually delivered. Condition with LeWM-style AdaLN (zero-initialised) or a Dyn-O-style action token. MARIE's Perceiver is a ready recipe for aggregating a variable number of agents. | MABL already separates a training-time global latent from an execution-time per-agent latent, which matches the scene-truth vs receiver-belief split. C-SWM's `--ignore-action` and LeWM's goal-only mode show action-free training is supported. | DreamerV3, TD-MPC2, MABL and MARIE as-is: their reward/continue heads and online RL loops do not apply to offline UAV3D logs. |
| (c) Small compute | LeWM recipe: a 1-term regulariser and about 15M parameters, "a few hours on 1 GPU" on pixels; much less on object tokens. C-SWM is tiny. TD-MPC2 at 1-5M, only if a reward signal is defined later. | All are trainable in hours on a consumer GPU once inputs are object tokens (20-frame UAV3D scenes, a few hundred objects each). | DreamerV3 ≥12M with online RL; DINO-WM (frozen ViT plus 53 s planning). |

**Shortlist (2-3 designs):**
1. **Set-LeWM (primary).** A set or transformer encoder over object tokens, a causal predictor with AdaLN conditioning on the communication action, and the loss `L_pred + λ·SIGReg`. It is the cleanest JEPA with a single hyperparameter, and its code is MIT-licensed and small.
2. **Relational contrastive model (C-SWM-style).** The same object encoder with a GNN transition and the hinge or InfoNCE loss. It acts as a non-JEPA, non-generative discriminative baseline at the same size.
3. **Bi-level generative baseline (MABL / Dreamer-lite).** A global scene latent plus per-receiver belief latents, trained with an object-set reconstruction loss (Hungarian or Chamfer over boxes) and a KL term. This is the generative arm. For the action effect, a deterministic variant is enough; the stochastic RSSM is optional.

Planning over communication actions: the actions are discrete (which objects or tracks to send under a budget). LeWM/DINO-WM-style CEM and TD-MPC2-style MPPI are continuous-action samplers. Over short horizons, use exhaustive or greedy enumeration of top-k candidate messages, or CEM over Bernoulli selection probabilities. This is an adaptation, not something any surveyed paper reports.

### 1.11 Matched-control experiment to isolate the JEPA objective
Goal: show that any gain comes from the latent-prediction objective, not from the backbone, model size, data or tuning budget.

**Hold fixed:**
- Identical object-token encoder and predictor, with the same width, depth and latent dimension (for example 192). Parameter counts must match within ±5%; count decoder or projector heads separately and report them.
- Identical data splits: UAV3D train/val/test with context frames and target horizon k ∈ {1, 2, 5, 10, 15} steps; at most 16 steps fit in a 20-frame scene.
- Identical optimiser, steps, batch and augmentation; matched GPU-hours.
- At least 3 seeds per arm.

**Vary only the training objective:**
- **J1, JEPA + SIGReg:** LeWM loss, one weight λ.
- **J2, JEPA + EMA target and stop-gradient:** BYOL / TD-MPC2-style consistency. This tests whether the anti-collapse mechanism itself matters.
- **G, generative:** decode future object sets in box space with a Hungarian-matched L1 + GIoU loss. The same trunk plus a decoder head; the decoder's parameters are reported.
- **C, contrastive:** C-SWM hinge or InfoNCE with in-batch negatives.
- **S, supervised direct prediction:** regress future ground-truth object states (no latent objective). This is an upper-reference arm that shows how much the latent objectives leave on the table.
- **Non-learned baselines:** constant-velocity Kalman prediction and hold-last.

**Evaluation (frozen trunks, identical protocol):**
- A linear probe and a 2-layer MLP probe trained on the same small labelled subset. Report future box centre error, existence/recall at horizon k, and receiver-belief error under the same delivered-message traces.
- Collapse diagnostics: effective rank of the latent, and per-dimension variance.
- Sample efficiency: probe accuracy vs number of labelled scenes.

**Scale check:** repeat J1 vs G vs C at two sizes (for example about 2M and about 8M) to confirm that the ranking of objectives is stable across size.

**Decision rule (set before running):** JEPA is "isolated" only if J1 or J2 beats both G and C by more than the seed confidence interval at matched parameters, at both sizes, and on the frozen probes, not only on end-to-end fine-tuning.

**Risk:** with low-dimensional object-state inputs, the usual JEPA argument (avoid modelling irrelevant pixel detail) is weak. Reconstruction of a box set is cheap and well-posed, so G ≈ J1 is a plausible outcome. Do not treat it as a failure of the pipeline.

---

## Part 2: Multi-UAV cooperative perception datasets and simulators

### 2.0 Reference: UAV3D (NeurIPS 2024 D&B)
- 5 UAVs (cross formation), 1,000 scenes x 20 frames (700/150/150 split), 25 images per sample, 3.3M 3D boxes, nuScenes format, CARLA towns 3/6/7/10 with AirSim. [V, from the local PDF and the project page]
- The 0.2 s frame interval comes from your context; neither the paper nor the repository states a frame rate. [U]
- Tracking benchmark: AMOTA etc., CenterPoint-based. Track IDs are implied by the nuScenes format and the tracking task, but the repository does not describe them. [U]
- Project page: https://huiyegit.github.io/UAV3D_Benchmark/. Code: https://github.com/huiyegit/UAV3D. No LICENSE file; the repository grants ARL a government-use right. [V]

### 2.1 U2UData: Feng et al., ACM MM 2024 (arXiv 2408.00606)
- 3 UAVs flying autonomously in U2USim (UE-based, a real-world mapping of Yunnan). 4 terrains, 7 weathers, elevation 56.6-3,000 m. [V]
- Scenes: 7 weathers x 100 manually selected scenarios, each 15 s long. [V] That is 700 scenes. [D]
- Rates: RGB-D at 30 Hz from 5 cameras per UAV (1920x1080); 64-channel LiDAR at 10 Hz. Totals: 315K LiDAR frames, 945K RGB and 945K depth frames. [V] That is about 150 LiDAR frames per UAV per scene. [D]
- Annotations: 2.41M 3D boxes (7-DoF, SusTechPoint) for 3 classes (bear, deer, wolf), annotated in each UAV's coordinate frame. Also airflow, brightness, temperature, humidity and smoke readings. [V]
- Tracking benchmark: AB3DMOT with AMOTA/MOTA/MT/ML. Track IDs are implied by these metrics but not described in the annotation section. [U]
- Split: random 70/15/15 over frames. [V] This is a potential temporal-leakage risk for world-model evaluation; re-split by scene.
- Trajectories are recorded (dataset). The formation modes are discipline, fixed and autonomous. [V]
- Paper licence: CC BY 4.0. Data licence: not stated on GitHub (https://github.com/fengtt42/U2UData). [V/U]
- Download: Hugging Face; https://huggingface.co/datasets/fengtt42/U2UData returned HTTP 401 today, so it may be gated or removed. [U] Size not stated. [U]
- Note: U2UData's Table 1 lists CoPerception-UAVs as "4s", meaning the sampling interval, not the scene length.

### 2.2 U2UData+ (U2UData-2): Feng et al., AAAI 2026 (arXiv 2509.00055) — the strongest candidate on length
- 15 UAVs in autonomous formation; 12 scenes (weather x terrain); 720 traces of 600 s each, 120 h in total. [V]
- Rates: sensors every 0.03 s; RGB/depth at 30 Hz, LiDAR at 10 Hz. Totals: 4.32M LiDAR frames and 12.96M RGB frames. [V]
- Internal inconsistency: 4.32M = 120 h x 3,600 x 10 Hz, which fits one LiDAR stream per trace rather than 15 UAVs per trace. Table 3 also says 5 or 3 traces per scene, which does not multiply to 720. How traces map to UAVs is unclear. [D/U]
- Annotations: 3D boxes (7-DoF, SusTechPoint) for 15 object classes. [V]
- However, the Fig. 4 caption reads "we select two swarm UAV collaboration clips and annotate them". Annotation coverage of the 120 h is therefore unclear, and track IDs are not described. [U]
- Size: 3.62 TB. The Hugging Face card says only one scenario (252 GB) is uploaded (the page lists 61.8 GB); the full set is obtained by emailing for a Baidu link. HF card licence: Apache-2.0. [V]
- Simulator: U2USim+ (UE5.2 plus Python/ROS 2 interfaces) is a closed-loop platform. You can choose flight algorithms, start points, formations and tasks, collect data online, and run closed-loop evaluation. The Linux build is on Hugging Face; the Windows/dev builds are by email. **Here, UAV flight does change what is observed.** [V per paper and project page; usability untested]
- Links: https://fengtt42.github.io/U2UData-2/, https://huggingface.co/datasets/fengtt42/U2UData-2, https://huggingface.co/datasets/fengtt42/U2USim-2, https://github.com/fengtt42/U2UData-2.

### 2.3 MCOP: Lin et al., ICCV 2025 (arXiv 2510.12679)
- **No new dataset.** MCOP adds semantic occupancy labels (7 classes, 0.4 m voxels) to three existing datasets. [V]
  - Air-Co-Pred → Air-Co-Pred-Occ (4 UAVs).
  - UAV3D → UAV3D-Occ (5 UAVs, one town only).
  - GauUScene → GauUScene-Occ (real; 4 UAV trajectories treated as one cluster).
- Task: occupancy only; no tracking. [V]
- Code and labels: no repository found. [U]
- Links: https://openaccess.thecvf.com/content/ICCV2025/html/Lin_MCOP_Multi-UAV_Collaborative_Occupancy_Prediction_ICCV_2025_paper.html, https://arxiv.org/abs/2510.12679.

### 2.4 CoPerception-UAVs: Where2comm, NeurIPS 2022
- 5 UAVs x 5 cameras (800x450) over CARLA towns 4/5/6 with AirSim, at 3 altitudes. Formations: discipline (123.8K images) and dynamic (8.1K images). [V]
- 131.9K images, 1.94M 3D boxes, plus 2D boxes, semantic and BEV labels. [V]
- **Samples are taken "randomly at about 4-second intervals"**, so there are no continuous sequences. Splits are random at the image level. Track IDs are not mentioned. [V/U]
- Scene count not stated; about 5,276 samples. [D]
- Hosting: Baidu (full set), Google Drive (sample). No licence; "Copyright © 2022 SJTU MAGIC". [V]
- Links: https://siheng-chen.github.io/dataset/coperception-uav/, https://github.com/MediaBrain-SJTU/where2comm.
- **Unsuitable** for multi-step prediction.
- CoPerception-UAVs+ (CoCa3D, CVPR 2023): about 10 agents, camera plus depth; sampling and track IDs not stated. https://siheng-chen.github.io/dataset/CoPerception+/ [V/U]

### 2.5 How2comm: Yang et al., NeurIPS 2023
- **No UAV data.** Evaluated on DAIR-V2X, V2XSet and OPV2V (vehicles, LiDAR). [V]
- Relevant only as method prior art: flow-guided delay compensation predicts collaborator features over delay. [V]
- Code: https://github.com/ydk122024/How2comm (MIT licence; configurations for V2XSet and OPV2V). [V]

### 2.6 CoDS (IEEE 2026, document 11554267)
- The IEEE Xplore page returned no content today: **inaccessible**. The IEEE venue and volume could not be confirmed. [U]
- Content checked from the arXiv version 2512.22513 (Gan, Liang, Zhang, Guo, Jin), local copy in `pdf/`. [V]
  - Vehicular V2X digital semantic communication: semantic codec, semantic ADC to bits, LDPC/QAM, and an uncertainty-aware network that drops features corrupted by decoding failures.
  - Evaluated on OPV2V only. **No UAV dataset.**
- Whether IEEE document 11554267 is the same paper is unverified. Search also surfaced an unrelated "CoDS" (ACM MM '26, arXiv 2608.14085). [U]

### 2.7 AirDreamer: arXiv 2606.03252 (Jun 2026)
- **No dataset; single drone.** DreamerV3-style RSSM: GRU state of 6144, 32x48 categorical latents, 101.7M parameters for training and 57.9M for inference. Inputs are 48x80 depth plus a 15-d state; the policy runs at 20 Hz. [V]
- Simulator: OmniDrones on Isaac Sim 4.1. Training: 2.5M environment steps in 38 h 43 min on 2x RTX 4090 D. [V]
- Navigation among static obstacles only; no perception targets, no multi-agent and no communication. [V]
- Code "will be publicly available"; no licence stated. [V]
- Relevance: an example of a closed-loop Dreamer on a drone, not a dataset for this sprint.

### 2.8 CommDreamer / AeroCity-RT: arXiv 2611.24244 (Nov 2026)
- AeroCity-RT setup [V]:
  - Sionna-RT ray tracing (depth 5, 2x10⁶ rays per sector) over procedural 1 km² cities: 88 train and 22 test.
  - 3GPP UMa tri-sector base stations (15 sectors) at 4.9 GHz, 100 MHz.
  - The UAV carries a 16x64 spherical LiDAR and receives SINR/RSRP reports.
- Closed loop: flight changes both LiDAR and radio observations. [V]
- **Single UAV**; no perception or tracking targets. Slot 0.2 s; episodes up to 750 steps (150 s). [V]
- CommDreamer architecture: categorical RSSM (256-d GRU, 32x32 latents), Dreamer losses, imagination horizon 38. GPU and training time not stated. [V/U]
- Code: https://github.com/ppppyq/AeroCity-RT exists with code (MIT licence, 3 commits, GPU optional except for Sionna RT); multi-UAV not stated. [V]
- Relevance: a radio-aware closed-loop simulator, but it has no objects to perceive and would need multi-UAV and target extensions.

### 2.9 Other candidates found during the check (not requested; verified at abstract or HTML level)
- **Air-Co-Pred** (Drones Help Drones, NeurIPS 2024):
  - 4 drones, static (fixed cameras at 50 m) over a CARLA Town10 intersection. [V]
  - 2 Hz; 200 scenes (170 train / 30 val); 32k images (1600x900); about 430k 3D boxes; nuScenes format; built for trajectory prediction. [V]
  - 8,000 samples / 200 scenes ≈ 40 samples ≈ **20 s per scene**. [D]
  - Instance IDs are implied by the nuScenes format and the prediction task. [U]
  - Data: Hugging Face https://huggingface.co/datasets/BRUCE-WZC/AIR and Baidu; no licence stated. [V/U]
  - Code: https://github.com/WangzcBruce/DHD.
- **Griffin** (AAAI 2026, arXiv 2503.06983):
  - **1 drone + 1 vehicle** (aerial-ground, not multi-UAV); 255 clips of about 15 s; 37.7k samples. [V]
  - 3D boxes with **persistent track IDs**. Drone flight is generated dynamically by AirSim physics. [V]
  - Code and data: https://github.com/wang-jh18-SVM/Griffin; no licence stated. [V/U]
- **AirV2X-Perception** (NeurIPS 2025 D&B, arXiv 2506.19283):
  - 3-5 drones plus up to 5 vehicles and 5 RSUs; 5 Hz; 6.73 h total. [V]
  - Drones carry a LiDAR and a downward camera. Annotations include 3D boxes and 3D MOT tracking labels. [V]
  - Drone modes: hover, patrol, escort. Per-sequence length and licence not stated. [V/U]
  - https://github.com/taco-group/AirV2X-Perception.

### 2.10 Dataset summary

| Dataset/sim | UAVs | Scene length | Rate | Scenes | Modalities | 3D boxes / track IDs | Trajectories | Availability / licence | Size |
|---|---|---|---|---|---|---|---|---|---|
| UAV3D | 5 | 20 frames (4 s per your context) | 0.2 s (your context) | 1,000 | 5 RGB/UAV + semantic | yes / implied (nuScenes) [U] | recorded | GDrive/Baidu; no licence | not stated |
| U2UData | 3 | 15 s | LiDAR 10 Hz, RGB-D 30 Hz | 700 [D] | 5 RGB-D, LiDAR, env sensors | yes (3 animal classes) / implied by AMOTA [U] | recorded (autonomous flight) | HF (401 today); CC BY paper | not stated |
| U2UData+ | 15 | 600 s | 0.03 s | 720 traces / 12 scenes | same as U2UData | yes (15 classes); coverage unclear [U] / not described | recorded, plus a **closed-loop sim** | HF Apache-2.0 (1 scenario), rest by email | 3.62 TB |
| MCOP | n/a (no new data) | n/a | n/a | uses UAV3D (1 town), Air-Co-Pred, GauUScene | RGB | occupancy only | n/a | code/labels not found | n/a |
| CoPerception-UAVs | 5 | none (samples about 4 s apart) | n/a | ~5.3k samples [D] | 5 RGB/UAV | yes / no | recorded | Baidu + GDrive sample; no licence | not stated |
| Air-Co-Pred | 4 (static) | ~20 s [D] | 2 Hz | 200 | 1 RGB/drone | yes / implied [U] | fixed hover | HF + Baidu; no licence | not stated |
| Griffin | 1 (+1 car) | ~15 s | ~10 Hz [U] | 255 | drone 5 RGB; car RGB + LiDAR | yes / **yes** | AirSim-generated | GitHub; no licence | 37.7k frames |
| AirV2X-Perception | 3-5 (+cars, RSUs) | not stated | 5 Hz | not stated | LiDAR + camera | yes / tracking labels | hover/patrol/escort | GitHub/HF; no licence | 6.73 h |
| How2comm | none (V2X only) | n/a | n/a | n/a | LiDAR | n/a | n/a | MIT code | n/a |
| CoDS | none (OPV2V) | n/a | n/a | n/a | LiDAR | n/a | n/a | IEEE page inaccessible | n/a |
| AirDreamer | 1 (sim) | not stated; 20 Hz | n/a | n/a | depth + state | none | **closed loop** | code "will be" released | n/a |
| AeroCity-RT | 1 (sim) | ≤150 s | 0.2 s | 88/22 cities | LiDAR + radio | none | **closed loop** | MIT | n/a |

### 2.11 Key question: longer multi-UAV sequences with track IDs, or a simulator where flight changes observations?
- **Longer than 4 s, multi-UAV, with 3D boxes:**
  - U2UData: 3 UAVs, 15 s at 10 Hz LiDAR.
  - U2UData+: 15 UAVs, 600 s, though annotation coverage and track IDs are unclear and only about 252 GB of 3.62 TB is public.
  - Air-Co-Pred: 4 static drones, about 20 s at 2 Hz, nuScenes format.
  - AirV2X-Perception: 3-5 drones among ground agents, 5 Hz, with tracking labels; per-sequence length not stated.
- **Explicitly verified persistent track IDs:** only Griffin, which has a single drone. For U2UData, Air-Co-Pred and AirV2X, track IDs are implied by tracking metrics or the nuScenes format but **not verified**. Open one sample annotation file before committing.
- **Closed-loop multi-UAV simulator with perception targets:** U2USim+ (15 UAVs, animals as targets, UE5.2/ROS 2) is the only one found; it is untested here and heavy. AeroCity-RT and OmniDrones (AirDreamer) are closed loop but single-UAV with no targets. A CARLA + AirSim co-simulation (the stack behind UAV3D, CoPerception, Griffin and AirV2X) can in principle produce longer sequences with your own flight policy. Whether UAV3D's own generation scripts are released was not verified. [U]
- **Practical reading for a 3-week sprint:** UAV3D's 20 frames allow context 4 plus prediction ≤16 steps. If longer horizons are required, the lowest-effort verified option is Air-Co-Pred: about 20 s, small, nuScenes-compatible, but the drones are static so there is no flight effect. U2UData is the next step (15 s, 3 moving UAVs), but first check its Hugging Face access (401 today) and its track-ID fields.
