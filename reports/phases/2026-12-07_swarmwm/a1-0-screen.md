# A1-0 communication-dependency screen: Predator-Prey vision 0 (pilot + 3-seed screen)

Date 08/12. Protocol: `a1-benchmark-protocol.md` (Revision 1). Code: `swarmbridge/experiments/swarmwm/a1/`.
Results: `runs/swarmwm/a1/` (`a10_summary.json`, `a10_table.csv`, `results/*.json`, `logs/`, plots).
Checkpoints (resume state + final weights, ~0.4 MB each): `runs/swarmwm/a1/ckpt/` (`*.pt`, git-ignored).
CPU only, Windows venv python, at most 6 processes. Nothing third-party was cloned or executed; all code is ours
(numpy + torch).

## 1. Setup

### 1a. Environment (IC3Net "easy", our numpy reimplementation)

Settings checked against `github.com/IC3Net/IC3Net` (`predator_prey_env.py` and the README "easy" command) on 08/12.

| Item | Value | Source |
|---|---|---|
| Grid | 5 × 5 | README easy: `--dim 5` |
| Agents | 3 predators, 1 prey | README easy: `--nagents 3`; `nenemies` default 1 |
| Vision | 0 (own cell only) | README easy: `--vision 0` |
| Episode length | 20 steps max | README easy: `--max_steps 20` |
| Actions | up, right, down, left, stay (moves clipped at the border) | env code |
| Prey | stationary | env code (`moving_prey` default False) |
| Start | all 4 cells distinct, uniform | env code (`np.random.choice(..., replace=False)`) |
| Reward | mode "mixed" (default): −0.05 per step for each predator not on the prey, 0 on the prey | env code (`TIMESTEP_PENALTY`, `PREY_REWARD`) |
| Freeze / end | a predator on the prey stays there; episode ends when all 3 are on the prey or at step 20 | env code |
| Observation | one-hot own cell (25) + prey-in-cell flag + other-predator-in-cell flag (27 dims) | IC3Net encodes the same cell content as a one-hot vocab |

Note: the IC3Net paper text says vision 1 for its Predator-Prey runs, while the README "easy" command uses vision 0.
We use vision 0 (the protocol's choice, and the stronger communication need).

Metrics:
- **J** = mean per-agent episode return (range −1 … 0). Primary.
- Success = all 3 predators on the prey by step 20.
- Episode length (steps to finish, 20 if not finished). The IC3Net paper reports this ("avg. steps", 5×5, n = 3):
  IRIC 16.5, IC 16.4, CommNet 9.1, IC3Net 8.9 (verified from the arXiv HTML, 08/12).

### 1b. Channel (`channel.py`)

- Topology T2: each agent broadcasts one packet per step; each ordered pair (j → i) has its own loss process.
- Lag 1: a packet created at step s is usable at s + 1 (MAMBA convention).
- Receiver rule "hold": keep the newest delivered packet from each teammate, with its age (t − s).
- Receipts (Rev. 1 encoding): packet (j, s) carries a 1-bit flag per teammate k = "I got k's packet from s − 1".
  Agent i learns that j got its packet only when a later packet from j reaches i.
- Common random numbers: link traces are drawn from the episode seed only. They are identical across methods, and
  the loss uniforms are shared across regimes.

| ID | Regime | Parameters |
|---|---|---|
| R0 | no communication | nothing delivered |
| R1 | ideal | lag 1, no loss |
| R3 | i.i.d. loss | p = 0.3 per (sender, receiver, step) |
| R5b4 | Gilbert-Elliott | e_G = 0.01, e_B = 1, π_B = 0.293 (mean loss 0.30), mean burst 4 (p_BG = 0.25, p_GB = 0.104) |
| R5b1 | Gilbert-Elliott control | same mean loss, mean burst 1 (p_BG = 1, p_GB = 0.414); state autocorrelation −0.41, so no positive burst correlation to exploit |

**Bit ledger (Rev. 1, total serialized bits).** Header = 4-bit creation step + 2-bit sender ID + 2 receipt bits
= 8 bits. Payload = 7 bits for both comm methods. Total = **15 bits per agent per step** (payload-only 7 bits,
diagnostic).

**Tests** (`test_a1.py`, plain runner, pytest is not installed): 19 tests, all pass. They cover:
- loss rate and run lengths for i.i.d. loss;
- GE loss rate, Bad-state share, mean burst (on a 40,000-step trace) and sign of the autocorrelation;
- no delivery before creation + lag; receipts need at least 2 steps;
- the vectorised schedule equals an event-driven packet simulator with explicit headers and receipt bitmaps
  (W = 1 and 2);
- flipping any future link outcome does not change the receiver state up to t (causality);
- receipts arrive only through teammates' packets;
- CRN identical across methods;
- bit-ledger identities; the 7-bit observation code round-trips;
- the learned message is exactly B binary values;
- behavioural causality: with the link off, agent 0's logits do not change when teammates' observations and
  actions are perturbed (and they do change with the link on);
- the PPO recompute reproduces the rollout log-probabilities;
- environment reward, freeze and termination.

### 1c. Methods (`agents.py`; all ours, shared parameters, agent-ID input, GRU 64, IPPO with a decentralised value head)

| Method | Message | Notes |
|---|---|---|
| **nocomm** (IPPO-GRU) | none | no-comm family; trained in R0 only (it ignores the link, so other regimes are identical) |
| **obsshare** | own observation at creation step, 7 bits (5-bit cell index + 2 flags), decoded exactly | per-teammate slot: payload, has-packet, age, receipt age |
| **learned** (CommNet-style, our reimplementation) | B = 7 binary values from the sender's GRU state (sign, straight-through tanh gradient) | same slot inputs; end-to-end gradient through the link into the sender, as in CommNet / IC3Net; per-teammate slots instead of CommNet's mean; no IC3Net gate (every agent sends every step) |
| **REF-C** (reference) | none: every agent sees the joint current observation (lag 0, no link) | centralised-information upper reference, not a baseline |

Not run in this screen: TarMAC, the IC3Net gate, classical belief filters, REF-L-state / REF-L-future, TR-rand,
world-model arms.

PPO settings (same for all methods, not tuned): 128 episodes per update, full-episode BPTT (20 steps), 4 epochs ×
4 minibatches, Adam 7e-4, clip 0.2, entropy 0.01, value coef. 0.5, grad-norm 0.5, γ = 0.99, λ = 0.95. A
predator's trajectory ends when it reaches the prey. Losses are masked after that, but the agent keeps sending
messages.

### 1d. Seeds, budget, timing

- Pilot / selection seed 100 (Rev. 1 item 5). It sets the budget and picks the "best comm family" for D1.
- Confirmatory seeds 0, 1, 2. Training episodes: seeds 10^8 (seed + 1) + k.
- Learning-curve episodes: 10000–10127, every 100k env steps.
- Held-out evaluation: 500 episodes, seeds 20000–20499, stochastic policy, CRN link traces. The protocol asked
  for ≥ 100; 500 only lowers the evaluation noise.
- Training condition: TR-match (train and test in the same regime). In addition, the R1-trained comm policies were
  evaluated zero-shot in every regime (TR-ideal). TR-rand was not run.
- Budget: **4M env steps per run** for every method (common budget, Rev. 1 item 6), fixed after the pilot.

**Timing (measured).**
- Timing pilot: 4 processes in parallel, untrained policies, 60k steps each. Env steps/s (one env step = all
  3 agents act): nocomm 6.0k, REF-C 5.6k, obsshare 4.5k, learned 3.5k.
- Full 4M-step pilot runs, same 4-process load: nocomm 5.7k (700 s), REF-C 3.0k (1,337 s), obsshare 2.8k
  (1,426 s), learned 2.45k (1,633 s). Steps/s fall during training because each update costs the same (128 full
  20-step episodes) while episodes get shorter.
- Screen: 30 runs, 6 processes, 20:28–23:25 (2 h 57 min wall). Pilot 28 min. Total about 3.4 h wall, CPU only.
- From about 21:00 to 21:25, Windows power throttling (EcoQoS) moved the windowless workers to efficiency cores
  (about 0.6 core each). They were opted out with `runs/swarmwm/a1/scripts/no_throttle.ps1`; after that each
  worker used about 1 full core. This changed wall-clock only, not results. Note for future detached CPU jobs on
  this machine (i5-14400F, hybrid cores).

## 2. Pilot (seed 100; selection only)

| Method (train regime) | J | Success | Steps | Change of J over the last 25% of budget |
|---|---|---|---|---|
| nocomm (R0) | −0.577 | 0.746 | 16.4 | +0.003 |
| obsshare (R1) | **−0.366** | 0.964 | 9.9 | +0.003 |
| learned (R1) | −0.368 | 0.942 | 10.0 | +0.012 |
| REF-C | −0.315 | 0.984 | 8.5 | +0.003 |

- Best comm family for D1 = **obsshare**. The margin over learned is 0.002, which is a tie, so learned is also
  reported as a sensitivity.
- The curves flatten by about 2M steps (`runs/swarmwm/a1/a10_pilot_curves.png`). The budget was set to 4M.

## 3. Screen results (seeds 0–2, 500 held-out episodes per seed)

Learning curves: `runs/swarmwm/a1/a10_curves.png` (4 panels, one per regime; nocomm and REF-C repeated as
references).

![A1-0 learning curves](../../../runs/swarmwm/a1/a10_curves.png)

**Have the curves flattened?** Change of the seed-mean curve return over the last 25% of the budget:
- nocomm +0.002; REF-C +0.005;
- comm methods −0.003 … +0.016, the largest for R1 (obsshare +0.013, learned +0.016).

So the comm arms under R1 may still gain about 0.01–0.02. That is below the R1–R0 gap (0.20) but of the same size
as the loss effects in §3c. Treat the loss effects as approximate.

### 3a. Main table (TR-match; mean over 3 seeds, 95% Welch t interval over seeds)

| Method | Regime | J | Success | Steps | Bits / agent / step (total; payload) | Age at use, mean / p90 | Delivered |
|---|---|---|---|---|---|---|---|
| random | — | −0.827 | 0.030 | 19.9 | 0 | — | — |
| nocomm | R0 | −0.562 [−0.587, −0.537] | 0.654 [0.537, 0.771] | 16.3 [15.1, 17.5] | 0 | — | — |
| obsshare | R1 | **−0.362** [−0.409, −0.314] | 0.965 [0.941, 0.988] | 9.9 [8.9, 11.0] | 15; 7 | 1.00 / 1 | 1.00 |
| learned | R1 | −0.380 [−0.406, −0.355] | 0.941 [0.913, 0.968] | 10.3 [9.6, 10.9] | 15; 7 | 1.00 / 1 | 1.00 |
| obsshare | R3 | −0.384 [−0.392, −0.375] | 0.955 [0.935, 0.975] | 10.6 [10.3, 10.9] | 15; 7 | 1.36 / 2 | 0.70 |
| learned | R3 | −0.390 [−0.396, −0.385] | 0.941 [0.925, 0.956] | 10.8 [10.6, 10.9] | 15; 7 | 1.36 / 2 | 0.70 |
| obsshare | R5b4 | −0.391 [−0.412, −0.370] | 0.946 [0.920, 0.972] | 11.1 [10.4, 11.8] | 15; 7 | 1.61 / 3 | 0.70 |
| learned | R5b4 | −0.407 [−0.424, −0.390] | 0.920 [0.887, 0.953] | 11.3 [10.9, 11.7] | 15; 7 | 1.62 / 3 | 0.70 |
| obsshare | R5b1 | −0.375 [−0.386, −0.364] | 0.957 [0.900, 1.000] | 10.3 [10.2, 10.5] | 15; 7 | 1.28 / 2 | 0.70 |
| learned | R5b1 | −0.391 [−0.406, −0.377] | 0.934 [0.916, 0.952] | 10.8 [10.4, 11.3] | 15; 7 | 1.28 / 2 | 0.70 |
| REF-C (reference) | joint obs, lag 0 | −0.318 [−0.344, −0.293] | 0.975 [0.908, 1.000] | 8.8 [8.1, 9.5] | n/a | 0 | n/a |

TR-ideal (trained in R1, evaluated zero-shot):

| Method | Eval regime | J | Success | Steps |
|---|---|---|---|---|
| obsshare | R3 | −0.392 [−0.409, −0.375] | 0.937 | 10.8 |
| learned | R3 | −0.402 [−0.430, −0.374] | 0.937 | 11.0 |
| obsshare | R5b4 | −0.408 [−0.414, −0.403] | 0.919 | 11.7 |
| learned | R5b4 | −0.429 [−0.456, −0.402] | 0.884 | 12.1 |
| obsshare | R5b1 | −0.376 [−0.402, −0.349] | 0.955 | 10.4 |
| learned | R5b1 | −0.390 [−0.406, −0.375] | 0.944 | 10.7 |
| obsshare | R0 (link cut) | −0.760 [−0.847, −0.673] | 0.205 | 17.6 |
| learned | R0 (link cut) | −0.748 [−0.844, −0.651] | 0.246 | 17.2 |

- Success intervals are capped at 1.
- With the link cut, the R1-trained comm policies fall far below the no-comm policy (−0.75 vs −0.56). They rely
  on the messages.
- Bits are total serialized bits (Rev. 1). Both comm methods send 15 bits per agent per step (7 payload + 8 header),
  so they are compared at equal bits.

### 3b. D0 sanity (anchor to IC3Net, "avg. steps", 5×5, n = 3)

| | Ours (4M steps) | IC3Net paper |
|---|---|---|
| No communication | 16.3 (nocomm) | IRIC 16.5, IC 16.4 |
| With communication | 9.9 (obsshare), 10.3 (learned, CommNet-style) | CommNet 9.1, IC3Net 8.9 |

- Same ordering and size of gap. Our comm arms are about 1 step slower than CommNet / IC3Net.
- Possible reasons: budget (the paper trains 1000 epochs × 10 updates × 16 processes × ≥ 500 steps, order 10^7–10^8
  env steps; P); vision (paper text says vision 1, the README says vision 0); no hyper-parameter tuning here.
- **D0: passes** (order of the published results), with the caveat that the anchor is the paper's metric, not a
  re-run of their code.

### 3c. D1 (Rev. 1 wording, pre-registered)

ΔV = J^b_R1 − J^b_R0. J^b_R1 = pre-selected family (obsshare, chosen on pilot seed 100). J^b_R0 = nocomm (the only
no-comm family). Decisions use the Welch interval; the bootstrap interval over 3 seeds is shown for completeness
and is too narrow.

| Contrast | J_R1 | J_R0 | ΔV [Welch 95%] | ΔV [bootstrap] | ΔV / (J_R1 − J_rand) [bootstrap] | D1 outcome |
|---|---|---|---|---|---|---|
| **Primary: obsshare (pilot-selected)** | −0.362 | −0.562 | **+0.201 [+0.161, +0.240]** | [+0.183, +0.223] | **0.43** [0.40, 0.46] | **(c) PASS**: CI excludes 0 and ratio ≥ 0.10 |
| Sensitivity: learned | −0.380 | −0.562 | +0.182 [+0.159, +0.205] | [+0.168, +0.196] | 0.41 [0.38, 0.43] | (c) PASS |

Secondary metrics, obsshare R1 vs nocomm R0:
- success +0.31 [+0.20, +0.42];
- steps −6.4 [−7.4, −5.4].

REF-C − obsshare R1 = +0.043 [+0.004, +0.083], about 22% of ΔV. REF-C adds lag 0 and centralised input, so this is
not a link effect.

**D1 outcome: Predator-Prey vision 0 passes D1 (communication dependency detected).** The "insufficient evidence"
branch does not apply: both CIs are far from 0.

### 3d. Retention ρ_r = (J_r − J^b_R0) / ΔV, primary levels

ΔV is the family's own R1 − R0 gap. Bootstrap 95% intervals over seeds. "Loss vs R1" = J_R1 − J_r (Welch 95%).

| Family | Regime | TR-match ρ [boot] | TR-match loss vs R1 | TR-ideal ρ [boot] | TR-ideal loss vs R1 |
|---|---|---|---|---|---|
| **obsshare (primary)** | R3 p 0.3 | **0.89** [0.81, 0.96] | 0.022 [−0.024, 0.067] | 0.85 [0.77, 0.92] | 0.031 [−0.011, 0.072] |
| **obsshare (primary)** | R5 burst 4 | **0.85** [0.78, 0.93] | 0.029 [−0.011, 0.070] | 0.77 [0.70, 0.82] | 0.047 [0.000, 0.093] |
| obsshare | R5 burst 1 (control) | 0.93 [0.84, 1.00] | 0.014 [−0.031, 0.058] | 0.93 [0.84, 1.02] | 0.014 [−0.025, 0.053] |
| learned | R3 p 0.3 | 0.95 [0.90, 1.00] | 0.010 [−0.015, 0.034] | 0.88 [0.81, 0.96] | 0.022 [−0.003, 0.046] |
| learned | R5 burst 4 | 0.85 [0.80, 0.91] | 0.027 [0.006, 0.048] | 0.73 [0.67, 0.80] | 0.049 [0.025, 0.073] |
| learned | R5 burst 1 (control) | 0.94 [0.88, 1.00] | 0.011 [−0.010, 0.032] | 0.95 [0.89, 1.01] | 0.010 [−0.011, 0.031] |

Paired contrasts (Welch 95%, 3 seeds each):
- **Burst cost at equal mean loss** (J_R5b1 − J_R5b4, TR-match):
  - obsshare +0.016 [−0.002, +0.033];
  - learned +0.016 [+0.001, +0.031].
  - About 8% of ΔV.
- **Training in the regime** (TR-match − TR-ideal):
  - R5b4: obsshare +0.017 [−0.002, +0.037]; learned +0.022 [−0.001, +0.044];
  - R3: +0.009 / +0.012, both CIs include 0.
  - This is the standard "message dropout" robustness gain (part of the baseline).

### 3e. D2 / GO reading (pre-registered rules; only part of the inputs exist)

| Rule | Needs | What we have | Reading |
|---|---|---|---|
| D2 | ρ ≥ 0.80 in **every** primary stochastic regime (R2 16 b, R3, R4, R5 b4, R6) **and** REF-L-state − best baseline < 0.10 ΔV | R3 0.89 (0.95 learned), R5 b4 0.85; R2, R4, R6 and REF-L-state **not run** | **Not evaluable.** The tested part of the condition holds: point estimates ≥ 0.80. The R5b4 lower bound is 0.78 |
| D2-narrow | 0.5 ≤ ρ < 0.8 in some primary regime | none among tested (TR-match). TR-ideal R5b4 0.73–0.77 is not the retention measure (best of TR-match / TR-rand) | not triggered on tested regimes |
| GO | ρ < 0.5 in ≥ 2 regimes, or REF-L-state − best baseline ≥ 0.2 ΔV in R5 / R6 | no ρ < 0.5. REF-L-state not run, but bounded (below) | **not met** on tested regimes |
| Negative control (Rev. 1 scope) | link-predictability components must not help under i.i.d. / burst 1 | no ISWM arm yet | not applicable yet; R5b1 is the cleanest regime (ρ 0.93–0.94) |

**Bound on REF-L-state in R5 burst 4.** A link-state oracle cannot beat the ideal link with the same architecture.
So REF-L-state − best baseline ≤ J_R1 − J_R5b4 (TR-match):
- obsshare 0.029 [−0.011, 0.070] = 15% of ΔV;
- learned 0.027 = 15%.

The GO threshold of 0.2 ΔV therefore cannot be reached at the primary burst-4 level on this task. This is an
approximate bound: it ignores learning noise and that the R1 comm curves have not fully flattened.

### 3f. Exploratory: harsher links, zero-shot (post-hoc, not trained in that level)

All 24 finished comm policies were evaluated on 3 untrained levels (`posthoc_eval.py`,
`results/posthoc_stress.json`): R3 p 0.5, R3 p 0.7, R5 burst 16 (mean loss 0.3). These are mismatch numbers, so they
are lower bounds for a policy trained at that level.

| Trained in → evaluated in | obsshare J (ρ) | learned J (ρ) |
|---|---|---|
| R3 → R3 p 0.5 | −0.407 (0.77) | −0.408 (0.85) |
| R3 → R3 p 0.7 | −0.443 (0.59) | −0.450 (0.62) |
| R5b4 → R5 burst 16 | −0.405 (0.79) | −0.418 (0.79) |
| R1 → R5 burst 16 | −0.467 (0.48) | −0.478 (0.46) |
| R1 → R3 p 0.7 | −0.501 (0.30) | −0.487 (0.41) |

- Retention drops to about 0.6 only at 70% loss.
- Under 16-step bursts, retention is about 0.8 for policies trained with bursts and about 0.5 for policies trained
  on the ideal link.
- So headroom exists only at levels well beyond the primary ones, and part of it is the known
  train-on-the-link effect.

## 4. Why retention is high here

- The prey is static, and the only task-critical fact is its cell.
- One delivered packet from a predator that sits on the prey gives the cell for the rest of the episode. The hold
  rule keeps it.
- Loss and bursts only delay that first delivery: mean age at use is 1.3–1.6 steps, p90 2–3.
- Nothing goes stale, so knowing or predicting link availability has little to act on.

## 5. Limitations

- 3 confirmatory seeds; decisions use Welch intervals (df ≈ 2–4), which are wide. Small effects (≤ 0.02 J, the size
  of the burst and loss effects) are not resolved.
- One hyper-parameter set for all methods, not tuned. The comm curves under R1 still rise by about 0.01–0.02 in the
  last quarter of the budget.
- The best family was chosen on a single pilot seed, by a 0.002 margin (a tie). Both families are reported.
- Only TR-match and TR-ideal. TR-rand, R2 (bit cap), R4 (delay), R6 (topology), REF-L-state / REF-L-future,
  classical belief baselines, TarMAC and the IC3Net gate were not run.
- The learned baseline is our CommNet-style reimplementation: per-teammate slots instead of mean aggregation, no
  gate. It is not called CommNet / IC3Net in a claim.
- Receipts are charged and given to the agents as inputs, but no ablation shows whether they are used.
- Evaluation uses the stochastic policy (as in training). The anchor (D0) is the paper's metric, not their code.
- Comm policies evaluated with the link cut (R0) still send and are charged 15 bits; this is only a reliance
  check.

## 6. Recommendation

1. **Predator-Prey vision 0 is communication-dependent.** D1 PASS: ΔV = +0.20 [+0.16, +0.24], 43% of the
   R1-vs-random range; success 0.65 → 0.96. Keep it as the positive control and the D0 anchor for model-free comm
   baselines.
2. **It is a weak testbed for the link mechanism of direction A** at the primary levels:
   - retention 0.85–0.95 at 30% i.i.d. or burst-4 loss;
   - total headroom to the ideal link ≤ about 15% of ΔV, so the pre-registered GO (≥ 0.2 ΔV) is out of reach;
   - the burst-specific cost is about 8% of ΔV.
   - The reason is structural: a static prey, so information never goes stale. Do not build the ISWM pilot on this
     task at these levels.
3. **Yes, screen VMAS Discovery next.** Targets respawn and agents move, so information goes stale and age, loss and
   outages should cost more. Use the same channel, ledger and analysis code. Run the R0 / R1 D1 screen first, with
   the same pilot → confirmatory split.
4. Cheap optional intermediate: Predator-Prey with a **moving prey**. The IC3Net code raises NotImplementedError
   for this, so it would be our variant and labelled as such. It makes the information perishable while keeping
   the task tiny. It would show directly whether perishability, not the task family, is what limits headroom.
5. If Predator-Prey is kept for A, use the harsher levels (p 0.7, burst 16) with TR-match training. Only there
   does zero-shot retention fall to 0.5–0.8.

## 7. Files

- Code (new): `swarmbridge/experiments/swarmwm/a1/`
  - `predprey.py`, `channel.py`, `agents.py`;
  - `run_a10.py`, `launch_a10.py`, `analyse_a10.py`, `posthoc_eval.py`;
  - `test_a1.py`: 19 tests, all pass.
- Results: `runs/swarmwm/a1/`
  - `a10_summary.json`, `a10_table.csv`;
  - `a10_curves.png`, `a10_pilot_curves.png`;
  - `results/*.json` and `*_curve.csv` (per run), `results/posthoc_stress.json`;
  - `logs/` (per-run logs, launcher logs, `no_throttle.log`), `scripts/no_throttle.ps1`.
- Checkpoints: `runs/swarmwm/a1/ckpt/*.pt` (resume state + final weights, about 0.4 MB each, 15 MB total;
  git-ignored).
- Reproduce:
  - `.venv\Scripts\python.exe swarmbridge\experiments\swarmwm\a1\launch_a10.py --matrix screen --steps 4000000 --procs 6`
  - then `analyse_a10.py` and `posthoc_eval.py`.

## 8. Pre-declared follow-up A1-1a: moving prey (written 08/12, before any moving-prey run)

Question: does information staleness open headroom for the link mechanism?

Variant (ours, labelled "PP-moving"; the IC3Net code raises NotImplementedError for moving prey):
- Same as §1a except the prey moves.
- Each step, after the predators move, the prey moves with probability p_move to a uniformly chosen neighbour
  (up / right / down / left, clipped at the border); otherwise it stays.
- p_move ∈ {0.5, 1.0}. Prey moves are pre-drawn from the episode seed (CRN across methods).
- Capture = a predator and the prey share a cell, after the predator move or after the prey move.
- A captured predator is frozen, as in IC3Net (`reached_prey` latch): reward 0 from then on.
- Episode ends when all 3 have captured, or at 20 steps. Reward and observation as in §1a.

Arms and seeds:
- Methods as in A1-0: nocomm (R0); obsshare and learned (R1, R3, R5b4, R5b1, TR-match, plus R1 zero-shot);
  REF-C.
- REF-L-state for obsshare in R5b4: true current GE state of both directions of every teammate link as extra
  inputs.
- Pilot seed 100 picks the best comm family and the budget (4M, or less only if the pilot curves are flat by then).
- Confirmatory seeds 0–2; 500 held-out episodes.

Rules: D1 / D2 / GO exactly as in the protocol (Rev. 1), with the Welch interval for decisions.

Pre-declared expectations (the screen tests them; they are not claims):
- E1: D1 still passes.
- E2: retention under R5b4 is lower than for the static prey (0.85), most at p_move = 1.0.
- E3: the burst cost (J_R5b1 − J_R5b4) and the REF-L-state gap grow with p_move.
- If REF-L-state − best baseline ≥ 0.2 ΔV in R5b4 at either p_move, that is a GO for the link mechanism on this
  variant. If it is < 0.1 ΔV with retention ≥ 0.8, staleness at this scale does not open headroom.
