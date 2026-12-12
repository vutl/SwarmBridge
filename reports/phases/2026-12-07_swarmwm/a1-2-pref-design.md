# A1-2 PRef: perishable private reference with lossy links (design, prior art, step 0)

Date 12/12. Status:
- Prior-art note and the step-0 design were written **before any PRef code or run**.
- Step 0 was approved by the coordinator; steps 1–3 need a separate go-ahead.
- Code: `swarmbridge/experiments/swarmwm/a1/pref.py` (ours, numpy, CPU). Results: `runs/swarmwm/a1/pref/`.

Terminology, aligned with the A-P ISWM line (`iswm-lite-design.md`, `w0/planning2.py`):
- **Receiver-knowledge estimate**: the sender's belief about what the receiver currently holds. This is the core
  object.
- **In-flight belief**: the delivery uncertainty of packets already sent.
- **Information state**: the sender's posterior over the link and the receiver's knowledge.
- **SKIP**: the no-send decision.
- **REF-K**: the exact receiver-knowledge oracle. It is the PRef counterpart of the A-P Q7x arm ("exact receiver
  knowledge at f").

## 1. Prior art (text only)

Read levels:
- **F**: full text read (via ar5iv HTML);
- **A**: abstract or summary only;
- **R**: read earlier in `novelty-reads-r2.md`.

| Work | Level | What it models | Channel | Receiver knowledge / staleness | Planning |
|---|---|---|---|---|---|
| ToM2C, Wang et al., ICLR 2022 | F | A ToM net predicts each other agent's **observation** (from its pose) and its **goal distribution**; a GNN decides whom to message (Gumbel edge cut / retain); the message is the inferred goal distribution for the receiver | Reliable; no loss, delay, receipts or hard budget (a KL-based "communication reduction" lowers volume) | No explicit model of what the receiver already holds, no staleness | ToM is an input feature (A2C); no imagined rollouts |
| I2C, Ding et al., NeurIPS 2020 | F | A prior net maps own observation + agent ID to "communicate with j?". It is trained on a causal-influence label (KL of own action distribution from the joint Q with or without j's action); request–reply of observation encodings | Reliable; at most 3 nearest agents; no loss, receipts or budget | Not modelled (the prior depends on the current observation only) | None |
| ETC-Net, Hu et al. 2021 (arXiv 2010.04978) | A | Learned event trigger under a bandwidth limit (constrained MDP, Lagrange multiplier) | Bandwidth penalty | Sender-local trigger | None |
| Kesper et al., L4DC 2023 | A | Hierarchical RL for event-triggered control; tracks the age of the last received update | Lossy network motivation | Age at the receiver, no estimate of receiver knowledge | None |
| Intention Sharing, Kim et al., ICLR 2021 | A | Imagined trajectories from a learned dynamics + other-agent model are compressed into the message | Reliable | Not modelled | Imagination for **message content**, not for **whether to send** |
| Policy belief learning ("communicate implicitly by actions"), Tian et al. | A | Actions as implicit signals, with a belief model of the observer | No explicit channel | Infers beliefs from actions (the closest idea to PRef source (iii)) | None |
| Roth, Simmons, Veloso 2005 (DEC-COMM) | R | Distribution over teammates' possible knowledge; send iff the predicted team-action value change exceeds the cost | Perfect channel | Exact knowledge tree, one step ahead | Value of information, one step |
| Spaan, Oliehoek, Vlassis 2008 | R | Dec-POMDP planning with stochastic delay | Delay, state-dependent link | Dec-COMM-like tracker for delays > 1 | Exact, tiny models |

What PRef adds, as a combination; no single element is claimed as new:
1. **Stale facts.** Goals switch at random, so a delivered fact expires. A send is worth something only if the
   receiver holds an old version.
2. **Lossy, bursty links with receipts.** GE links in both directions. Receipts are themselves lossy and delayed,
   so a missing receipt is ambiguous: was the fact lost, or only the receipt?
3. **A binding send budget.** "Send always" is not available, so the receiver-knowledge estimate decides where the
   budget goes.
4. **Inferring the receiver's knowledge from its behaviour.** The sender sees the receiver move and can tell which
   version it is acting on. This is a third, loss-free but sometimes ambiguous evidence stream, next to the link
   prior and the receipts.
5. Later steps: a **learned** teammate model (step 1) and **imagined rollouts over send decisions** (step 2), as in
   ISWM planner v2.

Closest risks:
- Roth 2005 and Spaan 2008 cover exact knowledge-aware sending on perfect or delayed channels.
- ToM2C covers learned inference of others' goals for whom-to-talk-to.
- An exact Bayesian filter that uses behaviour (our diagnostic arm RF+B) is standard HMM filtering. Any claim
  must rest on the learned and imagination steps under lossy receipts and a binding budget, not on step 0.

## 2. Step 0: pre-declared design (scripted agents, no learning)

### 2a. Environment (PRef, ours)

- Grid 7×7, N = 3 agents, T = 40 steps. Agents may share cells (no collisions in step 0).
- Each agent i has a goal cell g_i. Only its **sender** s(i) = (i + 1) mod 3 observes g_i. So every agent is the
  receiver of one fact and the sender of one fact. In step 0 the three sender–receiver pairs are independent.
- At t = 0, positions and goals are uniform and every receiver knows its initial goal (version 0).
- At each step t ≥ 1, g_i switches with hazard h to a uniform cell ≠ current; the version increases by 1. Switches
  are pre-drawn from the episode seed (common random numbers across rules).
- All positions are visible to all agents at lag 0. Goals are not.
- Team reward per step = mean over agents of 1[agent on its *current* goal after its move]. J = mean over the 40
  steps (range 0–1).

### 2b. Scripted receiver

- It holds the newest version delivered to it, v_i, and moves greedily toward goal[v_i]: along x if
  |dx| ≥ |dy| and dx ≠ 0, else along y, else stay.
- Deterministic, identical in all arms.

### 2c. Channel (A1 code: `channel.draw_trace`)

- Forward link s→i carries fact packets: current version + goal cell, 6 bits payload + 8 bits header. Lag 1: a
  packet sent at t is used by the receiver from t + 1 if `ok[t, s, i]`.
- Receipts: every step the receiver sends an ACK of its held version over the reverse link i→s (`ok[t, i, s]`,
  independent GE state). The sender has it at t + 1 if delivered. ACKs are not budget-limited (header bits).
- Regimes:
  - R5b4: GE, mean loss 0.3, burst 4, e_G 0.01, e_B 1;
  - R3: i.i.d. loss 0.3.
- **Send budget K** fact packets per sender per episode.

### 2d. Arms

Causal (the sender sees: goal history, own sends, arrived ACKs, all positions):
- **nocomm**: never send.
- **PER(P)**: send the current version every P steps (t mod P = 0, t ≥ 1).
- **EoC**: send at each switch (event-on-change).
- **EoC-R(τ)**: EoC, then resend the current version if no ACK of it has arrived τ steps after the last send.
- **RF(θ)**, receipt filter: exact forward filter over (forward GE state, reverse GE state, receiver's held
  version v), using known GE parameters, the own sends (in-flight belief) and the ACKs.
  - Score = P(v < current version) × P(forward delivery).
  - SKIP unless score ≥ θ.

Diagnostic, causal but using the exact scripted-receiver model:
- **RF+B(θ)**: RF plus the likelihood of the receiver's observed move under each candidate v (behaviour
  evidence).

Privileged references:
- **REF-K(θ)**: the RF filter conditioned on the true held version v at every decision (exact receiver knowledge;
  the link-state belief is still causal).
- **REF-KL(θ)**: as REF-K, and also the true forward GE state.
- **REF-U**: send every step, no budget (lossy).
- **REF-C**: every receiver always knows its current goal (perfect, lag 0).

All arms are capped at K sends, except REF-U and REF-C.

Parameter grids, tuned per rule and operating point on pilot blocks only:
- P ∈ {1, 2, 3, 4, 5, 6, 8, 10, 13, 20};
- τ ∈ {1, 2, 3, 4, 5, 6, 8, 10};
- θ ∈ {0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9}.

### 2e. Operating points, blocks, statistics, gate

- Grid:
  - h ∈ {0.03, 0.06, 0.10};
  - K ∈ {1, 2, 3, 4, 6};
  - regime ∈ {R5b4, R3}.
  - 30 points.
- Pilot blocks: 2 × 2,000 episodes, seeds 1,000,000 + 10,000 b + e. Confirmatory blocks: 5 × 2,000 episodes,
  seeds 2,000,000 + 10,000 b + e. Pilot blocks are never reused for confirmation.
- On the pilot blocks:
  - (1) tune each arm's parameter at each point;
  - (2) choose the best causal rule, i.e. the max J among PER, EoC, EoC-R, RF (RF+B excluded);
  - (3) choose the **operating point** = argmax of (J_REF-K − J_best causal) / (J_REF-C − J_nocomm).
- On the confirmatory blocks, at that point:
  - ΔV = J_REF-C − J_nocomm;
  - gap = J_REF-K − J_best causal (paired per episode; common seeds);
  - 95% t interval over the 5 block means (df 4).
- **Gate G0 (PASS)**: gap ≥ 0.2 ΔV **and** the 95% interval of the gap excludes 0.
  - Otherwise: "no knowledge headroom at step-0 scale". The task is not used for steps 1–2 in this form.
- Reported but not part of the gate:
  - the whole confirmatory grid (tuned parameters frozen from pilot);
  - RF+B − best causal: how much of the gap behaviour evidence closes when the receiver model is exact;
  - REF-KL − REF-K: the link-state part;
  - sends used, stale fraction (steps on which a receiver holds an old version).
- If G0 passes, step 1 is proposed with this order of reference points: RF (receipts only) < learned model ≤ RF+B
  (exact behaviour model) ≤ REF-K. If RF+B ≈ REF-K, the target for a learned teammate model is well defined.

### 2f. Expectations (tested, not claimed)

- Headroom is largest at a tight budget (K ≈ expected switches + 1) under burst loss. With unlimited sends, REF-U
  makes knowledge irrelevant.
- RF+B closes most of the REF-K gap, because the greedy receiver's move usually reveals its target. RF closes less,
  because receipts are lost 30% of the time.

## 3. Step-0 results (run 12/12 after the design above; 938 s wall, 4 CPU processes, launched hidden)

Files:
- `runs/swarmwm/a1/pref/step0.json`: pilot tuning, the selected point, the gate, and the confirmatory grid.
- `runs/swarmwm/a1/pref/step0.log`.

Code: `pref.py`, `pref_step0.py`, `test_pref.py`. The 7 tests pass, including filter calibration: predicted vs
observed stale frequency within 0.01 in every bin with > 2,000 decisions, for RF and RF+B.

### 3a. Gate G0 (pre-declared)

- Operating point chosen on the pilot blocks: **h 0.06, K 6, R3** (pilot ratio 0.033, the largest of the 30
  points).
- Tuned parameters (pilot): PER P 5, EoC-R τ 2, RF θ 0.7, RF+B θ 0.3, REF-K θ 0.02.

Confirmatory, 5 × 2,000 episodes:

| Quantity | Value [95% t interval over 5 blocks] |
|---|---|
| ΔV = J_REF-C − J_nocomm | 0.437 [0.432, 0.441] (0.746 − 0.309) |
| Best causal rule (pilot-selected) | RF (receipt filter), J 0.660 |
| J_REF-K | 0.675 |
| **gap = J_REF-K − J_RF** | **+0.0150 [+0.0140, +0.0159]** = **0.034 ΔV** |
| RF+B − RF | +0.0038 [+0.0031, +0.0044] (25% of the gap) |
| Sends used of K = 6: RF / RF+B / REF-K / EoC-R / EoC | 2.96 / 2.99 / 3.04 / 3.41 / 2.33 |
| Stale fraction: nocomm / EoC / EoC-R / RF / RF+B / REF-K / REF-U | 0.62 / 0.23 / 0.12 / 0.117 / 0.113 / 0.099 / 0.081 |

**G0: FAIL.** The gap excludes 0 but is 3.4% of ΔV; the gate needs ≥ 20%. By the pre-declared rule: no knowledge
headroom at step-0 scale, and the task is not used for steps 1–2 in this form.

### 3b. Whole grid (confirmatory blocks, parameters frozen from pilot; descriptive)

- **Knowledge gap J_REF-K − best causal:**
  - 0.000–0.015 J (0–3.4% of ΔV) at all 30 points;
  - < 1% of ΔV at every point under burst loss (R5b4);
  - largest at the loosest budget (K 6) under i.i.d. loss.
  - At K 1 it is about 0 (−0.001 … +0.001): the single send goes out at the first switch whatever the rule.
- **The receipt filter is nearly as good as exact knowledge.** RF is the best causal rule at 23 of 30 points,
  EoC-R at 3 and EoC at 4 (the K 1 points, where all non-periodic rules tie). EoC-R and RF are within 0.007 J
  everywhere.
  - With an ACK every step and 30% loss, the receiver-knowledge estimate becomes sharp within one or two steps.
  - Right after a switch, staleness is certain for every rule.
- **Behaviour evidence (RF+B − best causal):**
  - −0.0001 … +0.0038 J;
  - between about 0% and 100% of an already small gap. The largest shares are at K 6 under burst loss (92–97%), where
    receipts are also lost in bursts.
- **The budget binds at small K.** At h 0.06, R5b4: REF-U 0.665 vs REF-K 0.540 (K 2) and 0.593 (K 3). At K 6
  under R5b4, REF-K comes close to REF-U (0.645 vs 0.665).
- **Link-state oracle (REF-KL − REF-K, privileged, diagnostic):**
  - +0.009 … +0.063 J under R5b4, up to 16% of ΔV (h 0.03, K 1); 0 under R3 by construction.
  - Knowing whether the forward link is in a Bad burst right now is worth far more to a budget-limited sender than
    knowing the receiver's state.
  - This is the opposite of A1-1a, where REF-L-state added ~0 to a learned policy without a budget. The reason:
    here every send wasted into a burst costs budget.
- Expectations (§2f):
  - "headroom largest at a tight budget under burst loss": **not supported**. The knowledge gap is largest at
    K 6 under i.i.d. loss, and < 1% of ΔV under bursts.
  - "RF+B closes most of the gap": only at some points (about 0–100% of a gap that is itself ≤ 3.4% of ΔV;
    25% at the gate point).

### 3c. Reading

- In this form, PRef does not need a better receiver-knowledge estimate. A causal receipt filter, the
  hand-built counterpart of the A-P in-flight belief, already gets within 0.015 J of the exact-knowledge oracle.
  So steps 1–2 (a learned teammate model, imagination over send decisions) have nothing to recover here.
- REF-K is a threshold rule with exact knowledge, not an optimal policy. As in the A-P line, privileged
  references are diagnostics, not certified upper bounds. A planner that allocates the budget over the episode
  could use exact knowledge better than a threshold. The gate measures what knowledge adds to the same decision
  rule.
- Where value remains, it is in **predicting the forward link state** (REF-KL), not in the receiver's knowledge.
- Design choices that make the knowledge estimate easy, recorded for any redesign (each needs a new
  pre-declaration and approval):
  - ACKs every step and free;
  - a deterministic, fully known receiver;
  - one fact per link;
  - no competition between facts for the budget.
  - Candidate variants:
    - (a) receipts only piggybacked on the receiver's own budgeted sends, as in A1;
    - (b) several facts per sender competing for one budget, so knowledge decides *which* fact to send;
    - (c) a stochastic or learned receiver, where behaviour is informative but not decisive.
