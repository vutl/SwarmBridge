# A1-2 PRef: perishable private reference with lossy links (design, prior art, step 0)

Date 12/12. Status:
- Prior-art note and the step-0 design were written **before any PRef code or run**.
- Step 0 was approved by the coordinator; steps 1–3 need a separate go-ahead.
- Code: `swarmbridge/experiments/swarmwm/a1/pref.py` (ours, numpy, CPU). Results: `runs/swarmwm/a1/pref/`.
- 13/12: step 0d (§8, finite-budget planning with asymmetric hazards) pre-declared before any non-smoke run; §9
  (on-demand link sensing) is a design only.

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

## 4. Step 0b: pre-declared redesign (sparse receipts + competing facts; written 12/12 before any 0b code or run)

Approved by the coordinator as a redesign of step 0, not a pivot. Steps 1–2 still need a go-ahead.
Code: `pref2.py`, `pref_step0b.py`, `test_pref2.py`. Results: `runs/swarmwm/a1/pref/step0b.json`.

### 4a. What changes against step 0

- **(b) Competing facts.** Each agent's goal is a cell (x, y). The two components switch **independently**, each
  with hazard h; a switch draws a uniform different value in 0–6.
  - x_i is observed only by agent i + 1. y_i is observed only by agent i − 1 (mod 3).
  - So every agent is the sole sender of 2 facts, x_{a−1} to a − 1 and y_{a+1} to a + 1, and the sole receiver of
    2 facts.
  - **One budget K per sender** (both facts together) and **at most one packet per step**. Each step the sender
    chooses SKIP, fact 0 or fact 1.
- **(a) Sparse, delayed receipts.** There are no separate ACKs.
  - Every packet carries one fact plus a piggybacked receipt for its receiver: the sender's own held version of the
    component that this receiver sends to it. Packet a → a − 1 carries a's held y-version; a → a + 1 carries a's
    held x-version.
  - So a sender learns about one of its facts only when that receiver spends its own budget on a packet back to it,
    and the packet survives the link.
  - Header (A1 accounting): version 4 bits + receipt 4 bits + sender ID 2 bits; payload 3 bits. Not
    budget-relevant.
- **(c) Optional receiver noise ε ∈ {0, 0.2}.** With probability ε the receiver takes a uniform random action out
  of the 5, clipped at the walls. Otherwise it moves greedily toward (held x, held y).
- Unchanged:
  - grid 7×7, N 3, T 40;
  - lag 1; A1 GE / i.i.d. traces (`ok[t, sender, receiver]`);
  - initial values known at t = 0;
  - reward = mean over agents of 1[on the current (x, y) after the move]; J = mean over 40 steps;
  - common random numbers: switches, noise, and traces are pre-drawn per episode.

### 4b. Sender information state (per fact)

- Exact forward filter over (forward GE state F, receiver's held version v), one step behind as in step 0:
  - condition on the receipt that arrived (content = v one step earlier);
  - then on the receiver's observed move (RF+B only);
  - then on the own send of the previous step (in-flight belief, delivered w.p. 1 − e(F));
  - then the GE transition.
- **Approximation, declared:** a missing receipt is treated as uninformative (missing at random). The sender cannot
  tell "receiver did not send" from "lost", and the receiver's send policy is not modelled.
- Behaviour likelihood (RF+B): the move under each candidate value of this component, mixed with the ε random
  action. The other component is unknown to this sender.
  - **Refinement before any 0b result (12/12, after a unit test).** The first version marginalised the other
    component as uniform at every step, which double-counts evidence over time. The calibration test failed:
    predicted 0.42 vs observed 0.49 at ε 0.2.
  - RF+B now also tracks the receiver's believed other component w (7 values; sender's model: switches with
    hazard h to a uniform different value). Calibration error is now ≤ 0.008 in every bin at ε 0 and 0.2. RF:
    ≤ 0.017 in bins with > 500 decisions.
  - Also fixed before any run: EoC treated the known version-0 facts as unsent at t = 0. It changed sends, not J.
- The receipt also updates the link-state belief: a jump in v reveals a delivered packet.

### 4c. Arms (per sender; the chosen fact is the eligible one with the highest priority)

Causal:
- **nocomm**.
- **PER(P)**: every P steps, send the fact with the older last send.
- **EoC**: send a fact whose current version has not been sent yet (k = 0 first).
- **EoC-R(τ)**: eligible if the receipted version < current and (current not sent, or τ steps since its last send);
  oldest last send first.
- **RF(θ)**: score = P(v < current) · P(delivery); send the max-score fact if its score ≥ θ.
- **RFL(θs, θL), GE link-state filter rule**: eligible if P(stale) ≥ θs **and** P(delivery) ≥ θL; max score first.
  - It is the same causal filter as RF, but with a separate link gate. Where RF multiplies the two
    probabilities, RFL can defer a send during a believed Bad burst without lowering its staleness bar.
  - This is the "causal GE link-state filter" arm, reported next to REF-KL.

Diagnostic (causal, exact receiver model): **RF+B(θ)**.

Privileged:
- **REF-K(θ)**: the filter conditioned on the true v of each fact;
- **REF-KL(θ)**: also on the true current forward GE state;
- **REF-U**: no budget, one packet per step, facts alternating;
- **REF-C**: receivers always know both current components.

Grids (pilot-tuned per point):
- P {1, 2, 3, 4, 5, 6, 8, 10, 13, 20};
- τ {1, 2, 3, 4, 6, 8, 10, 15};
- θ {0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9};
- RFL: θs {0.1, 0.3, 0.5, 0.7, 0.9} × θL {0.2, 0.5, 0.8}.

### 4d. Points, blocks, gates

- Grid:
  - h ∈ {0.03, 0.06, 0.10} per component;
  - K ∈ {2, 4, 6, 10} per sender;
  - regime ∈ {R5b4, R3};
  - ε ∈ {0, 0.2}.
  - 48 points.
- Blocks:
  - pilot: 2 × 2,000 episodes, seeds 3,000,000 + 10,000 b + e;
  - confirmatory: 5 × 2,000 episodes, seeds 4,000,000 + 10,000 b + e.
  - These are new seeds, disjoint from step 0.
- Best causal set C = {PER, EoC, EoC-R, RF, RFL}; RF+B is excluded. The best member is chosen on the pilot.
- **G0 (receiver knowledge)**:
  - operating point = argmax over the grid of (J_REF-K − J_best C) / ΔV on the pilot, with ΔV = J_REF-C − J_nocomm;
  - on the confirmatory blocks, PASS iff gap ≥ 0.2 ΔV and the 95% t interval over the 5 block means of the paired
    per-episode gap excludes 0.
- **G0-L (link knowledge)**:
  - operating point = argmax of (J_REF-KL − J_best C) / ΔV on the pilot, chosen separately;
  - same PASS rule.
  - Also reported: REF-KL − REF-K (link part beyond knowledge) and RFL − RF (what the causal link gate recovers).
- Descriptive: the whole confirmatory grid with frozen parameters, RF+B − best C, sends, stale fraction, receipts
  received per fact.

### 4e. Expectations (tested, not claimed)

- Sparse receipts make the receiver-knowledge estimate much less sharp than in step 0. Expect the REF-K gap to grow
  most at small K, where receipts are rarest.
- Behaviour evidence (RF+B) closes part of the gap at ε 0 and less at ε 0.2.
- The causal link gate (RFL) recovers only a small part of REF-KL − REF-K. The current GE state is hard to see
  from sparse receipts.

## 5. Step-0b results (run 12/12 after §4; 4,581 s wall, 5 CPU processes, launched hidden)

Files:
- `runs/swarmwm/a1/pref/step0b.json`: both gates, the 48-point confirmatory grid, frozen parameters.
- `runs/swarmwm/a1/pref/step0b.log`.

Code: `pref2.py`, `pref_step0b.py`, `test_pref2.py` (6 tests pass).

### 5a. Gates (pre-declared; confirmatory 5 × 2,000 episodes; 95% t interval over block means of paired gaps)

| | G0 (receiver knowledge) | G0-L (link knowledge) |
|---|---|---|
| Point (pilot argmax) | h 0.06, K 6, R3, ε 0.2 | h 0.03, K 4, R5b4, ε 0 |
| Pilot ratio | 0.130 | 0.195 |
| ΔV = REF-C − nocomm | 0.432 (0.567 − 0.135) | 0.499 (0.822 − 0.323) |
| Best causal (pilot) | RF (θ 0.3), J 0.362 | EoC-R (τ 10), J 0.623 |
| Reference | REF-K 0.419 | REF-KL 0.720 |
| **Gap** | **+0.0566 [+0.0543, +0.0589] = 0.131 ΔV** | **+0.0971 [+0.0951, +0.0990] = 0.194 ΔV** |
| Verdict | **FAIL** (< 0.2 ΔV) | **FAIL** (< 0.2 ΔV; interval 0.190–0.198 ΔV) |
| RF+B − best causal | +0.0413 [+0.0398, +0.0428] (73% of the G0 gap) | +0.0354 (RF+B = REF-K = 0.658) |
| REF-KL − REF-K | 0 (i.i.d.) | +0.0614 [+0.0592, +0.0637] |
| RFL − RF (causal link gate) | 0.000 | 0.000 |
| Receipts per fact per episode (RF / REF-K / REF-U) | 1.59 / 1.74 / 14.0 | 0.80 / 0.86 / 14.0 |
| Sends used (RF / EoC-R / REF-K) | 4.5 / 5.4 / 5.0 of 6 | 2.3 / 3.0 / 2.6 of 4 |

By the pre-declared rules both gates fail. G0-L misses by 0.006 ΔV. The rule is not re-read: no further point,
budget or threshold is tried after seeing the result.

### 5b. Whole confirmatory grid (48 points, parameters frozen; descriptive)

- **Sparse receipts open receiver-knowledge headroom, but below the gate.**
  - REF-K − best causal reaches up to 0.135 ΔV (h 0.10, K 10, R3), against at most 0.034 in step 0 with per-step
    ACKs.
  - It is small at K 2 (0.002–0.044 ΔV), where the budget only allows sending at switches.
  - It is largest at K 6–10 under i.i.d. loss.
- **Behaviour evidence recovers most of it.** RF+B − best causal = 44–99% of the REF-K gap at points with a gap
  > 0.01 J. Mean share: 84% at ε 0, 74% at ε 0.2.
  - An exact model of how the receiver moves, plus a belief over its other component, comes close to exact
    knowledge of its held version.
- **Link-state knowledge is the larger remaining value.**
  - REF-KL − REF-K under R5b4: +0.009 … +0.091 J (up to 0.16 ΔV at h 0.06, K 4).
  - REF-KL − best causal reaches up to 0.194 ΔV.
  - At the G0-L point REF-KL beats even REF-U (0.720 vs 0.701, unlimited sends), because it avoids sending into
    bursts.
- **The causal GE link-state filter recovers none of it.** RFL − RF ranges from −0.014 to +0.003 J. With about one
  receipt per fact per episode, the current GE state is not observable to the sender.
- Best causal rule: RF at 32 points, EoC-R at 12, RFL at 4. The four RFL picks come from the pilot; on the
  confirmatory blocks they are within 0.0001 J of RF. EoC-R beats RF at 12 of the 18 R5b4 points with K ≥ 4,
  by up to 0.028 J (h 0.03, K 6). RF treats a missing receipt as uninformative (the declared approximation) and
  spends less of its budget.
- ε 0.2 lowers every J (ΔV 0.39–0.43 vs 0.50–0.57). It changes the knowledge gap fraction little (e.g. 0.131 vs
  0.131 at h 0.06, K 6, R3), and lowers the behaviour share as expected.

Expectations (§4e):
- "REF-K gap grows most at small K": **not supported**. It is smallest at K 2 and largest at K 6–10.
- "RF+B closes part of the gap, less at ε 0.2": **supported** (84% vs 74% mean share).
- "RFL recovers only a small part of REF-KL − REF-K": **supported**. It recovers about none.

### 5c. Reading

- Making receipts sparse and facts compete moves the receiver-knowledge headroom from 3.4% to 13% of ΔV (up to
  13.5% in the grid). That is still below the pre-declared 20%. Most of this headroom (74–84%) is already
  recovered by an exact Bayesian filter that reads the receiver's movement. A learned teammate model (step 1)
  could at best approach RF+B. On these numbers its value over RF would be about 0.03–0.06 J (7–11% of ΔV).
- The link-state reference is the closest to the gate (19.4% of ΔV), but its value comes from knowing the
  *current* Bad/Good state of a bursty link. With sparse receipts no causal filter we built sees that state
  (RFL ≈ RF). A causal route to this value would need a direct link observation, for example per-slot channel
  sensing or a pilot/beacon, not a better model of the teammate.
- REF-K and REF-KL are threshold rules with privileged inputs, not optimal policies. They are diagnostics, as in
  the A-P line.
- By the rules: neither gate passes, so steps 1–2 are not justified on PRef in this form. Whether a near-miss on
  G0-L (0.194) warrants a new pre-registered variant with link sensing is a decision for the coordinator; this
  report does not make it.

## 6. Step 0c (pre-declared 12/12, before any 0c code or run)

Approved by the external reviewer and the user as a set of audits and mechanism studies.

What stays fixed:
- Step 0 / 0b results and both gate FAILs stand.
- No new 0b points and no lowered thresholds.
- Steps 1–2 (learning) stay closed.

Code: `pref3.py` (simulator with joint score, link-state window, observation settings), `pref_step0c.py`
(parts 1–3), `pref_mini.py` (part 4), `test_pref3.py`. Results: `runs/swarmwm/a1/pref/step0c_*.json`.

Shared conventions for parts 1–3:
- Same environment, channel, arms and statistics as 0b (§4).
- Thresholds are picked on pilot blocks; arms are evaluated on fresh confirmatory blocks.
- Paired per-episode differences; 95% t interval over the 5 confirmatory block means (df 4).

Fresh seed ranges (never used before):

| | pilot | confirmatory |
|---|---|---|
| Parts 1–2 | 5,000,000 + 10,000 b + e, b < 2 | 6,000,000 + 10,000 b + e, b < 5 |
| Part 3 | 7,000,000 + 10,000 b + e, b < 2 | 8,000,000 + 10,000 b + e, b < 5 |

e < 2,000 throughout. L1 observation noise uses its own stream, rng [seed, 23], so random numbers are common
across arms.

### 6a. Part 1: score audit (joint score)

The finding behind this part is the coordinator's code check on `pref2.py` lines 181–184:
- RF, RFL and RF+B keep a joint belief b(F, v, w), but they score with a product of marginals,
  P(stale) × P(delivery).
- The decision-relevant quantity is S_joint = Σ_{F,v} b(F, v) 1[v < c] (1 − e_F).
- Product and joint are equal only when the belief is degenerate in v (REF-K) or in F (REF-KL).
- RF and RFL share one filter, so "RFL ≈ RF" in 0b only tested the extra threshold gate. It did not test whether
  the posterior carries link information.

Design:
- New arms RF-J and RFB-J: same filters as RF and RF+B, score = S_joint.
- Same threshold grid as RF: {0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9}.
- Grid: the whole 0b grid, 48 points. Arms RF, RF-J, RFB, RFB-J, each tuned on the part-1 pilot.
- Report RF-J − RF and RFB-J − RFB with CIs at every point.
- Descriptive; there is no gate.

### 6b. Part 2: posterior link diagnostics (no policy change)

Source: the confirmatory runs of RF and RFB (each at its pilot threshold), all 48 points. At every decision slot
of every channel, log:
- the filter's P(F_t = Bad) for the forward link;
- the true F_t;
- the filter's predicted delivery probability p_del and the true delivery outcome ok_t;
- the time since the last receipt arrived on that channel. Bins: 0–1, 2–3, 4–7, 8–15, ≥ 16 steps, none yet.

Report:
- **R5b4, P(F_t = Bad) vs F_t.** Brier score, AUC and a 10-bin calibration table, against the stationary prior
  π_B = 0.293 (Brier of the prior; AUC 0.5). Also per time-since-receipt bin.
- **R5b4 and R3, p_del vs ok_t.** Same metrics. Under R3 there is no hidden link state: F ≡ Good in
  `draw_trace`, and every slot is lost i.i.d. with p 0.3. So no predictor can beat the prior there; R3 is the null
  check.

### 6c. Part 3: direct link-observation mechanism study

**Which link is observed, and reciprocity.** `channel.draw_trace` draws one GE chain per ordered pair
(sender, receiver), from independent uniforms `u_tr[s, j, i]`. The forward link a → r and the reverse link
r → a are therefore independent chains.
- Reciprocity does not hold.
- A beacon from r measured at a (the reverse link) carries no information about the forward state F.
- Every observation below is of the **forward** link a → r. Physically it needs r to measure a's transmission or
  pilot and report back.
- Simplification, declared: the report's own delivery is modelled abstractly, through the noise q, the period M
  or the delay d. It is not sent through the lossy reverse link.

Timing:
- The sender decides at slot t; delivery at slot t depends on F_t.
- The freshest causal observation is F_{t−1}: measured in slot t − 1, available at decision t.
- Observing F_t itself is privileged.

Settings (per channel):

| Setting | Observation at decision t | Grid |
|---|---|---|
| L0 | none | — |
| L1 | noisy F_{t−1} (flipped w.p. q), every slot t ≥ 1 | q ∈ {0.1, 0.2, 0.3} |
| L2 | exact F_{t−1}, only at slots t ≡ 0 mod M | M ∈ {2, 4, 8} |
| L3 | exact F_{t−d}, every slot t ≥ d | d ∈ {1, 2, 4} (d = 1 is the fresh exact report) |
| L4 | exact current F_t | privileged diagnostic only |

The filter conditions on the observation exactly:
- It carries a window of the last d link states, (F_{t−d}, …, F_t), joint with (v, w).
- The observation multiplies in its likelihood, 1 − q if it matches and q otherwise (q = 0 for L2–L3).
- The window is then shifted by the GE transition.

Unit tests check that L0–L3 decisions at slot t do not change when the trace from slot t onward is perturbed. L4
is checked to use only F_t, nothing later. Under R3 the settings are vacuous (F ≡ Good); a unit test checks
that, so R3 is not run in part 3.

**Cost model (pre-declared).**
- **Zero-cost variant**, labelled as such everywhere: reports are free.
- **Charged variant:** each report costs κ = 1/16 of a send from the sender's budget K. Rationale: a 1-bit state
  report against a ≈ 16-bit fact packet (8-bit header + 3-bit value + receipt bits, rounded up).
  - The schedule is fixed, so the cost is paid up front: effective budget = K − κ × n_reports, with
    n_reports = 2 channels × (number of report slots).
  - That is 78/16 ≈ 4.9 sends for L1 and L3 (d 1), 2 × ⌊39/M⌋/16 for L2, and 2(40 − d)/16 for L3.
  - A send needs at least 1 budget unit left. Where the effective budget is < 1, J = nocomm by construction; this
    is reported as such.
  - Charged runs: RF-J and RFB-J under every L1–L3 setting.
- **Break-even report cost** for every zero-cost setting: κ* = (zero-cost gain) / (n_reports × m). Here m is the
  marginal value of one send of the best L0 causal arm, taken from adjacent K at the same h:
  m = (J(K + 2) − J(K)) / 2 for K 2 and 4, and (J(6) − J(4)) / 2 at K 6.

Points (pre-declared subset):
- R5b4, ε 0, h ∈ {0.03, 0.06, 0.10} × K ∈ {2, 4, 6}: 9 points.
- Excluded: K 10 (smallest link part in 0b), ε 0.2 (in 0b it barely changed the link fraction) and R3
  (vacuous).

Arms:
- RF, RF-J, RFB, RFB-J under each of the 11 settings (L0 + 10).
- EoC-R, REF-K, REF-KL, REF-C, nocomm.
- RFB(-J) with observation is the strong causal baseline.

Sets:
- **Best L0 causal** = pilot argmax over {EoC-R, RF, RF-J, RFB, RFB-J} at L0. RF+B is now counted as causal; it
  uses the true receiver model.
- **Best with observation s** = pilot argmax over {RF, RF-J, RFB, RFB-J} under setting s.

Decomposition at every point, with CIs; the combined gap is never attributed to link knowledge alone:
- Knowledge part = REF-K − best L0 causal.
- Link part = REF-KL − REF-K.
- Observation gain(s) = best with s − best L0 causal (zero-cost and charged).
- Recovery(s) = observation gain(s) / link part.
- Also reported: REF-KL − (best with L4), the knowledge part that remains when the current link state is known.

**"Practically useful" (pre-declared).** An observation setting is useful at a point if its gain over the best L0
causal arm is at least **0.025 J** (≈ 5% of ΔV in this grid), with the 95% CI excluding 0, at matched send
budget.
- This is judged separately for zero-cost and for charged (κ = 1/16).
- No 20%-of-ΔV gate is re-tested or rescued here.

### 6d. Part 4: finite-budget planning diagnostic (PRef-mini, exact)

This part is separate from the knowledge-headroom question.

PRef-mini, with reductions from PRef declared:
- **One sender, one receiver, 2 facts** (two goal components) over **one GE forward link** (PRef uses one link
  per fact).
- Fact k switches with hazard h_k: h_1 = h, h_2 = 2h. The facts are made asymmetric so that allocation matters.
- **Movement is dropped.** Reward per step = number of facts the receiver holds fresh (held version = current),
  measured at the start of steps 1…T. A send at t takes effect from t + 1.
  - With this reward the held version reduces exactly to a stale bit per fact. "Small V" is therefore V = 2
    (fresh/stale).
- Receipts arrive at each step with probability ρ = 0.25, independent of the state, so missing-at-random is exact
  here. A receipt carries both stale bits as of the start of the previous step (same lag as PRef).
- T = 10. Initially fresh; link at its stationary distribution.
- The sender observes switches, its own sends and receipts. Hidden: F and the delivery outcomes.

Grid: h ∈ {0.1, 0.25} × K ∈ {1, 2, 3} × {GE (mean loss 0.3, burst 4, e_G 0.01, e_B 1), i.i.d. 0.3}, 12 cells.

Policies, all on the same exact belief b(F, s_1, s_2) and the same budget:
- **THR-P / THR-J.** Send the argmax-score fact if its score ≥ θ, with score = product / joint.
  θ ∈ {0.01, 0.02, 0.05, 0.1, …, 0.9}, tuned by exact value.
- **MYO.** One-step expected utility with the joint score: send the fact with the largest expected gain in the next
  reward, S_joint,k (1 − h_k), whenever it is > 0.
- **LA(H).** H-step expectimax with leaf value 0. H ∈ {2, 3}.
- **ROLL(H).** H-step expectimax with leaf value = exact value of the tuned THR-J from the leaf. H ∈ {1, 2, 3}.
- **OPT.** Exact DP over the reachable belief set, memoised on (t, budget left, belief).
- **Privileged diagnostics** (not bounds on the causal problem): OPT-K (stale bits observed each step) and OPT-KL
  (stale bits and F_t observed).

Values are exact expectations; there is no sampling. Each policy's value is computed by the same recursion. The
only upper bound claimed is OPT within PRef-mini under its information state.

Reported per cell:
- Values normalised per fact-step.
- Gaps THR-J → OPT, THR-P → OPT, MYO → OPT and ROLL/LA(H) → OPT, also as a fraction of (OPT − no-send).

Ablations, if tractable:
- OPT-noHaz: re-plans each step with h = 0 for future switches; true belief.
- OPT-iidLink: re-plans with i.i.d. future link transitions at the same mean loss.
- Both are evaluated under the true model. They show how much of OPT's value comes from anticipating switches and
  bursts.

Exact DP must stay tractable. If it does not, T is reduced, and that is reported.

### 6d′. Changes made after unit tests, before any 0c run (12/12)

- **Ties.** Scores are rounded to 1e-12 before comparison, so an exact tie between a sender's two facts goes to
  fact 0. pref2 broke such ties by floating-point noise; these ties are common (symmetric beliefs).
  - The change alters 2–6% of episodes, with mean J within 0.0005.
  - With rounding switched off, pref3 reproduces pref2 exactly (test). All 0c arms use rounding.
- **L1 noise index.** The flip for the report about F_{t−1} uses the noise draw of slot t − 1, the slot that was
  measured. The first version used slot t, so the causality test (which perturbs the noise stream too) failed.
- **Window shift.** Re-implemented as a sum plus broadcast instead of a dense matrix product. Results are
  identical; it is faster.

### 6e. Expectations (tested, not claimed)

- Joint scoring changes J by little where the filter's v and F are nearly independent, which is most slots. It
  could matter after a recent send, when "stale" and "Bad" are correlated.
- Under R5b4 the posterior's P(Bad) is close to the prior, except shortly after an informative receipt.
- Fresh exact reports (L3 d 1) recover a large part of the link part at zero cost. Delay d ≥ 4 (one mean burst)
  and κ = 1/16 at small K recover little.
- PRef-mini: THR-J is within a few percent of OPT. MYO loses more at small K, by spending early.

## 7. Step-0c results (run 12–13/12 after §6, launched hidden, 5 CPU processes)

Wall time:
- Parts 1–2: 6,343 s.
- Part 3: 22,672 s. Total for the hidden run: 29,017 s.
- Part 4: 10 s, plus 10 s for a post-hoc variant.

Files (`runs/swarmwm/a1/pref/`):
- `step0c_p12.json`, `step0c_p3.json`, `step0c.log`;
- `step0c_p4.json`, `step0c_p4.log`;
- `step0c_p4_posthoc_h2x1.json` (post-hoc, labelled).

Tests: `test_pref3.py` 7/7 and `test_pref_mini.py` 3/3 pass. The PRef-mini DP equals an independent brute-force
enumeration to 1e-9.

The step 0 / 0b gates are not re-tested. Nothing below changes their FAIL verdicts.

### 7a. Part 1: score audit (48 points, fresh blocks; each arm pilot-tuned)

- **Under R3 (24 points), RF-J = RF and RFB-J = RFB exactly** (difference 0.0000). There the link state is
  degenerate (F ≡ Good), so joint = product.
- **Under R5b4, RF-J beats RF at 12 of 24 points.** Gain +0.0057 … +0.0310 J, every CI > 0.
  - Largest: +0.0310 [+0.0287, +0.0334] at h 0.03, K 6, ε 0.
  - The 12 points: h 0.03 with K ≥ 4; h 0.06 with K 6 and 10; h 0.10 with K 10 (both ε each).
  - At the other R5b4 points the difference is |Δ| ≤ 0.0001.
- **RFB-J − RFB is at most +0.0069 J** (h 0.03, K 10, ε 0); the range is −0.0002 … +0.0069.
- RF-J picks a different θ (often 0.2 instead of 0.5) and changes how many sends it makes, in both directions.
- Reading: the product-score bias was real for RF under bursty loss, up to 0.03 J (≈ 6% of ΔV).
  - For RF+B it is negligible. A plausible reason, not tested: the movement evidence pins v soon after a send, so
    the belief is close to degenerate in v.
  - In 0b, "RFL ≈ RF" therefore did not test link information, as the coordinator noted. Part 2 tests it
    directly.

### 7b. Part 2: posterior link diagnostics (confirmatory RF / RFB runs, 24 R5b4 + 24 R3 points, 57.6 M slots each)

P(F_t = Bad) against the true F_t, R5b4. The prior is π_B = 0.293; skill = 1 − Brier / Brier(prior).

| filter | Brier | Brier (prior) | skill | AUC | share of slots with P ∈ [0.2, 0.3) |
|---|---|---|---|---|---|
| RF | 0.2072 | 0.2074 | +0.001 | 0.506 | 98% |
| RF+B | 0.2051 | 0.2074 | +0.011 | 0.539 | 91% |

By time since the last receipt (skill / AUC):

| filter | 0–1 | 2–3 | 4–7 | 8–15 | ≥ 16 | no receipt yet (52–54% of slots) |
|---|---|---|---|---|---|---|
| RF | +0.014 / 0.551 | +0.003 / 0.522 | 0.000 / 0.506 | 0.000 / 0.502 | 0.000 / 0.500 | 0.000 / 0.500 |
| RF+B | +0.018 / 0.558 | +0.017 / 0.556 | +0.016 / 0.553 | +0.013 / 0.546 | +0.008 / 0.529 | +0.009 / 0.533 |

- **Calibration is good.** In every populated bin, mean P and the observed Bad frequency agree to within 0.006.
  Examples: RF 0.171 / 0.171, 0.441 / 0.437; RF+B 0.445 / 0.449, 0.562 / 0.565.
- **The posterior carries almost no link information.** Its predicted P(delivery) against the actual delivery
  gives nearly the same skill and AUC as P(Bad): RF +0.001 / 0.506, RF+B +0.011 / 0.538.
- **R3 null check:** skill 0.000 and AUC 0.500 in every bin, for both filters.
- Reading: with sparse piggybacked receipts the sender knows the forward link's current state only slightly better
  than the prior.
  - For RF, the information appears just after a receipt and is gone within about 4 steps.
  - RF+B extracts a little more from the receiver's movement (a delivered fact changes where it walks).
  - So the RFL ≈ RF result of 0b is explained by the posterior itself. It is not a test artefact.

### 7c. Part 3: direct forward-link observation (R5b4, ε 0, 9 points; zero-cost and charged κ = 1/16)

**Decomposition.** All CIs are 95% t over 5 block means.
- In 0c the best L0 causal arm is RF+B or RFB-J at every point. EoC-R is lower everywhere: 0.548 vs 0.558 at
  h 0.03, K 2.

| h | K | ΔV | best L0 causal (J) | REF-K | REF-KL | knowledge part = REF-K − best L0 | link part = REF-KL − REF-K |
|---|---|---|---|---|---|---|---|
| 0.03 | 2 | 0.497 | RFB 0.5582 | 0.5584 | 0.6424 | +0.0002 [−0.0001, +0.0006] | +0.0839 [+0.0824, +0.0855] |
| 0.03 | 4 | 0.497 | RFB-J 0.6627 | 0.6628 | 0.7229 | +0.0001 [−0.0003, +0.0005] | +0.0601 [+0.0586, +0.0617] |
| 0.03 | 6 | 0.497 | RFB-J 0.6997 | 0.7000 | 0.7312 | +0.0003 [−0.0001, +0.0007] | +0.0312 [+0.0298, +0.0326] |
| 0.06 | 2 | 0.575 | RFB-J 0.3181 | 0.3188 | 0.3820 | +0.0007 [+0.0002, +0.0012] | +0.0632 [+0.0608, +0.0656] |
| 0.06 | 4 | 0.575 | RFB 0.4315 | 0.4321 | 0.5235 | +0.0006 [+0.0005, +0.0008] | +0.0915 [+0.0901, +0.0929] |
| 0.06 | 6 | 0.575 | RFB 0.5055 | 0.5065 | 0.5771 | +0.0009 [+0.0002, +0.0017] | +0.0707 [+0.0688, +0.0725] |
| 0.10 | 2 | 0.552 | RFB 0.1707 | 0.1713 | 0.2048 | +0.0006 [−0.0000, +0.0013] | +0.0334 [+0.0324, +0.0345] |
| 0.10 | 4 | 0.552 | RFB-J 0.2427 | 0.2438 | 0.3094 | +0.0010 [+0.0002, +0.0018] | +0.0656 [+0.0639, +0.0674] |
| 0.10 | 6 | 0.552 | RFB-J 0.3072 | 0.3095 | 0.3868 | +0.0023 [+0.0020, +0.0027] | +0.0773 [+0.0754, +0.0792] |

- Under R5b4 at ε 0, **the knowledge part is ≈ 0** once RF+B counts as causal: ≤ 0.0023 J, ≤ 0.4% of ΔV. The
  remaining value is **all link part**: 0.031–0.092 J, 6–16% of ΔV.
  - So the G0-L-point split in 0b (7.1% knowledge + 12.3% link) was a split against EoC-R. Against RF+B the
    knowledge share at that point is 0.0001 J.
  - This subset does not cover R3 or ε 0.2. There 0b left RF+B 0.015 J below REF-K (G0 point, 0b seeds).
- RF+B with L4 (exact current F) matches REF-KL to within 0.0006 J at every point. Exact receiver knowledge adds
  nothing beyond the link.

**Observation settings.** Gain = best arm under the setting − best L0 causal arm, with sends ≤ K. Recovery =
gain / link part.

| setting | useful at zero cost (≥ 0.025 J, CI > 0) | zero-cost gain range (J) | recovery | useful charged (κ = 1/16) | charged gain range | break-even κ* (max) |
|---|---|---|---|---|---|---|
| L1 q 0.1 | 6/9 | +0.010 … +0.039 | 0.31–0.43 | 0/9 | −0.335 … −0.077 | 0.017 |
| L1 q 0.2 | 1/9 | +0.005 … +0.027 | 0.15–0.32 | 0/9 | −0.335 … −0.077 | 0.011 |
| L1 q 0.3 | 0/9 | +0.002 … +0.014 | 0.07–0.17 | 0/9 | −0.335 … −0.077 | 0.005 |
| L2 M 2 | 5/9 | +0.001 … +0.042 | 0.03–0.49 | 0/9 | −0.231 … −0.041 | 0.034 |
| L2 M 4 | 0/9 | +0.003 … +0.025 | 0.09–0.29 | 0/9 | −0.231 … −0.029 | 0.032 |
| L2 M 8 | 0/9 | +0.001 … +0.005 | 0.05–0.08 | 0/9 | −0.093 … −0.011 | 0.027 |
| L3 d 1 (fresh exact) | **7/9** | +0.011 … +0.056 | **0.36–0.62** | 0/9 | −0.335 … −0.077 | 0.024 |
| L3 d 2 | 2/9 | −0.003 … +0.030 | −0.11–0.36 | 0/9 | −0.335 … −0.077 | 0.010 |
| L3 d 4 | 0/9 | −0.001 … +0.005 | −0.01–0.07 | 0/9 | −0.335 … −0.077 | 0.001 |
| L4 (privileged) | 9/9 | +0.031 … +0.092 | 0.99–1.02 | — | — | — |

- **Zero cost (labelled).**
  - A fresh exact report of F_{t−1} recovers 36–62% of the link part and is useful at 7 of 9 points. It is not
    useful at h 0.03, K 6 (+0.011) or at h 0.10, K 2 (+0.020).
  - The value falls fast with staleness: d 2 recovers ≤ 36%, d 4 (about one mean burst) ≤ 7%.
  - It also falls fast with noise (q 0.3: ≤ 17%) and with sparsity (M 4: ≤ 29%; M 8: ≤ 8%).
  - Arms with observation send no more than the L0 arm, and often fewer: L3 d 1 vs L0 is 2.38 vs 3.04 sends at
    h 0.03, K 6. Consistent with this, the gain comes from not sending into a Bad burst.
- **Charged (κ = 1/16 send per report): useful at 0 of 9 points for every setting.** Every charged gain is
  negative.
  - Per-slot reports (L1, L3) cost about 4.9 sends. At K ≤ 4 the effective budget is < 1 (J = nocomm, as
    declared). At K 6 one send remains.
  - L2 M 8 costs 0.625 sends and is still −0.011 … −0.093.
  - The break-even report cost κ* is at most 0.034 sends per report. Reports would have to cost below about 1/30
    of a fact packet before they pay off.
- By the pre-declared definition: a fresh link-state report is practically useful at zero cost at 7/9 points (L3
  d 1), 6/9 (L1 q 0.1) and 5/9 (L2 M 2). Under the declared report cost, no setting is useful anywhere.

### 7d. Part 4: PRef-mini exact planning diagnostic (T 10, ρ 0.25, h_2 = 2h; 12 cells)

The exact DP is tractable at full size, so nothing was reduced; it has at most 23,394 belief states, at K 3.
Gaps are (OPT − policy) / (OPT − no-send); values are exact expectations.

| h | K | link | OPT per fact-step | THR-J | THR-P | MYO | LA2 | LA3 | ROLL1 | OPT-noHaz | OPT-iidLink | OPT-K − OPT | OPT-KL − OPT-K |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.10 | 1 | GE | 0.590 | 0.2% | 0.2% | 0.2% | 0.2% | 0.2% | 0.0% | 0.2% | 0.0% | +0.000 | +0.030 |
| 0.10 | 1 | IID | 0.590 | 0.2% | 0.2% | 0.2% | 0.2% | 0.2% | 0.0% | 0.2% | — | +0.000 | 0 |
| 0.10 | 2 | GE | 0.669 | 0.3% | 0.3% | 18.4% | 0.5% | 0.2% | 0.0% | 3.8% | 0.3% | +0.003 | +0.034 |
| 0.10 | 2 | IID | 0.671 | 0.4% | 0.4% | 12.4% | 12.4% | 0.1% | 0.1% | 12.4% | — | +0.006 | 0 |
| 0.10 | 3 | GE | 0.715 | 0.9% | 1.0% | 17.5% | 7.1% | 2.0% | 0.1% | 5.4% | 0.2% | +0.005 | +0.026 |
| 0.10 | 3 | IID | 0.720 | 1.6% | 1.6% | 12.2% | 5.9% | 3.2% | 0.3% | 11.9% | — | +0.013 | 0 |
| 0.25 | 1 | GE | 0.273 | 27.5% | 27.5% | 27.5% | 27.5% | 0.0% | 0.0% | 27.5% | 0.0% | +0.000 | +0.021 |
| 0.25 | 1 | IID | 0.273 | 27.5% | 27.5% | 27.5% | 27.5% | 0.0% | 0.0% | 27.5% | — | +0.000 | 0 |
| 0.25 | 2 | GE | 0.332 | 19.1% | 19.1% | 29.6% | 19.4% | 8.0% | 0.1% | 20.1% | 0.2% | +0.001 | +0.026 |
| 0.25 | 2 | IID | 0.333 | 19.8% | 19.8% | 28.1% | 19.8% | 6.8% | 0.0% | 28.1% | — | +0.003 | 0 |
| 0.25 | 3 | GE | 0.375 | 10.2% | 10.2% | 24.1% | 17.2% | 5.2% | 0.1% | 13.3% | 0.2% | +0.003 | +0.028 |
| 0.25 | 3 | IID | 0.377 | 10.9% | 10.9% | 21.9% | 16.1% | 5.0% | 0.0% | 21.3% | — | +0.008 | 0 |

- **Threshold to optimal.** 0.2–1.6% of span at h 0.1, but 10–28% at h 0.25.
  - The h 0.25 gap is allocation between heterogeneous facts. With one send left and only the fast-switching fact
    stale, OPT skips (Q: skip 4.10 vs send fact 2 3.40, at t 2, K 1). THR and MYO send it, because their score
    ignores how long a fact stays fresh.
  - Post-hoc check, labelled, with symmetric hazards h_2 = h (`step0c_p4_posthoc_h2x1.json`): THR-J is within
    0.0–2.5% of OPT in all 12 cells, and MYO still loses 8–19% at K ≥ 2.
- **Myopic to optimal.** 12–30% at K ≥ 2: MYO spends the budget at the first stale fact. At K 1 it equals THR.
- **Lookahead.**
  - One-step rollout over the tuned THR-J (ROLL1) is within 0.3% of OPT in every cell; ROLL2/3 are within 0.1%.
  - Pure lookahead without a leaf value is poor at H 2 (up to 27.5%). At H 3 it is 0–8%.
- **Anticipated future states.**
  - Re-planning with the true belief but no future switches (OPT-noHaz) loses 0.2–28%. Anticipating switches
    matters.
  - Re-planning with i.i.d. future link transitions (OPT-iidLink) loses ≤ 0.3%. Anticipating bursts in the plan
    is worth almost nothing once the current belief is exact.
- **Privileged information (diagnostic).**
  - Knowing the stale bits (OPT-K) adds ≤ 0.013 per fact-step.
  - Also knowing F_t (OPT-KL) adds 0.021–0.034 per fact-step under GE.
  - This is the same ordering as in PRef: the link part is larger than the knowledge part.

### 7e. Expectations (§6e) and reading

Expectations:
- "Joint scoring matters little, except after a recent send": **partly supported.** Little for RF+B (≤ 0.007 J),
  but up to 0.031 J for RF under R5b4.
- "P(Bad) stays near the prior, except just after an informative receipt": **supported** for RF. RF+B keeps a small
  skill (≈ 0.01) at all receipt ages.
- "Fresh exact reports recover a large part of the link part at zero cost; d ≥ 4 and κ 1/16 recover little":
  **supported**. Charged reports lose at every K, not only small K.
- "THR-J within a few percent of OPT; MYO loses more at small K": **partly supported.**
  - THR-J is within 2.5% only with symmetric facts (post-hoc). With the pre-declared asymmetric hazards it loses up
    to 28%.
  - MYO loses 12–30% at K ≥ 2 and equals THR at K 1.

Reading (descriptive; no gate is re-tested):
1. **Receiver knowledge.** In PRef under bursty loss, an exact Bayesian filter that reads the receiver's movement
   (RF+B, causal) leaves essentially no receiver-knowledge headroom. A learned teammate model has nothing to
   recover there.
   - Headroom remained in 0b only under i.i.d. loss with movement noise. That case was not part of this subset.
2. **Link knowledge.** The remaining value is the current state of a bursty forward link, and the sender's
   posterior does not carry it (AUC 0.51–0.54).
   - Only a fresh (≤ 1 step) and accurate (q ≤ 0.1) forward-link report recovers a useful part, 36–62% at zero
     cost.
   - At the declared report cost no setting pays off. The break-even cost is ≤ 1/30 of a fact packet.
   - Reciprocity does not hold in this channel model, so the report must come from the receiver.
3. **Planning.** The step-0 / 0b reference rules are threshold rules. In PRef-mini they are near-optimal for
   symmetric facts.
   - They lose up to 28% when facts differ in how long they stay fresh, because the score ignores that duration.
   - A one-step rollout over the threshold rule recovers almost all of it.
   - Burst anticipation in the planner is worth ≈ 0 once the belief is exact.
   - So budget allocation across heterogeneous facts is a planning gap. It is separate from the knowledge question
     and is not captured by the 0/0b gates.

## 8. Step 0d: finite-budget planning in full PRef with asymmetric fact hazards (pre-declared 13/12, before any non-smoke run)

Approved by the external reviewer and the user as high priority. It extends the PRef-mini planning diagnostic (§6d,
§7d) to full PRef.

What stays fixed:
- The step 0 / 0b gates and their FAILs stand (G0 and G0-L).
- No 20%-of-ΔV gate is re-tested or rescued, and no screening gate is added. This is a descriptive study of an
  algorithm. Every contrast is reported with its interval at every point.
- No point is added or dropped after seeing results. Nothing is re-tuned on confirmatory data.
- Steps 1–2 (learning) stay closed. The name "step 0d" keeps this study apart from them.

Code: `pref4.py` (simulator and arms), `pref_step0d.py` (driver), `test_pref4.py`.
Launcher: `runs/swarmwm/a1/scripts/pref_step0d.cmd` (hidden, 3 processes).
Results: `runs/swarmwm/a1/pref/step0d_pilot.json`, `step0d_conf.jsonl` (one line per finished job), `step0d.json`,
`step0d.log`.

### 8a. Environment change and belief

- The environment is as in 0b/0c (§4; no link observation, i.e. L0).
- **Per-component hazards.** The x component of every goal switches with hazard h_x, the y component with h_y.
  - Fact 0 of every sender is an x component (x of a − 1) and fact 1 a y component (y of a + 1).
  - So in the asymmetric settings every sender holds one fast and one slow fact.
- The same uniforms are used for every hazard setting (common random numbers across points). With h_x = h_y the
  data and all pref3 arms reproduce pref3 bit for bit (test).
- **Belief of all planning arms:** the RF+B filter b(F, v, w) with the joint score
  S_joint,k = Σ_{F,v} b(F, v) 1[v < c_k] (1 − e_F).
  - The w-model (the receiver's believed other component) switches with the hazard of that receiver's *other*
    component: h_{1−k} for the channel that carries component k.
  - **Declared approximation, found by a unit test before any run.** The receiver's held other component changes
    only when the other sender delivers, and that sender is budget-limited.
  - Log-score of the true held w, at (h_x, h_y) = (0.24, 0.03), K 4, R5b4, development seeds 0–799:

    | channel | declared hazard | swapped hazard |
    |---|---|---|
    | other component slow (0.03) | −0.18 | −0.43 |
    | other component fast (0.24) | −0.60 | −0.49 |

  - So on the channel whose other component is fast, the w-model switches too fast. It is kept as specified.
  - P(stale) calibration is not affected: ≤ 0.016 per bin (test threshold 0.02), on both channels, at (0.24, 0.06)
    with ε 0 and at (0.03, 0.12) with ε 0.2.
- Implementation changes that do not alter results: a 7 × 7 move-likelihood table, sparse receipt and send updates,
  and matrix products. All are bit-identical to pref3 (test).

### 8b. Differences from PRef-mini, and how each is handled

| PRef-mini | Full PRef (0d) | Handling |
|---|---|---|
| Reward = number of facts held fresh | Reward needs the receiver to walk to the goal. Its other component, sent by another sender, must also be current | ROLL1 simulates the walk (proxy "move"). The ablation ROLL1-F uses the PRef-mini freshness proxy with everything else equal; ROLL1 − ROLL1-F is reported. Stale fraction and stale-run length per fact are reported next to J |
| One link for both facts | One GE chain per channel, i.e. per fact | Particles carry one F per channel; the reduced belief and all scores are per channel |
| Exact belief, exact DP, T 10 | Filter with declared approximations, T 40, no DP | No OPT and no certified bound. ROLL arms are approximate planners. REF-C is a loose ceiling. REF-K / REF-KL are threshold rules with privileged inputs (diagnostics) |
| Receipts i.i.d. (ρ); missing at random is exact | Piggybacked receipts and movement evidence; missing at random is an approximation (§4b) | The real filter uses them. The continuation inside the rollout ignores them (open loop; declared) |
| One sender | Three senders coupled through their receivers | The sender's model represents the other component only through w |

### 8c. Points and seeds

| Hazard setting (h_x, h_y) | Role |
|---|---|
| (0.03, 0.03), (0.06, 0.06) | symmetric controls |
| (0.12, 0.03), (0.24, 0.06) | asymmetric, fast x (h_x = 4 h_y) |
| (0.075, 0.075), (0.15, 0.15) | symmetric, mean-matched to the two asymmetric settings |
| (0.03, 0.12) | mirrored asymmetric (fast y). Checks the tie rule (exact ties go to fact 0 = x) and the receiver's axis order (x first) |

- Main grid: 7 hazard settings × K {2, 4, 6} × {R5b4, R3}, ε 0: 42 points.
- ε 0.2 subset: (0.24, 0.06) and (0.15, 0.15) at K 4, R5b4. Total 44 points.
- Seeds, never used before (steps 0/0b/0c used the 1–8 M bases):
  - pilot 9,000,000 + 10,000 b + e (b < 2);
  - confirmatory 11,000,000 + 10,000 b + e (b < 5);
  - e < 2,000.
- Rollout stream: rng([first seed of the 1,000-episode chunk, 31, t, chunk length, sub-batch]). It never reads the
  trace or future switches (test).
- Smoke 12,000,000 / 12,500,000 and timing 12,900,000. These are never used for results.
- **Seed hygiene note.**
  - During development, timing checks ran untuned arms on 200 pilot-range seeds (9,000,000–9,000,199) at (0.24, 0.06)
    and (0.03, 0.03).
  - A first smoke attempt started on the declared pilot and confirmatory ranges. It was stopped after about 3 minutes
    without its output being read, and the smoke was moved to the 12 M ranges.
  - No confirmatory result has been seen.

### 8d. Arms

All arms use one packet per step and a budget of K per sender; each step is SKIP or one fact. The planning arms
(RFB-J, MYO, LT, LTB, ROLL*) share the RF+B belief.

Reference and diagnostic arms:
- **nocomm**, and **REF-C**, so that ΔV = REF-C − nocomm.
- **REF-K(θ), REF-KL(θ)**: privileged diagnostics, as in 0c. REF-KL runs under R5b4 only; under R3 it equals REF-K
  by construction.

Classical rules:
- **EoC-R(τ)**.
- **RF-J(θ)**: receipt-only filter with the joint score (reference).
- **RFB-J(θ)**: THR-J on the RF+B belief.
- **MYO(θ)**: one-step expected utility S_joint,k (1 − h_k). Send the argmax fact iff its score ≥ θ. It is
  thresholded, unlike MYO in PRef-mini, so it is not a strawman.
- **LT(θ, H)**: lifetime-aware classical priority.
  - Priority S_k L_k(H_eff), with L_k(H) = Σ_{n=1..H} (1 − h_k)^n and H_eff = min(H, T − t − 1).
  - Send the argmax fact iff S_k L_k(H_eff) ≥ θ L̄(H_eff), where L̄ = L at the mean hazard (h_x + h_y)/2.
  - The ranking is the reviewer's S^lifetime. The threshold is put on the scale of S_k so that one θ grid serves
    every H.
  - Properties (tested): with h_x = h_y, LT = RFB-J exactly (except that LT never sends at t = T − 1, which cannot
    change J). With H = 1, LT ranks as MYO: LT(θ, 1) = MYO(θ (1 − h̄)).
  - So LT − RFB-J is exactly the effect of correcting the hazard-insensitive score.
- **LTB(θ, H)**: LT with a budget-paced threshold θ · ((T − t) / left) / (T / K). It is the rate- and budget-aware
  classical variant.

Rollout arms:
- **ROLL1**: one-step search with a long-term continuation, at every slot and sender with budget ≥ 1 and some fact
  with S_k > 0. Otherwise SKIP, without a rollout. Steps:
  - Root actions: SKIP and each fact with S_k > 0.
  - Particles: M = 256 per channel, drawn from the filter belief b(F, v, w) by systematic sampling. Each channel's
    particles are randomly permuted, so the two channels are paired at random.
  - Sender's model, simulated to the episode end:
    - the GE chain of each channel;
    - deliveries;
    - the sender's own component switching at its hazard (uniform different value);
    - w switching at the other component's hazard;
    - the receiver moving greedily toward (held value, w) in the channel's axis order (ε random action if ε > 0).
  - Reward proxy per channel and step: 1[receiver on (current value, w)]. It is summed over the sender's two channels.
  - Continuation: the pilot-best base policy among {RFB-J, MYO, LT, LTB} at that point, with its pilot parameters.
    - It acts on an open-loop reduced belief b(F, stale) per channel. That belief is updated only by the path's own
      sends and switches; receipts and moves inside the rollout are ignored (declared approximation).
    - It respects the remaining budget.
  - Common random numbers across the root actions.
  - Q values are rounded to 1e-9; ties go to SKIP, then to fact 0.
- **ROLL2** (multi-step; open-loop two-step):
  - Each root action is followed at t + 1 by one of {base continuation, SKIP, fact 0, fact 1}.
  - Q(root) = the maximum over the second action. The base continuation takes over from t + 2.
- **ROLL1-F**: ROLL1 with the freshness proxy 1[fresh] per channel (the PRef-mini objective).
- The ROLL arms are not tuned; M is fixed by the smoke rule in §8h. They run on the confirmatory blocks only.

### 8e. Tuning and statistics

Grids, tuned on the pilot blocks at each point:
- EoC-R τ ∈ {1, 2, 3, 4, 6, 8, 10, 15}.
- RF-J, RFB-J, MYO, REF-K, REF-KL: θ ∈ {0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9}.
- LT: θ ∈ that grid ∪ {1.1, 1.3} (the score S_k L_k / L̄ can exceed 1 for the slow fact) × H ∈ {5, 10, 20, remaining}.
  That is 40 configurations.
- LTB: the same θ grid at LT's pilot-best H. This reduction is declared to bound the pilot cost.

Selections made on the pilot:
- ROLL continuation base = argmax over {RFB-J, MYO, LT, LTB}.
- Best classical = argmax over {EoC-R, RF-J, RFB-J, MYO, LT, LTB}.

Confirmatory blocks:
- All arms run on 5 × 2,000 episodes with common random numbers, so differences are paired per episode.
- 95% t interval over the 5 block means (df 4).
- Every arm's block means are stored, so any paired contrast can be recomputed from `step0d.json`.

Subsets, declared because of cost:
- ROLL2 and ROLL1-F run at R5b4, ε 0, hazards (0.12, 0.03), (0.24, 0.06), (0.075, 0.075), (0.15, 0.15), K {2, 4, 6}:
  12 points, full 5 × 2,000 episodes.
- ROLL1 runs at all 44 points.

### 8f. Reported at every point (all contrasts with 95% intervals, also as fractions of ΔV)

Key contrasts:
- **ROLL1 − LT**: sequential planning beyond the lifetime correction.
- **LT − RFB-J**: the lifetime correction of a hazard-insensitive score.
- LTB − LT (budget pacing) and MYO − RFB-J.
- ROLL1 − RFB-J, ROLL1 − base (its own continuation) and ROLL1 − best classical.
- ROLL2 − ROLL1 and ROLL2 − LT (multi-step).
- ROLL1 − ROLL1-F (the movement model).
- REF-K − RFB-J and REF-KL − REF-K (diagnostics).

**Asymmetric vs mean-matched control** (difference in differences, paired over the shared confirmatory blocks):
- pairs: (0.12, 0.03) vs (0.075, 0.075); (0.24, 0.06) vs (0.15, 0.15); mirror (0.03, 0.12) vs (0.075, 0.075);
- for LT − RFB-J, LTB − RFB-J, MYO − RFB-J, ROLL1 − RFB-J, ROLL1 − LT and ROLL1 − base.

Per arm:
- team reward J;
- per-fact service rate (sends per sender per fact);
- stale fraction per fact and mean stale-run length per fact;
- share of sends per quarter of the episode, and remaining budget at t = 10, 20, 30;
- receipts;
- computation: ms per sender-decision, ms per rollout and the share of decisions that need a rollout.

The mirrored point is reported next to its fast-x counterpart.

### 8g. Expectations (tested, not claimed)

1. **Symmetric and mean-matched symmetric points.**
   - LT = RFB-J by construction.
   - |ROLL1 − RFB-J| is small. In PRef-mini, with symmetric hazards, THR-J was within 2.5% of OPT.
   - ROLL1 can fall below RFB-J, because its sender model is approximate: open-loop continuation belief, w-model,
     Monte Carlo noise.
2. **Asymmetric points.**
   - LT − RFB-J > 0, and larger than at the mean-matched control (difference in differences > 0).
   - ROLL1 − LT > 0.
3. **Allocation.** At asymmetric points LT and ROLL1 send the fast fact less and the slow fact more than RFB-J.
   ROLL1 has more budget left at t = 10 and 20.
4. **Movement.** ROLL1 − ROLL1-F > 0 at asymmetric points. The freshness proxy overvalues the fast fact, whose
   receiver may not reach the goal before the next switch.
5. **Multi-step.** ROLL2 − ROLL1 ≈ 0. In PRef-mini, ROLL2/3 were within 0.2% of ROLL1.
6. **Budget pacing.** LTB − LT ≥ 0 at K 6.
7. **Mirror.** The fast-y point shows the same sign pattern as fast x.
8. **Movement and PRef-mini.** Whether the movement-dependent reward changes the PRef-mini picture is read from
   items 1, 2 and 4. There is no prior expectation on its size.

### 8h. Tests, smoke, choice of M and cost (13/12; smoke seeds, smoke J not interpreted)

**Tests.** `test_pref4.py`: 13/13 pass.
- pref3 reproduction: data, plus J / sends / receipts per episode for every shared arm, at three (regime, ε, h)
  settings.
- Move table = pref2 move likelihood.
- Filter calibration at asymmetric hazards.
- The w-model uses the other component's hazard.
- Lifetime formula.
- LT = RFB-J under symmetric hazards; LT(H = 1) = MYO.
- Causality: decisions at slots ≤ t0 do not change when the trace and receiver noise from t0, and the switches and
  values from t0 + 1, are perturbed. Checked for RF-J, RFB-J, MYO, LT, LTB, ROLL1 (move and fresh) and ROLL2.
- The rollout stream is the sender's own.
- Rollout sanity:
  - with K 0 it never sends;
  - with no switches and fresh receivers it never sends, and Q(send) = Q(SKIP);
  - with one fact certainly stale and a Good link, Q(send) > Q(SKIP) + 0.5 for three continuations and for ROLL2.
- Rollout vs explicit computation: no switches, i.i.d. link, budget 1. Q(send) − Q(SKIP) = 0.7 × (steps on the new
  target), computed from an explicit walk, within 5 standard errors at M = 100,000.
- Budget and bookkeeping.

**Smoke.** One point, (0.24, 0.06), K 4, R5b4, all arms; 2 × 100 pilot and 5 × 40 confirmatory episodes. It ran end
to end in 244 s. Time per sender-decision:

| arm | ms per decision | ms per rollout | share of decisions with a rollout |
|---|---|---|---|
| threshold arms on the RF+B belief | 0.022–0.023 | — | — |
| ROLL1 | 0.81 | 2.3 | 34% |
| ROLL2 | 2.7 | 6.8 | — |
| ROLL1-F | 1.0 | — | — |

**Choice of M.** ROLL1 on the same 200 smoke episodes:

| M | ms per rollout | paired J difference to the previous M |
|---|---|---|
| 128 | 1.1 | — |
| 256 | 2.2 | +0.0054 (se 0.0044) |
| 512 | 4.6 | −0.0032 (se 0.0039) |

Rule, declared now: the smallest M at which doubling gives no detectable gain. That gives **M = 256**.

**Cost estimate.** Timing mode, 100 episodes per point, under the current machine load:

| part | CPU-s |
|---|---|
| pilot | 37,000 |
| confirmatory threshold arms | 6,300 |
| ROLL1 | 25,800 |
| ROLL1-F | 8,200 |
| ROLL2 | 24,100 |
| total | ≈ 101,600 (≈ 28 CPU-h, ≈ 9.4 h wall at 3 processes) |

### 8i. Results (13–14/12; pilot 2 × 2,000 and confirmatory 5 × 2,000 episodes at all 44 points; 46,913 s wall)

Files: `runs/swarmwm/a1/pref/step0d.json` (all arms, block means, per-arm statistics, difference in differences),
`step0d_pilot.json`, `step0d_conf.jsonl`, `step0d.log`. Every number below is a paired contrast over the 5 confirmatory
blocks, 95% t interval, as a percentage of ΔV. `*` = interval above 0, `−` = below 0.

**Rollout vs the best classical rule (ROLL1 − best classical, pilot-selected).**
- Above at 13 / 44 points, below at 18 / 44, unresolved at 13 / 44.
- Above at all six (0.24, 0.06) points: +1.4%, +1.6%, +2.2%, +1.2%, +2.6%, +0.8% (K 2, 4, 6 × R5b4, R3), and +2.5% with
  ε 0.2.
- Also above at (0.12, 0.03) K 2 / 4 R5b4 (+0.5 / +0.8%), at the mirror (0.03, 0.12) K 4 R5b4 (+0.6%), and at
  (0.15, 0.15) K 2 R3, K 4 / 6 R5b4 (+0.3 to +0.6%).
- Below at every slow symmetric point with K ≥ 4 or R3 (down to −6.2% at (0.06, 0.06) K 6 R3), and at K 6 or R3 for
  (0.12, 0.03) and its mirror (down to −4.3%).
- Maxima, all at (0.24, 0.06) K 6 R5b4 ε 0 (ΔV 0.48220; J: ROLL1 0.20885, MYO 0.19614 = best classical, LT 0.19540,
  RFB-J 0.19215). Each maximum is stated with its comparator (corrected 15/12; the first version mixed comparators):
  - ROLL1 − best classical (MYO): +0.01271 J [+0.01106, +0.01436] = +2.64% of ΔV;
  - ROLL1 − LT: +0.01345 J [+0.01135, +0.01555] = +2.79%;
  - ROLL1 − RFB-J: +0.01670 J [+0.01473, +0.01868] = +3.46%;
  - ROLL2 − best classical: +0.01617 J = +3.35%; ROLL2 − RFB-J: +0.02016 J = +4.18%.

**Expectations (§8g):**

| # | expectation | outcome |
|---|---|---|
| 1 | symmetric: LT = RFB-J; \|ROLL1 − RFB-J\| small | LT = RFB-J exactly. ROLL1 is within ±0.7% at R5b4 K 2, but −1% to −6% at R3 and at K ≥ 4 for slow hazards (approximate sender model) |
| 2 | asymmetric: LT − RFB-J > 0 and > matched control; ROLL1 − LT > 0 | LT − RFB-J > 0 at 14 / 19 asymmetric points (incl. ε 0.2) (+0.1% to +0.8%). Difference in differences > 0 for LT − RFB-J in 13 / 18 pairs. ROLL1 − LT > 0 at all 6 (0.24, 0.06) points and at K 2 / 4 R5b4 for (0.12, 0.03) and the mirror; < 0 at K 6 and R3 there |
| 3 | allocation: fewer fast, more slow sends; more budget left early | Yes at every asymmetric R5b4 point. E.g. (0.24, 0.06) K 4: fast / slow sends RFB-J 3.20 / 0.80, LT 2.99 / 1.00, ROLL1 2.55 / 1.44, ROLL2 2.47 / 1.51; budget left at t = 10: 1.30, 1.56, 2.17, 2.40 |
| 4 | movement: ROLL1 − ROLL1-F > 0 | > 0 at 11 / 12 subset points (+0.4% to +4.4%), including the symmetric ones; +0.1% n.s. at (0.075, 0.075) K 6 |
| 5 | ROLL2 ≈ ROLL1 | ROLL2 − ROLL1 from 0.0% to +1.3%, > 0 at 7 / 12 points; largest at K 6 |
| 6 | LTB − LT ≥ 0 at K 6 | Not met. LTB − LT < 0 at 11 / 14 K 6 points (−0.3% to −1.5%); > 0 only at (0.03, 0.03) K 6 R3 (+0.4%) |
| 7 | mirror shows the same sign pattern | Yes: (0.03, 0.12) matches (0.12, 0.03) in sign for LT − RFB-J and ROLL1 − LT at every K and regime |

**Reading.**
- Under strongly asymmetric hazards ((0.24, 0.06)) the rollout planner beats every tuned classical rule at every K,
  regime and ε. The gain grows with K, up to +2.8% of ΔV over LT.
- It comes with the predicted allocation (fewer sends of the fast fact, budget kept for later) and depends on the
  movement model (ROLL1-F loses).
- The sign depends on the interaction of hazard asymmetry, budget and channel regime, not on one factor:
  - at (0.24, 0.06) ROLL1 wins under both R5b4 and R3 at every K;
  - at moderate asymmetry ((0.12, 0.03) and its mirror) it wins at K 2 / 4 R5b4 and loses at K 6 and under R3;
  - at slow symmetric hazards it loses mostly at K ≥ 4 and under R3 (R3 = i.i.d. loss, no link state to exploit).
  - Candidate causes (not yet separated): the open-loop continuation belief, the declared w-model approximation, and
    Monte Carlo noise.
- The lifetime correction LT − RFB-J is real but small (≤ 0.8% of ΔV).
- In absolute terms all differences are small next to ΔV (best +2.8%).

**Computation:** ROLL1 0.17–1.6 ms per sender-decision (threshold arms ≈ 0.02 ms); ROLL2 about 3× ROLL1.

## 9. Secondary study, design only (not run, not implemented): on-demand forward-link sensing

**Redesigned 15/12/2026** after the 15/12 review and the Deep Research update. They found the first design (13/12)
invalid in one place: with e_bad = 1.0 (`channel.py`), a forward probe can never return a Bad report. The earlier
design text is in git history (commit `29de5067`).

This is kept secondary to the A-D transition study ([../2026-12-15_cisdm/pref-transition-prereg.md](../2026-12-15_cisdm/pref-transition-prereg.md)):
- it reuses that study's observation-aware rollout;
- no code is written until that rollout exists and is tested;
- a final pre-declaration comes before any run.

**Background:**
- 0c part 3 found fixed-schedule link reports useful at 0 of 9 points, at a report cost of 1/16 of a send. The
  break-even cost was ≤ 1/30.
- The reviewer asked for adaptive sensing, used only when the expected observation could change the send decision.
- The fixed-schedule negative result is not evidence against every adaptive policy.
- The 0d reading also points here: if PRIV − best causal arm stays large in the A-D study, the missing piece is
  current-state information.

### 9a. Why the first design was wrong

- Under R5b4 the forward link loses every packet in Bad (e_bad = 1.0) and almost none in Good (e_good = 0.01).
- A probe on the forward link is itself a forward packet. In Bad it is never received, so the receiver cannot report
  "Bad".
- The outcomes of a probe are therefore **{report Good, nothing}**, and "nothing" mixes forward Bad with reverse
  loss.
- The old test "a zero-cost probe every slot reproduces L3 d 1" is false. L3 reported F_t whatever its value.
  **Removed.**
- A fact SEND already acts as a probe: its piggybacked receipt reveals delivery, and so F_t, at a cost of one budget
  unit.
- So a PROBE can only be worth more than a SEND when two things hold:
  - it is cheaper (κ_p < 1);
  - the information changes a later send decision enough to pay for the occupied slot.

### 9b. Model (planned `pref6.py` on top of `pref5.py`)

**Action set per sender and slot:** {SKIP, SEND_0, SEND_1, PROBE_0, PROBE_1}.
- One action per slot.
- A PROBE occupies the slot, so no fact is sent in that slot. This **opportunity cost** is part of the dynamics, not a
  separate charge.

**Forward leg.**
- PROBE_k is received iff the forward link of channel k delivers in slot t: the same uniform as a fact packet, so
  P = 1 − e_{F_t}.

**Pilot-detection variant (declared PHY assumption).**
- The receiver detects a probe's pilot even when it cannot decode it: with probability d_B in Bad, and always in
  Good.
- A detected-but-not-decoded probe produces a "Bad" report.
- d_B ∈ {0 (primary, follows e_bad = 1.0), 0.5}.

**Reverse leg.**
- The receiver replies in the same slot over the reverse link r → a: the independent GE chain R that also carries r's
  own packets and the piggybacked receipts.
- The reply is lost with probability e_{R_t}.
- Forward and reverse links stay independent, as in `channel.draw_trace` (no reciprocity).

**Outcomes at t + 1:** {report Good, report Bad (only if d_B > 0), nothing}, with

P(nothing | F_t, R_t) = 1 − [(1 − e_{F_t}) + e_{F_t} d_B 1(F_t = B)] (1 − e_{R_t}).

- The filter tracks b(F, R, v, w) per channel and conditions exactly on the outcome.
- R is also updated by the arrival of r's own packets. A missing own packet stays uninformative (missing-at-random,
  §4b).

**Costs:**
- κ_p from the prober's budget;
- κ_r from the responder's budget. A responder with less than κ_r left does not respond (an explicit outcome
  "nothing", modelled, not a loss approximation);
- grid κ_p ∈ {0 (labelled reference), 1/32, 1/16, 1/8, 1/4, 1/2}, κ_r ∈ {0, κ_p}.

**Variants:**
- **S-LR:** the reply also carries the receiver's held version, separating link information from knowledge
  information;
- **delay 2:** the report is used at t + 2.

### 9c. Planning with PROBE as a competing action

PROBE competes with SEND / SKIP **at the same state, in the same planner**.
- The ROLL1 rollout of the A-D study gets the two PROBE roots.
- Their values come from the observation-aware imagination:
  - the probe outcome is **sampled** per particle from the model;
  - the continuation belief is updated from the sampled outcome;
  - the continuation then acts on it, starting at t + 1.
- No realised future observation is replayed.
- With CRN across roots, and the same M and the same rollout streams as the transition arms.

**Arms** (send policy frozen per point from the A-D study):
- **S0:** no PROBE action (the best causal A-D arm).
- **S-ROLL:** ROLL1 over {SKIP, SEND_k, PROBE_k}.
- **S-VOI:** a classical myopic value-of-information rule.
  - Probe k iff VoI_k(b) > κ_p λ̂.
  - VoI_k(b) = E_o[max_a Q(b^o, a)] − max_a Q(b, a), with Q evaluated at t + 1. The slot is charged.
  - λ̂ = a rollout estimate of the value of one budget unit.
  - If the best action is the same under every outcome, VoI = 0.
- **S-EVT(p_lo, p_hi):** probe when the send policy would send fact k now and P(F_t = B) ∈ [p_lo, p_hi]. Grid
  p_lo ∈ {0.1, 0.2}, p_hi ∈ {0.5, 0.8}.
- **References:**
  - L4 (exact current F_t, free; privileged);
  - PRIV of the A-D study;
  - REF-KL.

### 9d. Points, statistics, reporting

- R5b4 (and R5b16 if the A-D study uses it). Under R3 the forward state is degenerate, so probing has no
  informational value: a check, not a study.
- ε 0; hazards (0.03, 0.03), (0.06, 0.06), (0.12, 0.03), (0.24, 0.06); K {2, 4, 6}: 12 points.
- Seeds: pilot 13,000,000 + …, confirmatory 14,000,000 + … (reserved since 0d). Block design and statistics as 0d.
- **Reported per arm and κ_p:**
  - J and the gain over S0 with its interval;
  - probes per episode, the probe outcome mix, budget spent on probes, slots spent on probes;
  - break-even κ_p (the largest κ_p whose gain interval is above 0);
  - decision time.
- There is no gate. A negative result is specific to this model and cost grid.

### 9e. Tests to write before any run

- **Causality:** perturbing the forward and reverse traces, switches and other senders' actions from t on leaves the
  decision at t unchanged.
- **Outcome likelihood:** the P(outcome | F, R) used by the filter agrees with brute-force enumeration of the slot's
  uniforms, on a tiny case, for d_B = 0 and d_B = 0.5.
- **e_bad = 1, d_B = 0:** a "report Bad" outcome is never generated.
- **Dominance:**
  - with κ_p ≥ 1 and κ_r ≥ 0, PROBE is never chosen in the exact PRef-mini DP extended with PROBE (it is dominated
    by SEND);
  - the rollout planner does the same up to MC noise.
- **R3:** the exact mini-DP never probes (no persistent state, and the slot has a cost); S-VOI's VoI = 0 up to MC
  noise.
- **VoI ≥ 0** up to MC noise, with CRN.
- **Calibration** of P(F_t = B) after probe outcomes.
