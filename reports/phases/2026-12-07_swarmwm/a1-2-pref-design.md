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
