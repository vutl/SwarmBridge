# ISWM planner v3: lifetime-aware receiver and objective (13/12/2026 –)

This report follows the external review of 09712d6d and 56ee19de, which approved:
- the planner alignment work: a drift model, a terminal value, confidence-weighted risk, and a receiver output gate applied to every baseline;
- a separate ablation to show where any gain comes from.

All work uses **train scenes**:
- The 12 evaluation scenes are the planner-v2 set: sorted, stride 12, offset 0.
- Models and receiver settings are fitted or tuned on **fit scenes**, which are disjoint from them: offsets 3, 6 and 9 for the drift / validity models; offset 6 for receiver tuning.
- Val is opened only after the design is locked; test is untouched.

## 1. Pre-declared design (written before any v3 closed-loop run)

### 1a. Measurements that come first (no policy change)

1. **Drift / validity data (`lifetime.py` DRIFT).**
   - Population: every sendable message. That is every sender track with hits ≥ 2 and an OBJ-T message, at every frame of the fit scenes.
   - Each message is dead-reckoned exactly as the receiver does it, for every later frame within MEM_S = 5 s.
   - It is compared with the GT position of the object its track is labelled with.
   - Validity u = P(error ≤ 2 m), the evaluation match radius. It is fitted as a logistic model with scene-grouped 4-fold CV, in three variants:
     - `full`: all sender-side features;
     - `rx`: packet content only (age, speed, decoded std);
     - `rx_meta`: `rx` plus a transmitted 3-bit existence r.
2. **Paired SEND / SKIP lifetime data (`lifetime.py` PAIR)** on the 12 evaluation scenes, for logged trajectories of `greedy-objt-L0` and `q3u-T9.21`.
   - At every decision, each candidate (SKIP, the executed message, and the planner-v2 shortlist) replaces only that one action. Delays, all later actions and the memory rules are unchanged, and the receiver is simulated to the end of the scene.
   - Realised effect vs SKIP over the rest of the scene:
     - exact pooled AP difference;
     - TP / FP / G4 counts at a fixed operating point;
     - GOSPA parts;
     - the message's own lifetime trace (alive, error, far).
   - These are compared with the decision-time predictions of the v2 objectives:
     - greedy over 3 frames (`g3`);
     - one decision then SKIP over the H3 window (`g5`);
     - roll H3 (`r3`);
     - q3u discrepancy;
     - v2 priority.
   - This is the action-level alignment check the review asked for, in place of correlations across policies at different rates.

### 1b. Planner v3 components (`planning3.py`; v2 unchanged)

| Component | Code | Definition |
|---|---|---|
| Receiver: output gate | `Rg<a>` / `Ru<x>` | Not reported or fused: received estimates older than a s, own coasting / memory estimates more than a s after their last detection, or received estimates with validity u < x |
| Receiver: validity-scored output | `Rc<k>` | Each reported estimate carries a validity u, and its output score is logit(u) + k·(−log var sum). Own detected tracks use `rx_meta` with the receiver's own r. Received tracks use `rx`, or `rx_meta` with `m`. CI-fused entries take u by noisy-or |
| Metadata | `m` | 3-bit quantised r per packet, charged at +3 bits |
| Objective: validity-weighted risk | `Ow` | Report weight w = validity u. Costs: missed target r·c/2; unmatched estimate w·c/2; matched pair r[u·d + (1−u)·c/2] + (1−r)·w·c/2 + r(1−u)·w·c/2. With u = w = 1 this is v2 (unit test) |
| Objective: terminal value | `t<g>` | 6 more frames beyond the window with no new sends: positions frozen at the window end, validity ages advanced, discount g per frame. Nothing inside the window is counted twice |
| Search | | `greedy-H<h>` = one decision, then SKIP over the same window as `roll-H<h>`. Base policy `Bthr` (v2) or `Blam` (send the top candidate if its one-step model improvement > λ·bits). Shortlist priority averaged over delivery scenarios. `ex` comparisons use identical per-step candidate lists and record regret under the model |

The receiver variant is applied identically:
- in the simulator;
- in the planner's internal model;
- to O-OBJT, q3u and q3uc.

With R0 / Ov2, v3 reproduces v2. Unit tests cover the receiver, the risk, and roll / ex choices and costs (`test_planning3.py`).

### 1c. Ablation (review §7)

| Arm | Receiver | Planning |
|---|---|---|
| A0 | R0 | greedy v2 (`greedy-objt-H1-…-R0-Ov2`) |
| A1 | best output gate (tuned on fit scenes) | greedy, Ov2 |
| A2 | validity-scored output (tuned) | greedy, Ow |
| A3 | as A2 | greedy-H3, Ow + terminal value |
| A4 | as A2 | roll-H3 (`Blam`), Ow + terminal value |
| A5 | learned value approximation | later, not now |

- Baselines with each receiver: O-OBJT, q3u, q3uc (threshold sweeps).
- Planners: λ sweep. Matched actual rate with scene bootstrap (1,000), no extrapolation.
- Roll vs greedy: TOST equivalence with a pre-declared margin of ±0.0005 AP (90% bootstrap interval inside the margin).
- Reported: AP, F1, G4@p, kbit/s per receiver, and decision latency. Latency is measured separately in a single process with no other jobs.
- Reading rules, as stated in the review:
  - if A1 takes most of the gain, the bottleneck is the receiver;
  - if A3 / A4 add to A2 on the same receiver, information-state planning contributes on its own.

## 2. Results

(filled in after the runs)
