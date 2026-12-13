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

## 2. Results (13–14/12; train scenes only)

Files: `runs/swarmwm/planning3/` — `drift_fit.json`, `validity.json`, `rxtune_f6.json`, `pair_greedy-objt-L0.json`
(R0), `pair_rc_*.json` (Rc0.1), `chosen_obj.txt`, `p3base.json`, `p3a2.json`, `p3a4.json`, `p3meta.json`,
`p3_matched.json`, `p3lat*`, `p3ex*`; `runs/swarmwm/planning2/p2merged2_matched.json`.
Chain: `runs/swarmwm/scripts/plan3_master.sh` / `plan3_cont.sh`; log `runs/swarmwm/logs/plan3_master.log`.

### 2a. Drift / validity (35 fit scenes, 1,472,184 message-frames)

- Validity falls from 0.69 at age 0–0.25 s to 0.33 at 3.5–5 s. 18.6% of messages are already false (> 2 m) at send.
- r < 0.5: 0.18 valid at send; r ≥ 0.95: 0.97 at send, 0.40 at 3.5–5 s.
- The dead-reckoning variance is too wide: normalised squared error median 0.20 at age 0, 0.03 at 3.5–5 s.
- Out-of-fold AUC of the validity model: full 0.848, rx 0.755, rx_meta 0.843, age only 0.630.

### 2b. Receiver tuning (replay of logged actions, 12 fit scenes, offset 6)

- Every output gate lowers AP: age gates Rg1 … Rg4 from −0.006 to −0.0003; validity gates Ru0.2 … Ru0.6 from ≈ 0 to
  −0.001. The best gate is Ru0.2 (≈ 0). It is used as A1.
- Validity-scored output raises AP for every policy: Rc0.1 +0.025 [+0.010, +0.038] for O-OBJT, q3u and greedy alike.
  It is used for A2–A4.

### 2c. Action-level alignment (PAIR / PAIR3, 12 evaluation scenes)

Candidates are SKIP, the executed message and the v2 shortlist (≤ 4 per decision). Each is simulated to the end of the
scene. Entries: Spearman correlation with the realised ΔAP / mean decision regret (ΔAP units).

| prediction | greedy source, R0 (4,557 cand.) | greedy source, Rc0.1 (4,557) | q3u source, Rc0.1 (4,912) |
|---|---|---|---|
| g3 (v2 risk, greedy 3 frames) | **0.234** / 2.4e-6 | **0.204** / 4.0e-6 | **0.253** / 4.8e-6 |
| v2 (= g5) | 0.200 / 2.7e-6 | 0.174 / 4.3e-6 | 0.204 / 4.9e-6 |
| sn7 (score-weighted report) | 0.202 / 2.7e-6 | 0.174 / 4.3e-6 | 0.205 / 4.9e-6 |
| w (validity-weighted risk) | 0.044 / 3.3e-6 | 0.155 / 5.0e-6 | 0.126 / 5.5e-6 |
| w_sn6 … w_sn8 | −0.01 / 3.9e-6 | 0.10 / 5.7e-6 | 0.06 / 6.3e-6 |
| w_sn7_t0.7 (+ terminal value) | −0.03 / 4.2e-6 | 0.08 / 6.1e-6 | 0.03 / 6.8e-6 |
| q3 (q3u discrepancy) | 0.137 / 4.0e-6 | 0.005 / 6.2e-6 | 0.059 / 7.1e-6 |
| r (existence) alone | 0.158 | 0.249 | 0.250 |

- Executed messages with realised ΔAP < 0: greedy 48% (R0) and 40% (Rc0.1); q3u 65% (Rc0.1).
- Per executed q3u message: +0.72 TP, +4.08 FP (+3.62 far). Per greedy message: +0.94 TP, +1.72 FP.
- **Objective choice.** The rule was declared after the R0 table and before the Rc0.1 run: the highest Spearman under
  Rc0.1, ties (< 0.005) broken by regret (`plan3_choose.py`). It chose **sn7**, tied with v2.
  - Deviation from §1c: A2 / A3 / A4 use sn7 / sn7 + t0.7 instead of Ow.
  - Ow is worse aligned than v2 under both receivers. The terminal value lowers alignment in every column.

### 2d. Closed-loop ablation (12 evaluation scenes, matched actual rate, scene bootstrap 1,000)

Absolute values (kbit/s : AP / G4@p):

| family | points |
|---|---|
| own view, R0 / Rc0.1 | 0 : 0.21964 / 0.126 · 0 : 0.24278 / 0.126 |
| A0 greedy v2, R0 | 0.178 : 0.22352 / 0.239 · 0.128 : 0.22285 / 0.218 · 0.073 : 0.22107 / 0.164 |
| A1 greedy, Ru0.2 | 0.179 : 0.22348 / 0.237 · 0.125 : 0.22277 / 0.216 · 0.071 : 0.22111 / 0.165 |
| A1.5 greedy v2 objective, Rc0.1 | 0.178 : 0.24639 / 0.244 · 0.128 : 0.24602 / 0.222 · 0.073 : 0.24442 / 0.165 |
| A2 greedy sn7, Rc0.1 | 0.177 : 0.24638 / 0.244 · 0.128 : 0.24602 / 0.222 · 0.073 : 0.24442 / 0.165 |
| A3 greedy-H3 sn7 + t0.7, Rc0.1 | 0.143 : 0.24608 / 0.233 · 0.123 : 0.24603 / 0.230 · 0.082 : 0.24518 / 0.196 |
| A4 roll-H3 Blam sn7 + t0.7, Rc0.1 | 0.143 : 0.24600 / 0.233 · 0.124 : 0.24610 / 0.231 · 0.082 : 0.24523 / 0.197 |
| q3u, Rc0.1 | 0.187 : 0.24421 / 0.207 · 0.132 : 0.24422 / 0.206 · 0.095 : 0.24414 / 0.195 · 0.064 : 0.24405 / 0.184 |
| q3uc, Rc0.1 | 0.118 : 0.24445 / 0.207 · 0.078 : 0.24426 / 0.195 · 0.051 : 0.24425 / 0.183 |

Matched-rate contrasts, ΔAP [95%] (G4@p where it matters):

| contrast | 0.05 kbit/s | 0.08 | 0.10 | 0.12 |
|---|---|---|---|---|
| A1 − A0 (gate) | +0.00005 [−0.00001, +0.00016] | +0.00009 [−0.00000, +0.00021] | +0.00006 [−0.00002, +0.00016] | +0.00002 [−0.00007, +0.00015] |
| A1.5 − A0 (receiver) | +0.0233 [+0.0079, +0.0318] | +0.0233 [+0.0078, +0.0319] | +0.0233 [+0.0078, +0.0319] | +0.0232 [+0.0077, +0.0318] |
| q3u Rc0.1 − q3u R0 | +0.0231 [+0.0079, +0.0315] | +0.0229 | +0.0228 | +0.0227 |
| A2 − A1.5 (objective) | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| A3 − A2 (H3 window + tail) | +0.00021 [−0.00060, +0.00107] | +0.00050 [−0.00082, +0.00184] | +0.00035 [−0.00071, +0.00137] | +0.00017 [−0.00075, +0.00129] |
| A4 − A3 (roll vs greedy, same window) | +0.00001 [−0.00002, +0.00005] | +0.00003 [−0.00002, +0.00010] | +0.00005 [−0.00003, +0.00013] | +0.00006 [−0.00008, +0.00020] |
| A2 − q3u (Rc0.1) | −0.00011 [−0.00103, +0.00083]; G4 −0.027 | +0.00053 [−0.00046, +0.00152] | +0.00105 [+0.00029, +0.00178] | +0.00160 [+0.00088, +0.00232] |
| A4 − q3u (Rc0.1) | +0.00011 [−0.00051, +0.00065]; G4 −0.014 | +0.00106 [+0.00009, +0.00206] | +0.00145 [+0.00066, +0.00236] | +0.00183 [+0.00095, +0.00275]; G4 +0.025 [+0.008, +0.042] |
| A2 − q3uc (Rc0.1) | −0.00040 [−0.00140, +0.00062]; G4 −0.033 [−0.048, −0.005] | +0.00034 [−0.00052, +0.00131] | +0.00084 [+0.00028, +0.00146] | — |
| q3u Rc0.1_m − q3u Rc0.1 (metadata, bits charged) | +0.00021 [+0.00012, +0.00032] | +0.00038 [+0.00020, +0.00060] | +0.00050 [+0.00026, +0.00078] | +0.00060 [+0.00033, +0.00091] |
| A2_m − A2 (metadata) | −0.00004 [−0.00011, +0.00003] | −0.00007; G4 −0.003 [−0.007, −0.000] | −0.00004 | −0.00001 |

At 0.03 kbit/s A2 − q3uc is −0.00054 [−0.00136, +0.00034], G4 −0.029 [−0.047, −0.006].

**TOST, roll vs greedy (margin ±0.0005 AP, 90% interval):**
- A4 vs A3 (same objective and window): the 90% intervals lie within ±0.0002 at 0.03–0.12 kbit/s → **equivalent**.
- A4 vs A2 (greedy H1): 90% intervals up to [−0.00057, +0.00162] → not shown equivalent, and no difference shown.
- v2, R0 (p2merged2), roll-H3 vs greedy: 90% intervals up to [−0.00031, +0.00118] → not shown equivalent.

**Reading by the §1c rules:**
- The receiver takes almost all of the gain: +0.023 AP for every policy.
- The output gate (A1) adds nothing. The new objectives add nothing (sn7 sends exactly as v2).
- The H3 window with a terminal value (A3) does not differ detectably from A2.
- Rollout adds nothing over greedy on the same window (equivalent).
- So information-state planning beyond greedy is not shown to contribute on its own.
- What remains is the planner-vs-q3u difference on the same receiver: +0.001 to +0.002 AP at 0.10–0.12 kbit/s (CI > 0).
  At ≤ 0.05 kbit/s the planner is below q3uc on G4.
- Communication itself is small next to the receiver effect: under Rc0.1 the best planner point is +0.0036 AP over
  own view (G4 0.126 → 0.244), against +0.023 from the output score alone.
- Metadata helps q3u slightly (+0.0002 to +0.0006, CI > 0), not the planner.

### 2e. future_obs / future_both at overlapping rates (v2 code, R0; p2d added to the merged analysis)

| contrast | 0.03 | 0.05 | 0.08 | 0.10 |
|---|---|---|---|---|
| future_obs − objt (roll-H3) | +0.00062 [+0.00035, +0.00089] | +0.00093 [+0.00054, +0.00137] | +0.00056 [+0.00004, +0.00128] | +0.00028 [−0.00010, +0.00073] |
| future_both − objt | +0.00078 [+0.00033, +0.00132] | +0.00123 [+0.00080, +0.00176] | +0.00105 [+0.00054, +0.00172] | +0.00080 [+0.00038, +0.00128] |
| future_both − future_obs | +0.00016 [−0.00010, +0.00051] | +0.00030 [+0.00005, +0.00055] | +0.00049 [+0.00023, +0.00075] | +0.00052 [+0.00023, +0.00078] |

- Privileged forecasts are worth about +0.0006 to +0.0012 AP over the causal forecast at matched rate.
- The realised delivery delays (future_both) add +0.0003 to +0.0005 on top at 0.05–0.10 kbit/s.
- These are diagnostic upper references, not deployable arms.

### 2f. Latency and search regret

Latency was measured in one process on 2 scenes, with WSL otherwise idle (load 1.0). PRef was still running on other
host cores.

| arm | ms per decision, mean | p95 |
|---|---|---|
| q3u | 111–239 | 180–391 |
| A2 greedy | 730–1,708 | 1,526–3,679 |
| A3 greedy-H3 + tail | 915–1,984 | 1,910–4,088 |
| A4 roll-H3 + tail | 6,006–12,433 | 11,851–28,448 |

- Frames are about 0.5 s apart, so only q3u fits a frame in this Python implementation.
- **Exhaustive H3 search** (3 scenes, 100 decisions each, model units):
  - greedy-H3 picks the ex action in 78–87% of decisions, roll in 75–82%;
  - mean model regret is greedy 0.03–0.08 vs roll 0.07–0.13.
  - Roll is not closer to the exhaustive optimum than greedy.

### 2g. Limitations

- One set of 12 evaluation scenes is used both for the objective choice (PAIR) and for the ablation. This is design
  stage; val is reserved until the design is locked.
- The A2 objective deviates from §1c (sn7 instead of Ow), by the declared rule.
- The terminal value was not tuned (g = 0.7, 6 frames).
- Latency is from Python on one core, not an optimised implementation.
