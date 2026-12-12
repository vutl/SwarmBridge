# ISWM planner v2: design-stage diagnostics (12–13/12/2026)

This report follows the external review of 290c75e8, which asked for six things:
- a check of beam pruning;
- an aligned risk objective;
- separate physical, content and receiver models;
- a causal in-flight belief;
- matched-rate evaluation against Q3 under the same uplink;
- a report of horizon, latency, AP, G4 and tracking.

The planner v2 code is 4523abf1, with fixes in be048654. Everything here uses **train scenes** (12 scenes: sorted, stride 12). Val is for after the design is locked; test is untouched. The 68-run pilot (290c75e8) remains exploratory.

## 1. What planner v2 is

| Component | v1 (290c75e8) | v2 |
|---|---|---|
| In-flight packets | realised arrival frame copied into the planner (leak) | planner gets `(sent frame, packet)` only; remaining delay sampled conditional on non-arrival; test `test_inflight_belief_ignores_realised_arrival` |
| Risk | one-sided nearest-estimate distance | expected GOSPA-style set risk (p = 1, c = 4 m, α = 2, one-to-one assignment); unmatched estimates and duplicates penalised; targets = noisy-or existence clusters of the fleet's causal tracks |
| Existence | none | LR on track features, fitted out-of-fold on train logs (121,529 rows, held-out-scene AUC 0.924, Brier 0.087) |
| Content model | CV-planned, OBJ-T-executed | step 0 uses the exact executed OBJ-T content; later steps use the selected physical model (cv / objt); execution always sends OBJ-T |
| Search | beam W2 over shortlist 4, pruning before rollout | `greedy` (one decision then SKIP), `roll` (each first action + base-policy continuation, no pruning), `ex` (exhaustive over per-step shortlists), `beam` (W2 / W8); ties broken by priority, SKIP last |
| Rate | fixed cap | λ·bits in the objective; matched actual-rate interpolation (no extrapolation), scene bootstrap 1000 |
| Baselines | Q3 with 20 links (not comparable) | `q3u` / `q3uc`: same single uplink, same content, largest Mahalanobis discrepancy to the receiver's projected set, threshold sweep |

Every UAV acts as the receiver in turn (5 per scene), and all arms share common random numbers. **Information access:** the scheduler sees all senders' current local tracks and the receiver's message table. This centralised access is not charged; it applies equally to q3u / q3uc and the planners.

## 2. Runs

| Tag | Scenes | Arms | Wall |
|---|---|---|---|
| p2a | 12 | 20: O-OBJT; q3u T0/9.21/25/100; q3uc T9.21/25; greedy L0/3e-4/1e-3; roll-objt H3/H5/H10 (L0), H3 L3e-4/1e-3; roll cv/future_obs/future_both H3; beam W2/W8 | 15,014 s, 5 procs |
| p2ex | 3 (stride 47), shortlist 2 | O-OBJT, ex-objt-H3, roll-objt-H3; `PLAN_COMPARE` records the roll / greedy choice at every exhaustive decision | 389 s |
| p2b | same 12 | 12 arms re-run with the fixed `future_both` and alignment logging | 6,427 s |
| p2c | same 12 | denser grid: greedy and roll-H3 at λ 3e-5 / 1e-4; q3u T50; q3uc T50/T100 | 3,039 s |

**Determinism check:** the 132 scene × arm runs repeated in p2b that had no code change reproduce p2a's actions and bits exactly (132/132).

**Bug found and fixed (be048654):** after the causal in-flight change, `future_both` was identical to `future_obs` (identical actions in every p2a scene). It now receives the realised delays for in-flight and new packets. This is a privileged diagnostic only. Test: `test_realised_delays_only_for_future_both`. The numbers below use the fixed version from p2b.

## 3. Pruning and horizon diagnostics

**Action identity.** In v1, H3 = H5 = H10 in 8/8 scene × kind pairs. In v2:

| Pair | Scenes with identical action sets | Mean Jaccard of action sets |
|---|---|---|
| roll H3 vs H5 | 0/12 | 0.48 |
| roll H3 vs H10 | 0/10 | 0.40 |
| roll H5 vs H10 | 1/10 | 0.68 |
| greedy vs roll H3 | 0/12 | 0.38 |
| roll H3 vs beam W2 | 0/10 | 0.24 |
| beam W2 vs W8 | 0/10 | 0.33 |
| q3u T9.21 vs greedy | 0/12 | 0.04 |

**Ties:** about 1% of decisions (e.g. roll H3: 13 / 1,200).

**Exhaustive agreement** (p2ex, 300 decisions, shortlist 2, `ex` enumerates fixed per-step shortlists from the root state):

| Policy | Same first action as `ex` |
|---|---|
| roll H3 | 254/300 = 84.7% (per scene 90 / 84 / 80) |
| greedy | 269/300 = 89.7% (per scene 92 / 93 / 84) |

Greedy agrees with exhaustive search more often than rollout does. One reason: the rollout's base-policy continuation (threshold 9.21) differs from the exhaustive continuation. On these 3 scenes, ex vs roll gives AP 0.196 vs 0.196 and G4@p 0.199 vs 0.182 (small sample, not a contrast).

**Decision latency** (mean / p95 per decision, 5 parallel processes on 6 CPUs):

| greedy | roll H3 | roll H5 | roll H10 | beam W2 | beam W8 | q3u |
|---|---|---|---|---|---|---|
| 0.75 / 1.4 s | 3.5 / 7.4 s | 5.2 / 11.1 s | 4.3 / 8.6 s | 1.4 / 2.7 s | 3.2 / 6.6 s | 0.39 / 0.61 s |

All are far above the frame interval (~0.5 s) except q3u. Most q3u time is building the forecast, which every arm pays.

## 4. Matched actual-rate results

Merged p2a + p2b + p2c, 12 train scenes, scene bootstrap 1000, linear interpolation within each family's measured range. Contrasts are AP [95% CI] and G4 recall at matched precision.

**Absolute operating points:**

| Arm | kbit/s per rx | AP | G4@p |
|---|---|---|---|
| O-OBJT | 0 | 0.21964 | 0.126 |
| q3u T0 / T9.21 / T25 / T50 / T100 | 0.187 / 0.132 / 0.095 / 0.064 / 0.034 | 0.22177 / 0.22163 / 0.22133 / 0.22106 / 0.22069 | 0.199 / 0.198 / 0.190 / 0.183 / 0.167 |
| q3uc T9.21 / T25 / T50 / T100 | 0.118 / 0.078 / 0.051 / 0.029 | 0.22184 / 0.22138 / 0.22113 / 0.22065 | 0.201 / 0.191 / 0.184 / 0.165 |
| greedy L0 / 3e-5 / 1e-4 / 3e-4 | 0.178 / 0.128 / 0.073 / 0.021 | 0.22352 / 0.22285 / 0.22107 / 0.21996 | 0.239 / 0.222 / 0.165 / 0.132 |
| roll H3 L0 / 3e-5 / 1e-4 / 3e-4 | 0.157 / 0.121 / 0.077 / 0.035 | 0.22329 / 0.22300 / 0.22165 / 0.22023 | 0.231 / 0.228 / 0.191 / 0.147 |
| roll H5 / H10 (L0) | 0.135 / 0.121 | 0.22282 / 0.22228 | 0.223 / 0.203 |
| roll cv H3 | 0.103 | 0.22233 | 0.210 |
| roll future_obs / future_both H3 | 0.117 / 0.116 | 0.22292 / 0.22344 | 0.231 / 0.244 |
| beam W2 / W8 | 0.166 / 0.172 | 0.22352 / 0.22351 | 0.235 / 0.238 |

**Contrasts at matched rate:**

| Contrast | 0.05 | 0.08 | 0.10 | 0.12 | 0.15 |
|---|---|---|---|---|---|
| roll H3 − q3u | −0.00016 [−0.00080, +0.00038] | +0.00053 [−0.00043, +0.00130] | **+0.00098** [+0.00030, +0.00166] | **+0.00144** [+0.00079, +0.00217] | **+0.00156** [+0.00087, +0.00234] |
| greedy − q3u | −0.00033 [−0.00125, +0.00064] | +0.00008 | +0.00057 [−0.00036, +0.00152] | **+0.00107** [+0.00018, +0.00188] | **+0.00148** [+0.00084, +0.00221] |
| roll H3 − q3uc | −0.00038 [−0.00087, +0.00016] | +0.00033 | **+0.00071** [+0.00028, +0.00126] | (q3uc max 0.118) | – |
| roll H3 − greedy | +0.00017 [−0.00041, +0.00070] | +0.00044 [−0.00048, +0.00133] | +0.00041 [−0.00034, +0.00110] | +0.00037 [−0.00034, +0.00116] | +0.00008 [−0.00043, +0.00060] |
| q3uc − q3u | +0.00022 [−0.00008, +0.00047] | +0.00020 | +0.00027 [−0.00019, +0.00069] | – | – |

G4@p for roll H3 − q3u: −0.013 / +0.006 / +0.017 / +0.029 / +0.032 at the five rates.

**Single-point families against roll-objt H3 at their own rate:**

| Contrast | Rate | AP | G4@p |
|---|---|---|---|
| roll H5 − H3 | 0.135 | −0.00030 [−0.00063, −0.00000] | −0.005 |
| roll H10 − H3 | 0.121 | −0.00071 [−0.00155, −0.00011] | −0.022 |
| roll cv − objt | 0.103 | −0.00011 [−0.00050, +0.00039] | +0.000 |
| future_obs − objt | 0.117 | +0.00005 [−0.00027, +0.00040] | +0.009 |
| future_both − objt | 0.116 | **+0.00060** [+0.00019, +0.00098] | +0.023 |

`future_both` vs `future_obs` and beam vs roll could not be compared at matched rate: no common measured rate, and no extrapolation. Raw points are in the table above (beam ≈ greedy L0 at a similar rate).

**Sensitivity to grid density.** With p2a's sparse λ grid alone, "cv > objt" (+0.00039) and "future_obs > objt" (+0.00063, CI > 0) appeared. With the denser grid both vanish. The sparse interpolation had underestimated a concave curve. These are not findings.

**Reading:**
1. At 0.10–0.15 kbit/s per receiver, the risk-based planners (greedy and roll H3) beat the same-uplink q3u baseline by +0.001 to +0.0016 AP and +0.017 to +0.032 G4@p. Below 0.08 there is no difference.
2. Multi-step rollout adds nothing over greedy at any rate.
3. Longer horizons are slightly worse than H3 (H10: −0.0007 AP, −0.022 G4).
4. Knowing realised delivery delays (`future_both`) helps (+0.0006 AP). Knowing future observations alone (`future_obs`) does not.

Absolute effects are small: the whole O-OBJT → best gap is about +0.004 AP. Most of the effect is in G4 (objects that only other UAVs have seen).

## 5. Objective-to-metric alignment

p2b + p2c log, per frame:
- `rhat`: the planner's causal risk of the executed receiver set;
- `rgt`: the same formula against GT;
- standard GOSPA parts against the GT the fleet has causally seen (G1–G4): missed, false, and localisation. False estimates are split into near (within c = 4 m of some GT) and far.

GT is used only in this scoring.

| Arm | kbit/s | AP | G4@p | rhat | GOSPA reach | GOSPA w/o far false | missed | false near / frame | false far / frame |
|---|---|---|---|---|---|---|---|---|---|
| O-OBJT | 0 | 0.21964 | 0.126 | 0.551 | 1.822 | 1.223 | 0.113 | 7.48 | 15.12 |
| q3u T100 | 0.034 | 0.22069 | 0.167 | 0.563 | 1.848 | 1.223 | 0.105 | 7.53 | 15.78 |
| roll H3 L1e-4 | 0.077 | 0.22165 | 0.191 | 0.564 | 1.842 | 1.215 | 0.103 | 7.55 | 15.82 |
| q3u T9.21 | 0.132 | 0.22163 | 0.198 | 0.584 | 1.919 | 1.222 | 0.100 | 7.62 | 17.59 |
| roll H3 L0 | 0.157 | 0.22329 | 0.231 | 0.570 | 1.857 | 1.209 | 0.096 | 7.63 | 16.37 |
| greedy L0 | 0.178 | 0.22352 | 0.239 | 0.577 | 1.867 | 1.210 | 0.095 | 7.66 | 16.60 |
| q3u T0 | 0.187 | 0.22177 | 0.199 | 0.600 | 1.940 | 1.223 | 0.099 | 7.66 | 18.10 |
| future_both H3 | 0.116 | 0.22344 | 0.244 | 0.554 | 1.831 | 1.205 | 0.097 | 7.57 | 15.82 |

Full table for 19 arms: `runs/swarmwm/planning2/p2bc_align.json`.

**Arm-level Spearman across 19 arms.** Lower risk should mean a higher metric, so a negative value is aligned.

| Risk measure | AP | G4@p | G3@p | F1 |
|---|---|---|---|---|
| planner rhat | **+0.41** | **+0.36** | −0.15 | −0.29 |
| GT GOSPA (reachable) | +0.34 | +0.33 | −0.30 | −0.38 |
| GT GOSPA without far-false term | −0.76 | −0.72 | −0.85 | −0.90 |
| missed fraction | −0.98 | −0.97 | −0.53 | −0.55 |
| far-false estimates per frame | +0.57 | +0.57 | −0.15 | −0.21 |

**Frame level:** within each arm, Spearman(rhat, per-frame GT GOSPA) = 0.78–0.80. rhat tracks scene and frame difficulty, but it ranks policies the wrong way.

**What this shows:**
- Communication reduces misses (0.113 → 0.095) but adds **far** false estimates (15.1 → up to 18.1 per frame). Near duplicates barely change (7.48 → 7.66).
- GOSPA counts every far estimate as a full false (c/2). AP ranks by confidence, and these estimates have large variance and score low, so AP is barely hurt.
- The planner's own risk has the same structure, so across policies it rewards sending less: O-OBJT has the lowest rhat. Yet at λ = 0 the planner sends.

**Hypothesis (to test, not yet shown):** the planner does not see the cost of a message over its lifetime.
- A received estimate is kept and dead-reckoned for MEM_S = 5 s.
- The planning window is H3 + 2 tail frames, about 2.5 s.
- For k > 0, the targets are predicted from the same sender tracks with the same motion model as the message content. Inside the window, message and target therefore agree by construction, and drift is never seen.
- The benefit is counted now; the drift cost (a far false estimate until expiry) falls mostly outside the window.
- This is consistent with H5 and H10 being worse, not better: a longer window over the same misaligned risk adds more predicted agreement without the corresponding uncertainty.

## 6. Status against the review

| Review item | Status |
|---|---|
| Exact H3 = H5 = H10 identity | resolved (0/12 identical) |
| Exhaustive agreement | 84.7% (roll), 89.7% (greedy), small instances |
| Rollout before pruning, greedy candidate | implemented (`roll`, `greedy`) |
| Synthetic delayed-benefit case | unit test, all four search modes keep the delayed benefit |
| False / duplicate penalties | implemented, but alignment shows the far-false term dominates and is misaligned with AP / G4 |
| Risk vs downstream | measured (§5): misaligned at arm level |
| Physical / content / receiver separation | content = executed OBJ-T at step 0; the receiver transition still dead-reckons for 5 s without a drift model |
| Causal in-flight belief | implemented and tested; realised delays only in the `future_both` diagnostic |
| Matched-rate, same-uplink Q3 | done (§4); q3u / q3uc |
| Tracking metrics | not yet (GOSPA parts only; no ID-switch / MOTA) |
| Charge centralised information access | not yet |

## 7. Next steps (proposed, train scenes only)

1. **Aligned receiver transition and terminal cost.**
   - Fit an empirical drift model on train: the probability that a dead-reckoned estimate of age a lies more than c from its object, by object class / speed.
   - Use it for (i) target uncertainty at k > 0, so a message and its target no longer agree by construction, and (ii) a terminal cost: the expected far-false penalty of each live received estimate over its remaining memory.
   - Check alignment again (§5 Spearman of rhat vs AP / G4 / F1) before any return comparison.
2. **Confidence-weighted set risk.** Weight unmatched estimates by an extraction weight from their variance or existence, as in confidence-ranked AP, and compare the alignment of the two risks.
3. **Receiver output gate.** Drop received estimates beyond age a* or variance v*. This is a receiver-side change that applies to all arms, tuned on train, to separate "send better" from "keep less".
4. **Base policy and latency.** Make the rollout base policy λ-aware; use the greedy result as the base (greedy agrees with exhaustive more often). Target under 0.5 s per decision before val.
5. Tracking metrics (ID switches) and an explicit cost for centralised information access, before the val run.

## Files

- Code:
  - `swarmbridge/experiments/swarmwm/w0/planning2.py`, `test_planning2.py` (11 tests), `plan2_analyse.py`, `plan2_align.py`
  - `coverage2.py` (`--load` accepts several dumps)
- Scripts in `runs/swarmwm/scripts/`:
  - `plan2_chain.sh`, `plan2b_chain.sh`, `plan2c_chain.sh`
  - `plan2_analyse.sh`, `plan2_merged.sh`, `fit_exist.sh`
- Results in `runs/swarmwm/planning2/`:
  - `p2a.json`, `p2a_matched.json`, `p2b.json`, `p2c.json`, `p2ex.json`, `p2merged_matched.json`, `p2bc_align.json`
  - `*_actions/` (per scene × arm diagnostics)
- Logs: `runs/swarmwm/logs/plan2_*.log`
- Dumps (outside git): `/home/uservutl/work/swarmwm/w0/planning2_<tag>.pkl.gz`
