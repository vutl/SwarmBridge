# PRef pref6: on-demand sensing (PROBE) competing with SEND / SKIP — DRAFT pre-registration

Status: DRAFT (16/12/2026), not frozen, nothing launched. Code `swarmbridge/experiments/swarmwm/a1/pref6.py`,
tests `test_pref6.py` (written before any run), driver `pref6_plan.py`, runner `runs/swarmwm/scripts/pref6_plan.sh`.
Base design: `reports/phases/2026-12-07_swarmwm/a1-2-pref-design.md` §9 (redesigned 15/12), updated by the 16/12 privileged
decomposition (privdec) and by workstream 4 of the 16/12 review of ac5c3395.

## 1. Question

C0c (pref5 ROLL1 with the observation-aware continuation) recovers a median 8.6% of the privileged current-state gap
(PRIV − C0). The 16/12 privdec run says which current-state part is worth most: Shapley shares of the PRIV gain
**F 79% / v 15% / w 5%** (median), with near-zero interactions. F is worth exactly 0 at all 21 R3 (i.i.d.) points,
where v carries the gain (up to +0.04 at K4/K6). The question: **can a sender buy some of that information online
by spending slot opportunities and budget on probes, and which information (link state vs receiver knowledge vs
both) pays?** C0c is the comparator throughout.

## 2. Model (as implemented; deviations from §9 marked ▲)

One action per sender and slot: SKIP, SEND_k, PROBE_k (k = channel / component).

- **Occupancy.** A probe occupies the sender's slot. No fact is sent by that sender in that slot (tested).
- **Prober cost.** κ_p is charged to the prober's budget (float budget).
- **Budget rule ▲ (new parameter, open question 1).** Sends always cost 1 and probes κ_p. Three rules:

  | rule | a send needs | first probe | probes 2…1/κ_p | without probes |
  |---|---|---|---|---|
  | `strict` (§9) | left ≥ 1, initial left = K | costs a whole send (4 − 1/16 leaves 3 sends) | free | = C0c |
  | `credit` | left > 0 (the last send may overdraw by < 1) | free | free until the spend reaches 1 | = C0c |
  | `dither` (proposed main) | left ≥ 1, initial left = K + U, U ~ Unif[0, 1) per (episode, agent), stream `[seed, 63]` | a spend s < 1 costs a send w.p. s | proportional in expectation | = C0c (floor(K + U) = K) |

  All three are bit-identical to C0c without probes (tested). The rule is decisive:
  - under `strict` the mini DP gives exactly zero probe value in every cell checked;
  - under `credit` the smoke probes cost almost no sends (spend 0.46 < 1: sends 3.98 vs C0c 3.99).

  The sender knows its own U, as it knows its budget, so the decision sees the exact lumpy cost. Averaged over episodes, the cost is proportional.
- **Probe guard ▲.** A probe is allowed only if it leaves at least one send (floor / ceil of left − κ_p ≥ 1 under strict / credit). A probe that removes the last send cannot change J, so it is weakly dominated.
- **Forward leg.** The probe is decoded iff the forward link of channel (a, k) delivers in slot t, using the same uniform as a fact packet (`ok_ch`).
  - If it is not decoded, it is detected (energy / pilot) with probability d_F: d_B in Bad, d_G in Good.
  - ▲ d_G = 0 by default. The §9b formula and the §9e test ("e_bad = 1, d_B = 0 ⇒ no Bad report") imply this, but the §9b text says "always detected in Good".
  - This only matters when a Good-state probe is not decoded (e_good = 0.01). d_G is a parameter; the tests cover d_G > 0.
- **Reverse leg.** The receiver replies in the same slot over r → a. That link is the forward link of the partner channel (P_A, P_K): an independent GE chain R, with no reciprocity.
  - The reply is lost with probability e_{R_t}.
  - The responder needs ≥ κ_r of budget, else it does not reply. A reply attempt costs it κ_r.
  - If two senders probe the same responder in one slot, they are charged in a fixed order (agent, then channel).
- **Outcomes** {G, B, N}:
  - P(G | F, R) = (1 − e_F)(1 − e_R);
  - P(B | F, R) = e_F d_F (1 − e_R);
  - N is the rest.

  They are used at t + 1, or at t + 2 in the delay-2 variant.
- **Reply content.** The receiver's held version v of component k and held other component w at the probe slot, pre-delivery (the time index of a receipt).
- **Probe kinds.** These are information sets for the sender's filter, not different packets.

  | kind | the filter uses |
  |---|---|
  | **L** | the outcome likelihood P(o \| F, R) only |
  | **K** ▲ | (v, w) when a reply arrives |
  | **J** | both (the physical probe) |

  ▲ **K is an ablation with state-independent delivery.** Each leg arrives with the stationary mean link reliability p̄ = Σ_F π_F (1 − e_F) (0.703 at R5b4, 0.7 at R3), independently of F and R. Arrival then carries no link information, and ignoring it is exact Bayes.

  The first implementation used physical arrival and simply ignored it in the filter. The mini DP exposed that: the K-probe value exceeded the free-knowledge bound OPT_K (13.507 > 13.447), because ignoring a state-dependent arrival is not a valid information set. A test now enforces OPT_probe(K) ≤ OPT_K.
- **Filter.** `Filter6` keeps the exact joint b(F, R, v, w) per (episode, sender, channel), using pref5's operations plus:
  - the R chain;
  - receipt arrival as an R likelihood. Missing receipts stay uninformative (MAR), as in pref5;
  - exact conditioning on probe outcomes;
  - exact delay 2: the conditioned copy is propagated alongside and swapped in one step later.

  Rows never conditioned on a probe outcome decide with pref5's Filter, which has the identical (F, v, w) marginal. This keeps "never" bit-identical to C0c (tested).
- ▲ **No dominance shortcut.** §9e's "κ_p ≥ 1 ⇒ PROBE dominated by SEND" is not valid in this model: a send's delivery is revealed only through receipts (probability ρ), whereas a probe's outcome always returns. It is replaced by the tests in §7.
- **Not modelled.** No collisions or interference between a reply and the responder's own send in the same slot (PRef has no MAC). Budget is per agent and shared by its sends, probes and replies.

## 3. What the privileged decomposition does and does not say

PRIV / P_F / P_v / P_w give the decision exact *current* state at every slot, for free, without using a slot. Probes
give *one-slot-old* (or two-slot-old), noisy, costly, slot-consuming information on one channel at a time.
**The privdec numbers motivate sensing and suggest where to look. They are NOT an achievable bound, and NOT an upper
bound on pref6 either.** The PRIV arms use the C0 (open-continuation) planner, while pref6 uses C0c. Neither is a
certified optimum.

How the parts map to probe kinds:

| privdec part | share (median) | probe kind that targets it | caveat |
|---|---|---|---|
| F (forward link state) | 79% (R5b4); 0 at R3 | L (and J) | probes reveal F_{t}, the decision needs F_{t+1}; the burst memory (GE, burst 4) is what carries it over |
| v (receiver's held version of k) | 15%; largest in R3 | K (and J) | reveals v_t pre-delivery; a switch or delivery at t changes it |
| w (receiver's other component) | 5% | K, J (content) | small; included for completeness |
| R (reverse link) | not in privdec | L, J | needed to interpret N outcomes; no direct value for sends |

Prediction from the table (not a gate): L/J value concentrated at R5b4 points; L value exactly 0 at R3 (F, R
degenerate); K value, if any, largest at R3 with K ≥ 4.

## 4. Policies (all on top of the C0c send policy)

| name | rule |
|---|---|
| never (= C0c) | no probes |
| PER(P) | at t ≥ 1 with t mod P = 0, probe the alternating channel, overriding the base action (guard permitting) |
| UTF(lo, hi) | if C0c would SEND_k and P(F_k = Bad) ∈ [lo, hi], probe k instead (§9c S-EVT); ▲ cooldown: not if k was probed in the last 2 slots |
| UTV(lo, hi) | if C0c would SEND_k and P(receiver already holds the current version) ∈ [lo, hi], probe k instead; same cooldown |

▲ Without the cooldown, the trigger re-fires after an N outcome (the belief stays in the window) and replaces every send by a probe. In the mini DP this costs 13.38 → 9.43, and in the first smoke UTF made 7.7 probes per agent. The cooldown keeps the heuristic baseline from being weak by construction.
| EVSI | see below |
| ROLL | see below |

- **EVSI (myopic value of sample information).**
  - VoI_k = E_o[max_a Q(b_o, a)] − max_a Q(b, a). Q uses C0c rollouts with common random numbers.
  - Outcomes are enumerated per kind. Content is coarsened to the stale bit; a garbling, so VoI is not overstated.
  - Probe the best k iff VoI_k − (Q_best − Q_SKIP) − (κ_p + κ_r) λ̂ > 0.
  - λ̂ = V(left) − V(left − 1) from the same rollouts. It is the prober's own shadow price, also used for κ_r: a documented approximation.
- **ROLL.**
  - ROLL1 over {SKIP, SEND_k, PROBE_k}.
  - Particles: (F, v, w) are drawn as in C0c, and R | (F, v, w) from b(F, R, v, w).
  - The outcome is sampled per particle and updates the continuation belief q(F, stale) at t + 1 (or t + 2):
    - link kinds: by P(o | F) with R marginalised at the decision;
    - knowledge kinds: by revealing the particle's stale bit when a reply arrives.
  - SEND / SKIP root values are bit-identical to rollout5 (tested).
  - The continuation inside rollouts is send-only and uses the number of sends still possible (floor / ceil of the budget under strict / credit).
- **Reduced exact DP** (`MiniSolver6`): PRef-mini with PROBE.
  - Setting: one sender, one receiver, two facts, belief over (F, s1, s2) with 8 states, receipts w.p. ρ, T = 10.
  - Reduction: the reverse link is i.i.d. with loss e_rev, so the belief stays 8-dimensional, with no R chain. Probe outcomes and receipts both concern the slot-t state and are applied before delivery and transition.
  - It gives exact OPT with probes and exact values of never / PER / UT-F / EVSI on the mini model.

## 5. Grid

- **Points.**
  - main: the 12 R5b4 points of §9d (hazards (0.03, 0.03), (0.06, 0.06), (0.12, 0.03), (0.24, 0.06) × K ∈ {2, 4, 6});
  - plus 4 R3 points (same hazards, K = 4).
  - **No-value controls:**
    - every L-kind arm at R3. F and R are degenerate there, so link information is worth exactly 0 and any dJ must be ≤ 0 (pure cost);
    - the IID rows of the mini DP, where OPT with L-probes = OPT without (tested);
    - κ_p = ∞ (never) on the same seeds.
- **Costs (main).** κ_p = 1/16, κ_r = 0, d_B = 0, delay 1, budget `dither` (proposed). Plus ROLL_J at κ_p = 1/4.
- **Main arms (per point).**
  - refs: C0c, nocomm, P_F, P_v, P_Fvw;
  - sensing: ROLL_L, ROLL_K, ROLL_J, EVSI_J, EVSI_K, UTF_J, UTV_K, PER_J, ROLL_J_k4.
- **Pilot tuning** (25M seeds, 2 × 500 episodes):
  - PER P ∈ {2, 4, 8};
  - UTF / UTV windows (lo, hi) ∈ {(0.1, 0.5), (0.2, 0.8), (0.05, 0.95)};
  - for kinds J and K, per point;
  - pick the highest pilot J; ties go to the first entry.

  EVSI and ROLL have no tuned parameters (base continuation = 0d tuned base, M = 256).
- **Variants** (4 points: (0.12, 0.03) K4, (0.24, 0.06) K4 and K2 in R5b4; (0.24, 0.06) K4 in R3):
  - ROLL_J at κ_p ∈ {1/32, 1/8, 1/2};
  - ROLL_J and EVSI_J with κ_r = κ_p (responder pays);
  - ROLL_J and EVSI_J with d_B = 0.5 (Bad detection);
  - ROLL_J and EVSI_J with delay 2;
  - ROLL_J and EVSI_J with budget `strict` (the §9 rule); ROLL_J with budget `credit`.
- **Mini DP grid.**
  - regimes GE / IID, h ∈ {0.05, 0.1, 0.2}, K ∈ {2, 3};
  - kinds L / K / J, κ_p ∈ {0, 1/16, 1/4, 1/2}, d_B ∈ {0, 0.5} (link kinds), budget dither (mean over 4 offsets u = 1/8, 3/8, 5/8, 7/8) / strict / credit;
  - e_rev = 0.3 (GE) or the i.i.d. loss (IID).
- **Not in this draft:** the full §9 κ grid {0, 1/32, 1/16, 1/8, 1/4, 1/2} × κ_r × d_B × kinds × all policies (too costly, see §9). S-LR (learned rule) is left for after the main results.

## 6. Seeds

- **Confirmatory:** 24,000,000 + 10,000 b + e, b = 0..4, e = 0..1999.
- **Pilot / tuning:** 25,000,000 + 10,000 b + e (b = 0, 1; e < 500).
- **Smoke:** 12,970,000 (smoke range, never used for results).
- The rollout streams are as in pref5 (ROLL_STREAM 31, observation stream +500,000). The probe outcome streams for ROLL use +700,000. The physical probe uniforms are `[seed, 61]` (detection) and `[seed, 62]` (reply loss), so common random numbers hold across arms.

## 7. Tests (written before any run; `test_pref6.py`, 49 tests)

1. never-probe, and every policy with κ_p = ∞ (under both budget rules), reproduce pref5 C0c on the same seeds, bit for bit (J, sends, stale, receipts, send log). Covered: R5b4, R3, R5b4 with ε 0.2; all policies.
2. Adding probe roots leaves the rollout values of SKIP / SEND bit-identical to rollout5 (kinds L/K/J, delay 1/2).
3. Probe outcome frequencies match the closed form by Monte Carlo (400k draws per (F, R); three (d_B, d_G) settings). With e_bad = 1 and d_B = 0 there is never a B report. A reply requires an attempt. K-kind arrival frequency = p̄², independent of the state.
4. The posterior after one probe matches Bayes by enumerating the physical events (decode / detect / reply), for kinds L/K/J and all outcomes and contents.
5. A three-probe sequence: the Filter6 (F, R) posterior equals path enumeration. Delay 2 equals delay 1 one step later.
6. A knowledge probe with perfect links gives b(v), b(w) degenerate at the truth (K and J).
7. Delay 2: the report changes nothing at t + 1, and at t + 2 equals the delay-1 belief propagated.
8. Budget accounting is exact: left = K − sends − κ_p·probes − κ_r·replies-paid. Under strict it is never negative; under credit it is > −1 with sends ≤ K. Outcome counts add up. A responder without budget never answers. The UT cooldown holds (no re-probe on a channel within cd slots).
9. A probe never sends a fact in the same slot, and there is at most one action per sender and slot.
10. Causality: future channel draws, switches, receiver noise and probe uniforms changed after t0 leave all actions up to t0 unchanged.
11. Mini DP:
    - the no-probe solver equals pref_mini OPT (GE, IID; strict and credit);
    - OPT_noprobe ≤ OPT_probe ≤ OPT_KL;
    - OPT_probe(K) ≤ OPT_K;
    - IID + L: OPT_probe = OPT_noprobe;
    - every rule ≤ OPT_probe.

Result: `test_pref5.py` + `test_pref6.py` 66/66 pass (pref5 17, pref6 49). pref5.py was not modified.

### 7b. Preliminary checks (smoke / single mini cells; not results)

Mini DP, GE, h = 0.1, K = 2, T = 10, e_rev = 0.3, d_B = 0.5:

| setting | OPT_noprobe | OPT_probe | EVSI | PER(5) | free-info bounds |
|---|---|---|---|---|---|
| strict, any kind, κ_p 1/16 or 1/4 | 13.385 | 13.385 | 13.385 | ≤ 13.21 | OPT_K 13.447, OPT_KL 14.124 |
| credit, J, κ_p 1/16 | 13.385 | 13.560 | 13.457 | 13.335 | (gap closed by OPT ≈ 24% of KL) |
| credit, J, κ_p 1/4 | 13.385 | 13.505 | 13.385 | 13.335 | |
| credit, K, κ_p 1/16 | 13.385 | 13.409 | 13.393 | 13.323 | OPT_K bound: +0.062 |
| IID, credit, K, κ_p 1/16 | 13.414 | 13.459 | 13.447 | 13.357 | OPT_K bound: +0.118 |
| IID, any rule, L | = | = | = | | link info worthless (exact) |


## 8. Metrics and statistics

- **Per arm and point:**
  - J (primary);
  - sends per agent, probes per agent;
  - probe budget = (κ_p·probes + κ_r·replies) / N;
  - outcome counts G / B / N;
  - responder budget paid;
  - decision-time cost (ms per decision row, and wall time).
- **Contrasts:** dJ vs C0c (never-sense) and vs nocomm (for scale), paired by block.
- **Statistics:** as the pref5 factorial — 5 blocks × 2,000 episodes, 95% t interval with df 4 on block means; sign counts over points (CI > 0 / includes 0 / < 0).
- **Gap closed:** dJ / (P_Fvw − C0c), reported per point as a descriptive ratio only (see §3: not a bound).
- **Decision rules: none.** This is exploration (project rule: prototype first). What will be reported:
  1. whether any sensing arm has CI > 0 vs C0c at R5b4 points;
  2. whether L arms at R3 are ≤ 0, as they must be. A CI > 0 there would flag a bug;
  3. kind ranking L vs K vs J;
  4. EVSI / ROLL vs tuned heuristics;
  5. the costs of each in decision time.

## 9. Compute (to be filled from the smoke run; see the fork report)

The smoke stage records `dec_ms` and wall time per arm. The estimate is given per stage at 6 procs. If the main grid exceeds about 3 days at 6 procs, these cuts are taken first: drop EVSI_K, then ROLL_J_k4, then reduce M to 128 for sensing arms only (C0c stays M = 256; noted as a deviation).

## 10. Open design questions

1. **Budget rule** (decisive; needs a decision before the pilot). See the §2 table.
   - `strict` (§9) makes the first probe cost a whole send.
   - `credit` makes the first ~1/κ_p probes free.
   - `dither` is proportional in expectation and keeps the §9 send rule. It is proposed for main, with strict and credit as variants.
   - Alternatives: a separate probe budget (airtime units), or a reward-unit price μ·probes.
2. **K-kind definition.** State-independent delivery at the mean reliability (exact Bayes) vs physical delivery with the arrival ignored (not a valid information set; it inflated the DP). With state-independent delivery, K is a counterfactual ablation, not a protocol. J is the physical probe.
3. **EVSI Monte Carlo bias.** VoI = E_o[max Q(b_o)] − max Q(b) is estimated from rollouts on different beliefs. Common random numbers fix the streams, but not the particles, so maximisation over noisy values biases VoI upward.
   - The credit smoke has EVSI probing 7.3 times per agent with J slightly below C0c.
   - Mitigations: a margin, larger M for VoI, or particle-matched conditioning (importance weights on the same particles instead of resampling).
4. **d_G.** Is a Good-state probe that was not decoded detected? §9 text vs formula; default 0.
5. **Same-slot reply vs the responder's own send.** Currently no interaction.
6. **κ_r pricing in EVSI** uses the prober's λ̂. Should it use the responder's?
7. **Probe guard** (a probe must leave ≥ 1 send). Alternatives: no guard, or a guard only for heuristics.
8. **Coarsening.** The K-kind content is coarsened to the stale bit inside EVSI / ROLL; the full (v, w) is used only in the filter.
9. **Reference for "free information".** The pref5 PRIV arms use the C0 planner. A C0c-planner PRIV (P_*c) would be cleaner, at the cost of one more arm set.
10. **Mini DP UT rule** has no cooldown: the mini value function is Markov in the belief, so history-dependent rules are not expressible there.
