# W0 predictive uncertainty: why turning vehicles are under-covered, and which head to use — UAV3D val

Date 08/12. The test split is untouched. Code: `swarmbridge/experiments/swarmwm/w0/uncertainty.py` (+
`uncertainty_tables.py` for the tables). Scripts: `runs/swarmwm/scripts/w0u_main.sh`, `w0u_stage2.sh` (diagnostics; its
leave-one-town-out part crashed on an empty Town10 5 s bin), `w0u_loto.sh` (leave-one-town-out relaunch, finished
folds reused), `w0u_smoke.sh`. Results: `runs/swarmwm/w0/w0u_main.json`, `w0u_diag.json`, `w0u_loto.json`.
Checkpoints stay in WSL `~/work/swarmwm/w0/run_w0u/`.

## 0. Short answer

- **The turning under-coverage is not a head problem.** Nine predictive heads on the same OBJ-T backbone all give the
  same turning coverage after calibration (90% HPD region: 0.63–0.68 at 1 s, 0.73–0.77 at 3 s, 0.76–0.82 at 5 s).
  Mixtures, a full covariance, a Student-t and an MTP multimodal head do not move it (all differences vs the single
  Laplace within about ±0.03, most CIs include 0).
- **Context-dependent calibration does not move it either** (speed × causal turn rate × missed × young cells, fitted on
  the reserved scenes): Δ coverage on turning −0.014 … +0.001 at 1–5 s, CIs include 0 or are tiny.
- **Main cause: the turn is not visible in the causal inputs.** "Turning" is defined from the GT future. The share of
  turning pairs barely changes with the measured turn rate (5 s: 0.20 in the lowest tercile, 0.26–0.27 in the two
  upper terciles). Selecting cases by a large future heading change selects the tails of any forecast that cannot
  anticipate the turn. The GT-conditioned lateral "bias" (GT 5.6 m further into the turn at 5 s, 63% of the error) is
  mostly this selection effect: conditioned on causal features only, the model under-extrapolates a measured turn by
  0.3–0.8 m at 5 s, and a causal mean correction removes nothing (R² ≤ 0.003).
- **The model is already heteroscedastic in the right direction**: its predicted scale is 2.2× larger on turning
  pairs (median, 5 s) and ranks turning pairs with AUC 0.70–0.76. The true error ratio is 2.7×. So it widens, but not
  enough, because it cannot tell which slow-looking car will turn.
- **The round-2 "under-coverage by 7–12 points" was partly a statistic error.** The round-2 "90% coverage" required both
  per-axis 90% intervals at once; that box has nominal coverage 0.81, not 0.90, for independent axes. With the proper
  joint 90% HPD region, the raw single Laplace already covers 0.85–0.90 overall (section 3.1).
- **Recommendation for downstream: gmix3** (3-component full-covariance Gaussian mixture), with one global scale per
  horizon. It has the best NLL in both seeds (−0.13 … −0.32 nats vs the single Laplace, all CIs exclude 0, about +2%
  parameters), the same mean error, the same calibrated coverage, and it also gains on turning NLL (−0.27 … −0.53).
  Its components overlap (it is a better heavy-tailed shape, not a manoeuvre-mode model). If a single-component
  density is required, use the **Student-t** (NLL −0.05 … −0.13, flattest PIT). Do not use the single Gaussian
  (NLL +0.12 … +0.57, error +0.03 … +0.32 m).
- **Turning-specific uncertainty needs information, not a head**: either earlier manoeuvre evidence (map / lane
  topology, which UAV3D lacks in our inputs, or teammate views), or a planner that treats the reported 90% region as
  marginal and adds a margin for manoeuvres.
- **Unseen town: calibration does not transfer.** Leave-one-town-out: 90% coverage drops to 0.72–0.84 overall and
  0.48–0.58 on turning at 3–5 s (−0.06 … −0.18 vs a size-matched seen-town control, all CIs exclude 0), with 32–40%
  larger error. In UAV3D a town also fixes the frame interval (0.2 / 0.4 / 0.6–0.7 s), so this is a map + time-base
  shift (section 6).

## 1. Setup

**Data, split, backbone** — exactly as round 2 (`w0-lite-ha3.md` §1, §7):
- causal detection tracks, 532,165 train anchors (140 scenes) and 111,907 val anchors (30 scenes);
- 120 fit scenes for training; 20 reserved train scenes (every 7th scene id) used **only** for calibration;
- OBJ-T (2-layer Transformer, d = 64, ego + 8 nearest tracks of the same UAV), residual over KF-CV, 8 epochs,
  AdamW one-cycle, same sampling RNG for every head, 2 seeds;
- evaluation on all 962,738 val (anchor, future frame) pairs, in horizon bins 0.5 / 1 / 2 / 3 / 5 s ± 25%.

The single Laplace retrained here reproduces round 2 (5 s error 5.81 / 5.78 m vs 5.78 / 5.81 in round 2).

**Heads (arms).** Same backbone, same inputs; only the last linear layer changes.

| Arm | Head | Params | Trained by |
|---|---|---|---|
| 1 `lap1` | single per-axis Laplace (round-2 reference) | 79,236 | NLL, one random future per anchor per epoch |
| 3 `gau1` | single Gaussian, full 2×2 covariance (ρ) | 79,365 | NLL |
| 3 `stu1` | single bivariate Student-t, full 2×2 scale, per-case df | 79,494 | NLL |
| 4 `lmix2/3` | 2 / 3-component per-axis Laplace mixture, weights per (context, horizon) | 80,010 / 80,655 | mixture NLL |
| 4 `gmix2/3` | 2 / 3-component full-covariance Gaussian mixture | 80,268 / 81,042 | mixture NLL |
| 5 `mtp3` | MTP-style: 3 mode trajectories (Laplace, function of horizon) + one mode probability per anchor | 80,463 | all future frames per anchor; relaxed WTA on ADE (ε = 0.05) + CE on the winning mode |
| 5 `mtp1` | same recipe, 1 mode (controls for the all-frames recipe) | 79,301 | same |

The MTP head was run although arm 4 showed little modal structure (section 4), so that "multimodal trajectory head"
is tested directly and not inferred.

**Calibration (fitted on the 20 reserved scenes, applied to val).** One multiplicative factor on every scale
parameter of the density (means and weights fixed):
- `raw`: none;
- `glob`: one factor per horizon bin (round-2 style; the main comparison);
- arm 2 `ctx`: one factor per cell of horizon bin × KF speed bin (0/2/6/10 m/s) × causal turn-rate tercile (+ "unknown")
  × missed detection × young track; cells with < 300 reserved pairs fall back to (speed × turn rate), then (turn
  rate), then the global factor. 19–25 fine cells per bin;
- `ctxhr`: horizon bin × causal turn-rate tercile only.
- Factors are found by bisection so that the 90% HPD region covers 90% of the reserved pairs of the cell.
- Causal turn rate: least-squares fit of ω over the whole detection history (past detections of a car on a circle lie
  off the backward constant-velocity line by ½·v·ω·τ²); speed ≥ 2 m/s, ≥ 2 detected history points. Terciles on the
  fit scenes: 0.013 / 0.045 rad/s. (A 3-point estimate was tried first and is noise-dominated: its tercile edges were
  0.3 / 2.5 rad/s.)
- No GT-future quantity is ever a calibration input. "Turning" is used only for evaluation and for marked oracle
  diagnostics.

**Metrics.**
- Error: mean / p90 of the point prediction (mixture mean; top-weight component and min over components also stored).
- NLL: per arm's own 2-D density, nats per pair.
- Coverage: **HPD level** u = P(p(Z) ≥ p(y)) under the predictive density (closed form for single components; 512
  Monte-Carlo samples per pair for mixtures); covered at level q if u ≤ q. Reported: 90% and 50% HPD coverage,
  reliability at q = 0.1 … 0.9, per-axis marginal PIT histograms, per-axis marginal 90% coverage (marg90) and the
  round-2 box statistic (box90, both axes at once).
- Subsets: all, turning (future GT path turns > 20°, as before), not turning, missed detection at t or t−1, young
  track (age ≤ 3). Sizes at 1 / 3 / 5 s: turning 1,330 / 23,052 / 32,601 of 154,918 / 188,059 / 141,672 (0.5 s: 47
  turning pairs only, not interpreted).
- Differences vs arm 1 (`lap1`, glob) with a scene bootstrap 95% CI (30 val scenes, `train_w0.boot_diff`), per seed.

## 2. Diagnosis of the turning under-coverage (single Laplace, glob)

**2.1 How large and where.** 90% HPD coverage on val, seed 0 / 1:

| Subset | 1 s | 2 s | 3 s | 5 s |
|---|---|---|---|---|
| all | 0.89 / 0.89 | 0.89 / 0.89 | 0.89 / 0.89 | 0.90 / 0.90 |
| turning | 0.65 / 0.65 | 0.70 / 0.71 | 0.75 / 0.75 | 0.79 / 0.79 |
| not turning | 0.89 / 0.89 | 0.91 / 0.90 | 0.91 / 0.91 | 0.93 / 0.93 |
| turning, 50% region | 0.22 / 0.26 | 0.29 / 0.29 | 0.31 / 0.32 | 0.38 / 0.37 |

- The global factor trades: straight cars are over-covered (0.93 at 5 s) so that the total reaches 0.90.
- The centre of the turning distribution is the worst part: only 22–38% fall in the 50% region. The PIT histograms of
  turning pairs are U-shaped (0.22 and 0.19 mass in the outer deciles at 1 s): GT lands in both tails, i.e. too
  narrow and off-centre, in both directions.
- The reserved scenes show the same picture (turning 0.74–0.78 at 1–5 s with the factor fitted on them). So this is
  not a reserved-vs-val calibration mismatch.

**2.2 Bias (mean error in the heading frame; GT minus prediction; moving cars, speed > 1 m/s).**

| Horizon | lateral, toward the GT turn (m) | along-track (m) | share of error that is systematic |
|---|---|---|---|
| 1 s | +0.99 [+0.55, +1.38] / +0.83 | −0.21 [−0.72, +0.18] | 0.33 / 0.29 |
| 2 s | +1.84 [+1.54, +2.13] / +1.73 | −0.06 | 0.43 / 0.41 |
| 3 s | +2.97 [+2.46, +3.45] / +2.92 | −0.06 | 0.53 / 0.52 |
| 5 s | +5.56 [+4.58, +6.52] / +5.58 | −1.01 [−1.66, −0.38] | 0.64 / 0.63 |

Seed 0 with CI / seed 1. Conditioned on the GT turn, the model "under-turns" strongly. But the sign of the lateral axis
uses the GT turn direction, so this is a **GT-conditioned** bias. The next check asks whether it exists conditioned
on what the model can see.

**2.3 Is the bias visible in causal features? (`w0u_diag.json`)** Lateral residual signed by the sign of the
*causal* turn rate, by its tercile (seed 0; seed 1 within 0.05 m):

| Horizon | low |ω| tercile | mid | high | turning share low / mid / high / unknown ω |
|---|---|---|---|---|
| 1 s | +0.03 | +0.03 | −0.01 | 0.008 / 0.010 / 0.015 / 0.004 |
| 3 s | +0.04 | +0.10 [+0.01, +0.20] | +0.16 [+0.02, +0.30] | 0.12 / 0.15 / 0.15 / 0.09 |
| 5 s | +0.12 | +0.36 [+0.14, +0.61] | +0.58 [+0.21, +0.92] | 0.20 / 0.27 / 0.26 / 0.20 |

- There is a real but small causal bias: when a turn is already measurable, the model under-extrapolates it by
  0.3–0.6 m at 5 s (gmix3: up to 0.8 m). That is ~10% of the GT-conditioned 5.6 m.
- A post-hoc causal mean correction (lateral offset = β·ω per horizon, least squares on the reserved scenes) explains
  ≤ 0.3% of the lateral residual variance and changes error and coverage by 0.00 (all and turning).
- **The turning share hardly depends on the measured turn rate.** Most turning cars look straight at time t. The turn
  starts later in the horizon (stop-and-turn at junctions, lane changes), so its timing and direction are not in the
  input.
- Coverage of turning pairs is about the same in every causal turn-rate tercile (5 s: 0.79 / 0.80 / 0.85; unknown ω
  0.75).

**2.4 Heteroscedasticity.** Does a larger predicted scale go with a larger error?

| Horizon | median scale turn / not turn | median error turn / not turn | Spearman(scale, error) turn / not | AUC of predicted scale for "turning" | AUC of causal |ω| |
|---|---|---|---|---|---|
| 1 s | 0.92 / 0.52 (1.8×) | 2.24 / 0.87 (2.6×) | 0.50 / 0.62 | 0.71 | 0.64 |
| 3 s | 2.10 / 0.94 (2.2×) | 4.65 / 1.55 (3.0×) | 0.48 / 0.60 | 0.75 | 0.57 |
| 5 s | 3.28 / 1.51 (2.2×) | 7.10 / 2.62 (2.7×) | 0.58 / 0.61 | 0.72 | 0.55 |

- The head is conditionally heteroscedastic: it already widens on turning pairs and its scale is a better turning
  detector (AUC 0.70–0.76) than the raw turn-rate estimate. It reads context (junction-like neighbour layouts, slow
  traffic) rather than an ongoing turn.
- It widens 1.8–2.2× where the error is 2.6–3.0× larger. The missing factor is what a calibrated forecaster cannot
  supply without knowing which car will turn.

**2.5 Oracle checks (GT label used; not deployable; seed 0).**

| Horizon | global factor | factor needed on reserved turning | factor needed on val turning | val turning cov90 with reserved-turning factor | + oracle bias removal |
|---|---|---|---|---|---|
| 1 s | 1.03 | 1.67 | 2.14 | 0.84 | 0.85 |
| 2 s | 1.08 | 1.77 | 2.20 | 0.85 | 0.88 |
| 3 s | 1.13 | 1.84 | 2.04 | 0.88 | 0.89 |
| 5 s | 1.21 | 2.10 | 1.82 | 0.92 | 0.92 |

- If the turn were known, a 1.7–2.1× wider region would restore most coverage. The needed factor differs between
  reserved and val turning pairs by up to 30% (small, scene-dependent subset).
- Removing the reserved-scene mean bias alone does not help: it changes turning coverage by +0.01 … +0.02 at 1–2 s
  and −0.03 … −0.05 at 3–5 s (5 s: 0.75 vs 0.80 without). The lateral offset varies a
  lot between cases (how far into the turn the car gets), so a constant shift moves the region away from the many
  small turns. Turning error is mostly **spread** (turn timing and magnitude), not a fixed offset.

**2.6 Multimodality (mixtures and MTP, seed 0, glob).**

| Head | effective components (all / turning, 3 s) | top-2 mode separation in scale units (median, 3 s, all / turning) | GT within 1 scale of a mode (turning, 3 s) | GT "between" two separated modes (turning) |
|---|---|---|---|---|
| lmix2 | 1.59 / 1.72 | 1.6 / 1.5 | 0.28 | 0.03 |
| lmix3 | 1.89 / 1.94 | 2.1 / 2.1 | 0.27 | 0.04 |
| gmix2 | 1.54 / 1.70 | 1.0 / 0.8 | 0.44 | 0.01 |
| gmix3 | 1.88 / 2.03 | 1.3 / 1.0 | 0.48 | 0.01 |
| mtp3 | 2.85 / 2.75 | 2.2 / 2.2 | 0.31 | 0.04 |

- The mixtures use 1.5–2 components, but their means sit within 1–2 scales of each other. They act as a **scale
  mixture** (a peaked centre plus heavy tails), not as distinct manoeuvre hypotheses. On turning pairs the components
  move even closer (gmix3 1.0 vs 1.3).
- The MTP head does learn spread-out modes (minFDE improves a lot, section 5), but its mode probabilities stay close
  to uniform (2.75–2.85 effective modes of 3, for turning and straight alike). It cannot say which mode applies. That
  is the same "not anticipated" finding from the mode side.
- The GT rarely falls between two separated modes (≤ 4%). The problem is not "mass between the modes"; GT mostly lands
  outside every component.

**2.7 Verdict on the four candidate causes.**

| Candidate | Evidence | Verdict |
|---|---|---|
| Manoeuvre ambiguity (turn not predictable from inputs) | turning share 0.20 → 0.27 across causal ω terciles; MTP mode probabilities ~uniform; GT-conditioned bias 10× the causal bias | **main cause** |
| Missing conditional heteroscedasticity | scale already 1.8–2.2× larger on turns, AUC 0.70–0.76; context cells add nothing (§3.3) | minor; the head widens, it cannot widen more without knowing the turn |
| Model bias | causal under-extrapolation of a measured turn 0.3–0.8 m at 5 s; causal mean correction R² ≤ 0.003 | small, real; not fixable post hoc |
| Calibration mismatch (reserved vs val) | turning coverage on reserved 0.74–0.78 ≈ val 0.65–0.79 | no |

## 3. Arm comparison

**3.1 All val pairs, calibrated (glob). Mean error (m) · NLL · 90% HPD coverage · 50% HPD coverage, seed 0 / 1.**

| Head | 1 s | 3 s | 5 s |
|---|---|---|---|
| lap1 | 1.57/1.58 · 2.54/2.55 · 0.89/0.89 · 0.46/0.45 | 3.31/3.33 · 3.99/3.99 · 0.89/0.89 · 0.53/0.53 | 5.81/5.78 · 5.09/5.06 · 0.90/0.90 · 0.57/0.56 |
| gau1 | 1.62/1.62 · 2.77/2.77 · 0.90/0.89 · 0.58/0.58 | 3.45/3.47 · 4.52/4.54 · 0.89/0.89 · 0.61/0.62 | 5.95/6.11 · 5.54/5.63 · 0.89/0.89 · 0.63/0.62 |
| stu1 | 1.56/1.56 · 2.49/2.48 · 0.89/0.89 · 0.49/0.49 | 3.32/3.31 · 3.87/3.86 · 0.89/0.89 · 0.52/0.52 | 5.81/5.80 · 4.96/4.96 · 0.89/0.90 · 0.54/0.56 |
| lmix2 | 1.56/1.57 · 2.48/2.49 · 0.90/0.89 · 0.46/0.45 | 3.33/3.33 · 3.83/3.85 · 0.90/0.89 · 0.49/0.48 | 5.82/5.76 · 4.93/4.93 · 0.90/0.89 · 0.52/0.51 |
| lmix3 | 1.57/1.57 · 2.46/2.48 · 0.90/0.90 · 0.46/0.46 | 3.33/3.33 · 3.78/3.78 · 0.89/0.90 · 0.48/0.49 | 5.80/5.83 · 4.84/4.86 · 0.90/0.89 · 0.49/0.50 |
| gmix2 | 1.59/1.58 · 2.46/2.45 · 0.89/0.89 · 0.53/0.53 | 3.38/3.35 · 3.81/3.80 · 0.89/0.89 · 0.53/0.54 | 5.89/5.85 · 4.88/4.86 · 0.89/0.90 · 0.52/0.55 |
| **gmix3** | 1.56/1.56 · **2.41/2.41** · 0.90/0.90 · 0.54/0.53 | 3.32/3.34 · **3.70/3.74** · 0.89/0.89 · 0.54/0.53 | 5.84/5.83 · **4.78/4.79** · 0.89/0.89 · 0.52/0.52 |
| mtp1 | 1.57/1.56 · 2.53/2.53 · 0.89/0.89 · 0.46/0.46 | 3.29/3.30 · 3.96/3.95 · 0.89/0.89 · 0.53/0.53 | 5.75/5.70 · 5.05/5.01 · 0.90/0.90 · 0.56/0.56 |
| mtp3 | 1.59/1.59 · 2.51/2.50 · 0.89/0.89 · 0.48/0.48 | 3.38/3.36 · 3.90/3.88 · 0.89/0.89 · 0.54/0.52 | 5.85/5.75 · 4.98/4.92 · 0.89/0.90 · 0.56/0.56 |

- Raw (uncalibrated) 90% HPD coverage of lap1 is 0.85–0.90 overall; the reserved-scene factor is only 0.99–1.21 (round
  2 fitted 1.20–1.54 because it targeted the box statistic). gmix3 needs 1.10–1.17, stu1 1.05–1.22.
- 90% coverage is matched by construction; the heads differ in NLL and in the 50% region (shape).

**3.2 Differences vs lap1-glob, scene-bootstrap 95% CI.** NLL (nats) and 90% coverage; seed 0 // seed 1.

| Head, subset | ΔNLL 1 s | ΔNLL 3 s | ΔNLL 5 s | Δcov90 5 s | Δerr 5 s (m) |
|---|---|---|---|---|---|
| gau1, all | +0.23 [+0.14, +0.31] // +0.22 | +0.53 [+0.37, +0.74] // +0.54 | +0.44 [+0.34, +0.56] // +0.57 | −0.006 // −0.014 [−0.022, −0.006] | +0.14 // +0.32 [+0.24, +0.42] |
| stu1, all | −0.05 [−0.07, −0.04] // −0.07 | −0.11 [−0.16, −0.08] // −0.13 | −0.13 [−0.18, −0.08] // −0.10 | −0.010 [−0.016, −0.005] // −0.003 | +0.00 // +0.02 (n.s.) |
| lmix3, all | −0.08 [−0.10, −0.05] // −0.08 | −0.21 [−0.26, −0.16] // −0.22 | −0.25 [−0.30, −0.21] // −0.19 | −0.003 // −0.005 (n.s.) | −0.01 // +0.05 (n.s.) |
| gmix2, all | −0.08 [−0.09, −0.06] // −0.10 | −0.17 [−0.24, −0.12] // −0.20 | −0.22 [−0.28, −0.16] // −0.20 | −0.010 [−0.016, −0.003] // +0.000 | +0.09 // +0.07 (n.s.) |
| **gmix3, all** | **−0.13 [−0.14, −0.12] // −0.14 [−0.16, −0.13]** | **−0.28 [−0.35, −0.23] // −0.25 [−0.32, −0.19]** | **−0.32 [−0.38, −0.26] // −0.27 [−0.33, −0.20]** | −0.007 // −0.015 [−0.024, −0.006] | +0.03 // +0.05 (n.s.) |
| mtp3, all | −0.03 // −0.05 | −0.09 // −0.12 | −0.11 // −0.13 | −0.008 // −0.005 | +0.04 // −0.03 (n.s.) |
| gmix3, turning | −0.27 [−0.42, −0.17] // −0.13 | −0.47 [−0.63, −0.33] // −0.36 | −0.27 [−0.41, −0.12] // −0.36 | −0.006 // −0.007 (n.s.) | −0.01 // −0.19 [−0.30, −0.06] |
| lmix3, turning | −0.42 // −0.16 | −0.32 // −0.21 | −0.10 // −0.13 | −0.015 // −0.007 (n.s.) | +0.04 // +0.00 |
| stu1, turning | −0.30 // −0.08 | −0.27 // −0.21 | −0.05 // −0.16 | −0.032 [−0.048, −0.016] // −0.004 | +0.18 [+0.02, +0.37] // +0.04 |
| gmix3, not turning | −0.13 // −0.14 | −0.26 // −0.23 | −0.33 // −0.24 | −0.007 // −0.017 [−0.025, −0.010] | +0.04 // +0.12 [+0.06, +0.18] |

- Every heavy-tailed or mixture head beats the single Laplace in NLL, in both seeds, at every horizon ≥ 1 s. The
  Gaussian is worse everywhere (its tails are too light for the residuals).
- **No head changes turning 90% coverage beyond ±0.03.** The NLL gains on turning come from tails, not from covering
  the turn.
- Mean error: all heads within ±0.1 m of lap1 except gau1 (+0.03 … +0.32 m). The all-frames recipe (mtp1) is slightly
  better (−0.06 / −0.08 m at 5 s, CI excludes 0), which is a training-recipe effect, not a head effect.
- gmix3 at 5 s keeps 0.89 coverage on all pairs, i.e. 0.01 below lap1 in one seed (the global factor is fitted on
  reserved scenes; the val miss is −0.015 in seed 1).

**3.3 Arm 2: context-dependent calibration (on lap1), Δ vs global factor.**

| Subset | ΔNLL (3 s) | Δcov90 1 s | Δcov90 3 s | Δcov90 5 s |
|---|---|---|---|---|
| all | −0.01 [−0.02, +0.01] | +0.000 | −0.001 | +0.001 |
| turning | +0.02 [−0.01, +0.05] | −0.014 [−0.028, +0.003] | −0.005 [−0.010, −0.001] | +0.001 |
| missed | +0.01 | −0.005 | +0.000 | −0.002 |

- The fitted cell factors vary only 0.87–1.47 (3 s) around the global 1.13. The causal turn-rate cells get 1.07–1.23.
  The fitted cells say the model is already calibrated *conditionally on causal context*. The residual turning gap
  sits inside each cell.
- The same holds for gmix3 and every other head (`ctx` rows in `w0u_main.json`).

## 4. Effective components (arm 4)

See §2.6. In short: K = 2 uses 1.5–1.7 effective components, K = 3 uses 1.8–2.1. The gain is a better shape (mass
near the mean plus heavy tails, and in gmix3 also correlated tails), not manoeuvre modes.

## 5. Modal vs single errors (arm 5), anchor level, dt ≤ 5 s, seed 0

| Head | ADE (mixture mean) | ADE top mode | minADE_K | FDE (mean) | FDE top mode | minFDE_K |
|---|---|---|---|---|---|---|
| lap1 | 2.24 | 2.24 | 2.24 | 3.61 | 3.61 | 3.61 |
| mtp1 | 2.23 | 2.23 | 2.23 | 3.58 | 3.58 | 3.58 |
| gmix3 | 2.24 | 2.28 | 1.77 | 3.61 | 3.66 | 2.76 |
| mtp3 | 2.27 | 2.44 | **1.50** | 3.66 | 3.87 | **2.28** |
| turning anchors: lap1 | 4.09 | 4.09 | 4.09 | 7.84 | 7.84 | 7.84 |
| turning anchors: mtp3 | 4.09 | 4.31 | **3.05** | 7.84 | 8.13 | **5.65** |

- mtp3 lowers minFDE_3 by 1.33 m [−1.48, −1.22] overall and by 2.19 m [−2.42, −1.91] on turning anchors. So 3 learned
  hypotheses do contain a turn.
- Its top-probability mode is **worse** than the single prediction (FDE 3.87 vs 3.61; turning 8.13 vs 7.84), and the
  mixture-mean error equals lap1. min-over-K is an oracle (it picks with GT); without a way to pick the mode, the
  single-prediction error does not improve.
- minADE/minFDE for gmix3 use the component index across frames; its weights change with the horizon, so these are
  per-frame oracles and only indicative.

## 6. Unseen-town calibration

**Town identifier.** UAV3D has one: `log.json` → `location`, linked through `scene.json` → `log_token`. Four CARLA
towns, 250 scenes each (scene ids 0–249 Town03, 250–499 Town06, 500–749 Town07, 750–999 Town10). Our split:
- train 140 scenes = 35 per town (reserved 20 = 5 per town); val 30 scenes = 9 Town03, 6 Town06, 9 Town07, 6 Town10;
- every val town is also a train town, so there is no unseen-town val scene.

**Protocol (leave-one-town-out, `w0u_loto.json`).** For each town X: train on the fit scenes of the other three towns
(90 scenes), fit the calibration on their reserved scenes (15), and evaluate on (a) the val scenes of X, pooled over
the four folds into all 30 val scenes, and (b) the 35 train scenes of X. References on the same val pairs: the 4-town
main model (120 fit scenes) and a size-matched 4-town control (90 fit scenes, 7–8 dropped per town, 15 reserved).
Unseen-town minus size-matched control isolates the town effect from the data-size effect. Arms: lap1 and gmix3, 2
seeds, glob and ctx calibration.

**Towns differ in time base, not only in map.** The reconstructed frame interval is a town property:
- median first-step interval: Town10 0.2 s, Town03 0.4 s, Town06 0.6–0.7 s, Town07 0.6–0.7 s (train and val alike);
- so Town10 scenes cover only ~4 s and have **no 5 s pairs**; Town06/07 scenes cover 12–16 s;
- median KF speed: Town10 3.0 m/s, the others 4.2–4.9 m/s.
"Unseen town" below therefore means unseen map **and** possibly unseen frame interval / traffic regime. The two cannot
be separated with four towns.

**6.1 Pooled over the 4 folds (all 30 val scenes), glob calibration. 90% HPD coverage: unseen town / seen-town
size-matched control / seen-town main model. Seed 0 // seed 1.**

| Head, subset | 1 s | 3 s | 5 s | Δ unseen − control at 5 s (CI) |
|---|---|---|---|---|
| lap1, all | 0.83 / 0.90 / 0.89 // 0.83 / 0.90 / 0.89 | 0.78 / 0.90 / 0.90 // 0.81 / 0.90 / 0.89 | 0.73 / 0.90 / 0.90 // 0.78 / 0.91 / 0.90 | −0.166 [−0.195, −0.141] // −0.130 [−0.154, −0.109] |
| lap1, turning | 0.57 / 0.63 / 0.65 // 0.58 / 0.64 / 0.65 | 0.51 / 0.75 / 0.75 // 0.53 / 0.76 / 0.75 | 0.50 / 0.79 / 0.79 // 0.55 / 0.80 / 0.79 | −0.290 [−0.332, −0.246] // −0.259 [−0.296, −0.216] |
| lap1, not turning | 0.83 / 0.90 / 0.90 // 0.83 / 0.90 / 0.89 | 0.82 / 0.92 / 0.92 // 0.85 / 0.92 / 0.91 | 0.80 / 0.93 / 0.93 // 0.85 / 0.94 / 0.93 | −0.129 [−0.158, −0.104] // −0.092 [−0.118, −0.071] |
| gmix3, all | 0.80 / 0.90 / 0.90 // 0.82 / 0.89 / 0.90 | 0.78 / 0.89 / 0.89 // 0.77 / 0.89 / 0.89 | 0.72 / 0.89 / 0.89 // 0.72 / 0.90 / 0.89 | −0.169 [−0.204, −0.136] // −0.183 [−0.217, −0.151] |
| gmix3, turning | 0.53 / 0.63 / 0.65 // 0.57 / 0.64 / 0.67 | 0.55 / 0.75 / 0.76 // 0.51 / 0.75 / 0.75 | 0.50 / 0.80 / 0.79 // 0.48 / 0.80 / 0.79 | −0.293 [−0.341, −0.245] // −0.313 [−0.369, −0.254] |

**Error and NLL (all pairs, seed 0; seed 1 within 0.1 m / 0.15 nats).**

| Head | mean error 1 / 3 / 5 s: unseen vs control | NLL 1 / 3 / 5 s: unseen vs control | ΔNLL unseen − control at 5 s |
|---|---|---|---|
| lap1 | 2.14 / 4.79 / 8.45 vs 1.62 / 3.46 / 6.03 (+32 … +40%) | 3.42 / 5.39 / 7.03 vs 2.61 / 4.10 / 5.21 | +1.81 [+1.45, +2.21] |
| gmix3 | 2.18 / 4.87 / 8.55 vs 1.63 / 3.49 / 6.13 | 3.42 / 5.13 / 6.56 vs 2.50 / 3.86 / 4.95 | +1.62 [+1.26, +2.01] |

**6.2 Per held-out town (val scenes of that town; train scenes of that town agree within 0.03). 90% coverage, all
pairs, lap1 seed 0 // seed 1.**

| Held-out town | 1 s | 3 s | 5 s | fold global factors 0.5 … 5 s |
|---|---|---|---|---|
| Town03 (0.4 s frames) | 0.75 // 0.76 | 0.76 // 0.79 | 0.78 // 0.81 | 0.97 … 1.07 |
| Town06 (0.6–0.7 s) | 0.68 // 0.73 | 0.65 // 0.71 | 0.68 // 0.75 | 0.99 … 1.26 |
| Town07 (0.6–0.7 s) | 0.87 // 0.87 | 0.77 // 0.80 | 0.70 // 0.74 | 1.00 … 1.28 |
| Town10 (0.2 s) | 0.88 // 0.87 | 0.89 // 0.90 | no 5 s pairs | 1.05 … 1.18 |

**Reading.**
- **Calibration does not transfer to an unseen town.** With a factor fitted on reserved scenes of the three training
  towns, 90% coverage in the held-out town falls to 0.72–0.84 overall (−0.06 … −0.18 vs the seen-town control, every
  CI excludes 0, both heads, both seeds) and to 0.48–0.58 on turning pairs at 3–5 s.
- It is not a data-size effect: the size-matched 4-town control (90 fit scenes) is as good as the 120-scene model
  (0.89–0.91).
- It is first an **error** shift, not only a scale shift: the mean error grows by 32–40% in the unseen town. The fold
  factors (0.97–1.28) are close to the main ones, because the reserved scenes come from the seen towns and cannot
  show the shift.
- Context calibration does not help in the unseen town either (pooled ctx − glob within ±0.01).
- gmix3 keeps a lower NLL than lap1 in the unseen town (5 s: 6.56 vs 7.03, seed 0; 6.87 vs 6.91, seed 1), but its
  coverage drop is the same or up to 0.05 larger. Neither head is robust to the town shift.
- The drop is uneven: Town10 (unique 0.2 s frame interval, slowest traffic) transfers best (0.87–0.90); Town06 is
  worst (0.65–0.75). So the frame interval alone does not explain the drop; map / traffic layout matters.
- Consequence for downstream use: the val calibration (0.89–0.90) holds only because every val town is also a train
  town. A deployment in a new town needs either training data from that town, or an online recalibration from a few
  scenes of it (not tested here), or a much wider margin.


## 7. Recommendation

Chosen by likelihood, calibration and error, in that order of discrimination (all heads tie on 90% coverage after
calibration and on mean error, except the Gaussian):
1. **Use gmix3 + one global scale per horizon bin (fitted on reserved scenes) downstream.** Best NLL in both seeds at
   every horizon, overall and on turning, missed and young subsets; same error; same calibrated 90% coverage; +2%
   parameters. Report and use the HPD region (or Monte-Carlo samples), not per-axis boxes.
2. If a closed-form single component is needed (e.g. inside the KF or a chance-constraint), use **stu1**: second
   tier in NLL, flattest PIT, exact elliptical HPD region.
3. Do not add context calibration cells, a turn-conditional scale or a multimodal trajectory head for coverage: none
   moves turning coverage, because the turn is not in the input. An MTP head is worth having only if a downstream
   consumer can use a hypothesis set with near-uniform probabilities (e.g. a planner that checks all 3 modes).
4. The calibration is valid only for towns seen in training. Before use in a new town (or a new frame interval),
   retrain with data from it or recalibrate online; the reserved-scene factor does not transfer (section 6).
5. Downstream consumers must treat the 90% region as **marginal** coverage. On cars that turn within the horizon it
   covers only 0.65–0.80. A message trigger or planner that needs per-manoeuvre guarantees must add an explicit
   margin, or get earlier manoeuvre evidence (map topology, teammate views of the junction).

## 8. Limitations

- Turning is defined from the GT future (> 20° heading change between the first and last future step), as in round 2.
  It mixes junction turns and lane changes, and slow cars contribute noisy headings.
- UAV3D gives no lane / map input in our features; the junction context is only implicit in the neighbour layout. A
  map-aware model could anticipate turns better; that is outside this study.
- The causal turn-rate estimate is noisy (detection noise 0.5 m); a better estimator could sharpen the context cells,
  but its AUC for turning is 0.55–0.64 and the turning share varies only 0.20–0.27 across terciles.
- MTP and mixture heads use the same 8-epoch recipe as the reference; no per-head tuning. Longer training might
  separate modes more, but the mode probabilities, not the mode locations, are the limiting factor.
- Mixture HPD coverage uses 512 Monte-Carlo samples per pair (per-pair noise ±0.02, averaged over ≥ 1k pairs).
- Town and frame interval are confounded in UAV3D (each town has one time base); the unseen-town result cannot say
  which of the two drives the drop. Online recalibration in a new town was not tested.
- 30 val scenes; turning CIs at 1 s rest on 1.3k pairs. 0.5 s turning (47 pairs) is not interpreted.
