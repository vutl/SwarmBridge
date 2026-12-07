# World-model architecture comparison (S0, 08/12)

> **Revised 08/12 by `s0-revision-r1.md` (review of 38363a83, R1–R9).** Where the two differ, the revision governs.

Source: method-level reads of 8 models; the full report with claim tags is in the appendix file
`world-model-architecture-comparison-detail.md`.

## Summary

| Model | Input | Latent | Objective | Anti-collapse | Use | Action conditioning | Multi-agent | Size / compute | Code |
|---|---|---|---|---|---|---|---|---|---|
| LeWorldModel | pixels | deterministic 192-d | JEPA + SIGReg | SIGReg | CEM, goal-reaching | AdaLN | no | ~15M, "a few hours, 1 GPU" | MIT |
| DreamerV3 | pixels / vectors | RSSM (GRU + categorical) | reconstruction + reward + continue + KL | reconstruction, free bits | actor-critic in imagination | GRU input | no | 12M–400M, A100 | MIT (JAX) |
| TD-MPC2 | states | deterministic, SimNorm | latent consistency + reward + TD | stop-gradient, EMA Q | MPPI + Q | input | no | 5M default, RTX 3090 | MIT |
| DINO-WM | frozen DINOv2 tokens | 196 patch tokens | latent L2 | frozen encoder | CEM, ~53 s per plan | concatenated | no | 19M predictor | MIT |
| Dyn-O | pixels → slots | static / dynamic slots | reconstruction + next-slot + InfoNCE + adversarial | InfoNCE, adversarial | rollouts only | action token | no | not reported | no licence file |
| C-SWM | pixels → K objects | object vectors, GNN | contrastive hinge | negatives | none | per object | no | tiny | MIT |
| MABL | per-agent vectors | bi-level RSSM | ELBO + reward | reconstruction + KL | MAPPO in imagination (CTDE) | joint / own | yes | A6000 / A100 | URL not found |
| MARIE | per-agent vectors | VQ tokens + Perceiver | token cross-entropy + reward | EMA codebook | MAPPO in imagination | own action | yes (2–7) | RTX 3090 | MIT |

None of them takes **object sets of variable size**, separates **action-free scene dynamics** from **action-conditioned
receiver effects**, or models a link.

## Fit to our needs

| Need | Design elements | Avoid |
|---|---|---|
| Object sets, variable size | object tokens with a padding mask; Dyn-O-style attention over objects (no positional encoding) + per-object recurrent update; or a C-SWM-style GNN | pixel encoders (LeWM, DINO-WM, Dreamer CNN): unnecessary on object inputs |
| Action-free scene + action-conditioned receiver / communication effect | MABL-style two levels: a scene latent rolled out without actions, and per-receiver belief latents updated by delivered messages; AdaLN (LeWM) or an action token (Dyn-O) for communication actions; MARIE Perceiver for a variable number of agents | DreamerV3 / TD-MPC2 reward and continue heads with online RL on recorded data |
| Embodied (direction C) | Dreamer / MABL / MARIE imagination with MAPPO, or TD-MPC2-style MPPI | DINO-WM planning latency |
| Small compute | LeWM recipe (one regulariser), C-SWM, TD-MPC2 at 1–5M | DreamerV3 ≥ 12M online |

## Shortlist

1. **Set-LeWM (primary).** Object-token encoder, causal predictor, AdaLN conditioning on communication actions, loss
   L_pred + λ·SIGReg.
2. **Relational contrastive (C-SWM-style).** Same encoder, GNN transition, hinge / InfoNCE. A discriminative, non-JEPA
   arm.
3. **Bi-level generative (MABL / Dreamer-lite).** Scene latent + per-receiver belief latents, object-set reconstruction
   (Hungarian / Chamfer) + KL.
4. **Physical baselines.** Constant velocity, tuned Kalman, hold-last.
5. **Supervised direct prediction.** Upper reference for the latent objectives.

**Planning over discrete communication actions.** Use enumeration or greedy top-k over candidate messages, or CEM over
Bernoulli selection probabilities. This is our adaptation; no surveyed paper does it.

## Matched control to isolate the JEPA objective

**Hold fixed:**
- encoder and predictor (parameters within ±5%, heads reported);
- data splits and horizons k ∈ {1, 2, 5, 10, 15} (UAV3D allows ≤ 16 steps);
- optimiser, steps, GPU-hours;
- at least 3 seeds.

**Vary only the objective:**
- J1, JEPA + SIGReg;
- J2, JEPA + EMA target / stop-gradient;
- G, generative object-set reconstruction;
- C, contrastive;
- S, supervised;
- non-learned constant velocity / Kalman / hold-last.

**Evaluate** with frozen probes:
- future box error;
- existence / recall at k;
- receiver-belief error under identical delivered-message traces;
- collapse diagnostics (effective rank).

Repeat at two model sizes.

**Decision rule, set before running.** JEPA is credited only if J1 or J2 beats both G and C beyond the seed CI at
matched size, at both sizes, on frozen probes.

**Expected risk.** With low-dimensional object inputs, reconstruction is cheap and G ≈ J1 is plausible. That outcome
is reported, not treated as a failure.
