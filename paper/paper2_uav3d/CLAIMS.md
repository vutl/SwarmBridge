# Claims and sources (draft, 30/12; development scenes)

Sources: `obj` = runs/swarmwm/prm/objective, `v2n` = runs/swarmwm/prm/v2n, `rep` = reports/phases/2026-12-15_cisdm/predictive-receiver-model.md. All values: R0, 0.12 kbit/s, 35 out-of-fold scenes unless stated.

| # | statement in the text | value | source | status |
|---|---|---|---|---|
| 1 | aligned label against count label, same inputs (S, B, G), AP | +0.0008 [+0.0004, +0.0012]; design +0.0014 [+0.0007, +0.0021] | obj/align_R0_{oof,design}.json; rep 10.6 | development |
| 2 | aligned rule against greedy planner, AP | +0.0011 [+0.0004, +0.0019]; design +0.0010 [-0.0002, +0.0028] | same | development; not resolved on the design scenes |
| 3 | aligned against scalar label, AP | +0.0002 [-0.0001, +0.0004] | same | no difference claimed |
| 4 | first-order change against measured AP gain | r = 0.99; count utility r = 0.59; 52 rule and threshold pairs | obj/linear.json; Fig. 1(b), (c) | descriptive |
| 5 | price of a false positive, training reference | 0.081 at score 0, 0.015 at score -2 | make_figures.py output (ref_dec.npz) | done |
| 6 | additional far false positives per decision | aligned 0.20, count 0.06, greedy 1.01 | obj/calib_oof.json; rep 10.5, 10.6 | development; added by communication, not the total |
| 7 | scalar penalty | beta = 0.0717, derived from the training rows | rep 10.6, 10.9 | done |
| 7b | operating score s_0 = -4.72 of the count and scalar labels | greedy trajectories of the 93 training scenes at pooled precision 0.614; the precision level comes from the 12 design scenes | rep 10.11; a5_analyse.s_op_from_base, planning3/p3a2.json | checked |
| 7c | s_0 between training sets with one town left out: -10.1 to -2.0; share of changed count labels 6-25% | - | rep 10.10 | done |
| 8 | no incremental AP benefit of the predicted receiver state was detected in the development comparison | HYB2Ap - ABPRMgAp 0.0000 [-0.0003, +0.0002] | obj/align_R0_oof.json | development |
| 9 | bits per message | 27 + 66 = 93 bit, padded to 96 | planning.decoded_packet | checked in code |
| 10 | matched access: learned rules above every planner without private receiver data, AP | against the best of them (discrepancy among tracks with existence probability >= 0.5, 110 m) +0.0020 [+0.0013, +0.0028]; count label +0.0012 [+0.0006, +0.0019] | v2n/loc_R0_oof.json; rep 10.12 | development |
| 10a | simple priorities (existence, age, position uncertainty, analytic lifetime) below the primary rule, AP | +0.0038 to +0.0052, all intervals above 0 (0.12 or 0.15 kbit/s) | prm/lock/lock_dev_oof.json; rep 10.13 | development |
| 10b | ACK and pose cost | - | v2n/loccost_*.json, pose_*.json | running |
| 10c | privileged reference with the same label (SCAp) above the primary rule, design scenes | +0.0015 [+0.0007, +0.0023] | v2n/apx_R0_design.json; rep 10.12 | development; out-of-fold run queued. Replaces the comparison with SC (count label) |
| 11 | which geometry input matters (aligned label) | - | v2n/geoap_R0_*.json | running |
| 12 | lossy regimes, training size, transfer | - | rep 10.8, 10.9 | running |
| 13 | ETSI-style rule | - | runs/swarmwm/etsi | running |

Framing (review of 30/12): object-level counterfactual message valuation, first-order AP-aligned supervision over downstream effects, closed-loop evaluation under constrained communication.

Not claimed: a fully decentralised protocol (selection over senders needs coordination); a new form of the AP weights (Sun et al., 2025); marginal AP as a label in general (Qiu et al., 2024); counterfactual message value or receiver models from history as such; better AP than the scalar label, or equivalence with it; an advantage of neural models; G4 recall at the level of the greedy planner; a reduction of all false positives by 80%.
