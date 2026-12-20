# Phase 2026-12-15: CISDM algorithm development (A-P / A5 and A-D / PRef transition)

Started 15/12/2026 after two ChatGPT Deep Research reports, approved by the user on 15/12:
- **main report** (19 pages), "SwarmBridge/SwarmWM: final algorithm direction after the prior-art review up to
  15/12/2026". It sets the overall direction, the prior-art boundaries, the CISDM working hypothesis, the
  work packages WP-A to WP-H and the external benchmark strategy;
- **update** (7 pages), "A5 and the PRef transition can start now, but claims and baselines must be locked". It
  adds the latest corrections.

**Precedence.** Where the immediate implementation details differ, the 7-page update wins. The 19-page report
still governs the overall direction, interpretation rules and claims to avoid.

The PDFs are the user's local files and are not committed.

## Research objective (user, 15/12)

Learn action-conditioned dynamics of the distributed information state, and use them for communication-aware
decisions under stochastic delivery and finite resources.

- **CISDM** (Causal Information-State Dynamics Model) is a working hypothesis, not an established contribution.
- The two branches are not forced into one architecture or one paper unless the evidence supports it.
- Simple, interpretable learned models and strong classical baselines come first. More complex architectures come
  only after a demonstrated limitation.
- There are no screening gates and no deadlines. Validation and test splits stay protected, and negative results
  are kept.

## Documents

| file | content | status |
|---|---|---|
| [a5-prereg.md](a5-prereg.md) | A-P / A5: counterfactual SEND/SKIP utility learning on UAV3D (train scenes) | pre-registered 15/12 |
| [pref-transition-prereg.md](pref-transition-prereg.md) | A-D: learned teammate-held information transition in PRef, plugged into ROLL1 | pre-registered 15/12 |
| [novelty-audit.md](novelty-audit.md) | narrow, living novelty audit for the two learned components | living |
| [uav3d-coverage-audit.md](uav3d-coverage-audit.md) | UAV3D local data, scene usage per experiment ([uav3d-scene-usage.md](uav3d-scene-usage.md)), design-set representativeness, frozen generalisation runs, val/test roadmap | 16/12, runs queued |
| [label-scaling.md](label-scaling.md) | A5 label scaling: PAIR5 profile, exact fast path (a5fast, 7 scenes bit-identical), nested 140/300/500/686 subsets, resumable driver, wall-time projection | 21/12, driver ready (waits for full-pool tracks) |
| [external-benchmark.md](external-benchmark.md) | external interactive benchmark: plan and adapter (communication layer on a speaker–listener task) | in preparation |
| sensing | redesigned §9 of [../2026-12-07_swarmwm/a1-2-pref-design.md](../2026-12-07_swarmwm/a1-2-pref-design.md) | design only, not implemented |

## Frozen baselines (WP-A)

These are frozen as of commit `29de5067`. Bug fixes only, each documented separately.
- **UAV3D:** q3u / q3uc, receiver Rc0.1 (validity.json), planner-v3 greedy (A2 = `greedy-objt-L<λ>-Rc0.1-Osn7`),
  OBJ-T, codec/OOSM/expiry/CI fusion (coverage2 / planning / planning2 / planning3).
- **PRef:** pref4 arms RFB-J, MYO, LT, LTB, EoCR, ROLL1 / ROLL2 with the 0d pilot-tuned parameters
  (`runs/swarmwm/a1/pref/step0d_pilot.json`), and the exact PRef-mini DP.

## Seed and split registry (new in this phase)

| use | range |
|---|---|
| UAV3D A5 data (train split) | scene offsets 1, 2, 4, 5, 7, 8, 10, 11 at stride 12 (93 scenes). Disjoint from the 12 design scenes (offset 0) and from the validity / receiver fit scenes (offsets 3, 6, 9) |
| UAV3D closed-loop evaluation | the 12 design scenes (offset 0), as for planner v3. Official val after design lock; test untouched |
| PRef transition training data | seeds 15,000,000 + … |
| PRef transition held-out evaluation data | seeds 16,000,000 + … |
| PRef planning pilot (any tuning) | seeds 17,000,000 + … |
| PRef planning confirmatory | seeds 18,000,000 + … |
| PRef sensing (reserved since 0d) | 13,000,000 / 14,000,000 |
| external benchmark | its own registry in external-benchmark.md |
