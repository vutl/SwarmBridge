# Novelty audit (S0, 08/12)

> **Updated 08/12 by `novelty-addendum-r1.md`** (MAMBA, Zeng RLC 2025, Plans-not-Percepts, Ornee & Sun Whittle, FFNet,
> CDCMA, OOSM / CI literature, and others). Changes: §1 rows marked R1, §2 item 1 rewritten, §4 baselines extended.

Basis: 21 papers read in full text plus method-level reads (`novelty-fulltext.md`, `literature-evidence-map.md`). This
is a targeted search, not a systematic review. Items marked U in the evidence map can still shrink the gaps below.

## 1. Idea elements

| Element | Status | Occupied by |
|---|---|---|
| World model for semantic communication | covered | WM-CDT, WorldGT, Jiang et al. |
| World model for cooperative perception | covered | World4V2X, LinkDreamer, MirrorComm, Mirror-JEPA, V2X-INCOP |
| Sender-side mirror / twin of the receiver | covered | Mirror-JEPA (exact mirror, deterministic delivery), WorldGT (ACK-synchronised), MirrorComm |
| Counterfactual task value of a message / token | covered | WorldGT (send-all vs none), WM-CDT (per-token long-horizon CIV), LinkDreamer (per-action risk) |
| Value × delivery probability, joint protection choice | covered | WorldGT, GOSC |
| Prediction across a fixed delay | covered | LocMW, Mirror-JEPA, World4V2X |
| Value at random arrival time, integrated over a delay distribution | **covered as a principle** for scalar / Markov / Kalman sources | Sun et al. 2020, Chen–Ephremides 2024, Huang et al. HARQ |
| (R1) Many Gauss-Markov sources, parallel channels, general random transmission times, update valued over the random delivery interval | **covered** | Ornee & Sun Whittle index (MobiHoc 2023 / ToN 2026); Bedewy et al. TIT 2021; Sun-Dán-Gross-Cao TAC 2025 (abstract) |
| (R1) Learned latent messages inside a multi-agent world model at execution | **covered** (ideal synchronous channel, previous-step latents) | MAMBA (AAMAS 2022) |
| (R1) Predictive message usable at any arrival time, trained with sampled delay, byte-counted | **covered** | FFNet (NeurIPS 2023); CDCMA (predicted futures, random delays, no bit budget); packetized predictive control |
| (R1) Out-of-sequence belief updates, belief sharing under delay / loss, CI fusion, multi-object OOS | **covered (classical)** | Bar-Shalom OOSM; García-Fernández TSP 2021; Schenato 2008; CI / GCI |
| Multi-agent scheduling of Kalman sources on contended fading channels | covered (single-slot delivery) | Chen et al. SE-DRL, Liu/Vucetic line |
| Multi-agent value-priced messages over a shared uplink with HARQ | covered (one-shot success weighting, myopic) | GOSC |
| JEPA multi-agent world model | covered (no communication) | MA-JEPA |
| World-model-based UAV control with communication awareness | covered (single UAV) | WM-CDT, CommDreamer |
| **Not found in what we read** | open | see §2 |

## 2. Open combinations (candidates, not yet claims)

1. **(Rewritten after R1.) Decision-dependent, contention-coupled delivery times.** Multi-source scheduling with random
   multi-slot delay is covered (Ornee & Sun). What is not found: delivery-time distributions that depend on the
   decision itself (payload size, MCS / OLLA state, ARQ) and are coupled across UAVs through contention and
   interference, in the value of a message. Thin, and only a combination.
2. **Perception-level multi-object state as the receiver belief.** Earlier valuation work uses scalar, Markov or LTI
   sources, or feature caches. A multi-object track set from several UAVs has birth/death, missed detections, data
   association and view-dependent detection quality, and its value is task risk.
3. **Learned decentralised world models that communicate under a realistic stochastic link.** MA-JEPA has no
   communication; GOSC has no learned world model. MAMBA is unread and may cover this.
4. **Active sensing for teammates' perception, jointly with message scheduling, in multi-agent model-based RL.**
   WM-CDT is single-agent and its sensing is passive.

Each open item is a combination. Per the reviewer's guidance, a combination alone is not a Q1 contribution: it needs a
**mechanism** whose effect can be isolated by ablation and explained.

## 3. Most dangerous prior art per direction

| Direction | Paper | Why |
|---|---|---|
| A (communication-aware multi-agent world models) | GOSC; MAMBA (unread) | GOSC covers multi-agent message valuation with HARQ and finds coarse values suffice; MAMBA puts communication inside multi-agent world models |
| B (world model for semantic communication on cooperative tracks) | WorldGT; WM-CDT | counterfactual task value with delivery probability (WorldGT); per-token long-horizon counterfactual value with RSSM (WM-CDT) |
| C (embodied multi-agent sensing + communication + control) | WM-CDT; CommDreamer | joint token selection and UAV control by imagination; communication-aware UAV world model |

## 4. Obligations for any paper in this line

**R1 additions:** the 11 mandatory baselines in `novelty-addendum-r1.md` §4 (Ornee & Sun Whittle per track, MAF / greedy,
smart-sensor forward prediction, buffered OOSM + CI / GCI, FFNet-style state + derivative, receiver-side
extrapolation, CDCMA-style predicted trajectory under a bit cap, MAMBA broadcast with the link injected, MATWM-style
teammate predictor, PPC prediction sequence, event-triggered sending at equal rate).

- Cite and compare against the four §3 papers and the remote-estimation antecedents.
- Baselines inherited from prior art:
  - WorldGT-style twin with delivery probability but no arrival time;
  - GOSC-style value-minus-price knapsack;
  - SchedCP-style DDQN;
  - AoI / AoII threshold;
  - SE-DRL-style AoI × channel;
  - HARQ-aware MSE per track;
  - Mirror / send-on-delta.
- Show that the claimed mechanism changes decisions, with effect size and CI, against the closest baseline:
  - send-time vs mean-delay vs full arrival-distribution valuation;
  - learned world model vs tuned Kalman.
- Read before any novelty claim: MAMBA, DMAWM, MARIE, MABL (A); the remaining UAV world-model papers (C); Ornee & Sun
  and multi-user AoII (B).
