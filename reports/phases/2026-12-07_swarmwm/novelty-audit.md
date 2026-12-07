# Novelty audit (S0, 08/12)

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
| Multi-agent scheduling of Kalman sources on contended fading channels | covered (single-slot delivery) | Chen et al. SE-DRL, Liu/Vucetic line |
| Multi-agent value-priced messages over a shared uplink with HARQ | covered (one-shot success weighting, myopic) | GOSC |
| JEPA multi-agent world model | covered (no communication) | MA-JEPA |
| World-model-based UAV control with communication awareness | covered (single UAV) | WM-CDT, CommDreamer |
| **Not found in what we read** | open | see §2 |

## 2. Open combinations (candidates, not yet claims)

1. **Multi-agent, multi-slot random delay.** None of the papers read combines multi-sensor contention with multi-slot
   random delay (ARQ/HARQ, queues, delayed-CQI MCS with OLLA, interference) in the value of a message. The Liu/Vucetic
   papers are single-slot.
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
