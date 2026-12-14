# Focused novelty audit for the two learned components (living document)

Started 15/12/2026. Scope is narrow: only prior art that could take the two components now being built.
- **A5:** learned long-term SEND/SKIP utility under an uncertain receiver state (UAV3D).
- **A-D:** a learned or structured transition of teammate-held knowledge under stochastic delivery and finite budget,
  used inside a communication planner (PRef).

The broader audits stay as they were:
- [../2026-12-07_swarmwm/novelty-audit.md](../2026-12-07_swarmwm/novelty-audit.md);
- `novelty-addendum-r1.md`;
- `novelty-reads-r2.md`, with full reads of Spaan 2008 and Roth 2005.

**Read status:**
- **F** = full text read by us earlier;
- **DR** = taken from the 15/12 Deep Research reports, not yet verified by us (to read);
- **A** = abstract only.

## 1. Claims we will NOT make (in isolation)

- receiver belief / receiver-state modelling;
- counterfactual packet utility, or receiver-relative message value;
- world-model communication; world model for messages;
- teammate modelling, or a teammate latent inside a world model;
- "first to plan communication by modelling teammate belief";
- freshness-aware scheduling;
- a "Roth/Spaan method" as one line: Roth–Simmons–Veloso and Spaan / Oliehoek are separate lines and are cited
  separately.

## 2. Closest prior art per component

| work | status | what it occupies | what it does not do (vs our components) |
|---|---|---|---|
| Mirror-JEPA, "Fresh, Not Full" (arXiv 2611.36561) | F (S0 audit), DR | sender keeps an **exact** mirror of the receiver feature state and sends when the receiver's prediction is not good enough; equal-byte gains on held-out data | exact mirror and deterministic delivery. Ours: inexact receiver state (stochastic delay, fusion, expiry), object-level validity, learned long-term utility |
| MirrorComm (arXiv 2611.02405) | F (S0), DR | mirrored world models at sender and receiver with synchronised histories; sends corrections | same synchronisation assumption; no budget-aware long-horizon value |
| WorldGT / Guess and Send (arXiv 2610.29587) | F (S0), DR | ACK-synchronised receiver twin; **counterfactual task-impact** of a packet before sending | current task impact in a near-synchronous twin. Ours: utility over the message lifetime (validity, far-false drift, G4, finite memory, delayed delivery); a learned value. **Closest to A5** |
| Agentic LinkDreamer (arXiv 2610.39258) | F (S0), DR | causal collaborator memory, latent prediction, freshness, uncertainty, link quality, residual budget → reuse / imagine / refresh | missing BEV features under intermittent links; no model of the teammate's private information-state transition; no SEND/SKIP counterfactual value |
| CoDreamer (arXiv 2406.13600) | A, DR | communication inside decentralised learned world models and policies (GNN) | no explicit information-state ledger, stochastic packets or bit budget |
| Dreamer-CPC | DR (to read) | messages generated from latent world-model histories | same as CoDreamer |
| MA-JEPA (arXiv 2609.33563) | F (S0), DR | action-conditioned latent dynamics and imagination, multi-agent | no communication |
| MAMBA (AAMAS 2022) | F (R1) | per-agent world models with learned latent messages, ideal synchronous channel | no stochastic delivery or budget; no receiver-knowledge model |
| Dreaming of Others (arXiv 2605.31361) | DR (to read) | factorised world model with a teammate latent and a ToM head predicting partner **behaviour** from partial histories (proposal, no results) | partner policy / intent, not partner **knowledge state** under our own communication actions. **Closest to A-D's framing** |
| Roth, Simmons, Veloso, AAMAS 2005 (DEC-COMM) and the 2006 what-to-communicate follow-up | F (R2) for 2005 | distribution over possible joint beliefs; communicate when it changes the team action; the 2006 work picks content by expected reward | no learning; no stochastic delivery or finite budget; exact joint-belief tree. The concept of belief-aware communication is theirs |
| Spaan, Oliehoek, Vlassis, ICAPS 2008 | F (R2) | communication inside decentralised planning, with communication cost and stochastic delay | classical planning; no learned transition |
| com-POMDP-IR | DR (to read) | approximates another agent's beliefs for proactive communication planning | to check: whether it learns the transition and whether it handles budgets |
| Ornee & Sun (Whittle index), Sun et al. remote estimation with random delay | F (R1) | value of an update over a random delivery interval, many sources, parallel channels | scalar / Gauss-Markov sources; no teammate knowledge, no task utility |

## 3. Defensible combination (working; must survive the experiments)

The combination the reports allow, in their words:
- a causal sender-side belief over the teammate's information state;
- action-conditioned on SEND/SKIP and on stochastic delivery;
- under a finite communication budget;
- trained to predict downstream decision-relevant transitions (validity, knowledge changes, value);
- used in communication-aware planning.

**Safest claim if everything works:**
> A learned communication-aware information-state model that predicts how teammate knowledge and message validity
> evolve under stochastic delivery and finite communication budgets, and uses those predictions for counterfactual
> communication decisions.

**What each component must show for this to stand:**
- **A5:** beat the classical receiver-relative scores and the receiver-twin-style planner (greedy-v3) at matched rate,
  without an exact mirror.
- **A-D:** a structured or learned teammate-knowledge transition that recovers decisions a hazard model gets wrong,
  and beats a strong classical (count / Bayesian) transition. Otherwise the result is "classical structure suffices".

## 4. Open reading list (to do alongside the experiments)

1. Dreaming of Others (2605.31361): full text. Is the "teammate latent" a knowledge state? Is there any
   communication action?
2. Dreamer-CPC: full text. Message semantics and any channel model.
3. com-POMDP-IR: what belief approximation it uses; budgets; learning.
4. Roth–Simmons–Veloso 2006 (what to communicate): any delivery stochasticity.
5. CoDreamer: full text, to check the channel model and whether messages carry knowledge-state information.

## 5. Log

- 15/12: created from the two Deep Research reports and the S0 / R1 / R2 audits. No new reads yet.
