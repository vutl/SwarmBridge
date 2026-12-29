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
| CoDreamer (arXiv 2406.13600) | F (15/12; appendix via summary) | always-on GNN message passing inside each agent's RSSM (reward/terminal heads) and actor-critic; range-gated edges ‖p_i−p_j‖≤C; agents "implicitly" capture others, "does not need to explicitly model all other agents"; results on Estimate Game, VMAS (marginal), Melting Pot | no SEND/SKIP action, no loss/delay/bit budget/ACK, no teammate-knowledge state; imagination reuses the start graph |
| Dreamer-CPC (arXiv 2607.19809, Takayama et al., Jul 2026) | A (16/12) | each agent keeps its own DreamerV3 world model + message module; messages inferred from latent states (observation/action history), CPC-based; Observer and CatchApple tasks, beats IPPO-CPC / no-comm | abstract states no loss, delay or budget. Occupies "world-model history makes better messages" |
| MA-JEPA (arXiv 2609.33563) | F (S0), DR | action-conditioned latent dynamics and imagination, multi-agent | no communication |
| MAMBA (AAMAS 2022) | F (R1) | per-agent world models with learned latent messages, ideal synchronous channel | no stochastic delivery or budget; no receiver-knowledge model |
| Dreaming of Others (arXiv 2605.31361) | F (15/12) | RSSM latent split [z_env, z_team]; ToM head supervised by the teammate's **next action** ("character, intent, and predicted actions"); 5-page conceptual workshop paper, "we do not report empirical results" | setting explicitly excludes "explicit communication channels"; models policy, not knowledge state; no communication action. Closest in framing to A-D but does not occupy it |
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

1. ~~Dreaming of Others~~ (done 15/12: behaviour latent, no communication).
2. Dreamer-CPC: full text. Message semantics and any channel model.
3. com-POMDP-IR: what belief approximation it uses; budgets; learning.
4. Roth–Simmons–Veloso 2006 (what to communicate): any delivery stochasticity.
5. ~~CoDreamer~~ (done 15/12: range-gated always-on GNN, no channel model).
6. MA-Dreamer (2204.04687), MACI, Intention Sharing, GAWM (2501.10116): new leads.

## 5. Log

- 15/12: created from the two Deep Research reports and the S0 / R1 / R2 audits.
- 15/12 (later): read in full: Dreaming of Others, CoDreamer (main text verbatim, appendix via summary). Neither models the teammate's held-information transition under the sender's own communication action, and neither has a stochastic budgeted channel. Not found yet (the automated search was blocked): Dreamer-CPC, com-POMDP-IR. Exact ids are needed. Leads from related work, not yet read: MA-Dreamer (arXiv 2204.04687, communication via shared latent rollouts), MACI (Pretorius et al.), Intention Sharing (Kim et al., ICLR 2021), GAWM (arXiv 2501.10116).
- 16/12: ChatGPT external review (Deep Research PDF, 16/12) added two items, checked against arXiv abstracts:
  - **Receiver-Specific Interventional Valuation of Semantic Atoms** (arXiv 2610.21504, Dehghani et al., Oct 2026).
    Abstract read (A):
    - signed per-receiver value of message atoms, identified by prospective randomized controlled delivery;
    - a shadow receiver estimates the utility from transmitter-available information;
    - LOO and Shapley atom values; limited link budget;
    - four-receiver intersection benchmark.
    - The abstract states no stochastic loss or delay.
    - **This is the closest prior art to A5.** Learned signed SEND/SKIP or receiver-specific utility is not novel.
  - com-POMDP-IR, Renoux et al. RO-MAN 2020 (via Spaan's publication page): the fetch timed out, so it is still
    not verified first-hand. The review states that recipient knowledge is modelled with duplicated state factors,
    together with proactive communication actions and robustness to lost messages. Until verified, the audit
    assumes this is correct, so no claim "first to model what a teammate knows for communication planning".
  - Ask-type multi-agent POMDP VoI (IEEE RA-L 2026, doc 11560930): not read.
- 30/12: search for prior art on metric-derived labels for message selection (web and arXiv only; F = method text read, A = abstract only, S = search snippet only). It narrows the contributions of the UAV3D paper.
  - **ORIC** (arXiv 2410.18919, F): exact difference of set mAP with and without offloading one image, used as a regression label for a send / do-not-send decision. The idea "marginal mAP as a supervised label for a communication decision" is taken. Whole images, one static link, no temporal consequence, no delay or loss.
  - **DetGain** (arXiv 2511.14197, F): closed-form effect of inserting one true or false positive with score s on dataset AP, used to choose training images. Our h1, h0 are the large-sample version of the same quantity, evaluated on the empirical precision curve. The weights are not a contribution; we cite them.
  - **MUTE** (arXiv 2607.03473, F): squared-loss regression of a counterfactual message value (value with and without the message) in multi-agent RL. No perception metric, no delay.
  - Dehghani et al. (arXiv 2610.21504, A), Mirror-JEPA (arXiv 2611.36561, A), Aoki et al. (arXiv 2004.10927, F): sender-side models of the receiver from history exist. "Receiver-aware from sender-accessible information" is not novel as a concept.
  - Hao et al. (arXiv 2611.06635, F): uncertainty-based selection of feature cells on the same dataset family; no selection rule is learned and no loss or delay is modelled. To be cited.
  - Remaining space, to our knowledge and with this limited search: per-message labels for object-level cooperative tracking, equal to the first-order effect on pooled AP accumulated over a counterfactual rollout with the same channel realisation, and the measured consequence of the label choice for closed-loop AP. The wording "influence function" is not used.
  - Ghnaya et al. (CNSM 2022, F, IFIP open PDF): actor-critic choice of field-of-view regions whose objects go into a message; the reward is a hand-built visibility value (distance and occlusion towards each neighbour). No message history, no detection metric, no per-object value. The search summary had attributed an entropy estimate from message history to this paper; that is Higuchi et al. (IV 2019) as described in its related work.
  - Lyu et al. (VNC 2025, F, open repository copy): value-of-information functions for the ETSI service. The sender keeps two estimates of each object, its own (LEM) and the one the network should have from the exchanged messages (VEI), and ranks objects by the Kullback-Leibler divergence between them or by the expected covariance divergence. Designed by hand, evaluated by tracking error; no detection metric, no learning, no long-term effect of a message. It describes Higuchi et al. (IV 2019) as a rule of the same kind that drops updates of low expected gain when the channel is loaded.
  - Lyu, Pesch, O'Driscoll (arXiv 2611.38276, 27/11/2026, F): adds a bounded Bhattacharyya term for disagreement to the same functions; receiver error under a payload limit; no AP, no learning.
  - Consequence: "send what the receiver should not know yet, judged from the message history" is established for object-level messages. Our discrepancy rule without private receiver data (q3u-SL0, Mahalanobis distance to the estimate implied by sent messages) is close to the mean term of the Kullback-Leibler function, so this family is represented among the baselines. The divergence itself is not implemented.
  - Not read, needed before submission: Higuchi et al. (IV 2019; closed access), Delooz et al. (IEEE Access 2022; open access, automatic download refused).
  - Baseline gap found by the same check: no rule from a V2X standard was in our set. The ETSI TS 103 324 rule is added (predictive-receiver-model.md, 10.10).
