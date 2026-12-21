# Receiver information state under realistic channels: UAV3D harness design (21/12)

Workplan: workplan-2026-12-21.md, amendment of 21/12 evening, item 2. Written before any lossy-channel run. Every
regime declared here is run and reported; none is added or dropped after seeing results.

## 1. Why the reliable harness cannot show information-state value

In planning3 the receiver r's packet table is filled only by packets that the fleet sent to r, every packet arrives
after 0-2 frames, and the sender learns arrival one frame later. The A5 "S" features project r's set from `table`
plus the in-flight list (a5data.features). In this harness that table is a deterministic function of the fleet's
own send ledger and at most two frames of delay, so S already contains almost everything the held / validity /
in-flight / channel factors could add. The offline result (those factors ~0, geometry 0.57-0.71 of the S -> S+C
gap) follows from this. The remaining S -> SC gap in the reliable harness is what r observes and fuses by itself
(private detections, track deletion, memory expiry). The geometry prior is a partial model of that.

Two consequences:
- In lossy regimes `table` is privileged. Every sender-side method must use a sender view of it (section 3).
- The reliable regime is kept as the control. There, the question is how well r's private observations can be
  predicted (spatial observation model, workplan item 3).

## 2. Regimes (data link fleet -> r, ACK link r -> sender)

All realisations are common random numbers keyed by (seed, receiver r, sender s, frame). They are independent of
the actions, so every method faces the same channel. One frame = 0.5 s (UAV3D).

| id | data delay (frames) | data loss | ACK |
|---|---|---|---|
| R0 (control) | U{0,1,2} (= planning2.delay_actual) | none | at arrival + 1 |
| D4 | U{0..4} | none | at arrival + 1 |
| Li10 | U{0,1,2} | i.i.d. 10% | at arrival + 1 |
| Li30 | U{0,1,2} | i.i.d. 30% | at arrival + 1 |
| Lb10 | U{0,1,2} | Gilbert-Elliott per link (s -> r): mean loss 10%, mean bad burst 4 frames | at arrival + 1 |
| Lb30 | U{0,1,2} | Gilbert-Elliott: mean loss 30%, mean bad burst 4 frames | at arrival + 1 |
| Li30A | as Li30 | as Li30 | delay + U{0,1,2}, ACK lost w.p. 0.3 |
| Lb30A | as Lb30 | as Lb30 | delay + U{0,1,2}, ACK lost w.p. 0.3 |

- Gilbert-Elliott: loss 1 in Bad and 0 in Good, P(B -> G) = 1/4, P(G -> B) = pi_B / (1 - pi_B) / 4, pi_B in
  {0.1, 0.3}. One chain per (seed, r, s) over the scene's frames, started from the stationary distribution.
- R0 with the legacy code path must reproduce the existing results bit for bit (test).
- No automatic retransmission. A method can resend a message, and every resend is charged.
- Overheard packets (rxbelief L features) pass through the same regime on the s' -> s link.

## 3. Sender information (identical for every method in a regime)

The sender (fleet scheduler for r) observes its sent packets, the ACKs that have arrived, overheard packets, its own
tracks and broadcast poses. It does not observe r's table or fused set.
- **S (optimistic ledger).** r's table is projected from every sent packet, assumed delivered after the maximum
  delay. In R0 this matches the current S semantics up to the delay assumption.
- **S-ack.** The table is projected from ACKed packets only.
- **SG.** S plus the geometry factor.
- **SAB (analytical belief).** Per packet, P(held | ACK history) from the regime's loss, delay and ACK
  distributions, with online estimates from the sender's own ACK history (Beta prior). A variant with true regime
  parameters (SAB-p) is reported as a diagnostic.
- **SLB (learned belief).** C-hat predicted from sender observables (S, AB, ACK history), trained per regime on
  training-scene logs with the true table as the label. Labels come from simulation, not from counterfactual
  rollouts.
- **SC (true C).** Privileged diagnostic, not a certified upper bound.
- **Baselines.** greedy-objt, q3u and q3uc receive the same optimistic-ledger view, and q3u / q3uc also the
  ACK-only view. Send-on-change with ACK (q3u family) stays mandatory.

The A5 utility scorer stays the round-2 GBDT trained on reliable-regime labels (utility conditional on delivery) in
phase 1. Lossy-regime counterfactual labels on a subset are phase 2, only if phase 1 shows that the scorer, rather
than the belief, limits the decisions.

## 4. Costs and budgets

- Rate grid: the same 5 thresholds per rule, matched as before to 0.03-0.15 kbit/s per receiver. Contrasts at
  0.05, 0.08, 0.10, 0.12 and 0.15 kbit/s by interpolation. Lost packets count toward the rate (airtime used).
- ACK cost: 16 bits per ACK on the reverse link, reported separately and in a charged variant. Overhearing is
  free (broadcast medium, declared); the feedback digest stays charged.

## 5. Scenes, metrics and analysis

- Row-1 train scenes: 12 design and 35 A5-out-of-fold (as receiver-belief.md s5). Val is used only after the design
  is locked; test stays untouched.
- Metrics: AP, F1, G3/G4 recall at matched precision, FP and TP per received frame, localisation error, delivered
  packet fraction and ACK statistics. Scene bootstrap 1000 (rxb_closed_report.py).
- Primary quantities per regime: the S -> SC gap and the share of it recovered by SG, SAB, SLB and S-ack, each with
  an interval. Also SAB versus SLB, and every belief arm versus greedy / q3u / q3uc. Read the regime trend
  (R0 -> Li -> Lb -> A) as a whole; no single favourable regime is singled out.

## 6. Implementation

- `swarmwm/w0/chan.py`: regime parsing and realisations; GE chains; tests (stationary loss and burst length within
  Monte-Carlo error; R0 equals delay_actual).
- planning3.run: arm suffix `-CH<id>`. Without the suffix the legacy path runs unchanged. With it: lost packets
  never enter `pending`; `sent_log` carries the sender's view (ACK frame or never); in-flight = sent, unACKed and
  not timed out; policies get the sender-view table; true-table features only for SC. A per-arm channel log is
  written (delivered fraction, ACKs).
- rxbelief.known_packets / belief_feats: regime-aware P(arrived) with loss, delay and ACK impairments.
- a5data.ledger_feats and features: computed from the sender view.
- The run is queued behind the label and new-row jobs at <= 4 processes, within memory (WSL 12 GB).
