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

## 7. Implementation notes (21/12, written before any lossy-regime result)

Code: `w0/chan.py` (regimes, realisations, sender view, regime-aware P(arrived)), `w0/chan_sim.py` (simulator under a
regime; planning3.run dispatches arms with `-CH<id>`, optional `-V<ack|opt>`), `w0/chan_policy.py` (belief rules),
`w0/chan_chat.py` (per-regime C-hat), `w0/chan_report.py` (per-regime report; reuses rxb_closed_report.metrics/job),
`runs/swarmwm/scripts/chan_closed.sh` (chain), `chan_smoke.sh`, tests `w0/test_chan.py`. planning3 itself gets only the
two parse tokens, the dispatch and an `ack_bits` dump key for CH arms; the legacy path is unchanged.

Deviations and precisions (declared):
1. **Correction to s1.** The A5 S features (a5data.FEAT_S) do not read `table`: they are track state plus the sender
   ledger (since_sent, last_acked, ack_age, send counts). The table and in-flight list enter only the C features, the
   q3u / q3uc projection and the planner. The argument of s1 still holds: in the reliable harness the ledger with
   ACK-at-arrival+1 determines the receiver table exactly (tested: the ACK-only sender view equals the true table,
   in-flight list and ACK flags under R0, `test_sender_view_legacy_equals_truth`).
2. **Sender views.** `ack`: table = ACKed packets, in-flight = sent, unACKed and younger than the timeout
   (dmax + 1 + ack_extra frames). `opt`: in addition, timed-out unACKed packets are assumed delivered (table and
   ledger). Under R0 both views equal the truth, so every `-CHR0` arm reproduces its legacy arm (equality smoke).
3. **Belief rules use the `ack` view** (they do their own inference from raw ACK information). S is run in both views
   (S = opt, Sack = ack); q3u / q3uc in both views; greedy-objt in the opt view. SC reads the true table and true
   in-flight list for its C features; its ledger features come from the ack view.
4. **SAB (online)** knows the delay bounds (dmax, ACK extra) and estimates its link's no-ACK probability from its own
   resolved packets with a Beta(1, 9) prior, attributing it entirely to data loss (no ACK-loss model). **SABp** knows
   all regime parameters; under Gilbert-Elliott it conditions the loss probability of an unACKed packet on the
   nearest resolved own packet of the same link (ACKed -> Good; timed out -> Bad with posterior
   loss / (loss + (1 - loss) ack_loss)). Overheard packets: heard on the snd -> s link by the regime's realisation;
   P(at r) = (1 - loss) P(d <= dm).
5. **AB feature definitions are unchanged** (the scorers are the reliable-regime GBDTs): only the P(arrived) inputs
   change. The `eta` feature keeps its 2-frame horizon (as trained), also under D4.
6. **SLB and SLBr.** SLB = reliable-regime C-hat (reference); SLBr = per-regime C-hat trained on rows logged from
   q3u-T9.21 and rand-P0.3 (both `-V ack`) on the 93 A5 train scenes (offsets 1,2,4,5,7,8,10,11), up to 6 sampled
   candidates per decision (stream (seed, f, r, 4343)); SLBr is also trained and run for R0 so that the learned
   belief is built the same way in every regime. Both use the SLB GBDT scorer.
7. **SG** uses the rxb SG model (`rxb_policy.py train SG`, trained in R0 by the parallel SG workstream). The chain
   waits for SG.pkl and its thresholds before the closed loop; under R0 it reuses the rxb SG closed-loop dump when it
   exists (identical by construction).
8. **Planner and q3u under D4.** The greedy planner samples in-flight delays from U{lo..dmax} and q3u / q3uc project
   in-flight packets at sent + dmax (both identical to the legacy code for dmax = 2). No method models loss in its
   projection except through the belief (the planner and q3u are optimistic about in-flight packets).
9. **Matched precision target** is the reliable-regime value (rxb matched_<tag>.json p_target) in every regime, so
   recall-at-precision numbers are comparable across regimes.
10. **Runtime gate**: before each chunk the chain waits for WSL MemAvailable > 5 GB and fewer than 11 python
    processes (queued behind the label and new-row jobs), then runs at 4 processes. Every chunk (regime x scene set x
    rule family) has its own dump, flag and completeness check (all arms x all scenes), so a kill loses one chunk.
11. **Greedy planner last.** greedy-objt costs about 3 s per decision (about 10x the other arms), so its chunks for all
    lossy regimes run after every other chunk; each lossy-regime report is then recomputed with the greedy rows. No arm
    is dropped.
12. **ACK charging of legacy rows (R0 report).** Legacy dumps carry no `ack_bits`; in the ACK-charged report they are
    charged 16 bits per packet (every packet is delivered and ACKed in R0), as the CH arms are.

Smoke (21/12, scene_0000, `chan_smoke.sh`):
- Equality: 6 legacy arms (q3u-T9.21, greedy-objt-L0-Osn7, rxb S / SAB / SLB / SC) against their `-CHR0` and
  `-CHR0-Vack` copies: 12 of 12 identical in actions, evaluation records and bits. The legacy arms equal the 08:38
  closed-loop dump (`closed_design.pkl.gz`, scene 0).
- Lossy (Lb30A): runs for q3u in both views, SAB, SABp, SC, plus greedy under D4. Delivered fraction 0.62-0.79,
  ACKed 0.52-0.60 of sent. SAB and SABp choose differently in 26 of 95 decisions. C-hat rows: 49 columns, no NaN.
  SLBr runs with a stand-in model.
- Tests: test_chan.py 9 passed.

## 8. Controls and channel-aware utility (23/12; written before any of these runs)

Workplan amendment of 23/12, items 1-4 (reviewer follow-up on 312cbe14). Implemented in chan_ctl.py (views),
chan_sim.py / chan_policy.py / planning3.parse (new tokens only), stat_sens.py (statistics), chan_labels.py +
chan_train.py (lossy labels). No existing arm string changes behaviour; this is checked by a regression run of existing
arms against the chain's dumps (ctl_smoke.sh) and by test_chan_ctl.py.

**8.1 Sender-local baselines.** q3u / q3uc / greedy-objt fuse r's own estimate set (`fc.own`), and the greedy
planner's targets include it. New tokens, valid only with -CH<id>:
- `-SL0`: r's own set is not used (empty at every planner step). Planner targets are clustered from the senders'
  tracks only.
- `-SLG` / `-SLG110`: r's own set is replaced by an analytical spatial-observation prediction. It is the clustered
  senders' tracks within 75 m / 110 m (horizontal) of r's broadcast pose at the decision frame. 75 m is the median and
  110 m the 90th percentile of r's own detections' distance to r's UAV (uav_id_check.json). Validity u = cluster
  existence. Targets as SL0. The pose is exact and uncharged, as for SG.
- Arms: q3u-T{0,9.21,25,50,100}, q3uc-T{9.21,25,50,100} x {SL0, SLG, SLG110} x {R0, Li30, Lb30}, optimistic view as
  the existing q3u. greedy-objt-L{0,3e-5,1e-4,3e-4} x {SL0, SLG} x {R0, Lb30}, last because of its cost.
- SCG (S + true C + geometry) is an extra privileged diagnostic in R0, Li30 and Lb30. It is trained like SG
  (rxb_policy train S,SCG into a separate model dir; S is retrained only as a reproduction check).
- Coordination overhead is reported separately and never added to the rate axis. Per decision the new-token arms
  record the number of fleet-wide candidates and the size of r's own set. Message models (declared):
  - M1: one bid per sender (32 bit), i.e. 4 x 32 bit per decision;
  - M2: every candidate summary (32 bit each);
  - M3: upload of r's own set to the scheduler (36 bit per estimate). M3 is the cost a centralised baseline needs to
    use r's private observations.

**8.2 Pose sensitivity.** The geometry features of SG, SAB and SLB are computed with:
- POs2: stale pose, 2 frames;
- POh4: updated every 4 frames, held;
- POv2: 2-frame latency, constant-velocity extrapolation over time;
- POw4: updated every 4 frames, extrapolated.

POs1 and POh2 are smoke-tested but not run in the main grid (the milder versions of the same mechanisms; declared
reduction for cost). Regimes R0 then Lb30. Models unchanged. Telemetry cost: 64 bit per pose, 5 poses per update for
the scheduler of r, i.e. 320 bit per frame at full rate and 80 bit per frame for the 4-frame variants. It is added to
the rate axis only in the charged reading (stat_sens.py --charge_pose; exact-pose arms are charged 320 bit per frame).

*Correction (23/12, after the first charged statistics run, before any pose-grid run).* The 320 bit per frame
model counts every pose once per scheduler (unicast). Each UAV broadcasts its pose and all schedulers hear it, so
the main charged reading now uses a broadcast model: 64 bit per receiver-frame (0.128 kbit/s per UAV at ~2 Hz, the
figure in the review), and 16 bit for the 4-frame variants. The unicast model (x5) is kept as an upper-bound reading
(stat_sens.py --pose_unicast; the first rxb design run is stored as rxb_design_charged_unicast).

**8.3 Statistics sensitivity (post hoc).** The preregistered fixed-rate analysis stays primary. stat_sens.py adds:
- rate coordinates recomputed inside each bootstrap replicate;
- TOST at margins 0.0005 / 0.001 / 0.002 AP (90% percentile interval inside +-m), chosen after seeing results, so
  not confirmatory;
- absolute numerator / denominator gaps beside recovery ratios, with an instability flag (denominator 95% lower
  bound <= 0.0005 AP, or > 2.5% of replicates <= 0);
- charged readings (ACK, pose).

It is run on rxb design / oof (with SG) and on the channel regimes as their dumps exist.

**8.4 Channel-aware utility.**
- **Labels.** Lossy-regime PAIR labels for Li30 and Lb30 (Lb30A queued after them). 32 train scenes, stratified 8 per
  town and 2 per row from rows 2-5 of the 686 pool (rng 2312). Row-1 scenes, including the 47 closed-loop
  evaluation scenes, are excluded; no val, no test.
- **Source behaviour.** Simulated inline under the regime channel (common random numbers, scene seed = scene
  number): q3u-T9.21 (ACK view) and rand-P0.3. These are the behaviour arms of the C-hat logs.
- **Candidates per decision.** SKIP, the executed action, the planner shortlist on the sender view, and NRAND random
  candidates, as a5data.
- **Rollouts.** Each candidate is rolled out to the end of the scene under the same channel realisations, with the
  logged actions replayed after the decision frame.
- **Label.** dU = dTP - dFP summed over the remaining frames at the R0 operating score (s_op of the A5 label cache),
  the same definition as the R0 labels.
- **Features stored.** FEATS from the sender view (S, view-C, G), the online belief features (F_BELIEF) and true C
  (diagnostic only).
- **Scorers** (chan_train.py; HistGradientBoosting, max_iter 300, lr 0.05, as rxb_policy):
  - `Sx` (S features, lossy labels of the regime);
  - `SABx` (S + F_BELIEF, lossy labels);
  - `S0x` (S features, the existing R0 labels of the same 32 scenes; size-matched control for "channel-adapted"
    versus "more labels").
  Thresholds are set as rxb_policy: matched send fractions for 0.03-0.15 kbit/s at the label trajectories' mean
  packet size.
- **Closed loop.** On the 12 design + 35 OOF scenes under the same regime, ACK view. Contrasts:
  - Sx - Sack (frozen R0 scorer, same view);
  - SABx - SAB;
  - Sx - S0x;
  - SABx - SG;
  - all vs greedy / q3u / q3uc;
  - and vs the sender-local SL0 / SLG baselines.
- Label realisations are realised (one channel draw per decision, CRN), so the scorers learn the expected utility
  given the features. SABp is a parameter-aware approximate filter, not a Bayes optimum.

**8.5 Order and resources** (ctl_closed.sh, hidden, resource gate as chan_closed.sh, <= 3 processes):
1. SCG training;
2. SCG and the q3u / q3uc sender-local arms in R0 / Li30 / Lb30;
3. lossy labels and scorers, then Sx / SABx / S0x closed loop;
4. pose sensitivity R0 then Lb30;
5. greedy sender-local arms.

Every chunk has a flag, a dump and a completeness check, and is resumable. Reports come from stat_sens.py per regime
and tag.
