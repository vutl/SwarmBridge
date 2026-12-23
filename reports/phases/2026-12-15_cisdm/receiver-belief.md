# Receiver-state belief for A5 (workstream 3 of workplan-2026-12-21; six arms of workplan-2026-12-16 s2b)

Status 21/12: implementation, tests and offline feature extraction running; offline results and the closed-loop
pre-registration follow in this file.

## 1. Question

In the A5 harness (UAV3D coverage2/planning3, receiver Rc0.1, PAIR5 labels U = dTP − dFP), the utility model with
the scheduler-level receiver block C (receiver table, fused set, in-flight packets) beats the sender-local model S.
C is privileged at a sender. Question: how much of the S → S+C utility gap can a sender recover from information it
can actually have, and which part of the receiver state carries it?

Primary metric: utility recovered, rec(q) = (U(arm) − U(S)) / (U(S+C) − U(S)) at matched send fractions q, out of fold.
Belief accuracy (AUC / R² against the true C) is secondary.

## 2. Arms and the factored belief

| Arm | Information at sender s about receiver r | Code |
|---|---|---|
| S | own track state, own sends and ACKs to r | a5data FEAT_S |
| S+L | + packets of other senders to r that s overheard | `ov_*` |
| S+AB | + analytic belief, factored (below) | `ab_*`, `ch_*`, `geo_*` |
| S+LB | + Ĉ = MLP(S, AB) → FEAT_C, supervised on true C in training logs only, cross-fitted | rxb_analyse |
| S+FB | + C-like features against a delayed digest of r's fused set; digest bits charged | `fb<T><q>_*` |
| S+C | true C (diagnostic) | a5data FEAT_C |
| S+C+AB | does the belief add anything once C is known | |

Factors of the belief (each also tested alone as S+factor):

- **held** (L + H): known packets to r about this object (own key, or within 2 m after dead reckoning), and
  P(r holds a copy) = 1 − Π(1 − p_arr). p_arr = 1 for an ACKed own packet; 1/(3 − d) for an unACKed own packet sent d
  frames ago (delay is uniform on {0, 1, 2} frames and no packet is lost, so an unACKed packet is still due);
  min(1, (d + 1)/3) for an overheard packet, whose delay to r the sender does not know.
- **validity**: expected age, predicted std (growth()) and validity u (planning3.validity, receiver model) of the
  freshest copy, as an expectation over which copy has arrived.
- **in-flight**: expected copies still in flight, expected time to the next arrival.
- **channel**: mean delay revealed by s's ACKs to r (last 6 frames), share of s's recent packets not yet ACKed.
- **geometry**: horizontal distance of the object to r's UAV, r's altitude, distance s–r (UAV poses = translation of
  CAMERA_BOTTOM_id_i per sample from v1.0 calibrated_sensor; declared as broadcast shared state).

Causality rules (tested in test_rxbelief.py): only sends with sent_f < f are used; another sender's packet is known to
s only after its own overhearing delay (same delay model as delivery, declared); the due frame of another sender's
packet at r is never read; ACK of an own packet is known at due + 1, as in a5data.ledger_feats.

Feedback digest: r broadcasts its fused set every T_fb ∈ {1, 2, 4} frames; the digest made at frame g is available to
senders at g + D_FB (D_FB = 1 frame). Positions are quantised to 1 m (coarse, 28 bits per estimate) or 0.25 m (fine,
36 bits); header 32 bits. Digest bits = 32 + n_est · b per broadcast per receiver, counted against the send budget.

Deviations from workplan-2026-12-16: (a) the harness channel has no packet loss, so "overhearing with the delivery
loss model" becomes overhearing with the delivery delay model; (b) the geometric prior uses distances, not a camera
frustum test (the four oblique cameras of each UAV cover a wide area; the frustum test is left as an extension).

## 3. Offline (feature-only) protocol

- Data: the existing PAIR5 decisions of the 4 source arms on the 93 train scenes (offsets 1, 2, 4, 5, 7, 8, 10, 11) and
  their labels (labels.npz, round 2). rxbelief.py recomputes the belief features for every non-SKIP candidate from the
  logged action jsons (replaying the logged trajectory of each receiver; no rollouts).
- Learner: the A5 GBDT (HistGradientBoostingRegressor, 300 iterations, lr 0.05) on U; 4 scene folds (as a5_analyse).
  S+LB: Ĉ out of fold for the test side, inner 2-fold cross-fit for the training side.
- Metrics: utility per decision at q ∈ {0.05, 0.1, 0.2, 0.3, 0.5} (top-scored candidate of the top-q decisions),
  rec(q), decision_eval at the training-fold threshold; scene-cluster bootstrap (1000) for U(arm) − U(S) and rec(q).
  FB arms reported uncharged (information value) and charged (digest bits converted to messages at the mean message
  size and removed from the budget).
- Commands: `runs/swarmwm/scripts/rxb_feats.sh 4` (features, outside git), then
  `python -I rxb_analyse.py` → runs/swarmwm/rxb/offline.json.

## 4. Offline results (21/12; runs/swarmwm/rxb/offline.json)

Setup: 222,262 candidates, 35,292 decisions, 93 scenes, all candidates joined to belief features. ΔS = U(arm) − U(S)
per decision at matched send fraction q; 95% scene-cluster bootstrap CI; rec = (U(arm) − U(S)) / (U(S+C) − U(S)).
U(S) = 0.095 / 0.136 / 0.190 / 0.238 / 0.282 at q = 0.05 / 0.1 / 0.2 / 0.3 / 0.5.

| Arm | ΔS q=0.05 | ΔS q=0.1 | ΔS q=0.2 | ΔS q=0.3 | ΔS q=0.5 | rec (range over q) | U at fitted thr |
|---|---|---|---|---|---|---|---|
| S+C (reference) | +0.071 [+0.044, +0.101] | +0.135 [+0.092, +0.180] | +0.210 [+0.160, +0.259] | +0.225 [+0.172, +0.279] | +0.209 [+0.153, +0.264] | 1 | 0.495 |
| S+AB | +0.054 [+0.024, +0.084] | +0.097 [+0.059, +0.136] | +0.133 [+0.088, +0.181] | +0.147 [+0.100, +0.200] | +0.157 [+0.112, +0.209] | 0.63–0.75 | 0.446 |
| S+geometry | +0.046 [+0.017, +0.075] | +0.090 [+0.050, +0.131] | +0.124 [+0.075, +0.173] | +0.127 [+0.080, +0.181] | +0.148 [+0.101, +0.203] | 0.57–0.71 | 0.439 |
| S+held | +0.002 | +0.003 | +0.009 | −0.003 | +0.010 | ≈ 0 (CIs include 0) | 0.305 |
| S+validity | +0.005 | +0.001 | +0.008 | +0.005 | +0.003 | ≈ 0 | 0.297 |
| S+inflight | +0.005 | +0.003 | +0.006 | +0.004 | +0.003 | ≈ 0 | 0.302 |
| S+channel | +0.002 | −0.000 | +0.002 | −0.007 | +0.002 | ≈ 0 | 0.295 |
| S+LB (C-hat) | +0.048 | +0.071 | +0.097 | +0.111 | +0.118 | 0.46–0.67 | 0.404 |
| S+AB+LB | +0.056 | +0.099 | +0.135 | +0.155 | +0.170 | 0.64–0.82 | 0.448 |
| S+FB1f, uncharged | +0.065 | +0.094 | +0.138 | +0.139 | +0.140 | 0.62–0.92 | 0.423 |
| S+FB4c, uncharged | +0.044 | +0.066 | +0.083 | +0.082 | +0.089 | 0.37–0.62 | 0.380 |
| any S+FB, charged | −U(S) | | | | | digest costs 5.2–28.9 messages per decision | |
| S+C+AB | +0.084 | +0.162 | +0.232 | +0.252 | +0.249 | 1.11–1.20 | 0.528 |

The other FB grid points lie between FB1f and FB4c, and coarser or less frequent digests recover less.

Belief accuracy (secondary):
- AUC of ab_pv_own for the true "held" is 0.999; AUC of ab_pv is 0.990.
- Spearman of ab_age with held_age on held rows is 0.94.
- R² of C-hat is 0.97–1.00 for the held / age / std / u columns, 0.92 for infl_key, 0.29–0.53 for the fused-set
  neighbourhood columns, and 0.05 for near_own.
- AUC of geo_dr for near_own is 0.70.

Reading:
1. A sender can recover about two thirds of the S→S+C utility gap (rec 0.63–0.75 for S+AB; all CIs of ΔS exclude 0).
2. Almost all of that comes from the geometry factor, i.e. where r's UAV is relative to the object (a self-view
   prior). The held / validity / in-flight / channel factors add about 0: in this harness nothing is lost and own
   packets are ACKed within 3 frames, so S's ACK features already carry them. Their belief is accurate (AUC 0.99+),
   but it is not decision-relevant beyond S.
3. The learned C-hat is accurate where C is easy (held, age) and poor where the gap lives (near_own R² 0.05). Used
   alone it recovers less than the analytic features. Combined with them it adds a little (S+AB+LB 0.64–0.82).
4. S+C+AB exceeds S+C (rec 1.11–1.20). The pose prior carries information that the current C block does not
   contain. A plausible reading is r's own view in the next frames, as the UAVs move; this is not tested here.
5. A full fused-set digest carries C-level information (uncharged FB1f rec up to 0.92 at q = 0.05). It costs
   1.7–9.6 kbit/s per receiver, against an A5 budget of 0.03–0.15 kbit/s, so it is infeasible as declared. In the
   closed loop every FB rule is infeasible at every pre-registered rate (thresholds.json), so no FB rule is run.
   A cheap feedback would have to be query-like: per candidate or event driven. That is the PROBE action of
   workstream 6, not a broadcast digest.

Limitations:
- Offline and feature-only: labels are the PAIR5 counterfactuals of the logged source arms.
- The geometry prior assumes that poses are broadcast shared state. The UAV index mapping (CAMERA_*_id_i ↔ harness
  sender i) is supported by its predictive value (AUC 0.70 for near_own) but not checked directly.
- Train scenes only. Row 1 only (old 140/12/35 setup).

## 5. Closed-loop pre-registration (written 21/12 before any closed-loop run; not changed after seeing results)

- Rules (rxb_policy.py, planning3 arm `a5-rxb_<set>-T<thr>-Rc0.1`): S, SL, SAB, SLB, SC and SFB{1,2,4}{c,f}. All are
  the A5 GBDT on U trained once on all 93 A5 train scenes with round-2 labels (4 source arms), so S and SC are
  retrained references on the same rows as the belief rules. SLB: C-hat MLP (S, AB) → FEAT_C on all 93 scenes; its
  GBDT is trained on 2-fold scene cross-fitted C-hat.
- Thresholds: 5 per rule, matching the offline send fraction to 0.03, 0.06, 0.09, 0.12, 0.15 kbit/s per receiver
  (as a5policy.thresholds; frame interval 0.5 s). For FB rules the mean digest rate on the training trajectories is
  subtracted first; a rate at which the digest alone exceeds the budget is recorded as infeasible and not run.
- Charging: planning3 adds the digest bits of every broadcast to the arm's bits (kbit_per_rx_s includes them).
- Scenes: the 12 design scenes (offset 0) and the 35 A5-out-of-fold scenes (offsets 3, 6, 9), analysed separately.
  Test split untouched; val not used.
- Primary contrasts (matched rate, interpolation at 0.05, 0.08, 0.10, 0.12, 0.15 kbit/s, scene bootstrap 1000):
  AP of SAB − S, SLB − S, SL − S, best feasible SFB − S, SC − S, and the recovered fraction
  (X − S)/(SC − S) where SC − S is positive. Secondary: G4 recall at matched precision, F1, contrasts against
  greedy-objt-L*-Rc0.1-Osn7 and q3u-T*-Rc0.1 from the existing dumps of the same scenes.
- No gate: every rule is run and reported, positive or negative.
- Command: `runs/swarmwm/scripts/rxb_closed.sh 4` (waits for the features; offline analysis, training, closed loop).

## Identity mapping and telemetry (21/12, review item 4; runs/swarmwm/rxb/uav_id_check.json)

**Question.** The geometry factor assumes that harness agent j (detections `det_train/*/agentft{j}`) is the UAV
whose pose is `CAMERA_BOTTOM_id_j` in the v1.0 metadata. Section 4 supported this only indirectly (AUC 0.70 for
near_own). It is now checked directly on all row-1 train scenes in the detection cache (score >= 0.3). The script
is `w0/uav_id_check.py`; it reads metadata and detector outputs only and writes aggregates.

**Geometry of the fleet.** The five bottom cameras fly as a plus-shaped formation at 61-66 m altitude:
- id_0 is at the centre and id_1-id_4 are about 20 m from it;
- the formation moves about 5 m per frame (median 4.95 m, max 5.45 m per 0.5 s);
- each agent's detections cover an area about 160 m x 140 m.

Footprints are therefore much larger than the UAV spacing, and the agents' detection sets overlap almost
completely.

**Naive test: nearest UAV (uninformative).** Each detection of agent j is assigned to the nearest UAV. The diagonal
fraction is 0.21, about chance (0.20). Every agent's row has the same shape, because the column reflects where the
objects are, not who saw them. The test also fails on detections unique to one agent (no detection of another
agent within 2 m): diagonal 0.18. These detections are mostly isolated false positives.

**Edge test (informative).** A detection that at least 3 of the other 4 agents see, but agent j misses
(match radius 2 m, each cluster counted once), should lie on the side of the formation away from UAV j. It is
assigned to the farthest UAV:

| missed only by agent j | farthest = id_0 | id_1 | id_2 | id_3 | id_4 | row diagonal |
|---|---|---|---|---|---|---|
| agent 0 | 0 | 170 | 300 | 252 | 312 | n/a (centre UAV is never farthest) |
| agent 1 | 0 | **2521** | 827 | 1207 | 512 | 0.50 |
| agent 2 | 0 | 673 | **4584** | 587 | 2107 | 0.58 |
| agent 3 | 0 | 822 | 486 | **4558** | 1621 | 0.61 |
| agent 4 | 0 | 349 | 1334 | 1962 | **5844** | 0.62 |

- For agents 1-4 the diagonal is the row maximum. Chance is 0.25, since id_0 is the centre and never the farthest.
- Most off-diagonal mass falls on the neighbouring side of the plus.
- Agent 0 rarely is the only agent to miss a detection (1,034 clusters, against 5,067-9,489 for the others). This
  is consistent with a central UAV whose footprint is covered by everyone; by elimination it maps to id_0.

**Verdict.** The mapping agent j <-> CAMERA_*_id_j holds for j = 1-4 by the edge test and for j = 0 by elimination
and position. The geometry factor reads the right UAV's pose. Because the formation is tight, geo_dr mostly encodes
an object's distance from the formation centre and its side of the formation, not a separate per-UAV view.

**Telemetry assumptions (declared).**
- Which pose is used: the geometry prior uses r's and s's CAMERA_BOTTOM poses at the decision frame f. This assumes
  zero-latency pose sharing. A one-frame-stale pose would be off by about 5 m, against a footprint of about
  +-80 m.
- Rate and cost: one pose per UAV per frame (2 Hz). A 3D position at 0.1 m resolution in a +-3 km local frame,
  plus UAV id and a frame stamp, is about 64 bits, i.e. about 0.13 kbit/s per broadcasting UAV. Without delta
  coding, a receiver hearing four others gets about 0.5 kbit/s.
- Why it is not charged: that is larger than the A5 perception budget (0.03-0.15 kbit/s per receiver), so it is
  declared as command-and-control / flight-safety telemetry that the swarm shares anyway, and it is not charged to
  the perception budget. This is an assumption, not a measurement. Charging it, or delta-coding the rigid formation
  (common velocity plus fixed offsets, a few bits per frame), remains an open cost item.
- Overhearing (L factor) stays free on the broadcast medium (declared); the feedback digest (FB rules) is charged.
- Sensitivity checks not run: a stale-pose (f - 1) closed-loop variant, and a charged-telemetry variant.

## 6. Closed-loop results (21/12; runs/swarmwm/rxb/matched_{design,oof}.json, report_{design,oof}.json)

Analysis: rxb_matched.sh (plan2_analyse) plus rxb_closed_report.py. The report script reads the same planning3 dumps
and reproduces every matched contrast of plan2_analyse exactly (max |diff| 0.0). It adds q3uc, the FP/TP
decomposition and a gap-recovery interval. Scene bootstrap 1000, 95% percentile intervals. Rates are interpolated
within each family's measured range. The S family starts at 0.11 kbit/s, so S contrasts exist at 0.12 and 0.15 only,
and q3uc ends at 0.118, so q3uc contrasts exist at 0.10 only. SC is the true-C diagnostic, not a certified upper
bound. No FB rule was feasible at any declared rate (s4 item 5), so none was run.

Levels at 0.12 kbit/s (OOF, 35 scenes; design 12 scenes in brackets):

| arm | AP | G3@p | G4@p | precision | FP / rx frame | TP / rx frame |
|---|---|---|---|---|---|---|
| S | 0.2413 (0.2441) | 0.502 | 0.178 | 0.601 | 28.39 | 42.72 |
| SL | 0.2412 (0.2437) | 0.504 | 0.177 | 0.601 | 28.37 | 42.73 |
| SAB | 0.2429 (0.2455) | 0.521 | 0.197 | 0.602 | 28.35 | 42.91 |
| SLB | 0.2425 (0.2452) | 0.518 | 0.198 | 0.601 | 28.43 | 42.90 |
| SC | 0.2441 (0.2475) | 0.538 | 0.236 | 0.603 | 28.41 | 43.24 |
| greedy-objt | 0.2429 (0.2458) | 0.506 | 0.240 | 0.594 | 29.45 | 43.09 |
| q3u | 0.2416 (0.2442) | 0.468 | 0.228 | 0.583 | 30.72 | 42.92 |

Contrasts (AP, 95% CI) at 0.12 kbit/s unless marked:

| contrast | OOF (35) | design (12) |
|---|---|---|
| SAB - S | +0.0016 [+0.0008, +0.0025] | +0.0014 [+0.0006, +0.0024] |
| SLB - S | +0.0012 [+0.0006, +0.0019] | +0.0011 [+0.0004, +0.0019] |
| SL - S | -0.0001 [-0.0004, +0.0002] | -0.0005 [-0.0010, -0.0000] |
| SC - S | +0.0028 [+0.0018, +0.0039] | +0.0033 [+0.0022, +0.0044] |
| recovery SAB | 0.55 [0.44, 0.66] | 0.41 [0.21, 0.59] |
| recovery SLB | 0.42 [0.29, 0.53] | 0.32 [0.11, 0.58] |
| SAB - SLB | +0.0004 [+0.0000, +0.0007] | +0.0003 [-0.0004, +0.0010] |
| SAB - greedy-objt | -0.0001 [-0.0008, +0.0007] | -0.0003 [-0.0012, +0.0010] |
| SAB - greedy-objt @ 0.10 | +0.0003 [-0.0004, +0.0012] | +0.0000 [-0.0012, +0.0016] |
| SAB - q3u | +0.0013 [+0.0004, +0.0023] | +0.0013 [+0.0005, +0.0024] |
| SAB - q3uc @ 0.10 | +0.0005 [-0.0003, +0.0015] | +0.0008 [+0.0001, +0.0020] |
| SLB - greedy-objt | -0.0004 [-0.0011, +0.0002] | -0.0006 [-0.0019, +0.0009] |
| SC - greedy-objt | +0.0012 [+0.0004, +0.0021] | +0.0017 [+0.0004, +0.0035] |
| SC - SAB | +0.0013 [+0.0008, +0.0017] | +0.0020 [+0.0012, +0.0028] |

Reading:
1. In the closed loop the analytical belief recovers about half of the S -> SC gap (0.55 OOF, 0.41 design), less
   than offline (0.63-0.75). The learned belief recovers less (0.42 / 0.32). SAB - SLB is +0.0004 on OOF with an
   interval touching 0.
2. **Against the strongest centralised baseline, greedy-objt, no AP difference is detected for either belief arm** (greedy-objt, q3u and q3uc fuse r's own observations, which the A5 rules never see; corrected 23/12, workplan amendment; a CI containing 0 is not equivalence, TOST is a declared sensitivity) The interval of
   SAB - greedy is [-0.0008, +0.0007] at 0.12 and [-0.0004, +0.0012] at 0.10. The +0.0003 quoted from the
   preliminary pooled reading at 0.10 is inside this interval and is not a gain. Against q3u, SAB is +0.0013
   (CI > 0). Against q3uc at 0.10 the OOF interval includes 0.
3. The arms reach similar AP by different routes. The A5 rules have about 1.0-1.1 fewer FP per received frame than
   greedy and 2.3 fewer than q3u (all CIs exclude 0), but find fewer G4 objects (SAB G4@p 0.197 vs greedy 0.240).
   The belief gain over S is in TP (+0.19 TP per frame, CI > 0), with FP unchanged.
4. SC - greedy is +0.0012 [+0.0004, +0.0021]: with true receiver state, the A5 scorer beats greedy at matched rate.
   Without it, the A5 rules are at the greedy level. The absolute size of every gap is 0.001-0.003 AP
   (0.1-0.3 AP points).
5. Localisation error of TPs differs by less than 0.006 m across all arms.
6. Geometry-only closed-loop arm SG (done 22/12; rxb_sg.sh, models trained like S/SAB):
   OOF recovery SG 0.47 [0.36, 0.57] vs SAB 0.55; SG - S +0.0013 [+0.0007, +0.0022]; SAB - SG +0.0002
   [+0.0000, +0.0004]; SLB - SG -0.0002 [-0.0005, +0.0001]; SC - SG +0.0015 [+0.0010, +0.0019];
   SG - greedy-objt -0.0003 [-0.0010, +0.0005]; SG - q3u +0.0010 [+0.0002, +0.0020].
   Design (12): SG 0.16 [-0.00, 0.33] vs SAB 0.41; SAB - SG +0.0008 [+0.0002, +0.0016].
   On the 35 OOF scenes geometry alone gives most of the analytical belief's closed-loop value. The belief factors
   add +0.0002 on OOF and +0.0008 on the 12 design scenes.

Interpretation: the evidence supports geometry-aware utility estimation, not learned information-state dynamics. The
reliable harness explains part of this. The receiver's packet table is a deterministic function of the fleet's send
ledger and at most 2 frames of delay. So the held / validity / in-flight / channel factors have almost nothing to
add, and the remaining gap is r's private observation and fusion (channel-regimes-design.md s1). The identity check
(above) also shows that the five UAVs fly about 20 m apart with about 160 m footprints. The geometry factor
therefore mainly encodes an object's position relative to the formation, not distinct per-UAV views. The next test
of information-state value is the lossy / delayed / ACK-impaired regimes (channel-regimes-design.md), with this
reliable regime as the control.
