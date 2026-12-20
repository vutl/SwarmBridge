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
