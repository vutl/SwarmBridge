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

## 4. Offline results

(pending)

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
