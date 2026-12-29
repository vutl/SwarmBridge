# Channel regimes: interim results (23/12, 3 of 8 regimes)

> **Correction 28/12.** The full-pool label runs normalised the OBJ-T inputs with the statistics of the wrong track file, so their messages carry degraded forecasts (median error +36% at 1 s, +64% at 3.3 s). In this report only the loss-trained rules (Sx, SABx, S0x; trained on 32 full-pool scenes) are affected; every other rule and every closed loop is not. The labels are being regenerated; see predictive-receiver-model.md 9.11.

Design: channel-regimes-design.md. Reports: runs/swarmwm/chan/report_<regime>_<tag>[_ack].json (chan_report.py,
scene bootstrap 1000). All 8 regimes will be reported; this file is updated as regimes finish. Greedy-objt runs last
for every lossy regime, so it is not in these tables yet. Baselines q3u / q3uc are centralised (they fuse r's own
observations; workplan amendment 23/12). Belief rules use the frozen reliable-regime A5 scorer (transfer test).
Naming: S = assumed delivery (optimistic ledger), S-ack = actual ACKs, SAB / SABp / SLB = delivery probability
(SABp: true regime parameters, an approximate parameter-aware filter, not a Bayes optimum).

Delivered fraction of sent packets: R0 1.00; Li30 0.68-0.70; Lb30 0.67-0.70.

OOF (35 scenes), AP at 0.12 kbit/s, uncharged ACKs:

| quantity | R0 | Li30 | Lb30 |
|---|---|---|---|
| SC - S (gap) | +0.0028 [+0.0018, +0.0039] | +0.0023 [+0.0015, +0.0032] | +0.0023 [+0.0014, +0.0031] |
| recovery SG | 0.47 [0.36, 0.57] | 0.41 [0.26, 0.54] | 0.49 [0.39, 0.60] |
| recovery SAB | 0.55 [0.44, 0.66] | 0.48 [0.30, 0.65] | 0.57 [0.43, 0.73] |
| recovery SABp | n/a | 0.49 [0.31, 0.66] | 0.56 [0.43, 0.71] |
| recovery SLB | 0.42 [0.29, 0.53] | 0.41 [0.24, 0.55] | 0.47 [0.33, 0.61] |
| recovery SLBr (per-regime C-hat) | 0.18 [-0.11, 0.40] | 0.18 [-0.13, 0.44] | 0.32 [0.05, 0.55] |
| S-ack - S | n/a (views equal) | -0.0000 [-0.0001, +0.0000] | -0.0000 [-0.0001, +0.0000] |
| SAB - SG | +0.0002 [+0.0000, +0.0004] | +0.0002 [-0.0000, +0.0004] | +0.0002 [-0.0000, +0.0004] |
| SABp - SAB | n/a | +0.0000 [-0.0001, +0.0001] | -0.0000 [-0.0001, +0.0000] |
| SLBr - SAB | -0.0010 [-0.0017, -0.0004] | -0.0007 [-0.0014, -0.0001] | -0.0006 [-0.0010, -0.0001] |
| SAB - q3u-ack | +0.0013 (q3u, views equal) | +0.0010 [+0.0003, +0.0018] | +0.0010 [+0.0003, +0.0019] |

Design (12 scenes) shows the same signs, with wider intervals and SAB - SG +0.0006 (Li30) / +0.0002 (Lb30).

Reading (interim, neutral):
- 30% i.i.d. or burst loss does not enlarge the S -> SC gap; it shrinks slightly.
- Beyond geometry, the information-state factors still add about +0.0002 (interval touching 0) in every regime.
  True channel parameters (SABp) add nothing over the online estimate. Actual ACKs (S-ack) and assumed delivery
  (S) give the same AP.
- The per-regime learned C-hat (SLBr) is below the analytical belief in every regime (CI < 0).
- Caveat: S-ack = S suggests that the frozen reliable-regime scorer barely uses the ledger features, which never
  varied in its training data. These results are a transfer test, not the definitive test of information-state
  value under loss. The lossy-regime PAIR labels and channel-adapted scorers (workplan amendment 23/12, item 4)
  address this.

## Update 27/12: Li30A and the sender-local controls

Generated from report_Li30A_{oof,design}.json and ctl/reports/report_{R0,Li30,Lb30}_{oof,design}.json. 0.12 kbit/s, ACK bits not charged,
scene bootstrap 1000; `*` = the 95% interval excludes 0; no multiplicity correction.

**Li30A** (4 of 8 regimes finished):

| quantity (AP) | OOF, 35 scenes | design, 12 scenes |
|---|---|---|
| SC - S | +0.0024 [+0.0016, +0.0032]* | +0.0027 [+0.0016, +0.0038]* |
| SAB - SG | +0.0002 [-0.0000, +0.0004] | +0.0006 [+0.0001, +0.0013]* |
| SABp - SAB | -0.0000 [-0.0001, +0.0000] | -0.0000 [-0.0002, +0.0001] |
| SLBr - SAB | -0.0010 [-0.0015, -0.0005]* | -0.0007 [-0.0011, -0.0003]* |
| SAB - q3uack | +0.0009 [+0.0003, +0.0017]* | +0.0009 [+0.0005, +0.0015]* |
| recovery SG | 0.42 [0.28, 0.55] | 0.16 [-0.08, 0.40] |
| recovery SAB | 0.49 [0.32, 0.66] | 0.37 [0.06, 0.67] |
| recovery SABp | 0.49 [0.31, 0.64] | 0.35 [0.02, 0.67] |
| recovery SLB | 0.41 [0.27, 0.54] | 0.32 [0.03, 0.57] |
| recovery SLBr | 0.09 [-0.22, 0.30] | 0.13 [-0.19, 0.42] |

**Sender-local baselines and SCG** (channel-regimes-design.md 8.1). SLG110 replaces the receiver's own set by the senders' tracks
within 110 m of its broadcast pose; SL0 uses no own set. These planners read nothing private of the receiver. SCG = S + true C +
geometry (privileged). OOF, 35 scenes:

| contrast | metric | R0 | Li30 | Lb30 |
|---|---|---|---|---|
| SAB - q3uSLG110 | AP | +0.0010 [+0.0004, +0.0018]* | +0.0008 [+0.0003, +0.0015]* | +0.0008 [+0.0003, +0.0015]* |
| SAB - q3uSLG110 | G4 recall | -0.011 [-0.020, -0.001]* | -0.004 [-0.012, +0.006] | -0.005 [-0.014, +0.005] |
| SG - q3uSLG110 | AP | +0.0008 [+0.0002, +0.0015]* | +0.0007 [+0.0001, +0.0013]* | +0.0006 [+0.0001, +0.0013]* |
| SG - q3uSLG110 | G4 recall | -0.011 [-0.022, -0.001]* | -0.004 [-0.013, +0.007] | -0.007 [-0.016, +0.003] |
| SAB - q3ucSLG110 | AP | +0.0008 [+0.0002, +0.0015]* | +0.0007 [+0.0002, +0.0014]* | +0.0007 [+0.0002, +0.0013]* |
| SAB - q3ucSLG110 | G4 recall | -0.015 [-0.025, -0.003]* | -0.006 [-0.017, +0.007] | -0.009 [-0.018, +0.003] |
| S - q3uSLG110 | AP | -0.0005 [-0.0013, +0.0002] | -0.0003 [-0.0009, +0.0003] | -0.0005 [-0.0010, +0.0001] |
| S - q3uSLG110 | G4 recall | -0.030 [-0.038, -0.022]* | -0.018 [-0.024, -0.011]* | -0.021 [-0.029, -0.013]* |
| q3uSLG110 - q3u | AP | +0.0003 [-0.0002, +0.0007] | +0.0003 [-0.0001, +0.0007] | +0.0003 [-0.0001, +0.0007] |
| q3uSLG110 - q3u | G4 recall | -0.021 [-0.035, -0.008]* | -0.014 [-0.024, -0.003]* | -0.012 [-0.023, +0.000] |
| SC - SCG | AP | -0.0004 [-0.0007, -0.0001]* | -0.0002 [-0.0005, +0.0001] | -0.0003 [-0.0007, -0.0000]* |
| SC - SCG | G4 recall | -0.002 [-0.008, +0.004] | -0.003 [-0.008, +0.003] | -0.001 [-0.006, +0.005] |
| SCG - SAB | AP | +0.0017 [+0.0011, +0.0021]* | +0.0014 [+0.0010, +0.0019]* | +0.0013 [+0.0008, +0.0017]* |
| SCG - SAB | G4 recall | +0.041 [+0.035, +0.048]* | +0.034 [+0.029, +0.039]* | +0.030 [+0.023, +0.037]* |

Design, 12 scenes, AP:

| contrast | R0 | Li30 | Lb30 |
|---|---|---|---|
| SAB - q3uSLG110 | +0.0014 [+0.0004, +0.0026]* | +0.0008 [+0.0002, +0.0017]* | +0.0010 [+0.0002, +0.0021]* |
| SAB - q3ucSLG110 | +0.0011 [+0.0002, +0.0023]* | +0.0006 [-0.0000, +0.0015] | +0.0008 [-0.0001, +0.0017] |
| q3uSLG110 - q3u | -0.0000 [-0.0007, +0.0006] | -0.0000 [-0.0005, +0.0005] | -0.0002 [-0.0007, +0.0003] |
| SC - SCG | +0.0003 [-0.0003, +0.0009] | +0.0002 [-0.0006, +0.0009] | +0.0002 [-0.0002, +0.0006] |
| SCG - SAB | +0.0017 [+0.0011, +0.0022]* | +0.0015 [+0.0008, +0.0024]* | +0.0017 [+0.0011, +0.0023]* |

SL0 and SLG (75 m) reach only the rates 0.15 (R0, q3uSL0) and 0.15 (R0, q3uSLG), so they have no entry at 0.12 kbit/s.

**Reading.**
- Li30A gives the same picture as Li30 and Lb30: the S to SC gap does not grow under loss, and the online estimate, the
  true channel parameters and geometry alone are close.
- Against planners with the same information access (no private receiver data), SAB and SG are higher in AP in all three
  regimes in OOF. In G4 recall they are lower in R0; in Li30 and Lb30 the G4 intervals include 0. In design, SAB is also
  higher than q3uSLG110 in AP in all three regimes.
- Removing the receiver's private set from q3u does not lower its AP detectably, but lowers its G4 recall in R0 and Li30.
- SCG is above SC in AP in OOF (R0, Lb30; the Li30 interval includes 0), but not in design, where the sign is reversed and
  the intervals include 0. Whether geometry adds to true receiver knowledge is therefore not settled.
- All A5 rules here use the frozen R0-trained scorers (transfer test). The channel-adapted scorers are in
  predictive-receiver-model.md 9.7 (e); so far their comparison is confounded with training-set size.

### Lb30A, design scenes (27/12)

Generated from `runs/swarmwm/chan/report_Lb30A_design.json` and `_ack`, compared with `report_Lb30_design.json` (same 12 scenes, same data channel, ACK at arrival + 1) and `report_Li30A_design.json` (i.i.d. data loss, same delayed and lossy ACK). Lb30A = Gilbert-Elliott data loss with mean loss 30% and mean bad burst 4 frames, ACK delayed by an extra U{0,1,2} frames and lost with probability 0.3 (channel-regimes-design.md 2). 0.12 kbit/s, scene bootstrap 1000, `*` = 95% interval excludes 0, no multiplicity correction. Only 12 design scenes: the intervals are wide, and an interval that includes 0 means no difference was detected, not equality. The Lb30A OOF run is not part of this section.

Delivered / ACKed fraction of sent packets for the SAB arm (charged-ACK arm): Lb30A 0.684 / 0.478; Lb30 0.676 / 0.676; Li30A 0.678 / 0.467. In Lb30A and Li30A the ACKed share of the delivered packets is 0.70 and 0.69; in Lb30 every delivered packet is ACKed. Part of the delivery history is therefore invisible to the sender in the A regimes.

**Lb30A, AP / F1 / G4 recall at matched precision, 0.12 kbit/s, ACK bits not charged:**

| contrast | AP | F1 | G4 recall at matched precision |
|---|---|---|---|
| Sack - S | +0.0000 [-0.0000, +0.0000] | +0.0000 [-0.0000, +0.0000] | +0.000 [+0.000, +0.000]* |
| SAB - S | +0.0006 [-0.0001, +0.0014] | +0.0007 [+0.0002, +0.0012]* | +0.014 [+0.004, +0.027]* |
| SAB - Sack | +0.0006 [-0.0001, +0.0014] | +0.0007 [+0.0001, +0.0012]* | +0.014 [+0.004, +0.027]* |
| SG - S | +0.0004 [-0.0001, +0.0010] | +0.0007 [+0.0002, +0.0012]* | +0.010 [-0.003, +0.022] |
| SAB - SG | +0.0002 [-0.0002, +0.0006] | +0.0001 [-0.0003, +0.0004] | +0.003 [-0.003, +0.011] |
| SABp - SAB | -0.0000 [-0.0002, +0.0001] | -0.0001 [-0.0002, +0.0001] | +0.001 [-0.000, +0.002] |
| SLB - S | +0.0009 [+0.0001, +0.0017]* | +0.0012 [+0.0005, +0.0021]* | +0.022 [+0.010, +0.037]* |
| SLBr - SLB | -0.0009 [-0.0017, -0.0003]* | -0.0011 [-0.0017, -0.0005]* | -0.017 [-0.024, -0.012]* |
| SLBr - SAB | -0.0006 [-0.0013, -0.0001]* | -0.0005 [-0.0008, -0.0003]* | -0.008 [-0.014, -0.005]* |
| SC - S | +0.0025 [+0.0016, +0.0033]* | +0.0032 [+0.0023, +0.0039]* | +0.054 [+0.042, +0.071]* |
| SC - SG | +0.0021 [+0.0012, +0.0029]* | +0.0025 [+0.0015, +0.0033]* | +0.044 [+0.024, +0.066]* |
| SC - SAB | +0.0019 [+0.0011, +0.0027]* | +0.0024 [+0.0016, +0.0032]* | +0.040 [+0.020, +0.061]* |
| SC - SABp | +0.0019 [+0.0010, +0.0028]* | +0.0025 [+0.0015, +0.0034]* | +0.039 [+0.020, +0.059]* |
| SC - SLBr | +0.0025 [+0.0016, +0.0034]* | +0.0030 [+0.0021, +0.0037]* | +0.048 [+0.029, +0.071]* |
| SAB - q3u | +0.0008 [+0.0002, +0.0015]* | +0.0030 [+0.0016, +0.0045]* | -0.026 [-0.038, -0.011]* |
| SAB - q3uack | +0.0008 [+0.0003, +0.0015]* | +0.0030 [+0.0017, +0.0045]* | -0.027 [-0.037, -0.012]* |

(Contrasts without a point at 0.12 in this report: none. SC - S in G4 and the like are privileged-rule references.)

**AP, three regimes with the same 12 scenes, 0.12 kbit/s, ACK bits not charged:**

| contrast | Lb30A | Lb30 (ACK at arrival + 1) | Li30A |
|---|---|---|---|
| Sack - S | +0.0000 [-0.0000, +0.0000] | +0.0000 [-0.0000, +0.0001] | -0.0000 [-0.0001, +0.0000] |
| SAB - S | +0.0006 [-0.0001, +0.0014] | +0.0007 [+0.0000, +0.0014]* | +0.0010 [+0.0001, +0.0022]* |
| SG - S | +0.0004 [-0.0001, +0.0010] | +0.0004 [-0.0001, +0.0010] | +0.0004 [-0.0002, +0.0010] |
| SAB - SG | +0.0002 [-0.0002, +0.0006] | +0.0002 [-0.0001, +0.0006] | +0.0006 [+0.0001, +0.0013]* |
| SABp - SAB | -0.0000 [-0.0002, +0.0001] | -0.0000 [-0.0002, +0.0001] | -0.0000 [-0.0002, +0.0001] |
| SLB - S | +0.0009 [+0.0001, +0.0017]* | +0.0007 [-0.0001, +0.0016] | +0.0009 [+0.0001, +0.0018]* |
| SLBr - SLB | -0.0009 [-0.0017, -0.0003]* | -0.0004 [-0.0013, +0.0005] | -0.0005 [-0.0014, +0.0001] |
| SC - S | +0.0025 [+0.0016, +0.0033]* | +0.0026 [+0.0017, +0.0035]* | +0.0027 [+0.0016, +0.0038]* |
| SC - SAB | +0.0019 [+0.0011, +0.0027]* | +0.0019 [+0.0011, +0.0027]* | +0.0017 [+0.0008, +0.0028]* |
| SC - SLBr | +0.0025 [+0.0016, +0.0034]* | +0.0022 [+0.0013, +0.0031]* | +0.0024 [+0.0014, +0.0034]* |

**Recovered part of the S -> SC gap in AP, 0.12 kbit/s:**

| rule | Lb30A | Lb30A, ACK charged | Lb30 | Lb30, ACK charged | Li30A |
|---|---|---|---|---|---|
| Sack | 0.00 [-0.01, 0.02] | 0.00 [-0.01, 0.02] | 0.01 [-0.00, 0.03] | 0.01 [-0.00, 0.03] | -0.00 [-0.02, 0.02] |
| SG | 0.17 [-0.05, 0.39] | 0.13 [-0.09, 0.34] | 0.17 [-0.02, 0.36] | 0.14 [-0.07, 0.33] | 0.16 [-0.08, 0.40] |
| SAB | 0.23 [-0.05, 0.48] | 0.20 [-0.10, 0.46] | 0.26 [0.02, 0.48] | 0.23 [-0.04, 0.45] | 0.37 [0.06, 0.67] |
| SABp | 0.23 [-0.08, 0.49] | 0.20 [-0.12, 0.46] | 0.26 [0.01, 0.49] | 0.23 [-0.04, 0.46] | 0.35 [0.02, 0.67] |
| SLB | 0.35 [0.02, 0.72] | 0.33 [-0.00, 0.69] | 0.29 [-0.03, 0.68] | 0.26 [-0.06, 0.66] | 0.32 [0.03, 0.57] |
| SLBr | -0.01 [-0.31, 0.23] | -0.04 [-0.36, 0.22] | 0.15 [-0.08, 0.33] | 0.13 [-0.11, 0.34] | 0.13 [-0.19, 0.42] |

**ACK bits charged (Lb30A), key contrasts at 0.12:**

| contrast | AP charged | F1 charged | G4 charged | interval vs 0 changes (uncharged -> charged) |
|---|---|---|---|---|
| Sack - S | +0.0000 [-0.0000, +0.0000] | +0.0000 [-0.0000, +0.0000] | +0.000 [+0.000, +0.000]* | none |
| SAB - S | +0.0005 [-0.0002, +0.0013] | +0.0006 [-0.0000, +0.0011] | +0.012 [+0.001, +0.026]* | F1: excluded 0 -> includes 0 |
| SABp - SAB | -0.0000 [-0.0002, +0.0001] | -0.0000 [-0.0001, +0.0000] | +0.001 [-0.000, +0.002] | none |
| SLBr - SLB | -0.0009 [-0.0018, -0.0003]* | -0.0010 [-0.0017, -0.0004]* | -0.017 [-0.023, -0.012]* | none |
| SG - S | +0.0003 [-0.0002, +0.0009] | +0.0006 [+0.0001, +0.0010]* | +0.009 [-0.005, +0.021] | none |
| SC - S | +0.0024 [+0.0015, +0.0033]* | +0.0030 [+0.0021, +0.0037]* | +0.053 [+0.041, +0.070]* | none |
| SC - SAB | +0.0020 [+0.0011, +0.0028]* | +0.0024 [+0.0015, +0.0033]* | +0.041 [+0.020, +0.062]* | none |

Over all 93 comparable contrast-metric cells at 0.12: 4 interval-vs-0 changes (SAB - S @ 0.12 F1 lost (bound within 0.0002 of 0); SAB - Sack @ 0.12 F1 lost (bound within 0.0001 of 0); SABp - S @ 0.12 F1 lost (bound within 0.0001 of 0); SLB - S @ 0.12 AP lost (bound within 0.0001 of 0)), 0 cells without a charged counterpart, largest AP point change 0.0001.

**Reading (neutral).** Short answer to 'does ACK feedback help the sender-side rules': Sack - S and SABp - SAB show no detectable difference (points at 0), SLBr - SLB is below 0 in Lb30A (interval excludes 0), SAB and SLB are above S in some metrics, and the gap to SC stays open (items 1-4).

1. Actual ACKs against assumed delivery for the same rule: Sack - S is +0.0000 [-0.0000, +0.0000] in AP (+0.000 [+0.000, +0.000]* in G4, i.e. an absolute difference below 0.0005 whose interval excludes 0 at three decimals), the same as in Lb30 (+0.0000 [-0.0000, +0.0001]) and Li30A (-0.0000 [-0.0001, +0.0000]). Feeding the sender the real, delayed and lossy ACK history changes nothing detectable for the plain S scorer, and S recovers 0.00 [-0.01, 0.02] of the S -> SC gap. This is consistent with the earlier reading that the frozen reliable-regime scorer barely uses the ledger features.
2. Rules that process the ACK history. SAB - S is +0.0006 [-0.0001, +0.0014] in AP in Lb30A (G4 +0.014 [+0.004, +0.027]*), against +0.0007 [+0.0000, +0.0014]* in Lb30 and +0.0010 [+0.0001, +0.0022]* in Li30A: positive points in all three, the Lb30A AP interval includes 0 while the Lb30 and Li30A AP intervals exclude it (the lower bound of Lb30 is +0.0000). SG - S (geometry only, no ACK history) is +0.0004 [-0.0001, +0.0010], and SAB - SG is +0.0002 [-0.0002, +0.0006] (Lb30: +0.0002 [-0.0001, +0.0006]; Li30A: +0.0006 [+0.0001, +0.0013]*), so in Lb30A the ACK-history rule is not detectably above geometry alone; SAB - SG excludes 0 in Li30A only, and the Lb30A and Li30A intervals overlap, so these 12 scenes do not separate the two regimes. SLB - S (learned belief) is +0.0009 [+0.0001, +0.0017]* in Lb30A, +0.0007 [-0.0001, +0.0016] in Lb30 and +0.0009 [+0.0001, +0.0018]* in Li30A.
3. SABp - SAB (true regime parameters against the online estimate) is -0.0000 [-0.0002, +0.0001] in AP: no difference detected, and the same in Lb30 (-0.0000 [-0.0002, +0.0001]) and Li30A (-0.0000 [-0.0002, +0.0001]); the online estimate loses nothing detectable by not knowing the ACK-loss and delay distributions. SLBr - SLB (per-regime learned C-hat against the learned belief) is -0.0009 [-0.0017, -0.0003]* in AP and -0.017 [-0.024, -0.012]* in G4, intervals below 0, whereas in Lb30 the AP interval includes 0 (-0.0004 [-0.0013, +0.0005]); in Li30A it is -0.0005 [-0.0014, +0.0001]. No regime in this comparison shows a gain from the per-regime retraining; Lb30A shows a decrease, Lb30 and Li30A intervals include 0.
4. Open gap to SC. SC - S is +0.0025 [+0.0016, +0.0033]*, SC - SAB +0.0019 [+0.0011, +0.0027]* and SC - SABp +0.0019 [+0.0010, +0.0028]*, all intervals above 0, with F1 and G4 recall also above 0 (table). Recovered share: SAB 0.23 [-0.05, 0.48], SABp 0.23 [-0.08, 0.49], SG 0.17 [-0.05, 0.39], SLB 0.35 [0.02, 0.72]; all intervals include 0 except SLB, so the share of the gap that is closed is poorly determined (SAB point estimate about a quarter; Lb30: 0.26 [0.02, 0.48], Li30A: 0.37 [0.06, 0.67]), while the gap itself is established (SC - S excludes 0). More than half of it is open for every rule by the point estimates.
5. ACK bits charged: 4 interval-vs-0 changes in 93 cells (SAB - S @ 0.12 F1 lost; SAB - Sack @ 0.12 F1 lost; SABp - S @ 0.12 F1 lost; SLB - S @ 0.12 AP lost); the crossing bound is within 0.0002 of 0 in each. SAB - S has AP +0.0005 [-0.0002, +0.0013] charged against +0.0006 [-0.0001, +0.0014]. No conclusion in 1-4 changes.
6. Not checked: Lb30A OOF (35 scenes) and the lossy-trained (PRM) rules in Lb30A; contrasts at rates other than 0.12; the SC - Sack and SC - SLB contrasts are not in the report.

## Li10 and Lb30A OOF (28/12)

Generated from report_{Li10_design,Li10_oof,Lb30A_oof}.json, 0.12 kbit/s, ACK bits not charged, scene bootstrap 1000; `*` = the interval excludes 0; no multiplicity correction. Delivered / ACKed share of the SAB packets: Li10 0.90 / 0.90, Lb30A 0.71 / 0.51. Six of eight regimes are finished (Lb10 and D4 are left). None of the rules below was trained on the affected full-pool labels.

**AP**

| contrast | Li10 design | Li10 OOF | Lb30A OOF |
|---|---|---|---|
| SAB - S | +0.0011 [+0.0000, +0.0024]* | +0.0015 [+0.0009, +0.0024]* | +0.0013 [+0.0007, +0.0020]* |
| SAB - SG | +0.0007 [-0.0000, +0.0015] | +0.0002 [-0.0000, +0.0005] | +0.0001 [-0.0000, +0.0004] |
| SG - S | +0.0004 [-0.0002, +0.0011] | +0.0013 [+0.0007, +0.0020]* | +0.0011 [+0.0006, +0.0017]* |
| SLB - S | +0.0010 [-0.0000, +0.0019] | +0.0012 [+0.0006, +0.0019]* | +0.0010 [+0.0005, +0.0016]* |
| Sack - S | +0.0000 [-0.0000, +0.0001] | -0.0000 [-0.0000, +0.0000] | +0.0000 [-0.0000, +0.0001] |
| SABp - SAB | +0.0000 [-0.0000, +0.0001] | -0.0000 [-0.0000, +0.0000] | -0.0000 [-0.0001, +0.0001] |
| SLBr - SLB | -0.0008 [-0.0021, +0.0001] | -0.0005 [-0.0011, -0.0001]* | -0.0006 [-0.0012, -0.0002]* |
| SC - SAB | +0.0023 [+0.0012, +0.0036]* | +0.0012 [+0.0007, +0.0017]* | +0.0010 [+0.0006, +0.0014]* |
| SAB - q3u | +0.0010 [+0.0004, +0.0019]* | +0.0012 [+0.0005, +0.0022]* | +0.0011 [+0.0004, +0.0020]* |
| SC - q3u | +0.0033 [+0.0020, +0.0050]* | +0.0024 [+0.0015, +0.0035]* | +0.0020 [+0.0012, +0.0029]* |

**G4 recall at matched precision**

| contrast | Li10 design | Li10 OOF | Lb30A OOF |
|---|---|---|---|
| SAB - S | +0.016 [+0.007, +0.028]* | +0.019 [+0.012, +0.026]* | +0.014 [+0.009, +0.020]* |
| SAB - SG | +0.007 [+0.000, +0.014]* | +0.001 [-0.001, +0.003] | +0.002 [-0.001, +0.004] |
| SG - S | +0.009 [-0.003, +0.021] | +0.018 [+0.011, +0.026]* | +0.013 [+0.007, +0.018]* |
| SLB - S | +0.025 [+0.009, +0.049]* | +0.018 [+0.011, +0.027]* | +0.013 [+0.007, +0.021]* |
| Sack - S | +0.000 [+0.000, +0.000] | -0.000 [-0.001, +0.000] | +0.000 [+0.000, +0.000]* |
| SABp - SAB | +0.000 [+0.000, +0.000]* | +0.000 [+0.000, +0.000]* | +0.000 [-0.001, +0.002] |
| SLBr - SLB | -0.017 [-0.031, -0.007]* | -0.007 [-0.015, +0.002] | -0.012 [-0.018, -0.006]* |
| SC - SAB | +0.049 [+0.029, +0.070]* | +0.036 [+0.030, +0.043]* | +0.029 [+0.023, +0.037]* |
| SAB - q3u | -0.038 [-0.048, -0.024]* | -0.027 [-0.042, -0.012]* | -0.019 [-0.031, -0.005]* |
| SC - q3u | +0.011 [-0.001, +0.027] | +0.009 [-0.005, +0.024] | +0.011 [-0.002, +0.024] |

Recovered share of the S to SC gap, OOF: SAB 0.56 [0.43, 0.71] in Li10 and 0.56 [0.42, 0.71] in Lb30A; SG 0.48 [0.37, 0.58] and 0.50 [0.40, 0.60]; SLB 0.45 and 0.44; SLBr intervals include 0. With ACK bits charged, SAB - q3u is +0.0011 [+0.0004, +0.0020]* and +0.0009 [+0.0003, +0.0018]*.

Reading: the pattern of the other regimes holds on both. Belief and geometry inputs raise AP over the sender-only rule and recover about half of the gap to the privileged rule. Real ACKs instead of assumed delivery (Sack - S) and true channel parameters instead of the online estimate (SABp - SAB) have no detectable AP effect. The learned per-regime receiver estimate (SLBr) is below the analytical one on OOF. SAB beats q3u in AP and loses to it in G4 recall. On OOF, SAB - SG is not resolved, so the gain over S cannot be attributed to packet history rather than current geometry.

## Lb10 (30/12)

Generated from report_Lb10_{design,oof}.json, 0.12 kbit/s, same conventions as above. Seven of eight regimes are finished; D4 OOF is running.

| contrast | AP design | AP OOF | G4 design | G4 OOF |
|---|---|---|---|---|
| SAB - S | +0.0011 [+0.0003, +0.0021]* | +0.0014 [+0.0008, +0.0023]* | +0.018 [+0.010, +0.029]* | +0.019 [+0.012, +0.027]* |
| SAB - SG | +0.0007 [+0.0001, +0.0014]* | +0.0001 [-0.0001, +0.0003] | +0.007 [-0.002, +0.018] | +0.002 [-0.000, +0.005] |
| SG - S | +0.0004 [-0.0002, +0.0010] | +0.0013 [+0.0007, +0.0021]* | +0.011 [-0.001, +0.023] | +0.017 [+0.009, +0.025]* |
| SLB - S | +0.0010 [+0.0001, +0.0018]* | +0.0012 [+0.0006, +0.0018]* | +0.026 [+0.013, +0.044]* | +0.019 [+0.011, +0.028]* |
| Sack - S | +0.0000 [-0.0000, +0.0000] | -0.0000 [-0.0001, +0.0000] | +0.000 [+0.000, +0.000]* | -0.000 [-0.000, +0.000] |
| SABp - SAB | +0.0001 [+0.0000, +0.0002]* | +0.0000 [-0.0000, +0.0000] | +0.000 [-0.000, +0.002] | +0.000 [+0.000, +0.001]* |
| SLBr - SLB | -0.0011 [-0.0025, -0.0002]* | -0.0005 [-0.0011, -0.0000]* | -0.022 [-0.040, -0.009]* | -0.009 [-0.017, -0.002]* |
| SC - SAB | +0.0018 [+0.0011, +0.0025]* | +0.0012 [+0.0007, +0.0017]* | +0.045 [+0.026, +0.064]* | +0.034 [+0.027, +0.042]* |
| SAB - q3u | +0.0010 [+0.0004, +0.0019]* | +0.0011 [+0.0003, +0.0022]* | -0.036 [-0.046, -0.021]* | -0.025 [-0.040, -0.009]* |
| SC - q3u | +0.0028 [+0.0017, +0.0041]* | +0.0024 [+0.0014, +0.0035]* | +0.009 [-0.005, +0.025] | +0.009 [-0.007, +0.025] |

Reading: same pattern as the other regimes.
