# Channel regimes: interim results (23/12, 3 of 8 regimes)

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
