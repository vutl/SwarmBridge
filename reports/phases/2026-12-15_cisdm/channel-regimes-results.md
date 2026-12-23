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
