# PRef pref6 MAIN stage: on-demand sensing (PROBE) vs C0c — results

Written 26/12/2026. Source of every table: `runs/swarmwm/a1/pref6/plan_main_analysis.json` (written by `pref6_plan.py --stage analyse --of main`), unless a table says "recomputed", in which case it was recomputed from `plan_main.jsonl` with the same estimator. Pre-registration: `pref6-prereg.md` (header still says DRAFT; the file was never edited into a frozen version, so "preregistered" below means "the draft in that file, which the runs followed").

## 1. Setup

- Each sender chooses one action per slot: SKIP, SEND_k, or PROBE_k. A probe occupies the slot (no fact is sent in it) and costs the prober kappa_p of budget. Main stage: kappa_p = 1/16, kappa_r = 0 (responder does not pay), d_B = 0 (an undecoded probe in Bad is never detected), reply delay 1, budget rule `dither` (initial budget K + U, U ~ Unif[0,1) per episode and agent; a send needs left >= 1; a probe that would remove the last send is not allowed).
- Probe outcomes are G (decoded, reply back), B (detected Bad), N (nothing). The reply travels over an independent reverse Gilbert-Elliott chain with no reciprocity. All sensing arms run the same C0c send policy (pref5 ROLL1, observation-aware continuation, per-point 0d tuned base continuation, M = 256) and differ only in the probe rule and kind.
- What the sender may observe through a probe, by kind: **L** the outcome likelihood only (link information on forward chain F and reverse chain R); **K** the receiver's held version v of the probed component and the other component w when a reply arrives, with arrival independent of the link state (state-independent delivery at the mean reliability, so K is a counterfactual ablation, not a protocol); **J** both (the physical probe). Reply content seen by the sender is the receiver state at the probe slot, before delivery.
- Reference arms on the same seeds: `C0c` (never probe, the comparator), `nocomm`, and privileged current-state arms `P_F`, `P_v`, `P_Fvw` (exact current state for free, open-continuation planner). The prereg (section 3) states they motivate sensing and are NOT achievable bounds on pref6.
- Probe rules: `ROLL_{L,K,J}` (ROLL1 over {SKIP, SEND_k, PROBE_k}); `ROLL_J_k4` (ROLL_J at kappa_p = 1/4); `EVSI_J`, `EVSI_K` (myopic value of sample information); `UTF_J` (probe when P(F_k = Bad) in a tuned window and C0c would send; cooldown 2 slots); `UTV_K` (same with P(receiver already holds current version)); `PER_J` (periodic probe, tuned period).
- Grid: 16 points (12 R5b4 = four hazard pairs x K in {2,4,6}; 4 R3 i.i.d. points = same hazards, K = 4) x 14 arms x 5 blocks of 2,000 episodes, seeds 24,000,000 + 10,000 b + e. Statistic: per-point paired difference to C0c over the 5 block means, 95% t interval, df 4; sign counts over points (CI>0 / includes 0 / CI<0).

## 2. Completeness check (done 26/12)

- `plan_main.jsonl`: 1,120 lines, 1,120 unique (point, arm, block) keys = 16 x 14 x 5. No missing key, no duplicate. All lines eb = 2000, base = 24,000,000, M = 256, blocks 0..4.
- The status log shows `main exit 0` and `analyse_main exit 0` (25/12 03:38); `flags/main.done` and `flags/analyse_main.done` exist; `logs/main.log` ends with "main: 1120/1120 expected lines present / done". The run was resumed once (23/12 20:26); the last log lines read "970/970", i.e. 970 jobs were left after the resume, the remainder was done before.
- Timestamps: last main row written 25/12 03:38:29.98, analysis file 03:38:32.84, so the analysis is newer than the last main row (by 3 s).
- I recomputed all 16 x 13 contrasts from the jsonl: the dJ and lower CI bound in the analysis JSON match to 1e-9 (0 mismatches). All 16 points x 14 arms have nb = 5.
- The main stage was run without `--lean` (14 arms at every point, including EVSI at all 16 points and EVSI_K).

## 3. Tuned parameters used (from `pilot_tuned.json`, pilot seeds 25,000,000, 2 x 500 episodes per cell, tuned per point and kind, highest pilot J, ties to the first entry)

- `PER_J`: P = 8 at all 16 points. P = 8 is the largest period in the grid {2, 4, 8}, so the tuning hit the edge of the grid; whether a larger P (fewer probes) would do better was not tested.
- `UTF_J` window (lo, hi): (0.1, 0.5) at 8 points, (0.2, 0.8) at 7, (0.05, 0.95) at 1 (0.24/0.06 K2 R5b4). `UTV_K` window: (0.2, 0.8) at 5 points, (0.05, 0.95) at 5, (0.1, 0.5) at 6. Per-point values are in `pilot_tuned.json`.
- ROLL and EVSI arms have no tuned parameters (0d tuned base continuation, M = 256).

## 4. Results against the items the prereg says will be reported (section 8)

The prereg section 8 has "Decision rules: none" (exploration); it lists five things to report. There are no numeric thresholds, so nothing below is a pass/fail against a threshold. The only hard check is item 2 (a bug flag).

| item | what was asked | outcome (R5b4 = 12 points, R3 = 4 points) |
|---|---|---|
| 1 | any sensing arm with CI > 0 vs C0c at R5b4 points | yes. ROLL_L 12/12, ROLL_J 12/12, ROLL_J_k4 7/12, EVSI_J 5/12, ROLL_K 3/12, EVSI_K 1/12, UTV_K 0/12, UTF_J 0/12 (11 of 12 CI < 0), PER_J 0/12 (8 CI < 0) |
| 2 | L arms at R3 must be <= 0; a CI > 0 would flag a bug | no flag. ROLL_L at R3: 0 CI>0 / 4 include 0 / 0 CI<0; dJ between -0.0004 and +0.0001. ROLL_J (J contains L) at R3 also 0/4/0 |
| 3 | kind ranking L vs K vs J | ROLL_L and ROLL_J are not separated (paired ROLL_J - ROLL_L: 0 CI>0 / 16 include 0 / 0 CI<0, mean +0.0000). ROLL_K is smaller (ROLL_J - ROLL_K: 11/5/0, mean +0.0052) |
| 4 | EVSI / ROLL vs tuned heuristics | ROLL_J - PER_J 16/0/0 (mean +0.0098); ROLL_J - UTF_J 12/4/0 (mean +0.0213); ROLL_J - UTV_K 13/3/0 (mean +0.0054); ROLL_J - EVSI_J 14/2/0 (mean +0.0049). The ROLL_J - X rows are recomputed paired contrasts |
| 5 | decision-time cost | see the cost table below |

Sign counts vs C0c over all 16 points (from `signs_vs_C0c`): ROLL_J 12/4/0, ROLL_L 12/4/0, ROLL_J_k4 8/8/0, ROLL_K 4/12/0, EVSI_J 5/7/4, EVSI_K 1/12/3, UTF_J 0/5/11, UTV_K 0/16/0, PER_J 0/4/12, nocomm 0/0/16, P_F 12/0/4, P_v 4/12/0, P_Fvw 16/0/0.

### 4.1 Per-point dJ vs C0c, mean [95% CI]

Format: dJ [lo, hi]; C0c column is mean J. Point label = hazards / K / regime.

#### References (privileged arms are motivation, not bounds)

| point | C0c J | nocomm | P_F | P_v | P_Fvw |
|---|---|---|---|---|---|
| 0.03/0.03 K2 R5b4 | 0.5579 | -0.2329 [-0.2389,-0.2268] | +0.0815 [+0.0786,+0.0844] | +0.0013 [-0.0013,+0.0040] | +0.0827 [+0.0798,+0.0856] |
| 0.03/0.03 K4 R3 | 0.6833 | -0.3582 [-0.3622,-0.3542] | -0.0286 [-0.0307,-0.0265] | +0.0032 [+0.0007,+0.0057] | +0.0040 [+0.0023,+0.0056] |
| 0.03/0.03 K4 R5b4 | 0.6618 | -0.3367 [-0.3402,-0.3332] | +0.0427 [+0.0419,+0.0436] | -0.0006 [-0.0018,+0.0006] | +0.0598 [+0.0586,+0.0609] |
| 0.03/0.03 K6 R5b4 | 0.6999 | -0.3749 [-0.3795,-0.3702] | +0.0246 [+0.0232,+0.0260] | -0.0004 [-0.0016,+0.0008] | +0.0303 [+0.0287,+0.0318] |
| 0.06/0.06 K2 R5b4 | 0.3141 | -0.1473 [-0.1514,-0.1431] | +0.0652 [+0.0617,+0.0688] | +0.0020 [-0.0000,+0.0039] | +0.0660 [+0.0625,+0.0696] |
| 0.06/0.06 K4 R3 | 0.4435 | -0.2767 [-0.2793,-0.2741] | -0.0105 [-0.0114,-0.0096] | +0.0019 [-0.0001,+0.0038] | +0.0053 [+0.0026,+0.0081] |
| 0.06/0.06 K4 R5b4 | 0.4326 | -0.2658 [-0.2697,-0.2619] | +0.0867 [+0.0842,+0.0892] | +0.0014 [+0.0001,+0.0026] | +0.0909 [+0.0887,+0.0930] |
| 0.06/0.06 K6 R5b4 | 0.5056 | -0.3387 [-0.3428,-0.3347] | +0.0560 [+0.0538,+0.0582] | +0.0004 [+0.0001,+0.0007] | +0.0713 [+0.0698,+0.0728] |
| 0.12/0.03 K2 R5b4 | 0.2694 | -0.1204 [-0.1217,-0.1191] | +0.0509 [+0.0494,+0.0524] | +0.0002 [-0.0014,+0.0018] | +0.0528 [+0.0512,+0.0544] |
| 0.12/0.03 K4 R3 | 0.3785 | -0.2294 [-0.2314,-0.2275] | -0.0098 [-0.0122,-0.0075] | +0.0018 [-0.0018,+0.0054] | +0.0045 [+0.0011,+0.0080] |
| 0.12/0.03 K4 R5b4 | 0.3729 | -0.2239 [-0.2257,-0.2221] | +0.0746 [+0.0726,+0.0766] | +0.0011 [-0.0004,+0.0027] | +0.0790 [+0.0773,+0.0807] |
| 0.12/0.03 K6 R5b4 | 0.4447 | -0.2957 [-0.2977,-0.2936] | +0.0603 [+0.0587,+0.0620] | -0.0001 [-0.0023,+0.0020] | +0.0719 [+0.0709,+0.0729] |
| 0.24/0.06 K2 R5b4 | 0.1222 | -0.0483 [-0.0501,-0.0466] | +0.0181 [+0.0169,+0.0193] | +0.0005 [-0.0006,+0.0016] | +0.0207 [+0.0190,+0.0225] |
| 0.24/0.06 K4 R3 | 0.1697 | -0.0958 [-0.0980,-0.0936] | -0.0068 [-0.0079,-0.0057] | -0.0005 [-0.0027,+0.0018] | +0.0021 [+0.0014,+0.0029] |
| 0.24/0.06 K4 R5b4 | 0.1689 | -0.0950 [-0.0969,-0.0931] | +0.0333 [+0.0307,+0.0359] | +0.0006 [-0.0007,+0.0019] | +0.0390 [+0.0373,+0.0406] |
| 0.24/0.06 K6 R5b4 | 0.2093 | -0.1354 [-0.1374,-0.1334] | +0.0482 [+0.0467,+0.0497] | +0.0028 [+0.0015,+0.0041] | +0.0544 [+0.0531,+0.0557] |

#### ROLL and EVSI arms

| point | C0c J | ROLL_L | ROLL_K | ROLL_J | ROLL_J_k4 | EVSI_J | EVSI_K |
|---|---|---|---|---|---|---|---|
| 0.03/0.03 K2 R5b4 | 0.5579 | +0.0123 [+0.0084,+0.0163] | +0.0003 [-0.0017,+0.0023] | +0.0106 [+0.0069,+0.0142] | +0.0035 [-0.0006,+0.0076] | +0.0067 [+0.0026,+0.0108] | -0.0008 [-0.0020,+0.0004] |
| 0.03/0.03 K4 R3 | 0.6833 | -0.0004 [-0.0013,+0.0004] | +0.0011 [+0.0003,+0.0019] | +0.0001 [-0.0013,+0.0015] | +0.0008 [-0.0006,+0.0022] | -0.0019 [-0.0029,-0.0010] | +0.0000 [-0.0019,+0.0019] |
| 0.03/0.03 K4 R5b4 | 0.6618 | +0.0104 [+0.0087,+0.0120] | +0.0006 [-0.0000,+0.0012] | +0.0102 [+0.0094,+0.0109] | +0.0031 [+0.0011,+0.0050] | +0.0031 [+0.0020,+0.0042] | +0.0003 [-0.0006,+0.0012] |
| 0.03/0.03 K6 R5b4 | 0.6999 | +0.0034 [+0.0027,+0.0042] | +0.0001 [-0.0012,+0.0014] | +0.0039 [+0.0025,+0.0052] | +0.0010 [-0.0004,+0.0024] | +0.0006 [-0.0004,+0.0016] | -0.0004 [-0.0015,+0.0007] |
| 0.06/0.06 K2 R5b4 | 0.3141 | +0.0083 [+0.0048,+0.0118] | +0.0013 [+0.0002,+0.0024] | +0.0085 [+0.0051,+0.0118] | +0.0021 [+0.0002,+0.0040] | +0.0040 [+0.0008,+0.0071] | +0.0012 [+0.0002,+0.0021] |
| 0.06/0.06 K4 R3 | 0.4435 | +0.0001 [-0.0015,+0.0016] | -0.0005 [-0.0031,+0.0022] | +0.0007 [-0.0015,+0.0029] | +0.0007 [+0.0006,+0.0009] | -0.0010 [-0.0033,+0.0014] | -0.0015 [-0.0039,+0.0008] |
| 0.06/0.06 K4 R5b4 | 0.4326 | +0.0086 [+0.0072,+0.0100] | -0.0009 [-0.0024,+0.0006] | +0.0093 [+0.0078,+0.0108] | +0.0015 [-0.0006,+0.0036] | -0.0002 [-0.0023,+0.0020] | -0.0013 [-0.0020,-0.0006] |
| 0.06/0.06 K6 R5b4 | 0.5056 | +0.0083 [+0.0073,+0.0094] | +0.0010 [+0.0001,+0.0019] | +0.0089 [+0.0075,+0.0102] | +0.0031 [+0.0015,+0.0047] | +0.0016 [+0.0001,+0.0031] | +0.0005 [-0.0004,+0.0014] |
| 0.12/0.03 K2 R5b4 | 0.2694 | +0.0091 [+0.0075,+0.0108] | +0.0006 [-0.0013,+0.0024] | +0.0087 [+0.0075,+0.0099] | +0.0027 [+0.0007,+0.0048] | +0.0032 [+0.0019,+0.0045] | +0.0006 [-0.0003,+0.0015] |
| 0.12/0.03 K4 R3 | 0.3785 | +0.0000 [+0.0000,+0.0000] | -0.0009 [-0.0043,+0.0025] | -0.0016 [-0.0036,+0.0004] | -0.0001 [-0.0036,+0.0033] | -0.0015 [-0.0046,+0.0017] | -0.0009 [-0.0028,+0.0009] |
| 0.12/0.03 K4 R5b4 | 0.3729 | +0.0087 [+0.0077,+0.0097] | -0.0007 [-0.0027,+0.0013] | +0.0099 [+0.0089,+0.0109] | +0.0026 [+0.0007,+0.0046] | -0.0003 [-0.0021,+0.0016] | -0.0023 [-0.0052,+0.0005] |
| 0.12/0.03 K6 R5b4 | 0.4447 | +0.0078 [+0.0064,+0.0093] | +0.0006 [-0.0000,+0.0013] | +0.0077 [+0.0059,+0.0096] | +0.0020 [+0.0001,+0.0040] | +0.0006 [-0.0012,+0.0024] | -0.0009 [-0.0018,+0.0001] |
| 0.24/0.06 K2 R5b4 | 0.1222 | +0.0020 [+0.0008,+0.0032] | +0.0003 [-0.0012,+0.0017] | +0.0015 [+0.0008,+0.0021] | +0.0009 [+0.0001,+0.0016] | +0.0002 [-0.0011,+0.0016] | -0.0002 [-0.0013,+0.0008] |
| 0.24/0.06 K4 R3 | 0.1697 | -0.0001 [-0.0004,+0.0002] | -0.0007 [-0.0031,+0.0017] | -0.0002 [-0.0013,+0.0008] | +0.0001 [-0.0015,+0.0016] | -0.0018 [-0.0028,-0.0008] | -0.0017 [-0.0023,-0.0011] |
| 0.24/0.06 K4 R5b4 | 0.1689 | +0.0038 [+0.0023,+0.0053] | -0.0003 [-0.0018,+0.0013] | +0.0046 [+0.0039,+0.0054] | +0.0007 [-0.0003,+0.0017] | -0.0020 [-0.0029,-0.0011] | -0.0014 [-0.0027,-0.0001] |
| 0.24/0.06 K6 R5b4 | 0.2093 | +0.0039 [+0.0025,+0.0053] | +0.0007 [+0.0000,+0.0014] | +0.0040 [+0.0023,+0.0056] | +0.0014 [-0.0003,+0.0032] | -0.0031 [-0.0040,-0.0023] | -0.0005 [-0.0023,+0.0012] |

#### Heuristic arms (tuned on pilot seeds)

| point | C0c J | UTF_J | UTV_K | PER_J |
|---|---|---|---|---|
| 0.03/0.03 K2 R5b4 | 0.5579 | -0.0147 [-0.0189,-0.0104] | +0.0002 [-0.0003,+0.0007] | -0.0030 [-0.0045,-0.0016] |
| 0.03/0.03 K4 R3 | 0.6833 | +0.0000 [+0.0000,+0.0000] | +0.0001 [-0.0006,+0.0008] | -0.0086 [-0.0099,-0.0072] |
| 0.03/0.03 K4 R5b4 | 0.6618 | -0.0302 [-0.0315,-0.0288] | +0.0004 [-0.0008,+0.0017] | -0.0062 [-0.0086,-0.0037] |
| 0.03/0.03 K6 R5b4 | 0.6999 | -0.0392 [-0.0406,-0.0378] | -0.0002 [-0.0005,+0.0001] | -0.0056 [-0.0066,-0.0045] |
| 0.06/0.06 K2 R5b4 | 0.3141 | -0.0099 [-0.0128,-0.0070] | -0.0001 [-0.0006,+0.0003] | -0.0013 [-0.0031,+0.0005] |
| 0.06/0.06 K4 R3 | 0.4435 | +0.0000 [+0.0000,+0.0000] | -0.0003 [-0.0018,+0.0013] | -0.0085 [-0.0107,-0.0063] |
| 0.06/0.06 K4 R5b4 | 0.4326 | -0.0281 [-0.0305,-0.0257] | -0.0001 [-0.0004,+0.0002] | -0.0064 [-0.0090,-0.0037] |
| 0.06/0.06 K6 R5b4 | 0.5056 | -0.0419 [-0.0444,-0.0394] | +0.0015 [-0.0000,+0.0030] | -0.0063 [-0.0071,-0.0055] |
| 0.12/0.03 K2 R5b4 | 0.2694 | -0.0060 [-0.0071,-0.0049] | +0.0002 [-0.0018,+0.0023] | -0.0005 [-0.0019,+0.0009] |
| 0.12/0.03 K4 R3 | 0.3785 | +0.0000 [+0.0000,+0.0000] | -0.0007 [-0.0022,+0.0007] | -0.0074 [-0.0089,-0.0059] |
| 0.12/0.03 K4 R5b4 | 0.3729 | -0.0234 [-0.0255,-0.0213] | -0.0002 [-0.0015,+0.0010] | -0.0049 [-0.0059,-0.0038] |
| 0.12/0.03 K6 R5b4 | 0.4447 | -0.0361 [-0.0375,-0.0346] | +0.0007 [-0.0004,+0.0017] | -0.0056 [-0.0071,-0.0041] |
| 0.24/0.06 K2 R5b4 | 0.1222 | -0.0010 [-0.0024,+0.0003] | -0.0006 [-0.0019,+0.0007] | +0.0003 [-0.0008,+0.0013] |
| 0.24/0.06 K4 R3 | 0.1697 | +0.0000 [+0.0000,+0.0000] | -0.0004 [-0.0013,+0.0005] | -0.0028 [-0.0045,-0.0011] |
| 0.24/0.06 K4 R5b4 | 0.1689 | -0.0077 [-0.0096,-0.0058] | +0.0005 [-0.0005,+0.0015] | -0.0008 [-0.0021,+0.0006] |
| 0.24/0.06 K6 R5b4 | 0.2093 | -0.0164 [-0.0181,-0.0147] | -0.0001 [-0.0010,+0.0008] | -0.0033 [-0.0041,-0.0025] |


### 4.2 Summary by regime (dJ vs C0c; counts CI>0 / includes 0 / CI<0; mean over points; [min, max])

| arm | R5b4 (12 pts) | R3 (4 pts) |
|---|---|---|
| nocomm | 0/0/12; mean -0.2179; [-0.3749,-0.0483] | 0/0/4; mean -0.2400; [-0.3582,-0.0958] |
| P_F | 12/0/0; mean +0.0535; [+0.0181,+0.0867] | 0/0/4; mean -0.0139; [-0.0286,-0.0068] |
| P_v | 3/9/0; mean +0.0008; [-0.0006,+0.0028] | 1/3/0; mean +0.0016; [-0.0005,+0.0032] |
| P_Fvw | 12/0/0; mean +0.0599; [+0.0207,+0.0909] | 4/0/0; mean +0.0040; [+0.0021,+0.0053] |
| ROLL_L | 12/0/0; mean +0.0072; [+0.0020,+0.0123] | 0/4/0; mean -0.0001; [-0.0004,+0.0001] |
| ROLL_K | 3/9/0; mean +0.0003; [-0.0009,+0.0013] | 1/3/0; mean -0.0003; [-0.0009,+0.0011] |
| ROLL_J | 12/0/0; mean +0.0073; [+0.0015,+0.0106] | 0/4/0; mean -0.0003; [-0.0016,+0.0007] |
| ROLL_J_k4 | 7/5/0; mean +0.0020; [+0.0007,+0.0035] | 1/3/0; mean +0.0004; [-0.0001,+0.0008] |
| EVSI_J | 5/5/2; mean +0.0012; [-0.0031,+0.0067] | 0/2/2; mean -0.0016; [-0.0019,-0.0010] |
| EVSI_K | 1/9/2; mean -0.0004; [-0.0023,+0.0012] | 0/3/1; mean -0.0010; [-0.0017,+0.0000] |
| UTF_J | 0/1/11; mean -0.0212; [-0.0419,-0.0010] | 0/4/0; mean +0.0000; [+0.0000,+0.0000] |
| UTV_K | 0/12/0; mean +0.0002; [-0.0006,+0.0015] | 0/4/0; mean -0.0003; [-0.0007,+0.0001] |
| PER_J | 0/4/8; mean -0.0036; [-0.0064,+0.0003] | 0/0/4; mean -0.0068; [-0.0086,-0.0028] |


(`P_F` at R3 is negative at all 4 points although it is privileged information: its planner is the open-continuation C0 planner, not C0c; the prereg flags this as a caveat in section 3 and open question 9. Not investigated here.)

### 4.3 Descriptive gap closed, dJ / (P_Fvw - C0c), R5b4 points

The prereg calls this a descriptive ratio only, not a bound. Computed from the analysis JSON dJ values.

| point | ROLL_L | ROLL_K | ROLL_J | EVSI_J | P_F share |
|---|---|---|---|---|---|
| 0.03/0.03 K2 R5b4 | 0.15 | 0.00 | 0.13 | 0.08 | 0.99 |
| 0.03/0.03 K4 R5b4 | 0.17 | 0.01 | 0.17 | 0.05 | 0.72 |
| 0.03/0.03 K6 R5b4 | 0.11 | 0.00 | 0.13 | 0.02 | 0.81 |
| 0.06/0.06 K2 R5b4 | 0.13 | 0.02 | 0.13 | 0.06 | 0.99 |
| 0.06/0.06 K4 R5b4 | 0.09 | -0.01 | 0.10 | -0.00 | 0.95 |
| 0.06/0.06 K6 R5b4 | 0.12 | 0.01 | 0.12 | 0.02 | 0.79 |
| 0.12/0.03 K2 R5b4 | 0.17 | 0.01 | 0.16 | 0.06 | 0.96 |
| 0.12/0.03 K4 R5b4 | 0.11 | -0.01 | 0.13 | -0.00 | 0.94 |
| 0.12/0.03 K6 R5b4 | 0.11 | 0.01 | 0.11 | 0.01 | 0.84 |
| 0.24/0.06 K2 R5b4 | 0.10 | 0.01 | 0.07 | 0.01 | 0.87 |
| 0.24/0.06 K4 R5b4 | 0.10 | -0.01 | 0.12 | -0.05 | 0.85 |
| 0.24/0.06 K6 R5b4 | 0.07 | 0.01 | 0.07 | -0.06 | 0.89 |


ROLL_L / ROLL_J close 0.07 to 0.17 of that gap (range over the 12 R5b4 points, ROLL_J 0.07 to 0.17); P_F alone is 0.72 to 0.99 of it.

### 4.4 Costs (means over the 16 points, from the analysis JSON)

| arm | probes/agent (min-med-max over pts) | probe budget | sends (C0c ->arm, mean) | dec_ms mean |
|---|---|---|---|---|
| ROLL_L | 0.00 / 2.86 / 6.96 | 0.174 | 3.48 -> 3.46 | 19.10 |
| ROLL_K | 0.08 / 0.47 / 1.31 | 0.031 | 3.48 -> 3.48 | 19.36 |
| ROLL_J | 0.38 / 2.80 / 6.89 | 0.180 | 3.48 -> 3.46 | 19.08 |
| ROLL_J_k4 | 0.28 / 1.20 / 1.51 | 0.263 | 3.48 -> 3.47 | 19.20 |
| EVSI_J | 0.37 / 3.07 / 9.98 | 0.210 | 3.48 -> 3.31 | 61.47 |
| EVSI_K | 0.03 / 0.38 / 0.71 | 0.022 | 3.48 -> 3.47 | 47.37 |
| UTF_J | 0.00 / 2.83 / 6.48 | 0.176 | 3.48 -> 3.25 | 8.66 |
| UTV_K | 0.00 / 0.02 / 0.42 | 0.004 | 3.48 -> 3.44 | 8.93 |
| PER_J | 0.90 / 2.61 / 3.84 | 0.161 | 3.48 -> 3.39 | 8.81 |

C0c dec_ms mean 8.94

`dec_ms` is ms per rollout decision row as logged (`timing.roll_s / n_roll`), measured on a machine fully loaded by other jobs, so absolute values are inflated and noisy; only the ratio between arms is informative (EVSI about 6.9x C0c per decision row, ROLL about 2.1x, heuristics about 1.0x). Probe budget = (kappa_p * probes + kappa_r * replies) / N per episode.

## 5. Limitations and things to check

- Effect sizes are small. The largest per-point ROLL_J dJ is +0.0106 (0.03/0.03 K2 R5b4); the mean over R5b4 points is +0.0073, against C0c J between 0.12 and 0.70 and a privileged gap (P_Fvw - C0c) of 0.02 to 0.09. These are confirmatory-seed results with 5 blocks, so df = 4 intervals are wide per point; sign counts over points are descriptive, not a joint test.
- Gains from sensing exist only where link information has value (R5b4); K-kind (knowledge-only, state-independent delivery) gains are 0 at most points. A few single-point CI > 0 for K or J_k4 at R3 (ROLL_K at 0.03/0.03 K4 R3: +0.0011 [+0.0003, +0.0019]; ROLL_J_k4 at 0.06/0.06 K4 R3: +0.0007 [+0.0006, +0.0009]) are not covered by the item-2 control (which concerns L arms). No multiplicity correction is applied across 13 arms x 16 points.
- `UTF_J` has dJ = 0 with CI [0, 0] at all four R3 points: the trigger never fires there (F degenerate). `ROLL_L` has dJ = 0.0000 [0, 0] at 0.12/0.03 K4 R3, consistent with zero probes there.
- UTF_J is negative at 11 of 12 R5b4 points (up to -0.042) and PER_J negative at 8 of 12 R5b4 points and all 4 R3 points; these heuristics were tuned on pilot seeds with a small grid (PER_J tuned to the edge P = 8). Heuristic losses therefore partly reflect the tuning grid; a wider grid was not run.
- EVSI_J: mixed signs (5 CI>0, 7 includes 0, 4 CI<0). The prereg (open question 3) names an upward Monte-Carlo bias in the VoI estimate; EVSI_J probes up to 9.98 times per agent at some point (median over points 3.07), and its sends fall from 3.48 to 3.31 on average. Not diagnosed further.
- Sends also differ across arms in the table above (UTF_J 3.25, PER_J 3.39, EVSI_J 3.31 vs C0c 3.48), so return differences mix probe information with fewer sends (the prereg's dither rule makes this cost proportional in expectation; sends listed are as logged).
- The privileged arms use the C0 planner while sensing arms use C0c (prereg section 3, open question 9); P_* values are context only. No P_*c reference arm exists.
- Single detector-free synthetic model (PRef) only; no channel-regime or UAV3D data are involved in this stage.
- The main-stage budget rule `dither`, d_G = 0 and kappa_r = 0 are choices made in the draft (open questions 1, 4, 6); the variants stage tests strict / credit / kappa_r / d_B / delay / kappa sweeps (see below) but main numbers hold only for the defaults.

## 6. Still running or not yet run (progress only, not interpreted)

- **variants** (240 confirmatory lines expected = 4 points x 12 arms x 5 blocks, non-lean): `plan_variants.jsonl` has 66 lines as of 26/12 00:37 (log `logs/variants.log`, last line "66/240", elapsed about 75,500 s on the resumed run). The running python children are `pref6_plan.py --stage variants --procs 6 --resume` (parent `pref6_plan.sh 6`). Lines present so far are only EVSI_J_kr (20), EVSI_J_dB (16), EVSI_J_d2 (15), EVSI_J_strict (15); no ROLL variant line exists yet (jobs are ordered EVSI first). `analyse_variants` has not been run; nothing from variants is interpreted here.
- **mini** (exact DP, K = 2 cells): after variants in the driver; `plan_mini.jsonl` has 49 lines left from earlier (21/12) attempts: 48 K = 2 lines out of 300 K = 2 cells (2 regimes x 3 h x 50 kind/kappa/d_B/budget cells) plus 1 K = 3 line (all 49 are regime GE, h = 0.05), no `mini.done` flag, no analysis. It has not run in the current chain; those 49 lines are not interpreted here.
- **mini_k3** (K = 3 cells, 1 process, 3 to 3.6 GB each, over 1 h each): not started in the current chain; the one K = 3 line (GE, L, strict; counted in the 49 above) is in `plan_mini.jsonl` from an earlier attempt, 299 more expected.
- The prereg's "not in this draft" items (full kappa x kappa_r x d_B grid, learned rule S-LR) were not run.

## 7. Files

- Inputs read: `reports/phases/2026-12-15_cisdm/pref6-prereg.md`, `swarmbridge/experiments/swarmwm/a1/pref6_plan.py`, `runs/swarmwm/a1/pref6/{status.log, flags/*, logs/analyse_main.log, logs/main.log (tail), pilot_tuned.json, plan_main.jsonl, plan_main_analysis.json}`; `plan_variants.jsonl` and `plan_mini.jsonl` only for line counts and arm names.

## 8. Variants stage (27/12)

Source: `runs/swarmwm/a1/pref6/plan_variants.jsonl` (variants), `plan_main.jsonl` (main-stage counterparts and C0c), `plan_variants_analysis.json` (vs C0c). Contrasts against the main-stage counterpart are not in the analysis JSON; they were recomputed from the two jsonl files with the same estimator as `pref6_plan.analyse` (per-block difference on the same seeds, 95% t interval, df = 4). Script: `pref6_report_variants.py`. Same conventions as sections 1-7: dJ = J(arm) - J(reference), format dJ [95% CI]; sign counts are CI>0 / includes 0 / CI<0. With 4 points, sign counts and means over points are descriptive only; no multiplicity correction, no decision rule (prereg section 8).

### 8.1 Completeness (checked 27/12)

- Expected by `jobs_for('variants')` (non-lean): 4 points x 12 arms x 5 blocks = 240 lines. `plan_variants.jsonl` has 240 lines, 240 unique (point, arm, block) keys, 0 missing, 0 duplicated. All lines have (eb, base, M) = [(2000, 24000000, 256)].
- Points: 0.12/0.03 K4 R5b4, 0.24/0.06 K4 R5b4, 0.24/0.06 K2 R5b4, 0.24/0.06 K4 R3. Arms (12): EVSI_J_d2, EVSI_J_dB, EVSI_J_kr, EVSI_J_strict, ROLL_J_credit, ROLL_J_d2, ROLL_J_dB, ROLL_J_k2, ROLL_J_k32, ROLL_J_k8, ROLL_J_kr, ROLL_J_strict.
- `logs/variants.log` last lines: "variants: 240/240 expected lines present", "done". `flags/variants.done` and `flags/analyse_variants.done` exist; status log: "2026-12-26 18:42:52 analyse_variants exit 0". Variants file last modified 26/12 18:42:49, analysis JSON 26/12 18:42:52 (analysis is newer than the last variants row).
- Recomputation of dJ vs C0c and its CI for all 4 x 12 cells from the jsonl: 0 mismatches with the analysis JSON (tolerance 1e-9). Every cell has nb = 5: True. Main-stage arms used as references: C0c, EVSI_J, ROLL_J, ROLL_J_k4 (all with 5 blocks at these 4 points).
- The variants stage was run without `--lean` (all 12 arms at all 4 points, including EVSI variants).

### 8.2 What each variant changes (from `pref6_plan.var_arms()`, `pref6-prereg.md` sections 2 and 5)

All variants keep the main-stage send policy (C0c), M = 256, the main-stage seeds (24,000,000 + 10,000 b + e) and kind J (the physical probe: link outcome plus receiver content). They differ from the main-stage ROLL_J / EVSI_J only in the one setting named. Main-stage defaults: kappa_p = 1/16, kappa_r = 0, d_B = 0, delay 1, budget `dither`.

| arm | change | plain meaning | main-stage counterpart |
|---|---|---|---|
| ROLL_J_k32 / ROLL_J_k8 / ROLL_J_k2 | kappa_p = 1/32, 1/8, 1/2 | a probe costs half / 2x / 8x as much of the prober's budget as in main (one send = 1) | ROLL_J (kappa_p 1/16); ROLL_J_k4 (kappa_p 1/4, main) is the next point of the same sweep |
| ROLL_J_kr, EVSI_J_kr | kappa_r = kappa_p = 1/16 | the responder also pays 1/16 for each reply attempt; a responder with less than kappa_r left does not reply | ROLL_J, EVSI_J |
| ROLL_J_dB, EVSI_J_dB | d_B = 0.5 | a probe that is not decoded while the forward link is Bad is detected with probability 0.5 (outcome B); in main it is never detected, so outcome N is the only non-decoded outcome | ROLL_J, EVSI_J |
| ROLL_J_d2, EVSI_J_d2 | reply delay 2 | the probe outcome reaches the sender's filter at t+2 instead of t+1 | ROLL_J, EVSI_J |
| ROLL_J_strict, EVSI_J_strict | budget rule `strict` | initial budget K, a send needs left >= 1, the first probe costs a whole send (4 - 1/16 leaves 3 sends), later probes up to 1/kappa_p are free | ROLL_J, EVSI_J (`dither`: initial budget K + U, cost proportional in expectation) |
| ROLL_J_credit | budget rule `credit` | a send needs left > 0 (the last send may overdraw by < 1), the first probes are free until the spend reaches 1 | ROLL_J (`dither`) |

Without probes all three budget rules reduce to C0c (tested, prereg section 7), so C0c is a valid comparator for every variant. The prereg (section 2) notes under `strict` the mini DP gives exactly zero probe value in the cells it checked, and under `credit` probes are almost free.

### 8.3 Reference rows at the 4 variant points (main stage)

| point | C0c J | ROLL_J (main) dJ vs C0c | ROLL_J_k4 (main) dJ vs C0c | EVSI_J (main) dJ vs C0c |
|---|---|---|---|---|
| 0.12/0.03 K4 R5b4 | 0.3729 | +0.0099 [+0.0089,+0.0109] | +0.0026 [+0.0007,+0.0046] | -0.0003 [-0.0021,+0.0016] |
| 0.24/0.06 K4 R5b4 | 0.1689 | +0.0046 [+0.0039,+0.0054] | +0.0007 [-0.0003,+0.0017] | -0.0020 [-0.0029,-0.0011] |
| 0.24/0.06 K2 R5b4 | 0.1222 | +0.0015 [+0.0008,+0.0021] | +0.0009 [+0.0001,+0.0016] | +0.0002 [-0.0011,+0.0016] |
| 0.24/0.06 K4 R3 | 0.1697 | -0.0002 [-0.0013,+0.0008] | +0.0001 [-0.0015,+0.0016] | -0.0018 [-0.0028,-0.0008] |

### 8.4 Variant arms

#### Summary over the 4 points

| arm | counterpart | vs C0c: signs (CI>0/incl 0/CI<0), mean over 4 pts | vs counterpart: signs, mean over 4 pts | mean probes/agent | mean sends (C0c -> arm) |
|---|---|---|---|---|---|
| ROLL_J_k32 | ROLL_J | 3/1/0; +0.0046 | 0/4/0; +0.0007 | 3.77 | 3.45 -> 3.44 |
| ROLL_J_k8 | ROLL_J | 3/1/0; +0.0022 | 0/2/2; -0.0017 | 2.19 | 3.45 -> 3.44 |
| ROLL_J_k2 | ROLL_J | 0/4/0; +0.0004 | 0/2/2; -0.0035 | 0.44 | 3.45 -> 3.45 |
| ROLL_J_kr | ROLL_J | 0/0/4; -0.0042 | 0/1/3; -0.0081 | 3.40 | 3.45 -> 3.22 |
| ROLL_J_dB | ROLL_J | 3/1/0; +0.0049 | 1/3/0; +0.0010 | 3.76 | 3.45 -> 3.44 |
| ROLL_J_d2 | ROLL_J | 0/4/0; +0.0008 | 0/2/2; -0.0031 | 2.55 | 3.45 -> 3.45 |
| ROLL_J_strict | ROLL_J | 0/4/0; -0.0002 | 0/1/3; -0.0042 | 0.02 | 3.45 -> 3.45 |
| ROLL_J_credit | ROLL_J | 3/1/0; +0.0043 | 0/4/0; +0.0003 | 4.54 | 3.45 -> 3.44 |
| EVSI_J_kr | EVSI_J | 0/1/3; -0.0024 | 0/3/1; -0.0015 | 2.15 | 3.45 -> 3.29 |
| EVSI_J_dB | EVSI_J | 0/2/2; -0.0006 | 0/4/0; +0.0004 | 3.71 | 3.45 -> 3.28 |
| EVSI_J_d2 | EVSI_J | 0/2/2; -0.0043 | 0/2/2; -0.0034 | 4.01 | 3.45 -> 3.28 |
| EVSI_J_strict | EVSI_J | 0/0/4; -0.0178 | 0/0/4; -0.0169 | 3.17 | 3.45 -> 2.75 |

#### Observations (descriptive; numbers are in the tables of this section)

- Probe cost (kappa_p sweep, ROLL_J): at the two K4 R5b4 points dJ vs C0c falls as kappa_p rises (0.12/0.03: +0.0119, +0.0099, +0.0052, +0.0026, +0.0011 at kappa_p 1/32, 1/16, 1/8, 1/4, 1/2; 0.24/0.06: +0.0045, +0.0046, +0.0022, +0.0007, +0.0008), and probes per agent fall from 5.3 / 6.1 (1/32) to 0.5 (1/2). kappa_p = 1/32 is not separated from 1/16 (0/4/0 vs ROLL_J). At kappa_p = 1/2 no point has CI > 0 vs C0c.
- Responder pays (kappa_r = kappa_p): ROLL_J_kr is below C0c at all 4 points (4 CI<0; mean -0.0042) and below ROLL_J at 3 of 4; sends fall from 3.45 to 3.22 on average; the responder pays 0.131 of budget per agent and episode (EVSI_J_kr 0.081). EVSI_J_kr: 3 CI<0 vs C0c.
- Bad detection (d_B = 0.5): ROLL_J_dB is +0.0010 over ROLL_J on average (1 CI>0 at 0.24/0.06 K2, 3 include 0); EVSI_J_dB is not separated from EVSI_J (0/4/0). At R3 the per-block J of ROLL_J_dB and ROLL_J are identical in all 5 blocks (dJ 0 [0, 0]); the same holds for EVSI_J_dB vs EVSI_J there.
- Delay 2: ROLL_J_d2 is below ROLL_J at 2 of 4 points (the two K4 R5b4 points: -0.0076 and -0.0039), and vs C0c 0 CI>0 / 4 include 0. EVSI_J_d2 is below EVSI_J at 2 of 4 and below C0c at 2 of 4.
- Budget rule: ROLL_J_strict probes almost never (0.02 per agent) and is not separated from C0c (0/4/0; dJ 0.0000 [-0.0000, +0.0000] at 0.12/0.03, and the other three points have intervals that include 0); it is below ROLL_J at 3 of 4 points, in line with the prereg statement that the first probe costs a whole send. ROLL_J_credit is not separated from ROLL_J (0/4/0; mean +0.0003) while using more probes (4.54 vs 3.19 per agent, mean over the 4 points; ROLL_J mean computed from the probe table in 8.4). EVSI_J_strict probes 3.17 per agent, loses sends (3.45 -> 2.75) and is below C0c at 4 of 4 points (mean -0.0178).
- At the R3 point no variant arm has CI > 0 vs C0c.

#### ROLL_J, probe-cost sweep (kappa_p 1/32, 1/8, 1/2; the 1/16 and 1/4 points are the main-stage ROLL_J and ROLL_J_k4 in 8.3)

| point | arm | J | dJ vs C0c | dJ vs counterpart | counterpart | probes/agent | probe budget | sends | dec_ms |
|---|---|---|---|---|---|---|---|---|---|
| 0.12/0.03 K4 R5b4 | ROLL_J_k32 | 0.3848 | +0.0119 [+0.0106,+0.0132] | +0.0020 [-0.0001,+0.0040] | ROLL_J | 5.31 | 0.166 | 3.79 | 21.7 |
| 0.12/0.03 K4 R5b4 | ROLL_J_k8 | 0.3781 | +0.0052 [+0.0033,+0.0071] | -0.0047 [-0.0060,-0.0034] | ROLL_J | 2.86 | 0.358 | 3.81 | 19.4 |
| 0.12/0.03 K4 R5b4 | ROLL_J_k2 | 0.3740 | +0.0011 [-0.0009,+0.0031] | -0.0088 [-0.0111,-0.0065] | ROLL_J | 0.50 | 0.248 | 3.82 | 18.4 |
| 0.24/0.06 K4 R5b4 | ROLL_J_k32 | 0.1733 | +0.0045 [+0.0023,+0.0067] | -0.0001 [-0.0024,+0.0022] | ROLL_J | 6.06 | 0.189 | 3.99 | 20.6 |
| 0.24/0.06 K4 R5b4 | ROLL_J_k8 | 0.1711 | +0.0022 [+0.0001,+0.0043] | -0.0024 [-0.0042,-0.0006] | ROLL_J | 3.20 | 0.399 | 3.98 | 20.1 |
| 0.24/0.06 K4 R5b4 | ROLL_J_k2 | 0.1697 | +0.0008 [-0.0012,+0.0028] | -0.0038 [-0.0063,-0.0013] | ROLL_J | 0.52 | 0.261 | 3.98 | 20.3 |
| 0.24/0.06 K2 R5b4 | ROLL_J_k32 | 0.1241 | +0.0019 [+0.0007,+0.0031] | +0.0004 [-0.0010,+0.0018] | ROLL_J | 2.96 | 0.092 | 2.00 | 24.0 |
| 0.24/0.06 K2 R5b4 | ROLL_J_k8 | 0.1239 | +0.0016 [+0.0011,+0.0022] | +0.0002 [-0.0005,+0.0008] | ROLL_J | 2.05 | 0.256 | 2.00 | 24.6 |
| 0.24/0.06 K2 R5b4 | ROLL_J_k2 | 0.1226 | +0.0003 [-0.0016,+0.0023] | -0.0011 [-0.0030,+0.0008] | ROLL_J | 0.46 | 0.232 | 2.00 | 24.4 |
| 0.24/0.06 K4 R3 | ROLL_J_k32 | 0.1700 | +0.0003 [-0.0014,+0.0021] | +0.0006 [-0.0016,+0.0028] | ROLL_J | 0.76 | 0.024 | 3.99 | 21.6 |
| 0.24/0.06 K4 R3 | ROLL_J_k8 | 0.1696 | -0.0001 [-0.0022,+0.0021] | +0.0002 [-0.0019,+0.0022] | ROLL_J | 0.67 | 0.084 | 3.99 | 21.1 |
| 0.24/0.06 K4 R3 | ROLL_J_k2 | 0.1692 | -0.0005 [-0.0016,+0.0006] | -0.0003 [-0.0019,+0.0013] | ROLL_J | 0.28 | 0.141 | 3.99 | 21.1 |

#### ROLL_J, responder cost / Bad detection / delay 2

| point | arm | J | dJ vs C0c | dJ vs counterpart | counterpart | probes/agent | probe budget | sends | dec_ms |
|---|---|---|---|---|---|---|---|---|---|
| 0.12/0.03 K4 R5b4 | ROLL_J_kr | 0.3645 | -0.0084 [-0.0107,-0.0061] | -0.0183 [-0.0211,-0.0155] | ROLL_J | 4.75 | 0.474 | 3.49 | 18.3 |
| 0.12/0.03 K4 R5b4 | ROLL_J_dB | 0.3837 | +0.0108 [+0.0084,+0.0133] | +0.0009 [-0.0017,+0.0036] | ROLL_J | 4.61 | 0.288 | 3.80 | 18.9 |
| 0.12/0.03 K4 R5b4 | ROLL_J_d2 | 0.3752 | +0.0023 [-0.0020,+0.0066] | -0.0076 [-0.0123,-0.0029] | ROLL_J | 3.41 | 0.213 | 3.82 | 19.5 |
| 0.24/0.06 K4 R5b4 | ROLL_J_kr | 0.1625 | -0.0064 [-0.0074,-0.0054] | -0.0110 [-0.0116,-0.0105] | ROLL_J | 5.50 | 0.558 | 3.57 | 21.1 |
| 0.24/0.06 K4 R5b4 | ROLL_J_dB | 0.1746 | +0.0058 [+0.0041,+0.0074] | +0.0011 [-0.0010,+0.0033] | ROLL_J | 5.95 | 0.372 | 3.98 | 21.2 |
| 0.24/0.06 K4 R5b4 | ROLL_J_d2 | 0.1696 | +0.0007 [-0.0014,+0.0028] | -0.0039 [-0.0063,-0.0016] | ROLL_J | 4.33 | 0.271 | 3.99 | 21.8 |
| 0.24/0.06 K2 R5b4 | ROLL_J_kr | 0.1211 | -0.0011 [-0.0017,-0.0005] | -0.0026 [-0.0030,-0.0022] | ROLL_J | 2.63 | 0.267 | 1.86 | 23.8 |
| 0.24/0.06 K2 R5b4 | ROLL_J_dB | 0.1256 | +0.0034 [+0.0023,+0.0044] | +0.0019 [+0.0006,+0.0031] | ROLL_J | 3.75 | 0.235 | 2.00 | 23.0 |
| 0.24/0.06 K2 R5b4 | ROLL_J_d2 | 0.1228 | +0.0006 [-0.0008,+0.0019] | -0.0009 [-0.0023,+0.0005] | ROLL_J | 1.90 | 0.119 | 2.00 | 23.6 |
| 0.24/0.06 K4 R3 | ROLL_J_kr | 0.1689 | -0.0008 [-0.0016,-0.0000] | -0.0006 [-0.0020,+0.0009] | ROLL_J | 0.72 | 0.076 | 3.96 | 21.6 |
| 0.24/0.06 K4 R3 | ROLL_J_dB | 0.1694 | -0.0002 [-0.0013,+0.0008] | +0.0000 [+0.0000,+0.0000] | ROLL_J | 0.73 | 0.046 | 3.99 | 23.1 |
| 0.24/0.06 K4 R3 | ROLL_J_d2 | 0.1694 | -0.0003 [-0.0020,+0.0014] | -0.0001 [-0.0023,+0.0022] | ROLL_J | 0.56 | 0.035 | 3.99 | 25.5 |

#### ROLL_J, budget rules

| point | arm | J | dJ vs C0c | dJ vs counterpart | counterpart | probes/agent | probe budget | sends | dec_ms |
|---|---|---|---|---|---|---|---|---|---|
| 0.12/0.03 K4 R5b4 | ROLL_J_strict | 0.3729 | +0.0000 [-0.0000,+0.0000] | -0.0099 [-0.0109,-0.0089] | ROLL_J | 0.00 | 0.000 | 3.83 | 18.8 |
| 0.12/0.03 K4 R5b4 | ROLL_J_credit | 0.3835 | +0.0106 [+0.0075,+0.0136] | +0.0007 [-0.0028,+0.0042] | ROLL_J | 6.46 | 0.403 | 3.78 | 17.9 |
| 0.24/0.06 K4 R5b4 | ROLL_J_strict | 0.1688 | -0.0000 [-0.0019,+0.0019] | -0.0047 [-0.0070,-0.0024] | ROLL_J | 0.06 | 0.004 | 3.98 | 20.5 |
| 0.24/0.06 K4 R5b4 | ROLL_J_credit | 0.1730 | +0.0042 [+0.0029,+0.0054] | -0.0005 [-0.0014,+0.0005] | ROLL_J | 7.36 | 0.460 | 3.98 | 20.1 |
| 0.24/0.06 K2 R5b4 | ROLL_J_strict | 0.1221 | -0.0001 [-0.0010,+0.0008] | -0.0016 [-0.0024,-0.0007] | ROLL_J | 0.02 | 0.002 | 1.99 | 23.8 |
| 0.24/0.06 K2 R5b4 | ROLL_J_credit | 0.1246 | +0.0023 [+0.0009,+0.0038] | +0.0009 [-0.0002,+0.0019] | ROLL_J | 3.53 | 0.220 | 2.00 | 23.7 |
| 0.24/0.06 K4 R3 | ROLL_J_strict | 0.1688 | -0.0009 [-0.0019,+0.0001] | -0.0006 [-0.0017,+0.0004] | ROLL_J | 0.00 | 0.000 | 3.99 | 25.3 |
| 0.24/0.06 K4 R3 | ROLL_J_credit | 0.1698 | +0.0001 [-0.0003,+0.0005] | +0.0003 [-0.0007,+0.0014] | ROLL_J | 0.80 | 0.050 | 3.99 | 22.6 |

#### EVSI_J variants

| point | arm | J | dJ vs C0c | dJ vs counterpart | counterpart | probes/agent | probe budget | sends | dec_ms |
|---|---|---|---|---|---|---|---|---|---|
| 0.12/0.03 K4 R5b4 | EVSI_J_kr | 0.3687 | -0.0042 [-0.0069,-0.0015] | -0.0039 [-0.0064,-0.0015] | EVSI_J | 2.99 | 0.293 | 3.59 | 80.8 |
| 0.12/0.03 K4 R5b4 | EVSI_J_dB | 0.3731 | +0.0002 [-0.0016,+0.0019] | +0.0004 [-0.0018,+0.0027] | EVSI_J | 4.81 | 0.301 | 3.57 | 110.8 |
| 0.12/0.03 K4 R5b4 | EVSI_J_d2 | 0.3615 | -0.0114 [-0.0122,-0.0106] | -0.0112 [-0.0124,-0.0100] | EVSI_J | 5.65 | 0.353 | 3.54 | 75.6 |
| 0.12/0.03 K4 R5b4 | EVSI_J_strict | 0.3392 | -0.0337 [-0.0361,-0.0314] | -0.0335 [-0.0363,-0.0307] | EVSI_J | 4.67 | 0.292 | 2.95 | 78.3 |
| 0.24/0.06 K4 R5b4 | EVSI_J_kr | 0.1659 | -0.0029 [-0.0045,-0.0014] | -0.0009 [-0.0032,+0.0014] | EVSI_J | 3.44 | 0.348 | 3.71 | 86.0 |
| 0.24/0.06 K4 R5b4 | EVSI_J_dB | 0.1680 | -0.0009 [-0.0017,-0.0000] | +0.0012 [-0.0004,+0.0027] | EVSI_J | 6.20 | 0.388 | 3.69 | 122.8 |
| 0.24/0.06 K4 R5b4 | EVSI_J_d2 | 0.1647 | -0.0041 [-0.0066,-0.0017] | -0.0021 [-0.0049,+0.0006] | EVSI_J | 6.33 | 0.396 | 3.70 | 82.7 |
| 0.24/0.06 K4 R5b4 | EVSI_J_strict | 0.1515 | -0.0174 [-0.0190,-0.0158] | -0.0154 [-0.0170,-0.0138] | EVSI_J | 5.61 | 0.351 | 3.02 | 87.5 |
| 0.24/0.06 K2 R5b4 | EVSI_J_kr | 0.1216 | -0.0006 [-0.0012,-0.0001] | -0.0009 [-0.0020,+0.0002] | EVSI_J | 1.93 | 0.196 | 1.89 | 94.6 |
| 0.24/0.06 K2 R5b4 | EVSI_J_dB | 0.1225 | +0.0003 [-0.0018,+0.0023] | +0.0000 [-0.0026,+0.0027] | EVSI_J | 3.26 | 0.204 | 1.91 | 133.9 |
| 0.24/0.06 K2 R5b4 | EVSI_J_d2 | 0.1211 | -0.0011 [-0.0029,+0.0006] | -0.0014 [-0.0024,-0.0003] | EVSI_J | 3.44 | 0.215 | 1.91 | 91.1 |
| 0.24/0.06 K2 R5b4 | EVSI_J_strict | 0.1117 | -0.0106 [-0.0113,-0.0099] | -0.0108 [-0.0120,-0.0096] | EVSI_J | 1.96 | 0.123 | 1.46 | 68.2 |
| 0.24/0.06 K4 R3 | EVSI_J_kr | 0.1677 | -0.0019 [-0.0045,+0.0006] | -0.0001 [-0.0023,+0.0021] | EVSI_J | 0.22 | 0.024 | 3.97 | 87.6 |
| 0.24/0.06 K4 R3 | EVSI_J_dB | 0.1678 | -0.0018 [-0.0028,-0.0008] | +0.0000 [+0.0000,+0.0000] | EVSI_J | 0.58 | 0.036 | 3.96 | 99.1 |
| 0.24/0.06 K4 R3 | EVSI_J_d2 | 0.1690 | -0.0007 [-0.0018,+0.0004] | +0.0012 [-0.0004,+0.0028] | EVSI_J | 0.61 | 0.038 | 3.96 | 104.1 |
| 0.24/0.06 K4 R3 | EVSI_J_strict | 0.1601 | -0.0096 [-0.0112,-0.0081] | -0.0078 [-0.0091,-0.0064] | EVSI_J | 0.45 | 0.028 | 3.57 | 87.1 |

#### kappa_p sweep in one table, ROLL_J, dJ vs C0c

| point | 1/32 | 1/16 (main) | 1/8 | 1/4 (main) | 1/2 |
|---|---|---|---|---|---|
| 0.12/0.03 K4 R5b4 | +0.0119 [+0.0106,+0.0132] | +0.0099 [+0.0089,+0.0109] | +0.0052 [+0.0033,+0.0071] | +0.0026 [+0.0007,+0.0046] | +0.0011 [-0.0009,+0.0031] |
| 0.24/0.06 K4 R5b4 | +0.0045 [+0.0023,+0.0067] | +0.0046 [+0.0039,+0.0054] | +0.0022 [+0.0001,+0.0043] | +0.0007 [-0.0003,+0.0017] | +0.0008 [-0.0012,+0.0028] |
| 0.24/0.06 K2 R5b4 | +0.0019 [+0.0007,+0.0031] | +0.0015 [+0.0008,+0.0021] | +0.0016 [+0.0011,+0.0022] | +0.0009 [+0.0001,+0.0016] | +0.0003 [-0.0016,+0.0023] |
| 0.24/0.06 K4 R3 | +0.0003 [-0.0014,+0.0021] | -0.0002 [-0.0013,+0.0008] | -0.0001 [-0.0022,+0.0021] | +0.0001 [-0.0015,+0.0016] | -0.0005 [-0.0016,+0.0006] |

Probes per agent for the same sweep (mean over blocks):

| point | 1/32 | 1/16 (main) | 1/8 | 1/4 (main) | 1/2 |
|---|---|---|---|---|---|
| 0.12/0.03 K4 R5b4 | 5.31 | 4.39 | 2.86 | 1.43 | 0.50 |
| 0.24/0.06 K4 R5b4 | 6.06 | 4.99 | 3.20 | 1.51 | 0.52 |
| 0.24/0.06 K2 R5b4 | 2.96 | 2.64 | 2.05 | 1.20 | 0.46 |
| 0.24/0.06 K4 R3 | 0.76 | 0.73 | 0.67 | 0.53 | 0.28 |

### 8.5 Items from the prereg section 8 that apply here

- Control (R3, i.i.d., link information worth exactly 0): the variant arms at the R3 point, dJ vs C0c: EVSI_J_d2 -0.0007 [-0.0018,+0.0004]; EVSI_J_dB -0.0018 [-0.0028,-0.0008]; EVSI_J_kr -0.0019 [-0.0045,+0.0006]; EVSI_J_strict -0.0096 [-0.0112,-0.0081]; ROLL_J_credit +0.0001 [-0.0003,+0.0005]; ROLL_J_d2 -0.0003 [-0.0020,+0.0014]; ROLL_J_dB -0.0002 [-0.0013,+0.0008]; ROLL_J_k2 -0.0005 [-0.0016,+0.0006]; ROLL_J_k32 +0.0003 [-0.0014,+0.0021]; ROLL_J_k8 -0.0001 [-0.0022,+0.0021]; ROLL_J_kr -0.0008 [-0.0016,-0.0000]; ROLL_J_strict -0.0009 [-0.0019,+0.0001]. There is no preregistered L-arm control for variants (item 2 concerns L arms; the variants use kind J, which contains receiver knowledge, so a small positive R3 value is not by itself a flag). Which arms have CI > 0 at R3: none; CI < 0: EVSI_J_dB, EVSI_J_strict, ROLL_J_kr.
- Decision-time cost: see the `dec_ms` column. As in 4.4 it was measured on a fully loaded machine; only ratios are informative. Mean over the 4 points: C0c 10.1, ROLL_J 20.1, EVSI_J 68.9 ms (main stage); variants: EVSI_J_d2 88.4, EVSI_J_dB 116.6, EVSI_J_kr 87.3, EVSI_J_strict 80.3, ROLL_J_credit 21.1, ROLL_J_d2 22.6, ROLL_J_dB 21.6, ROLL_J_k2 21.1, ROLL_J_k32 22.0, ROLL_J_k8 21.3, ROLL_J_kr 21.2, ROLL_J_strict 22.1.
- Responder budget paid per agent and episode (`paid_r`, mean over the 4 points): ROLL_J_kr 0.1312, EVSI_J_kr 0.0811; in the other variants kappa_r = 0.
- Probe outcome counts per agent (G / B / N, mean over the 4 points): ROLL_J 4.16 / 0.00 / 5.41; ROLL_J_dB 4.94 / 1.31 / 5.03; EVSI_J 4.65 / 0.00 / 6.43; EVSI_J_dB 4.66 / 1.43 / 5.06. (ROLL_J and EVSI_J are the main-stage rows at the same 4 points.)

### 8.6 Exact-DP mini check, K = 2 cells (PARTIAL)

- Grid for K = 2 in the driver: 300 cells (2 regimes x 3 h x 50 kind / kappa_p / d_B / budget cells; kappa_p = 0 only under `strict`). `plan_mini.jsonl` (last modified 27/12 02:39:30) has 185 lines, 185 unique keys: **184 of 300 K = 2 cells done** and 1 K = 3 cell (K = 3 not run in this stage: 299 cells missing).
- Missing K = 2 cells: 116. Of these, 5 are listed as `DEFERRED` in `logs/mini.log` (reasons: 2 x "needs more than PREF6_MINI_MAXGB", 3 x "process killed (memory)"); the other 111 have not been attempted or reported yet (the chain was restarted several times: status log lines: 2026-12-21 19:14:38 mini start; 2026-12-26 18:42:52 mini start; 2026-12-27 02:18:30 mini capped start; 2026-12-27 15:38:19 mini capped start). The log also has tracebacks from killed worker processes (`Process ForkProcess-...`).
- Status at the time of writing: the stage is NOT finished. No `flags/mini.done`; `analyse` was not run on mini. Last status line is "2026-12-27 15:38:19 mini capped start", i.e. a capped run (`PREF6_MINI_MAXGB`, `PREF6_MINI_MAXMIN`) had just started. The counts above can change.
- K = 2 cells done by (regime, h), out of 50 each: GE h=0.05: 50, GE h=0.1: 38, GE h=0.2: 24, IID h=0.05: 24, IID h=0.1: 24, IID h=0.2: 24. By regime: GE 112/150, IID 72/150; no IID cell under `dither` for kinds L and J is done yet.
- Done / expected by (regime, kind, budget): GE J credit: 12/18; GE J dither: 8/18; GE J strict: 14/24; GE K credit: 9/9; GE K dither: 9/9; GE K strict: 12/12; GE L credit: 15/18; GE L dither: 14/18; GE L strict: 19/24; IID J credit: 9/18; IID J dither: 0/18; IID J strict: 12/24; IID K credit: 9/9; IID K dither: 9/9; IID K strict: 12/12; IID L credit: 9/18; IID L dither: 0/18; IID L strict: 12/24.

Values are exact (no sampling error). OPT_noprobe = exact optimum without probes (of the same model and budget rule), OPT_probe = exact optimum with probes, evsi = value of the myopic EVSI rule, OPT_KL = optimum with free knowledge of link and receiver state (an upper reference for the information value, not an achievable value). Table: mean over the cells done in each group of (OPT_probe - OPT_noprobe) and (evsi - OPT_noprobe), and the largest value of each. Groups are not balanced (different cells missing), so means across groups are not comparable with each other.

| regime | kind | budget | kappa_p | cells done | mean OPT_probe - OPT_noprobe | max | mean evsi - OPT_noprobe | max | mean OPT_KL - OPT_noprobe |
|---|---|---|---|---|---|---|---|---|---|
| GE | L | strict | 0 | 4 | +0.0996 | +0.1555 | +0.0802 | +0.1386 | +0.6041 |
| GE | L | strict | 0.0625 | 5 | +0.0000 | +0.0000 | -0.1287 | +0.0000 | +0.6122 |
| GE | L | strict | 0.25 | 5 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.6122 |
| GE | L | strict | 0.5 | 5 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.6122 |
| GE | L | credit | 0.0625 | 5 | +0.1083 | +0.1555 | +0.0241 | +0.0642 | +0.6122 |
| GE | L | credit | 0.25 | 5 | +0.0719 | +0.1076 | +0.0000 | +0.0000 | +0.6122 |
| GE | L | credit | 0.5 | 5 | +0.0214 | +0.0335 | +0.0000 | +0.0000 | +0.6122 |
| GE | L | dither | 0.0625 | 4 | +0.0855 | +0.1353 | +0.0134 | +0.0252 | +0.6041 |
| GE | L | dither | 0.25 | 5 | +0.0351 | +0.0539 | +0.0000 | +0.0000 | +0.6122 |
| GE | L | dither | 0.5 | 5 | +0.0107 | +0.0167 | +0.0000 | +0.0000 | +0.6122 |
| GE | K | strict | 0 | 3 | +0.0226 | +0.0262 | +0.0222 | +0.0261 | +0.6176 |
| GE | K | strict | 0.0625 | 3 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.6176 |
| GE | K | strict | 0.25 | 3 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.6176 |
| GE | K | strict | 0.5 | 3 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.6176 |
| GE | K | credit | 0.0625 | 3 | +0.0226 | +0.0262 | +0.0078 | +0.0123 | +0.6176 |
| GE | K | credit | 0.25 | 3 | +0.0221 | +0.0255 | +0.0000 | +0.0000 | +0.6176 |
| GE | K | credit | 0.5 | 3 | +0.0152 | +0.0176 | +0.0000 | +0.0000 | +0.6176 |
| GE | K | dither | 0.0625 | 3 | +0.0221 | +0.0255 | +0.0078 | +0.0123 | +0.6176 |
| GE | K | dither | 0.25 | 3 | +0.0144 | +0.0164 | +0.0000 | +0.0000 | +0.6176 |
| GE | K | dither | 0.5 | 3 | +0.0076 | +0.0088 | +0.0000 | +0.0000 | +0.6176 |
| GE | J | strict | 0 | 2 | +0.0870 | +0.1003 | +0.0508 | +0.0549 | +0.4688 |
| GE | J | strict | 0.0625 | 4 | +0.0000 | +0.0000 | -0.1609 | +0.0000 | +0.5804 |
| GE | J | strict | 0.25 | 4 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.5804 |
| GE | J | strict | 0.5 | 4 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.5804 |
| GE | J | credit | 0.0625 | 4 | +0.1185 | +0.1528 | +0.0695 | +0.0863 | +0.5804 |
| GE | J | credit | 0.25 | 4 | +0.0854 | +0.1036 | +0.0041 | +0.0086 | +0.5804 |
| GE | J | credit | 0.5 | 4 | +0.0391 | +0.0426 | +0.0000 | +0.0000 | +0.5804 |
| GE | J | dither | 0.0625 | 2 | +0.0793 | +0.0899 | +0.0616 | +0.0635 | +0.4688 |
| GE | J | dither | 0.25 | 3 | +0.0442 | +0.0512 | +0.0040 | +0.0063 | +0.5590 |
| GE | J | dither | 0.5 | 3 | +0.0190 | +0.0202 | +0.0000 | +0.0000 | +0.5590 |
| IID | L | strict | 0 | 3 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.1169 |
| IID | L | strict | 0.0625 | 3 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.1169 |
| IID | L | strict | 0.25 | 3 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.1169 |
| IID | L | strict | 0.5 | 3 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.1169 |
| IID | L | credit | 0.0625 | 3 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.1169 |
| IID | L | credit | 0.25 | 3 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.1169 |
| IID | L | credit | 0.5 | 3 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.1169 |
| IID | K | strict | 0 | 3 | +0.0448 | +0.0560 | +0.0443 | +0.0554 | +0.1169 |
| IID | K | strict | 0.0625 | 3 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.1169 |
| IID | K | strict | 0.25 | 3 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.1169 |
| IID | K | strict | 0.5 | 3 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.1169 |
| IID | K | credit | 0.0625 | 3 | +0.0448 | +0.0560 | +0.0348 | +0.0554 | +0.1169 |
| IID | K | credit | 0.25 | 3 | +0.0443 | +0.0554 | +0.0000 | +0.0000 | +0.1169 |
| IID | K | credit | 0.5 | 3 | +0.0329 | +0.0415 | +0.0000 | +0.0000 | +0.1169 |
| IID | K | dither | 0.0625 | 3 | +0.0441 | +0.0552 | +0.0344 | +0.0546 | +0.1169 |
| IID | K | dither | 0.25 | 3 | +0.0298 | +0.0374 | +0.0000 | +0.0000 | +0.1169 |
| IID | K | dither | 0.5 | 3 | +0.0164 | +0.0207 | +0.0000 | +0.0000 | +0.1169 |
| IID | J | strict | 0 | 3 | +0.0448 | +0.0560 | +0.0443 | +0.0554 | +0.1169 |
| IID | J | strict | 0.0625 | 3 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.1169 |
| IID | J | strict | 0.25 | 3 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.1169 |
| IID | J | strict | 0.5 | 3 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.1169 |
| IID | J | credit | 0.0625 | 3 | +0.0448 | +0.0560 | +0.0348 | +0.0554 | +0.1169 |
| IID | J | credit | 0.25 | 3 | +0.0443 | +0.0554 | +0.0000 | +0.0000 | +0.1169 |
| IID | J | credit | 0.5 | 3 | +0.0329 | +0.0415 | +0.0000 | +0.0000 | +0.1169 |

- Sanity relations over the 184 done cells: OPT_noprobe <= OPT_probe violated in 0, evsi <= OPT_probe violated in 0 (tolerance 1e-6).
- IID with L probes (link information worth exactly 0): OPT_probe = OPT_noprobe in 21 of 21 done cells (max |diff| 0.00e+00).
- `strict`, kappa_p > 0: OPT_probe - OPT_noprobe > 1e-9 in 0 of 63 done cells (by regime and kind: GE J: 0/12; GE K: 0/9; GE L: 0/15; IID J: 0/9; IID K: 0/9; IID L: 0/9).

Detail, GE, h = 0.1, K = 2 (cells done only; `-` = not done):

| kind | dB | budget | kappa_p | OPT_noprobe | OPT_probe | evsi | OPT_KL |
|---|---|---|---|---|---|---|---|
| L | 0 | strict | 0 | 13.3846 | 13.5146 | 13.5039 | 14.1240 |
| L | 0 | strict | 0.0625 | 13.3846 | 13.3846 | 13.3846 | 14.1240 |
| L | 0 | strict | 0.25 | 13.3846 | 13.3846 | 13.3846 | 14.1240 |
| L | 0 | strict | 0.5 | 13.3846 | 13.3846 | 13.3846 | 14.1240 |
| L | 0 | credit | 0.0625 | 13.3846 | 13.5146 | 13.4075 | 14.1240 |
| L | 0 | credit | 0.25 | 13.3846 | 13.4737 | 13.3846 | 14.1240 |
| L | 0 | credit | 0.5 | 13.3846 | 13.4026 | 13.3846 | 14.1240 |
| L | 0 | dither | 0.0625 | 13.3846 | 13.4954 | 13.4064 | 14.1240 |
| L | 0 | dither | 0.25 | 13.3846 | 13.4246 | 13.3846 | 14.1240 |
| L | 0 | dither | 0.5 | 13.3846 | 13.3936 | 13.3846 | 14.1240 |
| L | 0.5 | strict | 0 | 13.3846 | 13.5401 | 13.5232 | 14.1240 |
| L | 0.5 | strict | 0.0625 | 13.3846 | 13.3846 | 13.3846 | 14.1240 |
| L | 0.5 | strict | 0.25 | 13.3846 | 13.3846 | 13.3846 | 14.1240 |
| L | 0.5 | strict | 0.5 | 13.3846 | 13.3846 | 13.3846 | 14.1240 |
| L | 0.5 | credit | 0.0625 | 13.3846 | 13.5401 | 13.4111 | 14.1240 |
| L | 0.5 | credit | 0.25 | 13.3846 | 13.4922 | 13.3846 | 14.1240 |
| L | 0.5 | credit | 0.5 | 13.3846 | 13.4181 | 13.3846 | 14.1240 |
| L | 0.5 | dither | 0.0625 | 13.3846 | 13.5198 | 13.4098 | 14.1240 |
| L | 0.5 | dither | 0.25 | 13.3846 | 13.4385 | 13.3846 | 14.1240 |
| L | 0.5 | dither | 0.5 | 13.3846 | 13.4013 | 13.3846 | 14.1240 |
| K | 0 | strict | 0 | 13.3846 | 13.4089 | 13.4080 | 14.1240 |
| K | 0 | strict | 0.0625 | 13.3846 | 13.3846 | 13.3846 | 14.1240 |
| K | 0 | strict | 0.25 | 13.3846 | 13.3846 | 13.3846 | 14.1240 |
| K | 0 | strict | 0.5 | 13.3846 | 13.3846 | 13.3846 | 14.1240 |
| K | 0 | credit | 0.0625 | 13.3846 | 13.4089 | 13.3934 | 14.1240 |
| K | 0 | credit | 0.25 | 13.3846 | 13.4085 | 13.3846 | 14.1240 |
| K | 0 | credit | 0.5 | 13.3846 | 13.4022 | 13.3846 | 14.1240 |
| K | 0 | dither | 0.0625 | 13.3846 | 13.4085 | 13.3934 | 14.1240 |
| K | 0 | dither | 0.25 | 13.3846 | 13.4006 | 13.3846 | 14.1240 |
| K | 0 | dither | 0.5 | 13.3846 | 13.3934 | 13.3846 | 14.1240 |
| J | 0 | strict | 0.0625 | 13.3846 | 13.3846 | 13.3846 | 14.1240 |
| J | 0 | strict | 0.25 | 13.3846 | 13.3846 | 13.3846 | 14.1240 |
| J | 0 | strict | 0.5 | 13.3846 | 13.3846 | 13.3846 | 14.1240 |
| J | 0 | credit | 0.0625 | 13.3846 | 13.5320 | 13.4490 | 14.1240 |
| J | 0 | credit | 0.25 | 13.3846 | 13.4865 | 13.3853 | 14.1240 |
| J | 0 | credit | 0.5 | 13.3846 | 13.4224 | 13.3846 | 14.1240 |
| J | 0 | dither | 0.25 | 13.3846 | 13.4358 | 13.3851 | 14.1240 |
| J | 0 | dither | 0.5 | 13.3846 | 13.4035 | 13.3846 | 14.1240 |

The mini DP is a one-sender, one-receiver, two-fact model with an i.i.d. reverse link (prereg section 4); its numbers say what an exact planner could gain from probes in that reduced model, not what the simulated reference process (PRef) gives. K = 3 cells (3 to 3.6 GB each, over 1 h each) are not run here.

### 8.7 Not checked / limitations

- Only 4 points x 5 blocks per arm; per-point CIs have df = 4 and sign counts over 4 points are not a test. No multiplicity correction over 12 arms x 4 points x 2 reference types.
- The variants share the main-stage tuning (none for ROLL / EVSI) and the main-stage defaults for everything not varied; each variant is one setting changed at a time, interactions (for example kappa_r with delay 2) were not run.
- A single-point variant result is not a statement about the 12 R5b4 main points; the 4 points were chosen in the prereg (not by outcome).
- `dec_ms` is from a loaded machine; sends differ across arms, so return differences mix probe information and fewer sends (as in section 5).
- Exact-DP check: partial (above); no K = 3 cell; deferred cells were not diagnosed; mini results concern the reduced model only.
- Everything here is the simulated reference process (PRef, synthetic Gilbert-Elliott channels); no UAV3D or detector data are involved.
