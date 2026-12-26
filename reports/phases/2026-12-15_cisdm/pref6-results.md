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
