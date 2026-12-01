# Supplementary data

Supplementary data for "Predictive mode selection under wireless rate uncertainty for multi-UAV semantic image
offloading" (ICT Express submission).

All files are numerical results, analysis outputs, protocols or integrity summaries. The archive contains no dataset
images, reconstructed images, per-image profiles, delivery logs or model weights. Code, stored per-episode results and
the selected checkpoints are in the public repository `https://github.com/vutl/uav-selective-mpc`; they are not
duplicated here.

## Contents

| Path | Content |
|---|---|
| `PROTOCOL.md` | Summary of both evaluation protocols: pools, seeds, blocks, Holm families, verdict rules, recall definition, hash lock |
| `independent_evaluation/contrasts_all.csv` | Every contrast of the 8 independent blocks: return difference with 95% CI, p, Holm-adjusted p and decision. Recall differences (seed and sequence-cluster CIs, levels) under three class mappings |
| `independent_evaluation/levels_all.csv` | Per-controller absolute performance per block: return, delivery outcomes, PSNR, energy, goodput, controller time, MPC decision diagnostics |
| `independent_evaluation/mode_utilisation.csv` | For all 14 modes, per block / controller / checkpoint: selections, share, compliant, below floor, late or dropped |
| `independent_evaluation/train_action_hist.csv` | Executed actions of the 9 UAVDT training runs. Off-policy runs are split into random warm-up and policy phases |
| `independent_evaluation/paper_numbers.json` | Exact values plotted in Figs. 2–3 and Table 1 of the article |
| `independent_evaluation/fig4_numbers.json` | Exact values of Fig. 4 of the article (post-hoc) |
| `independent_evaluation/analysis/` | Registered analysis output per block (JSON) and its text summary |
| `independent_evaluation/training_records/` | Training records of the 9 UAVDT runs: hyperparameters, validation curves, action histograms, selected step |
| `independent_evaluation/fitting/` | H* tuning on UAVDT training seeds, checkpoint selection, CPU encoding-time estimates |
| `independent_evaluation/L2_lock.json` | Hash lock written before any test image was processed |
| `earlier_visdrone_evaluation/paper_numbers.json` | Numbers of the earlier VisDrone evaluation (contrasts, levels, decompositions, weight re-scoring) |
| `earlier_visdrone_evaluation/summaries/` | Registered summaries: reference, ablation, network settings, learned incumbents |
| `earlier_visdrone_evaluation/posthoc/` | Post-hoc return decompositions and learned-vs-heuristic comparisons |
| `earlier_visdrone_evaluation/mode_utilisation.csv`, `mode_profiles.csv` | 14-mode selection statistics and per-mode profile summaries |
| `earlier_visdrone_evaluation/training_records/` | Training records of the 9 VisDrone runs (validation curves, selected step) |
| `supplementary_figures/supp_numbers.json` | Numerical sources of Figs. S1–S3 and Tables S2, S7–S13 of the Supplementary Material |
| `dataset_integrity/` | Pool manifests (file names and hashes, no images) and the duplicate and overlap audit summaries |

## Reproduction

1. Clone `https://github.com/vutl/uav-selective-mpc` and install `requirements.txt` (Python 3.12).
2. From `swarmbridge/experiments/uav_semcom/`, regenerate the outputs from the stored results without simulation:
   - `python paperA_ix_figures.py`: Figs. 2–3, Table 1 and the CSV files above;
   - `python paperA_ix_fig4.py`: Fig. 4;
   - `python paperA_supp.py`: the Supplementary Material figures and tables;
   - `python fd_posthoc.py verify`: integrity check of the earlier VisDrone evaluation.
3. Re-running the experiments requires the datasets from their official sources (VisDrone2019-DET, UAVDT), the
   detector checkpoint and a GPU for codec and detector profiling. Controller decisions use a wall-clock budget, so
   re-runs of MPC arms are not bit-identical.

## Machine-specific paths

Some stored files contain absolute paths of the original machine:
- the training records;
- `fitting/checkpoint_selection.json`;
- `L2_lock.json`.

They are left unchanged because the lock file hashes them. To reproduce, replace the prefix `/home/uservutl/work/`
with the `checkpoints/` directory of the code repository. For example:
- `/home/uservutl/work/paperA_ix/rl/ppoix_s0/ckpt_2000000.zip` → `checkpoints/paperA_ix/rl/ppoix_s0/ckpt_2000000.zip`;
- `/home/uservutl/work/fd_phase3/...` → `checkpoints/fd_phase3/...`.

The sha256 values in `L2_lock.json` and `checkpoints/SHA256SUMS` identify the files independently of their location.

## Conventions

- Return differences: paired 95% *t* CIs over 100 environment seeds.
- Holm decisions: within pre-registered families.
- Recall: system-level vehicle recall in percentage points.
- Arm names in the files:

  | Suffix | Controller |
  |---|---|
  | (none) | incumbent |
  | `+mpcnc` | nominal MPC |
  | `+mpcngg` | gate only |
  | `+mpcngb` | band only |
  | `+mpcng` | guarded MPC |
  | `+mpcngh1`, `+mpcngh0` | look-ahead H=1, H=0 |
  | `+mpc` | calibrated MPC |
  | `+mpcrh`, `+mpcrhnb` | RobustMPC-style predictor with / without band |

- Learned incumbents: `ppoix`, `qrix`, `dsix` (UAVDT) and `ppofd`, `qrfd`, `dsfd` (VisDrone).
