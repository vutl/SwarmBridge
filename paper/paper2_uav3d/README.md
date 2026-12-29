# Paper 2: metric-aligned message selection on UAV3D (draft)

Target: IEEE Transactions on Vehicular Technology. Working title: "Metric-Aligned Counterfactual Utility Learning for Bandwidth-Constrained Multi-UAV Cooperative Perception". Status: development results only; the validation protocol is a draft (`reports/phases/2026-12-15_cisdm/validation-lock.md`).

| file | content |
|---|---|
| `main.tex` | text; red TODO marks a result or a reading that does not exist yet |
| `CLAIMS.md` | every number in the text with its source file, and claims we do not make |
| `make_tables.py` | writes `tables/*.tex` from the result JSON files |
| `make_figures.py` | writes `figs/fig_label.pdf` |
| `build.sh` | tables, then pdflatex and bibtex in WSL |

Numbers are never typed into the tables by hand. Per-image artifacts and images of the dataset are not stored here (UAV3D has no licence text; research use only).
