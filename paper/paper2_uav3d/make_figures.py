"""Figure 'label' of the UAV3D paper: (a) weights of an added true / false positive, (b, c) label value against the measured AP gain.
Inputs: ref_dec.npz (reference curve of the 93 training scenes, outside git) and runs/swarmwm/prm/objective/linear.json (35 OOF scenes).
usage: python -I make_figures.py [ref_dec.npz]"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REF = sys.argv[1] if len(sys.argv) > 1 else "/home/uservutl/work/swarmwm/prm/objective/ref_dec.npz"
BLUE, ORANGE, INK, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"
S0 = -4.719170093536377
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"], "font.size": 8, "axes.linewidth": .6,
                     "mathtext.fontset": "stix", "pdf.fonttype": 42, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "xtick.major.width": .6, "ytick.major.width": .6, "axes.labelcolor": INK})
z, L = np.load(REF), json.load(open(HERE.parents[1] / "runs/swarmwm/prm/objective/linear.json"))
fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.05), gridspec_kw=dict(width_ratios=[1.15, 1, 1], wspace=.36))
o = np.argsort(z["s"]); s, h1, h0 = z["s"][o], z["h1"][o], z["h0"][o]
m = (s > -9) & (s < 4)
ax[0].plot(s[m], h1[m], color=BLUE, lw=1.4); ax[0].plot(s[m], -h0[m], color=ORANGE, lw=1.4)
ax[0].plot([S0, 4], [1, 1], color=MUTED, lw=.9, ls=(0, (4, 2))); ax[0].plot([S0, S0], [0, 1], color=MUTED, lw=.9, ls=(0, (4, 2))); ax[0].plot([-9, S0], [0, 0], color=MUTED, lw=.9, ls=(0, (4, 2)))
ax[0].text(-2.2, 1.03, "count label, both", color=MUTED, ha="center", va="bottom")
ax[0].text(-8.7, .66, "true positive, $h_1$", color=INK); ax[0].text(-8.7, .05, "false positive, $-h_0$", color=INK)
ax[0].set(xlim=(-9, 4), ylim=(-.03, 1.16), xlabel="Score of the estimate, $s$", ylabel="Weight (true positives)")
A = L["arms"]; y = np.array([a["dAP"] for a in A]) * 1e3
for k, (x, lab, r) in enumerate([(np.array([a["dTP"] - a["dFP"] for a in A]), "Count utility per decision", L["corr_dU"]),
                                 (np.array([a["dAP_linear"] for a in A]) * 1e3, "First-order AP change ($10^{-3}$)", L["corr_linear"])], 1):
    assert abs(np.corrcoef(x, y)[0, 1] - r) < 1e-6, (np.corrcoef(x, y)[0, 1], r)
    ax[k].scatter(x, y, s=13, color=BLUE, edgecolor="white", linewidth=.5, zorder=3)
    ax[k].text(.04, .95, f"$r={r:.2f}$", transform=ax[k].transAxes, va="top", color=INK)
    ax[k].set(xlabel=lab, ylabel="Measured AP gain ($10^{-3}$)")
lim = (min(y.min(), ax[2].get_xlim()[0]) - .1, max(y.max(), ax[2].get_xlim()[1]) + .1)
ax[2].plot(lim, lim, color=MUTED, lw=.7, ls=(0, (4, 2)), zorder=1); ax[2].set(xlim=lim); ax[1].set(ylim=ax[2].get_ylim())
for a, t in zip(ax, "abc"):
    a.spines[["top", "right"]].set_visible(False); a.grid(color="#e4e3df", lw=.4, zorder=0); a.set_axisbelow(True)
    a.set_title(f"({t})", fontsize=8, loc="left", color=INK, pad=3)
(HERE / "figs").mkdir(exist_ok=True)
fig.savefig(HERE / "figs/fig_label.pdf", bbox_inches="tight", pad_inches=.02)
if len(sys.argv) > 2:
    fig.savefig(sys.argv[2], dpi=170, bbox_inches="tight", pad_inches=.02)
print("price of a false positive (-h0/h1) at 0, -2:", [round(float(-np.interp(v, s, h0) / np.interp(v, s, h1)), 3) for v in (0, -2)])
