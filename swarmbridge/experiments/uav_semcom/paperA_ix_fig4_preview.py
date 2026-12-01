"""PREVIEW of a candidate Figure 4 for Paper A (not part of the frozen artifacts; not in the manuscript).
POST-HOC and descriptive: computed from the stored per-episode rows of the registered X1 ablation block
(runs/uav_semcom/paperA_ix/eval/x1_abl.json, seeds 30100-30199). No simulation, no training, no new data.

  (a) delivery outcomes per arm (H*, nominal, band only, guarded, calibrated): shares of the 52K images per episode
      that are compliant, delivered below the quality floor, late, dropped or never captured (mean over 100 seeds);
  (b) paired return decomposition guarded - nominal MPC (fd_posthoc.decompose):
      return = SCE (quality + deadline terms of delivered images) - below-floor (-1 each) - drops (-1 each)
               - uncaptured (-1 each) - energy (0.02 / kJ) - mission time (residual; checked against 0.3 K T)
      bars: mean difference, paired 95% t CI over the 100 seeds.

Outputs: paper/paperA/figs/fig_ix_delivery_preview.{pdf,png}; runs/uav_semcom/paperA_ix/paper/ix_fig4_preview.json
Usage: python paperA_ix_fig4_preview.py"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import paperA_ix_figures as F  # noqa: E402  (rcParams, paths)
from fd_next_summary import ci  # noqa: E402
from fd_posthoc import decompose  # noqa: E402

K = 5
EVAL = F.IX / "eval" / "x1_abl.json"
ARMS = [("", "Heuristic $H$*"), ("+mpcnc", "Nominal MPC"), ("+mpcngb", "Band-only MPC"), ("+mpcng", "Guarded MPC"),
        ("+mpc", "Calibrated MPC")]
OUTCOMES = [("ok", "Compliant", "#2a9d8f"), ("qv", "Below quality floor", "#e9b44c"), ("late", "Late", "#8e7cc3"),
            ("drop", "Dropped", "#c8553d"), ("unc", "Not captured", "#9a9a9a")]
COMP = [("sce", "Quality,\ndeadline"), ("viol", "Below\nfloor"), ("drop", "Drops"), ("energy", "Energy"),
        ("time", "Mission\ntime"), ("ret", "Return")]


def rows():
    o = json.loads(EVAL.read_text())
    out = {}
    for r in o["results"]:
        arm = r["combo"].split("|h=")[1]
        out[arm[arm.index("+"):] if "+" in arm else ""] = r["rows"]
    seeds = {tuple(r["seeds"]) for r in o["results"]}
    assert len(seeds) == 1, "arms not paired on identical seeds"
    return out


def main():
    R = rows()
    N = {"source": str(EVAL.relative_to(F.REPO)), "status": "post-hoc, descriptive", "outcomes": {}, "decomp": {}}
    for a, _ in ARMS:
        rs = R[a]
        m = {k: float(np.mean([r[f] for r in rs])) for k, f in
             (("ok", "ok_rate"), ("qv", "q_viol_rate"), ("late", "late_rate"), ("drop", "drop_rate"))}
        m["unc"] = float(np.mean([1 - r["captured"] for r in rs]))
        N["outcomes"][a or "H"] = m
    D = {a: [decompose(r, K) for r in R[a]] for a in ("+mpcnc", "+mpcng")}
    for d in D["+mpcnc"] + D["+mpcng"]:                            # return identity, as fd_posthoc verify
        assert abs(d["time"] - d["time_model"]) <= 0.5 + 0.01 * abs(d["time_model"]), "return identity off"
    for k, _ in COMP:
        N["decomp"][k] = ci([b[k] - a[k] for a, b in zip(D["+mpcnc"], D["+mpcng"])])
    N["decomp"]["uncapt"] = ci([b["uncapt"] - a["uncapt"] for a, b in zip(D["+mpcnc"], D["+mpcng"])])

    fig, axes = plt.subplots(2, 1, figsize=(3.45, 3.25), gridspec_kw=dict(hspace=0.62, height_ratios=[1.0, 1.05]))
    # (a) delivery outcomes
    ax = axes[0]
    for i, (a, lab) in enumerate(ARMS):
        left = 0.0
        for k, _, col in OUTCOMES:
            v = 100 * N["outcomes"][a or "H"][k]
            if v <= 0:
                continue
            ax.barh(i, v, left=left, height=0.66, color=col, edgecolor="white", linewidth=0.6)
            if v >= 8:
                ax.text(left + v / 2, i, f"{v:.1f}", ha="center", va="center", fontsize=6.6,
                        color="white" if k in ("ok", "drop") else F.INK)
            left += v
    ax.set_yticks(range(len(ARMS)))
    ax.set_yticklabels([lab for _, lab in ARMS], fontsize=7.2)
    ax.set_ylim(len(ARMS) - 0.5, -0.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of images (%)", fontsize=7.4, labelpad=1.5)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=7)
    ax.grid(axis="y", visible=False)
    used = [o for o in OUTCOMES if any(N["outcomes"][a or "H"][o[0]] > 0 for a, _ in ARMS)]
    hs = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in used]
    ax.legend(hs, [l for _, l, _ in used], loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=len(used),
              fontsize=6.6, handlelength=1.0, handletextpad=0.35, columnspacing=0.9, borderpad=0.1)
    ax.text(-0.36, 1.13, "(a)", transform=ax.transAxes, fontsize=7.6, fontweight="bold", va="bottom")
    # (b) return decomposition guarded - nominal
    ax = axes[1]
    xs = np.arange(len(COMP))
    for x, (k, _) in zip(xs, COMP):
        m, lo, hi = N["decomp"][k]
        ax.bar(x, m, 0.62, color="#4d4d4d" if k == "ret" else "#0072bd", zorder=2)
        ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor="black", elinewidth=0.8, capsize=2, zorder=3)
        ax.text(x, (hi if m >= 0 else lo) + (0.8 if m >= 0 else -0.8), f"{m:+.1f}".replace("-", "−"), ha="center",
                va="bottom" if m >= 0 else "top", fontsize=6.6)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(xs)
    ax.set_xticklabels([l for _, l in COMP], fontsize=6.8, linespacing=1.0)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.tick_params(axis="y", labelsize=7)
    ax.grid(axis="x", visible=False)
    lo_all = min(N["decomp"][k][1] for k, _ in COMP)
    hi_all = max(N["decomp"][k][2] for k, _ in COMP)
    ax.set_ylim(min(lo_all - 6, -2), hi_all + 6)
    ax.set_ylabel("$\\Delta$ return,\nguarded $-$ nominal", fontsize=7.2, linespacing=1.0)
    ax.text(-0.36, 1.02, "(b)", transform=ax.transAxes, fontsize=7.6, fontweight="bold", va="bottom")
    fig.savefig(F.PAPER / "figs" / "fig_ix_delivery_preview.pdf", bbox_inches="tight", pad_inches=0.01)
    fig.savefig(F.PAPER / "figs" / "fig_ix_delivery_preview.png", bbox_inches="tight", dpi=250)
    plt.close(fig)
    (F.OUTD / "ix_fig4_preview.json").write_text(json.dumps(N, indent=1))
    for k, v in N["outcomes"].items():
        print(k, {kk: round(100 * vv, 2) for kk, vv in v.items()})
    for k, v in N["decomp"].items():
        print(k, [round(x, 2) for x in v])


if __name__ == "__main__":
    main()
