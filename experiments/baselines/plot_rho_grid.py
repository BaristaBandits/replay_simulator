"""One figure, rows = rho (0, 0.3, 0.5, 0.7, 1), columns = days; each panel is the baselines comparison vs N."""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import run_baselines as RB

RHOS = [0.0, 0.3, 0.5, 0.7, 1.0]
frames = [pd.read_csv(HERE / "results" / "metrics_vs_twap.csv").assign(rho=0.0)]
frames += [pd.read_csv(HERE / "results_rho" / f"metrics_vs_twap_rho{r:g}.csv").assign(rho=r) for r in RHOS[1:]]
M = pd.concat(frames)
M = M[M.N != "all"].assign(N=lambda d: d.N.astype(int))
SEL = "mpc+joint_ridge"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.edgecolor": RB.INK2, "xtick.color": RB.INK2,
                     "ytick.color": RB.INK2, "axes.grid": True, "grid.color": RB.GRIDC, "grid.linewidth": .6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42})
fig, axs = plt.subplots(len(RHOS), 3, figsize=(15, 17), sharex=True, sharey=True)
ticks = [-100, -30, -10, -3, -1, 0, 1, 3, 10, 30, 100]
for i, rho in enumerate(RHOS):
    for j, day in enumerate(RB.DAYS):
        ax = axs[i, j]
        g = M[(M.rho == rho) & (M.day == day)]
        ax.axhline(0, color=RB.INK, lw=2, zorder=2)
        for b in RB.BASELINES:
            d = g[g.strategy == b].sort_values("N")
            ax.plot(d.N, d.extra_usd_mean, lw=1.5, ms=4, zorder=3, **RB.STYLE[b])
        d = g[g.strategy == "oracle"].sort_values("N")
        ax.plot(d.N, d.extra_usd_mean, color=RB.ORACLE_C, lw=2.2, ls="--", marker="*", ms=8, zorder=5)
        d = g[g.strategy == SEL].sort_values("N")
        ax.fill_between(d.N, d.extra_usd_ci95_low, d.extra_usd_ci95_high, color=RB.SEL_COLOR, alpha=.22, lw=0, zorder=4)
        ax.plot(d.N, d.extra_usd_mean, color=RB.SEL_COLOR, lw=3.2, marker="o", ms=5.5, mec="white", mew=1, zorder=6)
        ax.set_yscale("symlog", linthresh=1.0, linscale=0.8)
        ax.set_yticks(ticks); ax.set_yticklabels([f"{t:g}" for t in ticks]); ax.set_ylim(-80, 80)
        ax.set_xticks(RB.NS); ax.tick_params(axis="x", labelrotation=45)
        if i == 0:
            ax.set_title(RB.DAY_LABEL[day])
        if j == 0:
            ax.set_ylabel(f"rho = {rho:g}\nextra $ vs TWAP per order", fontsize=10)
        if i == len(RHOS) - 1:
            ax.set_xlabel("parent order size N (shares)")
h = [plt.Line2D([], [], color=RB.INK, lw=2, label="TWAP (zero line)")]
h += [plt.Line2D([], [], lw=1.5, ms=5, label=RB.NICE[b], **RB.STYLE[b]) for b in RB.BASELINES]
h += [plt.Line2D([], [], color=RB.ORACLE_C, lw=2.2, ls="--", marker="*", ms=9, label="Oracle schedule (rho=0-optimal; not optimal for rho>0)"),
      plt.Line2D([], [], color=RB.SEL_COLOR, lw=3.2, marker="o", ms=6, mec="white", label="MPC + joint ridge (selected; band: 95% block-bootstrap CI)")]
fig.legend(handles=h, loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, 0.0))
fig.suptitle("Classical baselines vs the selected joint-forecast strategy, relative to TWAP, for impact persistence rho = 0 ... 1\n"
             "(T = 10 s, dt = 1 s; symlog y-axis; exponential / U-shaped schedules are literature-inspired baselines)", fontsize=11, y=0.995)
fig.tight_layout(rect=(0, 0.045, 1, 0.975))
fig.savefig(HERE / "results_rho" / "baselines_comparison_all_rho.pdf", bbox_inches="tight")
fig.savefig(HERE / "results_rho" / "baselines_comparison_all_rho.png", dpi=170, bbox_inches="tight")
