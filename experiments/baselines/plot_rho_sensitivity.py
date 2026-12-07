"""One figure: extra proceeds vs TWAP (pooled over N) as a function of rho, per day. rho = 0 comes from the earlier run."""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import run_baselines as RB

rows = [pd.read_csv(HERE / "results" / "metrics_vs_twap.csv").assign(rho=0.0)]
for r in (0.3, 0.5, 0.7, 1.0):
    rows.append(pd.read_csv(HERE / "results_rho" / f"metrics_vs_twap_rho{r:g}.csv").assign(rho=r))
M = pd.concat(rows)
M = M[M.N == "all"]
M.to_csv(HERE / "results_rho" / "pooled_extra_usd_by_rho.csv", index=False)
fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.8), sharey=True)
for ax, day in zip(axs, RB.DAYS):
    ax.axhline(0, color=RB.INK, lw=2)
    for b in RB.BASELINES:
        d = M[(M.strategy == b) & (M.day == day)].sort_values("rho")
        ax.plot(d.rho, d.extra_usd_mean, lw=1.7, ms=5, **RB.STYLE[b])
    d = M[(M.strategy == "oracle") & (M.day == day)].sort_values("rho")
    ax.plot(d.rho, d.extra_usd_mean, color=RB.ORACLE_C, lw=2.4, ls="--", marker="*", ms=10)
    d = M[(M.strategy == "mpc+joint_ridge") & (M.day == day)].sort_values("rho")
    ax.fill_between(d.rho, d.extra_usd_ci95_low, d.extra_usd_ci95_high, color=RB.SEL_COLOR, alpha=.22, lw=0)
    ax.plot(d.rho, d.extra_usd_mean, color=RB.SEL_COLOR, lw=3.8, marker="o", ms=7, mec="white", mew=1.2, zorder=6)
    ax.set_yscale("symlog", linthresh=1.0, linscale=0.8)
    ax.set_yticks([-100, -30, -10, -3, -1, 0, 1, 3, 10, 30]); ax.set_yticklabels(["-100", "-30", "-10", "-3", "-1", "0", "1", "3", "10", "30"])
    ax.set_xticks([0, .3, .5, .7, 1]); ax.set_title(RB.DAY_LABEL[day]); ax.set_xlabel("impact persistence rho")
axs[0].set_ylabel("extra proceeds vs TWAP per order ($, symlog, pooled over N)")
h = [plt.Line2D([], [], color=RB.INK, lw=2, label="TWAP (zero line)")]
h += [plt.Line2D([], [], lw=1.7, ms=6, label=RB.NICE[b], **RB.STYLE[b]) for b in RB.BASELINES]
h += [plt.Line2D([], [], color=RB.ORACLE_C, lw=2.4, ls="--", marker="*", ms=10, label="Oracle schedule (rho=0-optimal; not optimal for rho>0)"),
      plt.Line2D([], [], color=RB.SEL_COLOR, lw=3.8, marker="o", ms=7, mec="white", label="MPC + joint ridge (impact-unaware; band: 95% CI)")]
fig.legend(handles=h, loc="lower center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, -0.04))
fig.suptitle("Sensitivity to impact persistence rho (T = 10 s, dt = 1 s, N = 800-1500 pooled)", fontsize=11)
fig.tight_layout(rect=(0, 0.1, 1, 0.95))
fig.savefig(HERE / "results_rho" / "rho_sensitivity.pdf", bbox_inches="tight")
fig.savefig(HERE / "results_rho" / "rho_sensitivity.png", dpi=200, bbox_inches="tight")
