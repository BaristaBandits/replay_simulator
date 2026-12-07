"""Main-paper execution figure (existing results only): 2x3, rows = ITCH test days, cols = rho 0, 0.5, 1."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper_results"))
import build_paper_results as B
import matplotlib.pyplot as plt, numpy as np, pandas as pd
DAYS = [("ITCH 2019-10-30", "2019-10-30"), ("ITCH 2020-01-30", "2020-01-30")]
RH = [0.0, 0.5, 1.0]
ORDER = ["oracle", "mpc+joint_ridge", "mpc+liquidity_ridge", "mpc+persistence", "depth_adaptive"]
LAB = {"oracle": "Oracle schedule (optimal only at $\\rho$=0; replayed at $\\rho$>0)", "mpc+joint_ridge": "MPC + Joint Ridge",
       "mpc+liquidity_ridge": "MPC + Liquidity Ridge ($\\rho$=0 only)", "mpc+persistence": "MPC + Persistence",
       "depth_adaptive": "Depth-adaptive TWAP"}
rows = []
for label, day in DAYS:
    for rho in RH:
        gb, gu = B.gains(B.load_traj(day, rho))
        for s in ORDER:
            if s not in gu: continue
            for N, g in gu[s].groupby(level="N"):
                x = g.droplevel("N").sort_index().to_numpy()
                lo, hi = B.ci(x)
                rows.append(dict(panel=label, day=day, rho=rho, strategy=s, N=N, gain_usd=x.mean(), ci_lo_usd=lo, ci_hi_usd=hi))
D = pd.DataFrame(rows); D.to_csv(ROOT / "paper_results/execution_main_data.csv", index=False)
lo_, hi_ = D.ci_lo_usd.min(), D.ci_hi_usd.max()
ylim = (-np.ceil(abs(lo_)) - 1, 10 ** np.ceil(np.log10(hi_)) if False else np.ceil(hi_ / 10) * 10 + 10)
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8.5, "axes.titlesize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "legend.fontsize": 7.5, "pdf.fonttype": 42, "ps.fonttype": 42})
fig, axs = plt.subplots(2, 3, figsize=(5.5, 4.0), sharex=True, sharey=True)
for i, (label, day) in enumerate(DAYS):
    for j, rho in enumerate(RH):
        ax = axs[i, j]; ax.axhline(0, color=B.STY["twap"]["color"], lw=1.2, zorder=1)
        for k, s in enumerate(ORDER):
            d = D[(D.day == day) & (D.rho == rho) & (D.strategy == s)].sort_values("N")
            if d.empty: continue
            st = B.STY[s]; dx = (k - 2) * 7
            ax.errorbar(d.N + dx, d.gain_usd, yerr=[d.gain_usd - d.ci_lo_usd, d.ci_hi_usd - d.gain_usd], color=st["color"],
                        marker=st["marker"], ls=st["ls"], lw=1.1, ms=3.2, capsize=1.2, elinewidth=.6, zorder=3)
        ax.set_yscale("symlog", linthresh=1, linscale=0.7)
        ax.set_ylim(*ylim)
        ax.set_yticks([-1, 0, 1, 10, 100][0:5] if ylim[1] > 100 else [-1, 0, 1, 10])
        ax.set_yticklabels(["$-1$", "0", "1", "10", "100"][:len(ax.get_yticks())])
        ax.set_xticks([800, 1000, 1200, 1400]); ax.set_xlim(740, 1560)
        ax.grid(True, color="#e0e0e0", lw=.5)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        if i == 0: ax.set_title(rf"$\rho$ = {rho:g}")
        if j == 2: ax.text(1.03, 0.5, label, transform=ax.transAxes, rotation=270, va="center", fontsize=8)
fig.supxlabel("parent order size $N$ (shares)", fontsize=8.5, y=0.2)
fig.supylabel("improvement over TWAP ($ per parent order)", fontsize=8.5, x=0.01)
h = [plt.Line2D([], [], color=B.STY[s]["color"], marker=B.STY[s]["marker"], ls=B.STY[s]["ls"], lw=1.1, ms=3.5) for s in ORDER]
h.insert(0, plt.Line2D([], [], color=B.STY["twap"]["color"], lw=1.2))
fig.legend(h, ["TWAP (zero line)"] + [LAB[s] for s in ORDER], loc="lower center", ncol=2, frameon=False, columnspacing=1.2, handlelength=2.2)
fig.subplots_adjust(left=0.115, right=0.95, top=0.95, bottom=0.30, wspace=0.08, hspace=0.12)
for ext in ("pdf", "png"): fig.savefig(ROOT / f"paper_results/execution_main.{ext}", dpi=400)
print(ylim, "ok")
