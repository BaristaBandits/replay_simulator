"""Improvement over TWAP in dollars vs order size N, rho = 0, 0.3, 0.5, one figure per evaluation day (existing results only)."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper_results"))
import build_paper_results as B
import matplotlib.pyplot as plt, numpy as np, pandas as pd
RH = [0.0, 0.3, 0.5]
rows = []
for label, day in B.DAYS.items():
    for rho in RH:
        gb, gu = B.gains(B.load_traj(day, rho))
        for s in B.CORE[1:]:
            if s not in gu: continue
            for N, g in gu[s].groupby(level="N"):
                x = g.droplevel("N").sort_index().to_numpy()
                lo, hi = B.ci(x)
                rows.append(dict(panel=label, day=day, rho=rho, strategy=s, N=N, gain_usd=x.mean(), ci_lo_usd=lo, ci_hi_usd=hi))
D = pd.DataFrame(rows); D.to_csv(ROOT / "paper_results/fig_vs_N_data.csv", index=False)
for label, day in B.DAYS.items():
    fig, axs = plt.subplots(2, 3, figsize=(14, 7.2), sharex=True)
    for j, rho in enumerate(RH):
        for i in range(2):
            ax = axs[i, j]; ax.axhline(0, color="#222", lw=1.5)
            for s in B.CORE[1:]:
                if i == 1 and s == "oracle": continue
                d = D[(D.panel == label) & (D.rho == rho) & (D.strategy == s)].sort_values("N")
                if d.empty: continue
                st = B.STY[s]; dx = (B.CORE.index(s) - 2.5) * 6
                ax.errorbar(d.N + dx, d.gain_usd, yerr=[d.gain_usd - d.ci_lo_usd, d.ci_hi_usd - d.gain_usd], color=st["color"],
                            marker=st["marker"], ls=st["ls"], lw=st["lw"], ms=5, capsize=2, elinewidth=.9)
            ax.grid(True, color="#ddd", lw=.6)
            for sp in ("top", "right"): ax.spines[sp].set_visible(False)
            if i == 0:
                ax.set_yscale("symlog", linthresh=1, linscale=0.8)
                ax.set_title(rf"$\rho$ = {rho:g}   (all strategies, symlog)")
            else:
                ax.set_title("oracle omitted, linear scale"); ax.set_xlabel("parent order size N (shares)")
            if j == 0: ax.set_ylabel("improvement over TWAP ($ per order)")
    h = [plt.Line2D([], [], color=B.STY[s]["color"], marker=B.STY[s]["marker"], ls=B.STY[s]["ls"], lw=B.STY[s]["lw"]) for s in B.CORE[1:]]
    fig.legend(h, [B.NAME[s] for s in B.CORE[1:]], loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle(f"{label}: mean over 331 windows; 95% block-bootstrap CI. Oracle = rho=0 schedule replayed (optimal only at rho=0; not an upper bound at rho>0). "
                 "MPC+Liquidity only available at rho=0 on ITCH.", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    tag = day
    for ext in ("pdf", "png"): fig.savefig(ROOT / f"paper_results/fig_vs_N_{tag}.{ext}", dpi=250)
    plt.close(fig)
print("ok")
