"""
Plots for a completed experiment directory (reads only the saved CSVs; no simulator needed).

Usage:
  python plot_results.py outputs/experiments/<experiment_id> [--show] [--block-length 10]
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from lobster_replay.evaluation import aggregate_metrics, paired_comparisons, paired_deltas


def _configs(agg):
    return sorted(agg[["T", "dt"]].drop_duplicates().itertuples(index=False, name=None))


def _style(strategies):
    return {s: f"C{i}" for i, s in enumerate(sorted(strategies))}


def line_vs_N(agg, col, ylabel, title, fname, out, plt, band=None):
    """One figure per (T, dt); one panel per rho; one line per strategy."""
    files, col_of = [], _style(agg.strategy_name.unique())
    for T, dt in _configs(agg):
        A = agg[(agg["T"] == T) & (agg.dt == dt)]
        rhos = sorted(A.rho.unique())
        fig, axs = plt.subplots(1, len(rhos), figsize=(5.5 * len(rhos), 4), squeeze=False, sharey=True)
        for ax, rho in zip(axs[0], rhos):
            for s, g in A[A.rho == rho].groupby("strategy_name"):
                g = g.sort_values("N")
                ax.plot(g.N, g[col], "o-", color=col_of[s], label=s)
                if band:
                    ax.fill_between(g.N, g[band[0]], g[band[1]], color=col_of[s], alpha=0.15)
            ax.set(title=f"ρ = {rho}", xlabel="parent quantity N (shares)")
            ax.grid(alpha=0.3)
        axs[0, 0].set_ylabel(ylabel); axs[0, 0].legend(fontsize=8)
        fig.suptitle(f"{title} (T = {T} s, Δt = {dt} s)")
        fig.tight_layout()
        f = out / f"{fname}_T{T}_dt{dt}.png"; fig.savefig(f, dpi=120); files.append(f.name)
    return files


def make_plots(exp_dir, show=False, block_length=10):
    exp_dir = Path(exp_dir)
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = exp_dir / "plots"; out.mkdir(exist_ok=True)
    traj = pd.read_csv(exp_dir / "trajectories.csv")
    agg = aggregate_metrics(traj)
    files = []
    files += line_vs_N(agg, "is_parent_bps_mean", "mean parent IS (bps); band = p5–p95",
                       "1. Parent-order implementation shortfall vs N", "01_is_parent_vs_N", out, plt,
                       band=("is_parent_bps_p5", "is_parent_bps_p95"))

    # 2. distribution of parent IS across starting windows
    col_of = _style(traj.strategy_name.unique())
    for (T, dt, rho), g in traj.groupby(["T", "dt", "rho"]):
        Ns, strats = sorted(g.N.unique()), sorted(g.strategy_name.unique())
        fig, ax = plt.subplots(figsize=(max(7, 1.2 * len(Ns) * len(strats)), 4.5))
        w = 0.8 / len(strats)
        for i, s in enumerate(strats):
            data = [g[(g.strategy_name == s) & (g.N == n)].is_parent_bps.dropna() for n in Ns]
            bp = ax.boxplot(data, positions=np.arange(len(Ns)) + (i - (len(strats) - 1) / 2) * w, widths=w * 0.9,
                            patch_artist=True, showfliers=False)
            for b in bp["boxes"]:
                b.set_facecolor(col_of[s]); b.set_alpha(0.6)
            ax.plot([], [], color=col_of[s], lw=8, alpha=0.6, label=s)
        ax.set_xticks(range(len(Ns))); ax.set_xticklabels(Ns)
        ax.set(xlabel="parent quantity N (shares)", ylabel="parent IS (bps)",
               title=f"2. Parent IS across starting windows (T = {T} s, Δt = {dt} s, ρ = {rho}); whiskers 1.5 IQR")
        ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y"); fig.tight_layout()
        f = out / f"02_is_parent_distribution_T{T}_dt{dt}_rho{rho}.png"; fig.savefig(f, dpi=120); files.append(f.name)

    # 3. paired improvement over TWAP
    pc = paired_comparisons(traj, block_length=block_length)
    if not pc.empty:
        dl = paired_deltas(traj)
        pcp = pc[pc.metric == "is_parent_bps"]
        for (T, dt, rho), g in dl.groupby(["T", "dt", "rho"]):
            strats = sorted(g.strategy_name.unique()); Ns = sorted(g.N.unique())
            fig, axs = plt.subplots(1, len(strats), figsize=(6 * len(strats), 4.2), squeeze=False)
            for ax, s in zip(axs[0], strats):
                h = g[g.strategy_name == s]
                ax.boxplot([h[h.N == n].delta for n in Ns], positions=range(len(Ns)), showfliers=False, widths=0.5)
                c = pcp[(pcp.strategy_name == s) & (pcp["T"] == T) & (pcp.dt == dt) & (pcp.rho == rho)].set_index("N").loc[Ns]
                ax.errorbar(range(len(Ns)), c.mean_delta_bps, yerr=[c.mean_delta_bps - c.ci95_low, c.ci95_high - c.mean_delta_bps],
                            fmt="o", color="C3", capsize=4, label=f"mean, 95% block-bootstrap CI (L = {block_length})")
                ax.axhline(0, color="k", lw=0.8); ax.set_xticks(range(len(Ns))); ax.set_xticklabels(Ns)
                ax.set(title=f"{s} − TWAP", xlabel="parent quantity N (shares)", ylabel="Δ parent IS (bps); < 0 = better than TWAP")
                ax.legend(fontsize=7); ax.grid(alpha=0.3, axis="y")
            fig.suptitle(f"3. Paired improvement over TWAP on identical windows (T = {T} s, Δt = {dt} s, ρ = {rho})")
            fig.tight_layout()
            f = out / f"03_paired_vs_twap_T{T}_dt{dt}_rho{rho}.png"; fig.savefig(f, dpi=120); files.append(f.name)

    # 4. heatmaps across N and T (panels per dt and rho)
    for s, A in agg.groupby("strategy_name"):
        combos = sorted(A[["dt", "rho"]].drop_duplicates().itertuples(index=False, name=None))
        for col, lab, cmap, tag in [("is_parent_bps_mean", "mean parent IS (bps)", "viridis", "is")]:
            fig, axs = plt.subplots(1, len(combos), figsize=(4.8 * len(combos), 3.8), squeeze=False)
            for ax, (dt, rho) in zip(axs[0], combos):
                P = A[(A.dt == dt) & (A.rho == rho)].pivot(index="T", columns="N", values=col)
                im = ax.imshow(P.to_numpy(), aspect="auto", cmap=cmap, origin="lower")
                ax.set_xticks(range(P.shape[1])); ax.set_xticklabels(P.columns, rotation=45)
                ax.set_yticks(range(P.shape[0])); ax.set_yticklabels(P.index)
                for i in range(P.shape[0]):
                    for jj in range(P.shape[1]):
                        ax.text(jj, i, f"{P.to_numpy()[i, jj]:.2f}", ha="center", va="center", fontsize=7, color="w")
                ax.set(title=f"Δt = {dt} s, ρ = {rho}", xlabel="N (shares)", ylabel="T (s)")
                fig.colorbar(im, ax=ax, label=lab)
            fig.suptitle(f"4. {lab} across N and T: {s}"); fig.tight_layout()
            f = out / f"04_heatmap_{tag}_{s}.png".replace("(", "_").replace(")", "").replace(",", "_").replace("=", "")
            fig.savefig(f, dpi=120); files.append(f.name)
    # 5. total proceeds vs N, and the dollar shortfall behind them (one figure per T, dt, rho)
    t = traj.assign(cost_usd=traj.N * traj.arrival_mid - (traj.total_proceeds + traj.total_unfilled * traj.terminal_mid))
    for (T, dt, rho), g in t.groupby(["T", "dt", "rho"]):
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
        for s, h in g.groupby("strategy_name"):
            st = h.groupby("N").agg(p=("total_proceeds", "mean"), p5=("total_proceeds", lambda v: v.quantile(.05)),
                                    p95=("total_proceeds", lambda v: v.quantile(.95)), c=("cost_usd", "mean"),
                                    c5=("cost_usd", lambda v: v.quantile(.05)), c95=("cost_usd", lambda v: v.quantile(.95)))
            a1.plot(st.index, st.p / 1e3, "o-", color=col_of[s], lw=2, ms=6, label=s)
            a1.fill_between(st.index, st.p5 / 1e3, st.p95 / 1e3, color=col_of[s], alpha=0.15, lw=0)
            a2.plot(st.index, st.c, "o-", color=col_of[s], lw=2, ms=6, label=s)
            a2.fill_between(st.index, st.c5, st.c95, color=col_of[s], alpha=0.15, lw=0)
        a1.set(xlabel="parent quantity N (shares)", ylabel="total proceeds ($ thousands)",
               title="Total proceeds (mean; band p5–p95 across windows)")
        a2.set(xlabel="parent quantity N (shares)", ylabel="N·arrival mid − (proceeds + unfilled·terminal mid) ($)",
               title="Dollar shortfall vs arrival mid (mean; band p5–p95)")
        for ax in (a1, a2):
            ax.grid(alpha=0.3); ax.spines[["top", "right"]].set_visible(False)
        if g.strategy_name.nunique() > 1:
            a1.legend(fontsize=8)
        fig.suptitle(f"5. Proceeds vs N (T = {T} s, Δt = {dt} s, ρ = {rho})")
        fig.tight_layout()
        f = out / f"05_proceeds_vs_N_T{T}_dt{dt}_rho{rho}.png"; fig.savefig(f, dpi=120); files.append(f.name)
    if show:
        plt.show()
    plt.close("all")
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment_dir")
    ap.add_argument("--show", action="store_true", help="display the figures interactively")
    ap.add_argument("--block-length", type=int, default=None, help="block length for the paired CI (default: config)")
    a = ap.parse_args()
    cfg = json.loads((Path(a.experiment_dir) / "config.json").read_text())
    L = a.block_length or cfg.get("bootstrap", {}).get("block_length", 10)
    for f in make_plots(a.experiment_dir, show=a.show, block_length=L):
        print(f)


if __name__ == "__main__":
    main()
