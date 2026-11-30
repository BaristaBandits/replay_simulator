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
    ch = pd.read_csv(exp_dir / "child_decisions.csv.gz")
    agg = aggregate_metrics(traj)
    files = []
    files += line_vs_N(agg, "is_parent_bps_mean", "mean parent IS (bps); band = p5–p95",
                       "1. Parent-order implementation shortfall vs N", "01_is_parent_vs_N", out, plt,
                       band=("is_parent_bps_p5", "is_parent_bps_p95"))
    files += line_vs_N(agg, "mean_completion_rate", "mean completion rate (filled / N)",
                       "2. Completion rate vs N", "02_completion_vs_N", out, plt)
    files += line_vs_N(agg, "full_completion_pct", "% of trajectories fully completed",
                       "3. Full-completion probability vs N", "03_full_completion_vs_N", out, plt)
    files += line_vs_N(agg, "avg_levels_touched_mean", "mean levels touched per traded child",
                       "8. Levels touched vs N", "08_levels_touched_vs_N", out, plt)

    # 4. distribution of parent IS across starting windows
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
               title=f"4. Parent IS across starting windows (T = {T} s, Δt = {dt} s, ρ = {rho}); whiskers 1.5 IQR")
        ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y"); fig.tight_layout()
        f = out / f"04_is_parent_distribution_T{T}_dt{dt}_rho{rho}.png"; fig.savefig(f, dpi=120); files.append(f.name)

    # 5-6. cumulative shares sold and remaining inventory vs elapsed time (middle N of each config)
    ch = ch.merge(traj[["trajectory_id", "strategy_name", "N", "T", "dt", "rho"]], on="trajectory_id")
    ch["cum_sold_frac"] = 1 - ch.remaining_inventory_after / ch.parent_quantity
    ch["remaining_frac_before"] = ch.remaining_inventory_before / ch.parent_quantity
    for (T, dt, rho), g in ch.groupby(["T", "dt", "rho"]):
        Ns = sorted(g.N.unique()); N = Ns[len(Ns) // 2]
        g = g[g.N == N]
        n_dec = int(round(T / dt))
        for num, col, ylab, name in [(5, "cum_sold_frac", "cumulative shares sold / N (after each child)", "cumulative_sold"),
                                     (6, "remaining_frac_before", "remaining inventory / N (before each child)", "remaining_inventory")]:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            for s, h in g.groupby("strategy_name"):
                st = h.groupby("elapsed_time")[col].agg(["mean", lambda v: v.quantile(.1), lambda v: v.quantile(.9)])
                st.columns = ["mean", "p10", "p90"]
                x = st.index + (dt if num == 5 else 0)
                ax.plot(x, st["mean"], "o-", color=col_of[s], label=f"{s} (mean)")
                ax.fill_between(x, st.p10, st.p90, color=col_of[s], alpha=0.15)
            k = np.arange(n_dec)
            target = (k + 1) / n_dec if num == 5 else 1 - k / n_dec
            ax.step(k * dt + (dt if num == 5 else 0), target, "k--", where="post", label="TWAP target schedule")
            ax.set(xlabel="elapsed time (s)", ylabel=ylab, ylim=(-0.02, 1.02),
                   title=f"{num}. {name.replace('_', ' ').title()} (N = {N}, T = {T} s, Δt = {dt} s, ρ = {rho}); band p10–p90")
            ax.legend(fontsize=8); ax.grid(alpha=0.3); fig.tight_layout()
            f = out / f"0{num}_{name}_N{N}_T{T}_dt{dt}_rho{rho}.png"; fig.savefig(f, dpi=120); files.append(f.name)

    # 7. best-bid exhaustion vs beyond-best execution frequency
    for T, dt in _configs(agg):
        A = agg[(agg["T"] == T) & (agg.dt == dt)]
        rhos = sorted(A.rho.unique())
        fig, axs = plt.subplots(1, len(rhos), figsize=(5.5 * len(rhos), 4), squeeze=False, sharey=True)
        for ax, rho in zip(axs[0], rhos):
            for s, g in A[A.rho == rho].groupby("strategy_name"):
                g = g.sort_values("N")
                ax.plot(g.N, 100 * g.best_bid_exhaustion_freq, "o-", color=col_of[s], label=f"{s}: exhausts best bid")
                ax.plot(g.N, 100 * g.beyond_best_execution_freq, "s--", color=col_of[s], label=f"{s}: executes beyond best")
            ax.set(title=f"ρ = {rho}", xlabel="parent quantity N (shares)"); ax.grid(alpha=0.3)
        axs[0, 0].set_ylabel("% of child decisions"); axs[0, 0].legend(fontsize=7)
        fig.suptitle(f"7. Best-bid exhaustion vs beyond-best execution (T = {T} s, Δt = {dt} s)"); fig.tight_layout()
        f = out / f"07_exhaustion_vs_beyond_T{T}_dt{dt}.png"; fig.savefig(f, dpi=120); files.append(f.name)

    # 9. paired improvement over TWAP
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
            fig.suptitle(f"9. Paired improvement over TWAP on identical windows (T = {T} s, Δt = {dt} s, ρ = {rho})")
            fig.tight_layout()
            f = out / f"09_paired_vs_twap_T{T}_dt{dt}_rho{rho}.png"; fig.savefig(f, dpi=120); files.append(f.name)

    # 10. heatmaps across N and T (panels per dt and rho)
    for s, A in agg.groupby("strategy_name"):
        combos = sorted(A[["dt", "rho"]].drop_duplicates().itertuples(index=False, name=None))
        for col, lab, cmap, tag in [("is_parent_bps_mean", "mean parent IS (bps)", "viridis", "is"),
                                    ("mean_completion_rate", "mean completion rate", "magma", "completion")]:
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
            fig.suptitle(f"10. {lab} across N and T: {s}"); fig.tight_layout()
            f = out / f"10_heatmap_{tag}_{s}.png".replace("(", "_").replace(")", "").replace(",", "_").replace("=", "")
            fig.savefig(f, dpi=120); files.append(f.name)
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
