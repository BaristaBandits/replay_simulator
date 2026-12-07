"""Train and validate the liquidity-only forecaster (depth-consumption cost at t + h).

    python build_forecast_dataset.py        # once: per-second book snapshots (also the joint models' inputs)
    python build_temporal_dataset.py        # once: per-second event aggregates
    python train_liquidity_forecaster.py

Target: depth_cost_{t+h}(q) = 1e4 * (1 - R_{t+h}(q) / (q * best_bid_{t+h})), a correction to the current
depth cost (persistence base, squared error). Reconstruction holds the best bid at t.
Split as before: train 2019-01-30 + 2019-03-27, validate 2019-07-30, refit on all three development
days; the test days are never loaded. h = 1..10; q = 50, 75, 80, 90, 100, 125, 150, 200, ..., 1500.

Models (all scored on identical eligible examples): liquidity persistence, ridge (temporal), and
LightGBM on snapshot / snapshot + temporal / snapshot + temporal + event features. LightGBM leaves and
minimum leaf sizes are the ones already chosen for the joint models (no grid search; only the number
of rounds is early-stopped on the validation day). Outputs: outputs/liquidity_forecaster/ and
models/liquidity_*; the joint forecasters and their outputs are only read.
"""
import json
from pathlib import Path
import time

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lobster_replay import liquidity_forecaster as LF  # noqa: E402
from lobster_replay import proceeds_forecaster as PF  # noqa: E402
from lobster_replay import targets as T  # noqa: E402
from lobster_replay import temporal_forecaster as TFC  # noqa: E402
import train_proceeds_forecaster as P2  # noqa: E402  (palette, BASE)
import train_temporal_forecaster as TT  # noqa: E402  (stack, dataset, fit_ridge, predict_full)

TRAIN_DAYS, VAL_DAY = T.DEV_DAYS[:2], T.DEV_DAYS[2]
K_TRAIN, K_ES, SEED = 24, 10, 20190730
MAX_ROUNDS, PATIENCE = 2000, 100
OUT = Path("outputs/liquidity_forecaster")
CUR = -3
JOINT_DIRS = {"joint_snapshot_lgbm": Path("models/proceeds_lgbm_train2days"),
              "joint_ridge_temporal": Path("models/temporal_ridge_train2days"),
              "joint_lgbm_snap_temporal": Path("models/temporal_lgbm_train2days"),
              "joint_lgbm_snap_temporal_event": Path("models/temporal_event_lgbm_train2days")}
# (feature set, fixed LightGBM structure reused from the joint models, model directory)
LGBM = {"lgbm_snapshot": ("snapshot", dict(num_leaves=31, min_data_in_leaf=500), "liquidity_lgbm_snapshot"),
        "lgbm_snap_temporal": ("snap_temporal", dict(num_leaves=63, min_data_in_leaf=1000), "liquidity_lgbm_snap_temporal"),
        "lgbm_snap_temporal_event": ("snap_temporal_event", dict(num_leaves=127, min_data_in_leaf=1000),
                                     "liquidity_lgbm_snap_temporal_event")}
FEATURE_SETS = {"snapshot": ("snapshot",), **TFC.FEATURE_SETS}
RIDGE_DIR = "liquidity_ridge_temporal"
LIQ = ["persistence", "ridge_temporal", "lgbm_snapshot", "lgbm_snap_temporal", "lgbm_snap_temporal_event"]
JOINT = list(JOINT_DIRS)
COLORS = {"persistence": P2.INK2, "ridge_temporal": "#f47230", "lgbm_snapshot": "#257de0",
          "lgbm_snap_temporal": "#00b894", "lgbm_snap_temporal_event": "#f2a600",
          "joint_snapshot_lgbm": "#7aa7e0", "joint_ridge_temporal": "#f7a577",
          "joint_lgbm_snap_temporal": "#7fd9c4", "joint_lgbm_snap_temporal_event": "#f7d36b"}
JOINT_LABEL = {"persistence": "proceeds persistence (= liquidity persistence)"}


# ------------------------------------------------------------------------------------------ metrics
def liq_metrics(pred, y, cur):
    e, dp, da = pred - y, pred - cur, y - cur
    up, nt = y > cur, y != cur
    pdp = np.mean(dp * dp)
    cov = np.mean((dp - dp.mean()) * (da - da.mean()))
    corr = cov / np.sqrt(np.var(dp) * np.var(da)) if np.var(dp) > 0 else np.nan
    return {"n": int(e.size), "mae_bps": float(np.mean(np.abs(e))), "rmse_bps": float(np.sqrt(np.mean(e * e))),
            "bias_bps": float(np.mean(e)),
            "dir_acc_nonties": float(((pred > cur)[nt] == up[nt]).mean()),
            "majority_dir_acc_nonties": float(max(up[nt].mean(), 1 - up[nt].mean())),
            "p_tie": float(1 - nt.mean()), "p_cost_up": float(up.mean()),
            "change_r2": float(1 - np.mean(e * e) / np.mean(da * da)),
            "change_corr": float(corr), "change_slope": float(cov / np.var(dp)) if np.var(dp) > 0 else np.nan,
            "pred_change_mean_abs_bps": float(np.mean(np.abs(dp))), "actual_change_mean_abs_bps": float(np.mean(np.abs(da))),
            "frac_pred_at_zero": float(np.mean(pred == 0))}


def proc_metrics(Rp, R, notional):
    e = Rp - R
    eb = 1e4 * e / notional
    return {"n": int(e.size), "mae_usd": float(np.mean(np.abs(e))), "rmse_usd": float(np.sqrt(np.mean(e * e))),
            "bias_usd": float(np.mean(e)), "mae_bps": float(np.mean(np.abs(eb))),
            "rmse_bps": float(np.sqrt(np.mean(eb * eb))), "bias_bps": float(np.mean(eb))}


def _improve(t, keys):
    ref = t[t.model == "persistence"].set_index(keys) if keys else t[t.model == "persistence"].iloc[0]
    for m in ("mae", "rmse"):
        col = [c for c in t.columns if c.startswith(m + "_")][0]
        base = t.join(ref[[col]].add_suffix("_pers"), on=keys)[col + "_pers"] if keys else ref[col]
        t[f"{m}_improvement_pct"] = 100 * (1 - t[col] / base)
    return t


def evaluate(day, cost_preds, R_preds, mask_liq, mask_proc, liq_models, proc_models):
    """Liquidity tables on mask_liq, proceeds tables on mask_proc, each: overall, by h, by q, by (h, q)."""
    H, Q = len(day.horizons), len(day.quantities)
    cur = np.broadcast_to(day.cur_cost[None], day.y.shape).astype(float)
    notional = np.broadcast_to((np.asarray(day.quantities, float)[None, :] * day.bid[:, None])[None], day.y.shape)
    out = {}
    for kind, models, mask in (("liq", liq_models, mask_liq), ("proc", proc_models, mask_proc)):
        tabs = {"overall": [], "by_h": [], "by_q": [], "by_hq": []}
        for name in models:
            def run(sl):
                s = mask[sl]
                if kind == "liq":
                    return liq_metrics(cost_preds[name][sl][s], day.y[sl][s], cur[sl][s])
                return proc_metrics(R_preds[name][sl][s], day.R_fut[sl][s], notional[sl][s])
            tabs["overall"].append({"model": name, **run(np.s_[:, :, :])})
            for a, h in enumerate(day.horizons):
                if not mask[a].any():
                    continue
                tabs["by_h"].append({"model": name, "h": h, **run(np.s_[a, :, :])})
                for b, q in enumerate(day.quantities):
                    if mask[a, :, b].any():
                        tabs["by_hq"].append({"model": name, "h": h, "q": q, **run(np.s_[a, :, b])})
            for b, q in enumerate(day.quantities):
                if mask[:, :, b].any():
                    tabs["by_q"].append({"model": name, "q": q, **run(np.s_[:, :, b])})
        for k, keys in (("overall", []), ("by_h", ["h"]), ("by_q", ["q"]), ("by_hq", ["h", "q"])):
            out[f"{kind}_{k}"] = _improve(pd.DataFrame(tabs[k]), keys)
    return out


def bid_move_split(day, R_preds, mask, models):
    """Reconstructed-proceeds error with the best bid unchanged vs moved over the horizon. When the bid is
    unchanged the reconstruction error is purely liquidity; when it moves the price move dominates."""
    same = np.broadcast_to((day.bid_fut == day.bid[None])[:, :, None], day.y.shape)
    notional = np.broadcast_to((np.asarray(day.quantities, float)[None, :] * day.bid[:, None])[None], day.y.shape)
    rows = []
    for lab, m in (("all", mask), ("best bid unchanged", mask & same), ("best bid moved", mask & ~same)):
        for name in models:
            rows.append({"subset": lab, "model": name, "share_of_examples": float(m.sum() / mask.sum()),
                         **proc_metrics(R_preds[name][m], day.R_fut[m], notional[m])})
    t = pd.DataFrame(rows)
    for m in ("mae", "rmse"):
        base = t[t.model == "persistence"].set_index("subset")[f"{m}_usd"]
        t[f"{m}_improvement_pct"] = 100 * (1 - t[f"{m}_usd"] / t["subset"].map(base))
    return t


# ------------------------------------------------------------------------------------ shape of curves
def shape_checks(day, cost):
    """Reconstructed R_hat(q) = q * bid * (1 - cost/1e4) with R_hat(0) = 0: increasing and concave?"""
    q = np.asarray(day.quantities, float)
    w = np.diff(np.concatenate([[0], q]))
    res = {}

    def marg(R):
        R = np.concatenate([np.zeros(R.shape[:2] + (1,)), R], axis=2)
        return np.diff(R, axis=2) / w[None, None, :]

    m = marg(q[None, None, :] * day.bid[None, :, None] * (1 - cost / 1e4))
    d2 = np.diff(m, axis=2)
    res.update({"curves": int(m.shape[0] * m.shape[1]), "segments": int(m.size),
                "non_increasing_segments": int((m <= 0).sum()),
                "curves_with_non_increasing_segment": float((m <= 0).any(axis=2).mean())})
    for tol, lab in ((0.0, "0"), (1e-4, "0.01c"), (1e-3, "0.1c"), (1e-2, "1c")):
        res[f"concavity_violating_pairs_tol_{lab}"] = float((d2 > tol).mean())
        res[f"curves_with_concavity_violation_tol_{lab}"] = float((d2 > tol).any(axis=2).mean())
    res["max_violation_cents_per_share"] = float(100 * max(d2.max(), 0))
    res["violation_rate_by_pair_tol_0"] = [float(x) for x in (d2 > 0).mean(axis=(0, 1))]
    full = day.fut_full.all(axis=2)                          # realised curves for reference
    Ra = (day.R_fut)[full]
    ma = np.diff(np.concatenate([np.zeros((len(Ra), 1)), Ra], axis=1), axis=1) / w[None, :]
    res["realised_curves_checked"] = int(full.sum())
    res["realised_concavity_violating_pairs_tol_1e-9"] = float((np.diff(ma, axis=1) > 1e-9).mean())
    return res


# ------------------------------------------------------------------------------------------ fitting
def fit_lgbm_es(days, trip, blocks, names, structure, es):
    X, y = TT.stack(days, trip, blocks)
    dtr = TT.dataset(X, y, names)
    del X, y
    des = TT.dataset(es[0], es[1], names, reference=dtr)
    params = {**P2.BASE, **structure}
    b = lgb.train(params, dtr, num_boost_round=MAX_ROUNDS, valid_sets=[des], valid_names=["val"],
                  callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])
    return b, params, {"best_iteration": b.best_iteration, "val_rmse_bps": float(np.sqrt(b.best_score["val"]["l2"])),
                       "val_mae_bps": float(b.best_score["val"]["l1"])}


def fit_lgbm_fixed(days, trip, blocks, names, params, rounds):
    X, y = TT.stack(days, trip, blocks)
    return lgb.train(params, TT.dataset(X, y, names), num_boost_round=max(rounds, 1))


def config(blocks, names, extra):
    return {"horizons": list(LF.HORIZONS), "quantities": list(LF.QUANTITIES), "blocks": list(blocks),
            "feature_names": names, "target": "depth cost at t+h: 1e4*(1 - R_{t+h}(q)/(q*bid_{t+h})), "
            "fully fillable future sales; prediction = max(0, current depth cost + correction)",
            "reconstruction": "q * bid_t * (1 - cost/1e4)", "k_train": K_TRAIN, "k_es": K_ES, "seed": SEED,
            "window": list(T.ANALYSIS_WINDOW), "predict_threads": 1, "residual": True, "history_seconds": 31, **extra}


def clip(a):
    return np.maximum(a, 0.0)


def to_proceeds(day, cost):
    return np.asarray(day.quantities, float)[None, None, :] * day.bid[None, :, None] * (1 - cost / 1e4)


# ------------------------------------------------------------------------------------------- joint
def joint_predictions(date, liq_day):
    """Proceeds predictions ($, shape of the liquidity day, NaN on the 6 extra sizes) of the existing
    joint forecasters on the validation day; also asserts the eligible sets coincide."""
    jd = TFC.make_temporal_day(date)                                       # the joint models' own grid / data
    idx = LF.JOINT_IDX
    if not (np.array_equal(jd.fut_full, liq_day.fut_full[:, :, idx]) and np.array_equal(jd.t, liq_day.t)):
        raise RuntimeError("joint and liquidity eligible sets differ")
    q15 = np.asarray(jd.quantities, float)[None, None, :]
    out = {}
    for name, d in JOINT_DIRS.items():
        if name == "joint_snapshot_lgbm":
            f = PF.LGBMProceedsForecaster.load(d)
            y = TT.predict_full(jd, ("snapshot",), TT.lgbm_corr(f.booster))
        else:
            f = TFC.TemporalProceedsForecaster.load(d)
            y = TT.predict_full(jd, f.blocks, lambda X, f=f: f.backend.predict(X, num_threads=8))
        R = np.full(liq_day.y.shape, np.nan)
        R[:, :, idx] = q15 * jd.bid[None, :, None] * (1 + y / 1e4)
        out[name] = R
    pers = jd.R_now[None, :, :]
    assert np.allclose(pers, liq_day.R_now[None, :, idx], rtol=1e-9)         # same persistence
    return out


# --------------------------------------------------------------------------------------------- plots
def plots(res, lodo, day, cost_preds, best, imp, out):
    out.mkdir(parents=True, exist_ok=True)
    shown = [m for m in LIQ if m != "persistence"]

    def lines(ax, df, x, col, models, ls="-"):
        for m in models:
            d = df[df.model == m]
            ax.plot(d[x], d[col], color=COLORS[m], marker="o", ms=3, ls=ls, label=m)

    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, col, ttl in zip(axs, ("mae_bps", "rmse_bps"), ("MAE", "RMSE")):
        lines(ax, res["liq_by_h"], "h", col, LIQ)
        ax.set_xlabel("horizon h (s)")
        ax.set_ylabel(f"{ttl} of future depth cost (bps)")
        ax.set_title(f"Validation {ttl}, all 21 quantities")
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "1_liquidity_error_vs_horizon.png")
    plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(15, 3.8))
    for ax, col, ttl in zip(axs[:2], ("mae_bps", "rmse_bps"), ("MAE", "RMSE")):
        lines(ax, res["liq_by_q"], "q", col, LIQ)
        ax.set_xscale("log")
        ax.set_xticks([50, 100, 200, 500, 1000, 1500], ["50", "100", "200", "500", "1000", "1500"])
        ax.set_xlabel("sell quantity q (log scale)")
        ax.set_ylabel(f"{ttl} (bps)")
        ax.set_title(f"Validation {ttl} vs quantity")
    lines(axs[2], res["liq_by_q"].query("model != 'persistence'"), "q", "rmse_improvement_pct", shown)
    axs[2].axhline(0, color=P2.INK2, lw=1)
    axs[2].set_xscale("log")
    axs[2].set_xticks([50, 100, 200, 500, 1000, 1500], ["50", "100", "200", "500", "1000", "1500"])
    axs[2].set_xlabel("sell quantity q (log scale)")
    axs[2].set_ylabel("RMSE improvement over persistence (%)")
    axs[2].set_title("Improvement vs quantity")
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "2_liquidity_error_vs_quantity.png")
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, col, ttl in zip(axs, ("mae_improvement_pct", "rmse_improvement_pct"), ("MAE", "RMSE")):
        M = res["liq_by_hq"].query("model == @best").pivot(index="q", columns="h", values=col).sort_index(ascending=False)
        lim = max(np.nanmax(np.abs(M.to_numpy())), 0.5)
        im = ax.imshow(M.to_numpy(), aspect="auto", cmap=P2.DIV, norm=TwoSlopeNorm(0, -lim, lim))
        ax.set_xticks(range(M.shape[1]), M.columns)
        ax.set_yticks(range(M.shape[0]), M.index)
        ax.grid(False)
        for (r, c), v in np.ndenumerate(M.to_numpy()):
            ax.text(c, r, f"{v:.1f}", ha="center", va="center", fontsize=5.5, color=P2.INK)
        ax.set_title(f"{best}: {ttl} improvement over liquidity persistence (%)")
        ax.set_xlabel("horizon h (s)")
        plt.colorbar(im, ax=ax, shrink=.85)
    axs[0].set_ylabel("sell quantity q")
    fig.tight_layout()
    fig.savefig(out / "3_liquidity_improvement_heatmap.png")
    plt.close(fig)

    cur = np.broadcast_to(day.cur_cost[None], day.y.shape).astype(float)
    mask = day.fut_full & np.isfinite(cur)
    rng = np.random.default_rng(0)
    idx = rng.choice(mask.sum(), size=min(400_000, mask.sum()), replace=False)
    da = (day.y - cur)[mask][idx]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, m in zip(axs[:2], (best, "ridge_temporal" if best != "ridge_temporal" else "lgbm_snap_temporal")):
        dp = (cost_preds[m] - cur)[mask][idx]
        nz = (da != 0) | (dp != 0)
        lo, hi = np.percentile(da[nz], [1, 99])
        plo, phi = np.percentile(dp[nz], [1, 99])
        ax.hexbin(dp[nz], da[nz], gridsize=60, extent=(plo, phi, lo, hi), bins="log", cmap=P2.SEQ, mincnt=1)
        ax.set_xlabel("predicted change in depth cost (bps)")
        ax.set_ylabel("actual change in depth cost (bps)")
        ax.set_title(f"{m} (examples with a change; 400k sample)")
    for m in shown:
        dp = (cost_preds[m] - cur)[mask][idx]
        edges = np.unique(np.percentile(dp, np.linspace(0, 100, 21)))
        k = np.clip(np.digitize(dp, edges[1:-1]), 0, len(edges) - 2)
        xs = np.array([dp[k == j].mean() for j in range(len(edges) - 1)])
        ys = np.array([da[k == j].mean() for j in range(len(edges) - 1)])
        axs[2].plot(xs, ys, color=COLORS[m], marker="o", ms=3, label=m)
    ref = axs[2].get_xlim()
    axs[2].plot(ref, ref, color=P2.INK2, ls="--", lw=1, label="perfect calibration")
    axs[2].set_xlabel("predicted change (bps), ventile means")
    axs[2].set_ylabel("mean actual change (bps)")
    axs[2].set_title("Calibration of predicted liquidity-cost changes")
    axs[2].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(out / "4_predicted_vs_actual_change.png")
    plt.close(fig)

    both = LIQ + JOINT
    fig, axs = plt.subplots(2, 2, figsize=(13, 8))
    for r, (tab, x, xl) in enumerate((("proc_compare_by_h", "h", "horizon h (s)"), ("proc_compare_by_q", "q", "sell quantity q"))):
        for ax, col, ttl in zip(axs[r], ("mae_improvement_pct", "rmse_improvement_pct"), ("MAE", "RMSE")):
            ax.axhline(0, color=P2.INK2, lw=1)
            for m in both:
                if m == "persistence":
                    continue
                d = res[tab][res[tab].model == m]
                ax.plot(d[x], d[col], color=COLORS[m], marker="o", ms=3, lw=1.6, ls="--" if m.startswith("joint") else "-",
                        label=m)
            ax.set_xlabel(xl)
            ax.set_ylabel(f"reconstructed-proceeds {ttl} improvement\nover proceeds persistence (%)")
    axs[0, 0].legend(fontsize=6, ncol=2)
    fig.suptitle("Proceeds errors: liquidity models (solid; best bid held at t) vs existing joint forecasters (dashed); "
                 "15 common quantities, identical examples", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out / "5_reconstructed_proceeds_vs_joint.png")
    plt.close(fig)

    days = list(dict.fromkeys(lodo["held_out"]))
    fig, axs = plt.subplots(1, 4, figsize=(17, 3.9))
    w = 0.8 / len(shown)
    for ax, col, ttl in zip(axs, ("liq_mae_improvement_pct", "liq_rmse_improvement_pct", "proc_mae_improvement_pct",
                                  "proc_rmse_improvement_pct"),
                            ("liquidity MAE", "liquidity RMSE", "reconstructed proceeds MAE", "reconstructed proceeds RMSE")):
        ax.axhline(0, color=P2.INK2, lw=1)
        for k, m in enumerate(shown):
            d = lodo[lodo.model == m].set_index("held_out").loc[days]
            ax.bar(np.arange(len(days)) + (k - (len(shown) - 1) / 2) * w, d[col], width=w * .9, color=COLORS[m], label=m)
        ax.set_xticks(range(len(days)), [f"held out\n{d}" for d in days], fontsize=7)
        ax.set_ylabel(f"{ttl} improvement\nover persistence (%)")
        ax.grid(axis="x", visible=False)
    axs[0].legend(fontsize=6)
    fig.suptitle("Leave-one-day-out (fixed hyper-parameters and rounds)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "6_leave_one_day_out.png")
    plt.close(fig)

    top = imp.head(25).iloc[::-1]
    gcol = {"snapshot": "#257de0", "temporal": "#00b894", "dcost": "#f47230", "event": "#f2a600", "request": P2.INK2}
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.barh(top["feature"], top["gain_share"], color=[gcol[g] for g in top["group"]], height=.7)
    for g, c in gcol.items():
        ax.barh([], [], color=c, label=g)
    ax.legend(fontsize=7, loc="lower right")
    ax.set_xlabel("share of total split gain")
    ax.set_title(f"Feature importance, {imp.attrs['model']} (top 25)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out / "7_feature_importance.png")
    plt.close(fig)


def importance(booster, names, day, model):
    groups = {n: blk for blk in TFC.BLOCKS for n in day.names((blk,))[:-3]}
    imp = pd.DataFrame({"feature": names, "gain": booster.feature_importance("gain"),
                        "splits": booster.feature_importance("split")})
    imp["group"] = [groups.get(n, "request") for n in names]
    imp["gain_share"] = imp["gain"] / max(imp["gain"].sum(), 1e-12)
    imp = imp.sort_values("gain", ascending=False).reset_index(drop=True)
    imp.attrs["model"] = model
    return imp


# ----------------------------------------------------------------------------------------- live checks
def live_checks(model_dir, day, cost_pred, n_snap=40, seed=1):
    """Reload from disk, predict through the live interface, compare with the offline grid predictions
    (cost clipped at zero), and check that omitting the persistence base would be visibly wrong."""
    f = LF.LiquidityForecaster.load(model_dir)
    ev = "event" in f.blocks
    q = np.asarray(day.quantities, float)
    worst, no_base, neg = 0.0, 0.0, 0
    for i in np.random.default_rng(seed).choice(day.n, n_snap, replace=False):
        hist = TFC.BookHistory.from_day(day.date, int(day.t[i]), with_events=ev)
        live = f.predict_matrix(hist, LF.HORIZONS, LF.QUANTITIES)
        offline = q[None, :] * day.bid[i] * (1 - cost_pred[:, i, :] / 1e4)
        worst = max(worst, float(np.nanmax(np.abs(live - offline))))
        raw = (cost_pred[:, i, :] - day.cur_cost[i][None, :])                   # correction only
        no_base = max(no_base, float(np.nanmax(np.abs(live - q[None, :] * day.bid[i] * (1 - np.maximum(raw, 0) / 1e4)))))
        neg += int((live > q[None, :] * day.bid[i] * (1 + 1e-12)).sum())        # cost < 0  <=>  proceeds > q * bid
    return {"max_abs_diff_usd_vs_offline": worst, "max_abs_diff_usd_if_base_omitted": no_base,
            "predictions_with_negative_cost": neg}


def latency(model_dir, day, reps=150):
    f = LF.LiquidityForecaster.load(model_dir)
    ev = "event" in f.blocks
    hists = [TFC.BookHistory.from_day(day.date, int(t), with_events=ev) for t in day.t[:: day.n // reps][:reps]]
    t0 = time.perf_counter()
    for h in hists:
        f.predict_matrix(h, LF.HORIZONS, LF.QUANTITIES)
    return 1e3 * (time.perf_counter() - t0) / len(hists)


# ---------------------------------------------------------------------------------------------- main
def predict_all(day, models):
    """models: {name: (blocks, correction)} -> clipped depth-cost predictions (H, n, Q), plus persistence."""
    out = {"persistence": np.broadcast_to(day.cur_cost[None], day.y.shape).astype(float)}
    for name, (blocks, corr) in models.items():
        out[name] = clip(TT.predict_full(day, blocks, corr))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    timing, checks = {}, {}
    t0 = time.perf_counter()
    days = {d: LF.make_liq_day(d) for d in T.DEV_DAYS}                    # test days never loaded
    timing["make_days_s"] = time.perf_counter() - t0
    val = days[VAL_DAY]
    tr_days = [days[d] for d in TRAIN_DAYS]
    trip_tr = [PF.sample_triples(d, K_TRAIN, SEED + k) for k, d in enumerate(tr_days)]
    trip_es = [PF.sample_triples(val, K_ES, SEED + 100)]
    names = {fs: val.names(b) for fs, b in FEATURE_SETS.items()}
    pd.concat([PF.exclusion_table(d) for d in days.values()]).to_csv(OUT / "exclusions.csv", index=False)
    print({fs: len(n) for fs, n in names.items()}, "train rows", sum(len(t[0]) for t in trip_tr), flush=True)

    # ---- validation models ----
    t0 = time.perf_counter()
    Xes, yes = TT.stack([val], trip_es, FEATURE_SETS["temporal"])
    ridge, alpha, ridge_rows = TT.fit_ridge(tr_days, trip_tr, Xes, yes)
    del Xes, yes
    pd.DataFrame(ridge_rows).to_csv(OUT / "ridge_alpha_search.csv", index=False)
    timing["ridge_fit_s"] = time.perf_counter() - t0
    print("ridge alpha", alpha, flush=True)
    rcfg = config(FEATURE_SETS["temporal"], names["temporal"], {"alpha": alpha})
    LF.LiquidityForecaster(ridge, {**rcfg, "train_days": list(TRAIN_DAYS), "role": "validation"}).save(
        Path("models") / f"{RIDGE_DIR}_train2days")

    boosters, chosen = {}, {}
    for model, (fs, structure, sub) in LGBM.items():
        t0 = time.perf_counter()
        Xes, yes = TT.stack([val], trip_es, FEATURE_SETS[fs])
        b, params, info = fit_lgbm_es(tr_days, trip_tr, FEATURE_SETS[fs], names[fs], structure, (Xes, yes))
        p_own = b.predict(Xes, num_threads=8) + Xes[:, CUR]
        checks[f"{model}_val_l2_lightgbm"] = float(b.best_score["val"]["l2"])
        checks[f"{model}_val_l2_recomputed_with_base"] = float(np.mean((p_own - yes) ** 2))
        checks[f"{model}_val_l2_recomputed_without_base"] = float(np.mean((p_own - Xes[:, CUR] - yes) ** 2))
        checks[f"{model}_es_persistence_l2"] = float(np.mean((Xes[:, CUR] - yes) ** 2))
        del Xes, yes
        boosters[model], chosen[model] = b, {**structure, **info, "train_seconds": time.perf_counter() - t0}
        print(model, chosen[model], flush=True)
        cfg = config(FEATURE_SETS[fs], names[fs], {"params": params, "num_boost_round": info["best_iteration"]})
        LF.LiquidityForecaster(TFC._LGBMBackend(b), {**cfg, "train_days": list(TRAIN_DAYS), "role": "validation"}).save(
            Path("models") / f"{sub}_train2days")
    pd.DataFrame([{"model": m, **c} for m, c in chosen.items()]).to_csv(OUT / "lightgbm_rounds.csv", index=False)

    # ---- validation predictions on identical examples ----
    t0 = time.perf_counter()
    spec = {"ridge_temporal": (FEATURE_SETS["temporal"], ridge.predict)}
    for model, (fs, _, _) in LGBM.items():
        spec[model] = (FEATURE_SETS[fs], TT.lgbm_corr(boosters[model]))
    cost = predict_all(val, spec)
    R_liq = {m: to_proceeds(val, c) for m, c in cost.items()}
    R_liq["persistence"] = np.broadcast_to(val.R_now[None], val.y.shape).astype(float)
    R_joint = joint_predictions(VAL_DAY, val)
    timing["predict_val_s"] = time.perf_counter() - t0
    cur = np.broadcast_to(val.cur_cost[None], val.y.shape)
    mask21 = val.fut_full & np.isfinite(cur)
    mask15 = np.zeros_like(mask21)
    mask15[:, :, LF.JOINT_IDX] = mask21[:, :, LF.JOINT_IDX]
    del cur
    res = evaluate(val, cost, {**R_liq, **R_joint}, mask21, mask15, LIQ, LIQ + JOINT)
    res21 = evaluate(val, cost, R_liq, mask21, mask21, LIQ, LIQ)
    n21, n15 = int(mask21.sum()), int(mask15.sum())
    for k, v in res.items():
        v.to_csv(OUT / f"val_{k.replace('proc_', 'proc_compare_15q_').replace('liq_', 'liquidity_')}.csv", index=False)
    for k in ("proc_overall", "proc_by_h", "proc_by_q", "proc_by_hq"):
        res21[k].to_csv(OUT / f"val_proc_recon_21q_{k[5:]}.csv", index=False)
    split = bid_move_split(val, R_liq, mask21, LIQ)
    split.to_csv(OUT / "val_proc_recon_21q_by_bid_move.csv", index=False)
    print(split.round(4).to_string(), flush=True)
    res["proc_compare_by_h"], res["proc_compare_by_q"] = res.pop("proc_by_h"), res.pop("proc_by_q")
    print(res["liq_overall"][["model", "mae_bps", "rmse_bps", "mae_improvement_pct", "rmse_improvement_pct",
                              "dir_acc_nonties", "change_r2", "change_corr"]].round(4).to_string(), flush=True)
    print(res["proc_overall"][["model", "mae_usd", "rmse_usd", "mae_bps", "rmse_bps", "mae_improvement_pct",
                               "rmse_improvement_pct"]].round(4).to_string(), flush=True)

    # persistence-equals-joint-persistence sanity, shapes, non-negativity
    shapes = {m: shape_checks(val, cost[m]) for m in LIQ if m != "persistence"}
    shapes["persistence"] = shape_checks(val, cost["persistence"])
    checks["min_predicted_cost_bps"] = {m: float(np.nanmin(cost[m])) for m in LIQ}
    checks["frac_pred_clipped_at_zero_among_eligible"] = {
        m: float((cost[m][mask21] == 0).mean()) for m in LIQ}
    checks["frac_actual_zero_depth_cost_among_eligible"] = float((val.y[mask21] == 0).mean())
    best = res["liq_overall"].query("model != 'persistence'").sort_values("rmse_bps")["model"].iloc[0]
    best_lgbm = min(LGBM, key=lambda m: float(res["liq_overall"].set_index("model").loc[m, "rmse_bps"]))
    imp = importance(boosters[best_lgbm], names[LGBM[best_lgbm][0]], val, best_lgbm)
    imp.to_csv(OUT / "feature_importance.csv", index=False)
    group_imp = {m: importance(boosters[m], names[LGBM[m][0]], val, m).groupby("group")["gain_share"].sum().to_dict()
                 for m in LGBM}
    for m, sub in (("ridge_temporal", f"{RIDGE_DIR}"), *((m, LGBM[m][2]) for m in LGBM)):
        d = Path("models") / f"{sub}_train2days"
        checks[f"{m}_saved_inference"] = live_checks(d, val, cost[m])
        timing[f"{m}_predict_matrix_10x21_ms"] = latency(d, val)

    # ---- leave-one-day-out ----
    lodo_rows = []
    for k, held in enumerate(T.DEV_DAYS):
        t0 = time.perf_counter()
        fit_days = [days[d] for d in T.DEV_DAYS if d != held]
        trip = [PF.sample_triples(d, K_TRAIN, SEED + 10 * k + j) for j, d in enumerate(fit_days)]
        hd = days[held]
        sp = {}
        r, _, _ = TT.fit_ridge(fit_days, trip, alpha=alpha)
        sp["ridge_temporal"] = (FEATURE_SETS["temporal"], r.predict)
        for model, (fs, structure, _) in LGBM.items():
            b = fit_lgbm_fixed(fit_days, trip, FEATURE_SETS[fs], names[fs], {**P2.BASE, **structure},
                               chosen[model]["best_iteration"])
            sp[model] = (FEATURE_SETS[fs], TT.lgbm_corr(b))
        c = predict_all(hd, sp)
        Rl = {m: to_proceeds(hd, v) for m, v in c.items()}
        Rl["persistence"] = np.broadcast_to(hd.R_now[None], hd.y.shape).astype(float)
        mk = hd.fut_full & np.isfinite(np.broadcast_to(hd.cur_cost[None], hd.y.shape))
        e = evaluate(hd, c, Rl, mk, mk, LIQ, LIQ)
        ov = e["liq_overall"].merge(e["proc_overall"], on="model", suffixes=("_liq", "_proc"))
        ov = ov.rename(columns={"mae_improvement_pct_liq": "liq_mae_improvement_pct",
                                "rmse_improvement_pct_liq": "liq_rmse_improvement_pct",
                                "mae_improvement_pct_proc": "proc_mae_improvement_pct",
                                "rmse_improvement_pct_proc": "proc_rmse_improvement_pct"})
        ov.insert(0, "held_out", held)
        ov.insert(1, "fit_days", "+".join(d for d in T.DEV_DAYS if d != held))
        lodo_rows.append(ov)
        print("LODO", held, ov[["model", "liq_mae_improvement_pct", "liq_rmse_improvement_pct", "change_corr",
                                "proc_rmse_improvement_pct"]].round(3).to_string(), flush=True)
        del c, Rl
        timing[f"lodo_{held}_s"] = time.perf_counter() - t0
    lodo = pd.concat(lodo_rows)
    lodo.to_csv(OUT / "leave_one_day_out.csv", index=False)

    plots(res, lodo, val, cost, best, imp, OUT / "plots")

    # ---- final refit on all development days ----
    t0 = time.perf_counter()
    all_days = [days[d] for d in T.DEV_DAYS]
    trip_all = [PF.sample_triples(d, K_TRAIN, SEED + 7 + k) for k, d in enumerate(all_days)]
    r, _, _ = TT.fit_ridge(all_days, trip_all, alpha=alpha)
    LF.LiquidityForecaster(r, {**rcfg, "train_days": list(T.DEV_DAYS), "role": "final"}).save(Path("models") / RIDGE_DIR)
    for model, (fs, structure, sub) in LGBM.items():
        X, y = TT.stack(all_days, trip_all, FEATURE_SETS[fs])
        ds = TT.dataset(X, y, names[fs])
        checks[f"{model}_final_init_score_equals_current_depth_cost"] = bool(
            np.array_equal(ds.get_init_score(), X[:, CUR].astype(np.float64)))
        params = {**P2.BASE, **structure}
        final = lgb.train(params, ds, num_boost_round=max(chosen[model]["best_iteration"], 1))
        pf = final.predict(X, num_threads=8) + X[:, CUR]
        checks[f"{model}_final_insample_mse"] = float(np.mean((pf - y) ** 2))
        checks[f"{model}_final_insample_mse_persistence"] = float(np.mean((X[:, CUR] - y) ** 2))
        cfg = config(FEATURE_SETS[fs], names[fs], {"params": params, "num_boost_round": chosen[model]["best_iteration"],
                                                   "train_days": list(T.DEV_DAYS), "role": "final"})
        LF.LiquidityForecaster(TFC._LGBMBackend(final), cfg).save(Path("models") / sub)
        f2 = LF.LiquidityForecaster.load(Path("models") / sub)
        sel = np.random.default_rng(3).choice(len(X), 5000, replace=False)
        checks[f"{model}_final_reload_max_abs_diff_bps"] = float(
            np.max(np.abs(f2.predict_norm(X[sel]) - np.maximum(pf[sel], 0))))
        del X, y, ds
    timing["final_refit_s"] = time.perf_counter() - t0
    timing["model_dir_kb"] = {p.name: sum(f.stat().st_size for f in p.iterdir()) / 1e3
                              for p in Path("models").iterdir() if p.name.startswith("liquidity")}

    summary = {"train_days": TRAIN_DAYS, "val_day": VAL_DAY, "k_train": K_TRAIN, "k_es": K_ES,
               "quantities": list(LF.QUANTITIES), "n_eval_21q": n21, "n_eval_15q": n15,
               "n_features": {fs: len(n) for fs, n in names.items()}, "ridge_alpha": alpha, "chosen": chosen,
               "best_model_by_val_liquidity_rmse": best, "liquidity_overall": res["liq_overall"].to_dict(orient="records"),
               "proceeds_15q_overall": res["proc_overall"].to_dict(orient="records"),
               "group_importance": group_imp, "checks": checks, "shape_checks": shapes, "timing": timing}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps({k: summary[k] for k in ("chosen", "ridge_alpha", "best_model_by_val_liquidity_rmse", "checks",
                                              "group_importance", "timing")}, indent=1, default=float))
    print(json.dumps({m: {k: v for k, v in s.items() if k != "violation_rate_by_pair_tol_0"} for m, s in shapes.items()}, indent=1))


if __name__ == "__main__":
    main()
