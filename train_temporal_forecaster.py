"""Train and validate temporal proceeds forecasters against persistence and the snapshot model.

    python build_forecast_dataset.py        # once (Phase 2): book snapshots + curves
    python build_temporal_dataset.py        # once: per-second event aggregates
    python train_temporal_forecaster.py

Unchanged from Phase 2: target, (h, q) grid, normalisation, persistence base (every model
learns y - current_cost_bps under squared error), split (train 2019-01-30 + 2019-03-27,
validate 2019-07-30, test days never loaded), refit on all three development days.

Models, all scored on the identical eligible validation examples:
    persistence                  current book
    snapshot_lgbm                the saved Phase-2 model (models/proceeds_lgbm_train2days), unchanged
    ridge_temporal               one ridge per horizon on temporal + cost-change features
    lgbm_snap_temporal           LightGBM, snapshot + temporal + cost-change features
    lgbm_snap_temporal_event     ... + event-level features from the ITCH message file

Also: leave-one-day-out diagnostics over the development days (fixed hyper-parameters), and
explicit checks that the persistence base is included in validation scoring, in saved-model
inference and in the final refit. Outputs go to outputs/temporal_forecaster/; the Phase-2
model and outputs are not touched.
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

from lobster_replay import proceeds_forecaster as PF  # noqa: E402
from lobster_replay import targets as T  # noqa: E402
from lobster_replay import temporal_forecaster as TFC  # noqa: E402
import train_proceeds_forecaster as P2  # noqa: E402  (palette, BASE, GRID, shape_checks)

TRAIN_DAYS, VAL_DAY = T.DEV_DAYS[:2], T.DEV_DAYS[2]
K_TRAIN, K_ES, SEED = 24, 10, 20190730
OUT = Path("outputs/temporal_forecaster")
SNAPSHOT_MODEL = Path("models/proceeds_lgbm_train2days")
ALPHAS = (1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 10.0)
MAX_ROUNDS = 2000
LGBM_MODELS = {"lgbm_snap_temporal": ("snap_temporal", "temporal_lgbm"),
               "lgbm_snap_temporal_event": ("snap_temporal_event", "temporal_event_lgbm")}
RIDGE = ("ridge_temporal", "temporal", "temporal_ridge")
MODELS = ["persistence", "snapshot_lgbm", "ridge_temporal", "lgbm_snap_temporal", "lgbm_snap_temporal_event"]
COLORS = {"snapshot_lgbm": "#257de0", "ridge_temporal": "#f47230", "lgbm_snap_temporal": "#00b894",
          "lgbm_snap_temporal_event": "#f2a600", "persistence": P2.INK2}
CUR = -3


# ------------------------------------------------------------------------------------- data helpers
def stack(days, trip, blocks):
    Xs, ys = [], []
    for d, (i, a, b) in zip(days, trip):
        X, y = TFC.assemble(d, i, a, b, blocks)
        Xs.append(X)
        ys.append(y)
    return np.vstack(Xs), np.concatenate(ys).astype(np.float32)


def dataset(X, y, names, reference=None):
    ds_params = {k: P2.BASE[k] for k in ("max_bin", "feature_pre_filter", "verbose")}
    ds = lgb.Dataset(X, y, init_score=X[:, CUR].astype(np.float64), feature_name=names, reference=reference,
                     free_raw_data=True, params=ds_params)
    return ds.construct()


def predict_full(day, blocks, correction):
    """Predictions (bps) for every (h, snapshot, q): current_cost_bps + correction(X)."""
    out = np.empty(day.y.shape)
    n, Q = day.n, len(day.quantities)
    i, b = np.divmod(np.arange(n * Q), Q)
    for a in range(len(day.horizons)):
        X, _ = TFC.assemble(day, i, np.full(i.size, a), b, blocks)
        out[a] = (correction(X) + X[:, CUR]).reshape(n, Q)
    return out


def lgbm_corr(booster, num_iteration=None):
    return lambda X: booster.predict(X, num_iteration=num_iteration, num_threads=8)


# ------------------------------------------------------------------------------------------ metrics
def _m(pred, y, cur, usd):
    e, dp, da = pred - y, pred - cur, y - cur
    eu = e * usd
    with np.errstate(invalid="ignore", divide="ignore"):
        var_p = np.var(dp)
        cov = np.mean((dp - dp.mean()) * (da - da.mean()))
        corr = cov / np.sqrt(var_p * np.var(da)) if var_p > 0 else np.nan
    imp_act, imp_pred = y > cur, pred > cur
    nontie = y != cur
    return {"n": int(e.size), "mae_bps": float(np.mean(np.abs(e))), "rmse_bps": float(np.sqrt(np.mean(e ** 2))),
            "bias_bps": float(np.mean(e)), "mae_usd": float(np.mean(np.abs(eu))),
            "rmse_usd": float(np.sqrt(np.mean(eu ** 2))), "bias_usd": float(np.mean(eu)),
            "dir_acc": float((imp_pred == imp_act).mean()),
            "dir_acc_nonties": float((imp_pred[nontie] == imp_act[nontie]).mean()),
            "majority_dir_acc": float(max(imp_act.mean(), 1 - imp_act.mean())),
            # change in proceeds relative to persistence, delta = y - current_cost
            "change_r2": float(1 - np.mean(e ** 2) / np.mean(da ** 2)),
            "change_corr": float(corr), "change_slope": float(cov / var_p) if var_p > 0 else np.nan,
            "change_mae_bps_nonzero": float(np.mean(np.abs(e[nontie]))),
            "pred_change_mean_abs_bps": float(np.mean(np.abs(dp))),
            "actual_change_mean_abs_bps": float(np.mean(np.abs(da)))}


def evaluate(day, preds):
    """preds: {model: (H, n, Q)}. Identical eligible set for all models. Returns long tables."""
    cur = np.broadcast_to(day.cur_cost[None], day.y.shape).astype(float)
    mask = day.fut_full & np.isfinite(cur)
    usd = np.broadcast_to(np.asarray(day.quantities, float)[None, None, :] * day.bid[None, :, None] / 1e4,
                          day.y.shape)
    overall, by_h, by_q, by_hq = [], [], [], []
    for name, p in preds.items():
        overall.append({"model": name, **_m(p[mask], day.y[mask], cur[mask], usd[mask])})
        for a, h in enumerate(day.horizons):
            s = mask[a]
            by_h.append({"model": name, "h": h, **_m(p[a][s], day.y[a][s], cur[a][s], usd[a][s])})
            for b, q in enumerate(day.quantities):
                sb = s[:, b]
                by_hq.append({"model": name, "h": h, "q": q,
                              **_m(p[a][:, b][sb], day.y[a][:, b][sb], cur[a][:, b][sb], usd[a][:, b][sb])})
        for b, q in enumerate(day.quantities):
            s = mask[:, :, b]
            by_q.append({"model": name, "q": q, **_m(p[:, :, b][s], day.y[:, :, b][s], cur[:, :, b][s],
                                                     usd[:, :, b][s])})
    tabs = [pd.DataFrame(t) for t in (overall, by_h, by_q, by_hq)]
    for t, keys in zip(tabs, ([], ["h"], ["q"], ["h", "q"])):
        ref = t[t.model == "persistence"].set_index(keys)[["mae_bps", "rmse_bps"]] if keys else \
            t[t.model == "persistence"][["mae_bps", "rmse_bps"]].iloc[0]
        if keys:
            r = t.join(ref.add_suffix("_pers"), on=keys)
            t["mae_improvement_pct"] = 100 * (1 - r["mae_bps"] / r["mae_bps_pers"])
            t["rmse_improvement_pct"] = 100 * (1 - r["rmse_bps"] / r["rmse_bps_pers"])
        else:
            t["mae_improvement_pct"] = 100 * (1 - t["mae_bps"] / ref["mae_bps"])
            t["rmse_improvement_pct"] = 100 * (1 - t["rmse_bps"] / ref["rmse_bps"])
    return tabs, int(mask.sum())


# ----------------------------------------------------------------------------------------- fitting
def fit_ridge(days, trip, es_X=None, es_y=None, alpha=None):
    """Ridge on the 'temporal' feature set; alpha chosen on early-stopping rows if not given."""
    X, y = stack(days, trip, TFC.FEATURE_SETS["temporal"])
    mean, scale = TFC.RidgeBackend.moments(X)
    stats = TFC.fit_ridge_stats(X, y, PF.HORIZONS, mean, scale)
    del X, y
    if alpha is not None:
        return TFC.solve_ridge(stats, alpha, mean, scale, PF.HORIZONS), alpha, []
    rows, best = [], None
    for al in ALPHAS:
        m = TFC.solve_ridge(stats, al, mean, scale, PF.HORIZONS)
        p = m.predict(es_X) + es_X[:, CUR]
        r = {"alpha": al, "val_rmse_bps": float(np.sqrt(np.mean((p - es_y) ** 2))),
             "val_mae_bps": float(np.mean(np.abs(p - es_y)))}
        rows.append(r)
        if best is None or r["val_rmse_bps"] < best[1]["val_rmse_bps"]:
            best = (m, r)
    return best[0], best[1]["alpha"], rows


def fit_lgbm(days, trip, blocks, names, es=None, params=None, rounds=None):
    """With `es` = (X, y): grid search with early stopping; else fixed params / rounds."""
    X, y = stack(days, trip, blocks)
    dtr = dataset(X, y, names)
    del X, y
    if es is None:
        return lgb.train({**params}, dtr, num_boost_round=max(rounds, 1)), None, []
    des = dataset(es[0], es[1], names, reference=dtr)
    rows, best = [], None
    for g in P2.GRID:
        params = {**P2.BASE, **g}
        t0 = time.perf_counter()
        b = lgb.train(params, dtr, num_boost_round=MAX_ROUNDS, valid_sets=[des], valid_names=["val"],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        r = {**g, "best_iteration": b.best_iteration, "val_rmse_bps": float(np.sqrt(b.best_score["val"]["l2"])),
             "val_mae_bps": float(b.best_score["val"]["l1"]), "train_seconds": time.perf_counter() - t0}
        print("   ", r, flush=True)
        rows.append(r)
        if best is None or r["val_rmse_bps"] < best[1]["val_rmse_bps"]:
            best = (b, r, params)
    return best[0], (best[1], best[2]), rows


# ----------------------------------------------------------------------------------------- checks
def check_saved_matrix(model_dir, day, pred, n_snap=60, seed=1):
    f = TFC.TemporalProceedsForecaster.load(model_dir)
    ev = "event" in f.blocks
    rng = np.random.default_rng(seed)
    q = np.asarray(day.quantities, float)
    worst, worst_pers = 0.0, 0.0
    for i in rng.choice(day.n, n_snap, replace=False):
        hist = TFC.BookHistory.from_day(day.date, int(day.t[i]), with_events=ev)
        live = f.predict_matrix(hist, PF.HORIZONS, PF.QUANTITIES)
        offline = q[None, :] * day.bid[i] * (1 + pred[:, i, :] / 1e4)
        no_base = q[None, :] * day.bid[i] * (1 + (pred[:, i, :] - day.cur_cost[i][None, :]) / 1e4)
        worst = max(worst, float(np.max(np.abs(live - offline))))
        worst_pers = max(worst_pers, float(np.max(np.abs(live - no_base))))
    return {"max_abs_diff_usd_vs_offline": worst, "max_abs_diff_usd_if_base_omitted": worst_pers}


def latency(model_dir, day, reps=200):
    f = TFC.TemporalProceedsForecaster.load(model_dir)
    ev = "event" in f.blocks
    hists = [TFC.BookHistory.from_day(day.date, int(t), with_events=ev) for t in day.t[:: day.n // reps][:reps]]
    t0 = time.perf_counter()
    for h in hists:
        f.predict_matrix(h, PF.HORIZONS, PF.QUANTITIES)
    return 1e3 * (time.perf_counter() - t0) / len(hists)


# ------------------------------------------------------------------------------------------- plots
def plots(by_h, by_q, by_hq, lodo, day, preds, best, imp, out):
    out.mkdir(parents=True, exist_ok=True)
    shown = [m for m in MODELS if m != "persistence"]
    for df, x, fname, xl in ((by_h, "h", "1_improvement_vs_horizon.png", "horizon h (s)"),
                             (by_q, "q", "2_improvement_vs_quantity.png", "sell quantity q (shares)")):
        fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
        for ax, col in zip(axs, ("mae_improvement_pct", "rmse_improvement_pct")):
            ax.axhline(0, color=P2.INK2, lw=1)
            for m in shown:
                d = df[df.model == m]
                ax.plot(d[x], d[col], color=COLORS[m], marker="o", ms=3, label=m)
            ax.set_xlabel(xl)
            ax.set_ylabel(("MAE" if "mae" in col else "RMSE") + " improvement over persistence (%)")
        axs[0].legend(fontsize=7)
        fig.suptitle("Validation day 2019-07-30, all eligible examples", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / fname)
        plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, col in zip(axs, ("mae_improvement_pct", "rmse_improvement_pct")):
        M = by_hq[by_hq.model == best].pivot(index="q", columns="h", values=col).sort_index(ascending=False)
        lim = max(np.nanmax(np.abs(M.to_numpy())), 0.5)
        im = ax.imshow(M.to_numpy(), aspect="auto", cmap=P2.DIV, norm=TwoSlopeNorm(0, -lim, lim))
        ax.set_xticks(range(M.shape[1]), M.columns)
        ax.set_yticks(range(M.shape[0]), M.index)
        ax.grid(False)
        for (r, c), v in np.ndenumerate(M.to_numpy()):
            ax.text(c, r, f"{v:.1f}", ha="center", va="center", fontsize=5.5, color=P2.INK)
        ax.set_title(f"{best}: {'MAE' if 'mae' in col else 'RMSE'} improvement (%)")
        ax.set_xlabel("horizon h (s)")
        plt.colorbar(im, ax=ax, shrink=.85)
    axs[0].set_ylabel("sell quantity q")
    fig.tight_layout()
    fig.savefig(out / "3_improvement_heatmap_best.png")
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    days = list(dict.fromkeys(lodo["held_out"]))
    w = 0.8 / len(shown)
    for ax, col in zip(axs, ("mae_improvement_pct", "rmse_improvement_pct")):
        ax.axhline(0, color=P2.INK2, lw=1)
        for k, m in enumerate(shown):
            d = lodo[lodo.model == m].set_index("held_out").loc[days]
            ax.bar(np.arange(len(days)) + (k - (len(shown) - 1) / 2) * w, d[col], width=w * 0.9,
                   color=COLORS[m], label=m)
        ax.set_xticks(range(len(days)), [f"held out {d}" for d in days])
        ax.set_ylabel(("MAE" if "mae" in col else "RMSE") + " improvement over persistence (%)")
        ax.grid(axis="x", visible=False)
    axs[0].legend(fontsize=7)
    fig.suptitle("Leave-one-day-out over the development days (fixed hyper-parameters)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "4_leave_one_day_out.png")
    plt.close(fig)

    cur = np.broadcast_to(day.cur_cost[None], day.y.shape)
    mask = day.fut_full & np.isfinite(cur)
    rng = np.random.default_rng(0)
    idx = rng.choice(mask.sum(), size=min(300_000, mask.sum()), replace=False)
    da = (day.y - cur)[mask][idx]
    dp = (preds[best] - cur)[mask][idx]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    lo, hi = np.percentile(da, [0.5, 99.5])
    plo, phi = np.percentile(dp, [0.5, 99.5])
    axs[0].hexbin(dp, da, gridsize=70, extent=(plo, phi, lo, hi), bins="log", cmap=P2.SEQ, mincnt=1)
    axs[0].set_xlabel("predicted change vs persistence (bps)")
    axs[0].set_ylabel("actual change vs persistence (bps)")
    axs[0].set_title(f"{best}: change in proceeds (300k sample)")
    edges = np.unique(np.percentile(dp, np.linspace(0, 100, 21)))
    k = np.clip(np.digitize(dp, edges[1:-1]), 0, len(edges) - 2)
    xs = np.array([dp[k == j].mean() for j in range(len(edges) - 1)])
    ys = np.array([da[k == j].mean() for j in range(len(edges) - 1)])
    axs[1].plot([xs.min(), xs.max()], [xs.min(), xs.max()], color=P2.INK2, ls="--", lw=1, label="perfect calibration")
    axs[1].plot(xs, ys, color=COLORS[best], marker="o", ms=4, label="mean actual change by ventile of prediction")
    axs[1].set_xlabel("predicted change (bps)")
    axs[1].set_ylabel("mean actual change (bps)")
    axs[1].set_title("Calibration of the predicted change")
    axs[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "5_change_calibration_best.png")
    plt.close(fig)

    top = imp.head(25).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    gcol = {"snapshot": "#257de0", "temporal": "#00b894", "dcost": "#f47230", "event": "#f2a600",
            "request": P2.INK2}
    ax.barh(top["feature"], top["gain_share"], color=[gcol[g] for g in top["group"]], height=.7)
    for g, c in gcol.items():
        ax.barh([], [], color=c, label=g)
    ax.legend(fontsize=7, loc="lower right")
    ax.set_xlabel("share of total split gain")
    ax.set_title(f"Feature importance, {imp.attrs['model']} (top 25)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out / "6_feature_importance.png")
    plt.close(fig)


def importance(booster, names, day, model):
    groups = {}
    for blk in TFC.BLOCKS:
        for n in day.names((blk,))[:-3]:
            groups[n] = blk
    imp = pd.DataFrame({"feature": names, "gain": booster.feature_importance("gain"),
                        "splits": booster.feature_importance("split")})
    imp["group"] = [groups.get(n, "request") for n in names]
    imp["gain_share"] = imp["gain"] / max(imp["gain"].sum(), 1e-12)
    imp = imp.sort_values("gain", ascending=False).reset_index(drop=True)
    imp.attrs["model"] = model
    return imp


# ---------------------------------------------------------------------------------------------- main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    timing, checks = {}, {}
    t0 = time.perf_counter()
    days = {d: TFC.make_temporal_day(d) for d in T.DEV_DAYS}             # test days never loaded
    timing["make_days_s"] = time.perf_counter() - t0
    val = days[VAL_DAY]
    tr_days = [days[d] for d in TRAIN_DAYS]
    trip_tr = [PF.sample_triples(d.base, K_TRAIN, SEED + k) for k, d in enumerate(tr_days)]
    trip_es = [PF.sample_triples(val.base, K_ES, SEED + 100)]
    names = {fs: val.names(TFC.FEATURE_SETS[fs]) for fs in TFC.FEATURE_SETS}
    print({fs: len(n) for fs, n in names.items()}, "train rows", sum(len(t[0]) for t in trip_tr), flush=True)

    # ---- ridge (validation model) ----
    t0 = time.perf_counter()
    Xes_r, yes_r = stack([val], trip_es, TFC.FEATURE_SETS["temporal"])
    ridge, alpha, ridge_rows = fit_ridge(tr_days, trip_tr, Xes_r, yes_r)
    del Xes_r, yes_r
    timing["ridge_fit_s"] = time.perf_counter() - t0
    pd.DataFrame(ridge_rows).to_csv(OUT / "ridge_alpha_search.csv", index=False)
    print("ridge alpha", alpha, ridge_rows, flush=True)
    base_cfg = {"horizons": list(PF.HORIZONS), "quantities": list(PF.QUANTITIES),
                "target": "1e4 * (R_{t+h}(q) / (q * best_bid_t) - 1), fully fillable future sales only",
                "k_train": K_TRAIN, "k_es": K_ES, "seed": SEED, "window": list(T.ANALYSIS_WINDOW),
                "predict_threads": 1, "residual": True, "history_seconds": 31}
    ridge_cfg = {**base_cfg, "blocks": list(TFC.FEATURE_SETS["temporal"]), "feature_names": names["temporal"],
                 "alpha": alpha}
    TFC.TemporalProceedsForecaster(ridge, {**ridge_cfg, "train_days": list(TRAIN_DAYS), "role": "validation"}).save(
        Path("models") / f"{RIDGE[2]}_train2days")

    # ---- LightGBM (validation models) ----
    lgbm_val, hp_rows = {}, []
    for model, (fs, _) in LGBM_MODELS.items():
        print(model, flush=True)
        t0 = time.perf_counter()
        Xes, yes = stack([val], trip_es, TFC.FEATURE_SETS[fs])
        booster, (chosen, params), rows = fit_lgbm(tr_days, trip_tr, TFC.FEATURE_SETS[fs], names[fs], es=(Xes, yes))
        # check 1: LightGBM's own validation score includes the persistence base (init_score)
        p_own = booster.predict(Xes, num_threads=8) + Xes[:, CUR]
        checks[f"{model}_val_l2_lightgbm"] = float(booster.best_score["val"]["l2"])
        checks[f"{model}_val_l2_recomputed_with_base"] = float(np.mean((p_own - yes) ** 2))
        checks[f"{model}_val_l2_recomputed_without_base"] = float(np.mean((p_own - Xes[:, CUR] - yes) ** 2))
        del Xes, yes
        timing[f"{model}_search_s"] = time.perf_counter() - t0
        hp_rows += [{"model": model, **r} for r in rows]
        lgbm_val[model] = (booster, chosen, params)
        cfg = {**base_cfg, "blocks": list(TFC.FEATURE_SETS[fs]), "feature_names": names[fs], "params": params,
               "num_boost_round": chosen["best_iteration"]}
        TFC.lgbm_forecaster(booster, {**cfg, "train_days": list(TRAIN_DAYS), "role": "validation"}).save(
            Path("models") / f"{LGBM_MODELS[model][1]}_train2days")
    pd.DataFrame(hp_rows).to_csv(OUT / "hyperparameter_search.csv", index=False)

    # ---- validation predictions, identical examples ----
    snap = PF.LGBMProceedsForecaster.load(SNAPSHOT_MODEL)
    t0 = time.perf_counter()
    preds = {"persistence": np.broadcast_to(val.cur_cost[None], val.y.shape).astype(float),
             "snapshot_lgbm": predict_full(val, ("snapshot",), lgbm_corr(snap.booster)),
             "ridge_temporal": predict_full(val, TFC.FEATURE_SETS["temporal"], ridge.predict)}
    for model, (fs, _) in LGBM_MODELS.items():
        preds[model] = predict_full(val, TFC.FEATURE_SETS[fs], lgbm_corr(lgbm_val[model][0]))
    timing["predict_val_all_models_s"] = time.perf_counter() - t0
    (overall, by_h, by_q, by_hq), n_eval = evaluate(val, preds)
    overall.to_csv(OUT / "val_metrics_overall.csv", index=False)
    by_h.to_csv(OUT / "val_metrics_by_h.csv", index=False)
    by_q.to_csv(OUT / "val_metrics_by_q.csv", index=False)
    by_hq.to_csv(OUT / "val_metrics_by_h_q.csv", index=False)
    print(overall[["model", "mae_bps", "rmse_bps", "mae_improvement_pct", "rmse_improvement_pct", "dir_acc",
                   "change_r2", "change_corr"]].to_string(), flush=True)

    # check 2: saved validation models, reloaded, through the live BookHistory interface
    for model, sub in ((RIDGE[0], RIDGE[2]), *((m, LGBM_MODELS[m][1]) for m in LGBM_MODELS)):
        checks[f"{model}_saved_inference"] = check_saved_matrix(Path("models") / f"{sub}_train2days", val, preds[model])
    shapes = {m: P2.shape_checks(val.base, preds[m]) for m in MODELS if m not in ("persistence",)}
    best = overall[overall.model != "persistence"].sort_values("rmse_bps")["model"].iloc[0]
    best_lgbm = min(LGBM_MODELS, key=lambda m: float(overall.set_index("model").loc[m, "rmse_bps"]))
    imp = importance(lgbm_val[best_lgbm][0], names[LGBM_MODELS[best_lgbm][0]], val, best_lgbm)
    imp.to_csv(OUT / "feature_importance.csv", index=False)
    group_imp = {m: importance(lgbm_val[m][0], names[LGBM_MODELS[m][0]], val, m).groupby("group")["gain_share"].sum()
                 .to_dict() for m in LGBM_MODELS}
    for m, sub in ((RIDGE[0], RIDGE[2]), *((m, LGBM_MODELS[m][1]) for m in LGBM_MODELS)):
        timing[f"{m}_predict_matrix_10x15_ms"] = latency(Path("models") / f"{sub}_train2days", val)

    # ---- leave-one-day-out (diagnostic; fixed hyper-parameters and rounds) ----
    lodo_rows = []
    snap_params, snap_rounds = snap.config["params"], snap.config["num_boost_round"]
    for k, held in enumerate(T.DEV_DAYS):
        t0 = time.perf_counter()
        fit_days = [days[d] for d in T.DEV_DAYS if d != held]
        trip = [PF.sample_triples(d.base, K_TRAIN, SEED + 10 * k + j) for j, d in enumerate(fit_days)]
        hd = days[held]
        p = {"persistence": np.broadcast_to(hd.cur_cost[None], hd.y.shape).astype(float)}
        b, _, _ = fit_lgbm(fit_days, trip, ("snapshot",), hd.names(("snapshot",)), params=snap_params,
                           rounds=snap_rounds)
        p["snapshot_lgbm"] = predict_full(hd, ("snapshot",), lgbm_corr(b))
        r, _, _ = fit_ridge(fit_days, trip, alpha=alpha)
        p["ridge_temporal"] = predict_full(hd, TFC.FEATURE_SETS["temporal"], r.predict)
        for model, (fs, _) in LGBM_MODELS.items():
            _, chosen, params = lgbm_val[model]
            b, _, _ = fit_lgbm(fit_days, trip, TFC.FEATURE_SETS[fs], names[fs], params=params,
                               rounds=chosen["best_iteration"])
            p[model] = predict_full(hd, TFC.FEATURE_SETS[fs], lgbm_corr(b))
        (ov, *_), _ = evaluate(hd, p)
        ov.insert(0, "held_out", held)
        ov.insert(1, "fit_days", "+".join(d for d in T.DEV_DAYS if d != held))
        lodo_rows.append(ov)
        del p
        print("LODO", held, ov[["model", "mae_improvement_pct", "rmse_improvement_pct"]].to_string(), flush=True)
        timing[f"lodo_{held}_s"] = time.perf_counter() - t0
    lodo = pd.concat(lodo_rows)
    lodo.to_csv(OUT / "leave_one_day_out.csv", index=False)

    plots(by_h, by_q, by_hq, lodo, val, preds, best, imp, OUT / "plots")

    # ---- final refit on all development days, fixed hyper-parameters / rounds ----
    t0 = time.perf_counter()
    trip_all = [PF.sample_triples(days[d].base, K_TRAIN, SEED + 7 + k) for k, d in enumerate(T.DEV_DAYS)]
    all_days = [days[d] for d in T.DEV_DAYS]
    r, _, _ = fit_ridge(all_days, trip_all, alpha=alpha)
    TFC.TemporalProceedsForecaster(r, {**ridge_cfg, "train_days": list(T.DEV_DAYS), "role": "final"}).save(
        Path("models") / RIDGE[2])
    for model, (fs, sub) in LGBM_MODELS.items():
        _, chosen, params = lgbm_val[model]
        X, y = stack(all_days, trip_all, TFC.FEATURE_SETS[fs])
        ds = dataset(X, y, names[fs])
        # check 3: the refit dataset carries the persistence base as init_score
        checks[f"{model}_final_init_score_equals_current_cost"] = bool(np.array_equal(
            ds.get_init_score(), X[:, CUR].astype(np.float64)))
        final = lgb.train(params, ds, num_boost_round=max(chosen["best_iteration"], 1))
        pf = final.predict(X, num_threads=8) + X[:, CUR]
        checks[f"{model}_final_insample_mse"] = float(np.mean((pf - y) ** 2))
        checks[f"{model}_final_insample_mse_persistence"] = float(np.mean((X[:, CUR] - y) ** 2))
        cfg = {**base_cfg, "blocks": list(TFC.FEATURE_SETS[fs]), "feature_names": names[fs], "params": params,
               "num_boost_round": chosen["best_iteration"], "train_days": list(T.DEV_DAYS), "role": "final"}
        TFC.lgbm_forecaster(final, cfg).save(Path("models") / sub)
        # reloaded final model == in-memory final model (base added at inference)
        f2 = TFC.TemporalProceedsForecaster.load(Path("models") / sub)
        sel = np.random.default_rng(3).choice(len(X), 5000, replace=False)
        checks[f"{model}_final_reload_max_abs_diff_bps"] = float(np.max(np.abs(f2.predict_norm(X[sel]) - pf[sel])))
        del X, y, ds
    timing["final_refit_s"] = time.perf_counter() - t0
    timing["model_dir_kb"] = {p.name: sum(f.stat().st_size for f in p.iterdir()) / 1e3
                              for p in Path("models").iterdir() if p.name.startswith("temporal")}

    summary = {"train_days": TRAIN_DAYS, "val_day": VAL_DAY, "k_train": K_TRAIN, "k_es": K_ES,
               "train_rows": int(sum(len(t[0]) for t in trip_tr)), "es_rows": int(len(trip_es[0][0])),
               "n_eval_examples": n_eval, "n_features": {fs: len(n) for fs, n in names.items()},
               "ridge_alpha": alpha, "chosen": {m: lgbm_val[m][1] for m in LGBM_MODELS},
               "best_model_by_val_rmse": best, "overall": overall.to_dict(orient="records"),
               "group_importance": group_imp, "checks": checks, "shape_checks": shapes, "timing": timing}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps({k: summary[k] for k in ("chosen", "ridge_alpha", "best_model_by_val_rmse", "checks",
                                              "group_importance", "timing")}, indent=1, default=float))


if __name__ == "__main__":
    main()
