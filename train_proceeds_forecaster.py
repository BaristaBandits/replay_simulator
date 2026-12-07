"""Train and validate the joint execution-proceeds forecaster (LightGBM vs persistence).

    python build_forecast_dataset.py        # once: per-second book snapshots for the dev days
    python train_proceeds_forecaster.py

Split: train 2019-01-30 + 2019-03-27; validate 2019-07-30 (hyper-parameters, early stopping,
all reported metrics); the test days 2019-10-30 and 2020-01-30 are never loaded. The chosen
configuration is then refit on all three development days with the early-stopped number of
rounds and saved to models/proceeds_lgbm/.

Sampling: each training snapshot contributes K_TRAIN (h, q) pairs drawn uniformly without
replacement from the 150 (seeded); early stopping uses K_ES pairs per validation snapshot.
Reported validation metrics use EVERY eligible (snapshot, h, q) of the validation day.
"""
import json
from pathlib import Path
import time

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lobster_replay import features as FE  # noqa: E402
from lobster_replay import proceeds_forecaster as PF  # noqa: E402
from lobster_replay import targets as T  # noqa: E402

TRAIN_DAYS, VAL_DAY = T.DEV_DAYS[:2], T.DEV_DAYS[2]
K_TRAIN, K_ES, SEED = 40, 15, 20190730
OUT = Path("outputs/proceeds_forecaster")
MODEL_DIR, VAL_MODEL_DIR = Path("models/proceeds_lgbm"), Path("models/proceeds_lgbm_train2days")

BASE = dict(objective="regression", metric=["l2", "l1"], learning_rate=0.05, feature_fraction=0.8,
            bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, max_bin=255, num_threads=8, verbose=-1,
            seed=SEED, deterministic=True, force_row_wise=True,
            feature_pre_filter=False)
BASE["boost_from_average"] = False                      # start exactly at persistence (init_score)
GRID = [dict(num_leaves=15, min_data_in_leaf=2000), dict(num_leaves=31, min_data_in_leaf=500),
        dict(num_leaves=63, min_data_in_leaf=1000), dict(num_leaves=127, min_data_in_leaf=1000)]
CUR = -3                                                 # column of current_cost_bps in assemble()

BLUE, ORANGE, INK, INK2, GRIDC = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
SEQ = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#b3262a", "#f08a8b", "#efefef", "#519ced", "#0e3d7e"])
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 130, "font.size": 9, "axes.titlesize": 10,
                     "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                     "grid.color": GRIDC, "grid.linewidth": .6, "axes.spines.top": False,
                     "axes.spines.right": False, "lines.linewidth": 2, "legend.frameon": False})


def stack(days, per, seed):
    Xs, ys = [], []
    for k, d in enumerate(days):
        X, y = PF.assemble(d, *PF.sample_triples(d, per, seed + k))
        Xs.append(X)
        ys.append(y)
    return np.vstack(Xs), np.concatenate(ys).astype(np.float32)


def predict_full(model, day):
    """Predictions for every (h, snapshot, q) of a day, shape (H, n, Q), chunked by h."""
    out = np.empty(day.y.shape)
    n, Q = day.n, len(day.quantities)
    i, b = np.divmod(np.arange(n * Q), Q)
    for a in range(len(day.horizons)):
        X, _ = PF.assemble(day, i, np.full(i.size, a), b)
        out[a] = (model.predict(X, num_threads=8) + X[:, CUR]).reshape(n, Q)
    return out


def summarise(err_l, err_p, err_l_d, err_p_d, imp_act, imp_l):
    def m(e):
        return np.mean(np.abs(e)), np.sqrt(np.mean(e ** 2)), np.mean(e)
    (al, rl, bl), (ap, rp, bp) = m(err_l), m(err_p)
    (ald, rld, bld), (apd, rpd, bpd) = m(err_l_d), m(err_p_d)
    return {"n": int(err_l.size),
            "lgbm_mae_bps": al, "lgbm_rmse_bps": rl, "lgbm_bias_bps": bl,
            "pers_mae_bps": ap, "pers_rmse_bps": rp, "pers_bias_bps": bp,
            "lgbm_mae_usd": ald, "lgbm_rmse_usd": rld, "lgbm_bias_usd": bld,
            "pers_mae_usd": apd, "pers_rmse_usd": rpd, "pers_bias_usd": bpd,
            "mae_improvement_pct": 100 * (1 - al / ap), "rmse_improvement_pct": 100 * (1 - rl / rp),
            "p_actual_improve": float(imp_act.mean()),
            "lgbm_dir_acc": float((imp_l == imp_act).mean()),
            "pers_dir_acc": float((~imp_act).mean()),
            "majority_class_dir_acc": float(max(imp_act.mean(), 1 - imp_act.mean()))}


def evaluate(day, pred):
    cur = np.broadcast_to(day.cur_cost[None], day.y.shape)
    mask = day.fut_full & np.isfinite(cur)                 # identical eligible set for both models
    qv = np.asarray(day.quantities, float)[None, None, :]
    dollars = qv * day.bid[None, :, None] / 1e4            # $ per bp of normalised target
    el, ep = pred - day.y, cur - day.y
    imp_act, imp_l = day.y > cur, pred > cur

    def block(sel):
        return summarise(el[sel], ep[sel], (el * dollars)[sel], (ep * dollars)[sel], imp_act[sel], imp_l[sel])
    overall = block(mask)
    nontie = mask & (day.y != cur)
    overall["p_tie"] = float(1 - nontie.sum() / mask.sum())
    overall["lgbm_sign_acc_nonties"] = float((imp_l[nontie] == imp_act[nontie]).mean())
    rows = []
    for a, h in enumerate(day.horizons):
        for b, q in enumerate(day.quantities):
            sel = np.zeros_like(mask)
            sel[a, :, b] = mask[a, :, b]
            rows.append({"h": h, "q": q, **block(sel)})
    by_h = [{"h": h, **block(mask & (np.arange(len(day.horizons))[:, None, None] == a))}
            for a, h in enumerate(day.horizons)]
    by_q = [{"q": q, **block(mask & (np.arange(len(day.quantities))[None, None, :] == b))}
            for b, q in enumerate(day.quantities)]
    excluded = {"eligible": int(mask.sum()), "with_future": int(day.has_future.sum() * len(day.quantities)),
                "excluded_partial_future": int((~day.fut_full & day.has_future[:, :, None]).sum()),
                "excluded_partial_now_only": int((day.fut_full & ~np.isfinite(cur)).sum())}
    return overall, pd.DataFrame(rows), pd.DataFrame(by_h), pd.DataFrame(by_q), excluded


def shape_checks(day, pred):
    """Is the predicted revenue curve q -> R_hat(q) (with R_hat(0) = 0) increasing and concave?"""
    q = np.asarray(day.quantities, float)
    R = q[None, None, :] * day.bid[None, :, None] * (1 + pred.astype(float) / 1e4)
    R = np.concatenate([np.zeros(R.shape[:2] + (1,)), R], axis=2)
    marg = np.diff(R, axis=2) / np.diff(np.concatenate([[0], q]))[None, None, :]   # $/share per segment
    res = {"curves": int(marg.shape[0] * marg.shape[1]),
           "segments": int(marg.size),
           "non_increasing_segments": int((marg <= 0).sum()),
           "curves_with_non_increasing_segment": float((marg <= 0).any(axis=2).mean())}
    d2 = np.diff(marg, axis=2)                              # concave <=> marginal price non-increasing
    for tol, lab in ((0.0, "0"), (1e-4, "0.01c"), (1e-3, "0.1c"), (1e-2, "1c")):
        res[f"concavity_violating_pairs_tol_{lab}"] = float((d2 > tol).mean())
        res[f"curves_with_concavity_violation_tol_{lab}"] = float((d2 > tol).any(axis=2).mean())
    # the realised (labelled, fully filled) curves for reference
    Ra = q[None, None, :] * day.bid[None, :, None] * (1 + day.y.astype(float) / 1e4)
    full_curve = day.fut_full.all(axis=2)
    Ra = np.concatenate([np.zeros(Ra.shape[:2] + (1,)), Ra], axis=2)[full_curve]
    ma = np.diff(Ra, axis=1) / 100
    res["realised_curves_checked"] = int(full_curve.sum())
    for tol, lab in ((1e-9, "1e-9"), (1e-4, "0.01c")):
        res[f"realised_concavity_violating_pairs_tol_{lab}"] = float((np.diff(ma, axis=1) > tol).mean())
    # where on the curve the violations sit (pair index k: segment k+1 vs k, 0 = [0,100] vs [100,200])
    res["violation_rate_by_pair_tol_0"] = [float(x) for x in (d2 > 0).mean(axis=(0, 1))]
    return res


def latency(model, day, reps=300):
    t_all, ob = PF.load_book_snapshots(day.date)
    books = ob[np.searchsorted(t_all, day.t[:: max(1, day.n // reps)])][:reps]
    pers = PF.PersistenceForecaster()
    out = {}
    for name, f in (("lgbm", model), ("persistence", pers)):
        t0 = time.perf_counter()
        for r in books:
            f.predict_matrix(r, PF.HORIZONS, PF.QUANTITIES)
        out[f"{name}_predict_matrix_10x15_ms"] = 1e3 * (time.perf_counter() - t0) / len(books)
    return out


# ------------------------------------------------------------------------------------------- plots
def plots(day, pred, by_h, by_q, by_hq, booster, names, out):
    out.mkdir(parents=True, exist_ok=True)
    for df, x, fname, xl in ((by_h, "h", "1_mae_vs_horizon.png", "horizon h (s)"),
                             (by_q, "q", "2_mae_vs_quantity.png", "sell quantity q (shares)")):
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
        for ax, unit in zip(axs, ("bps", "usd")):
            ax.plot(df[x], df[f"pers_mae_{unit}"], color=ORANGE, marker="o", ms=3, label="persistence")
            ax.plot(df[x], df[f"lgbm_mae_{unit}"], color=BLUE, marker="o", ms=3, label="LightGBM")
            ax.set_xlabel(xl)
            ax.set_ylabel("MAE, " + ("bps of q·bid" if unit == "bps" else "$ proceeds"))
            ax.set_title(f"Validation MAE ({'normalised' if unit == 'bps' else 'dollars'})")
        axs[0].legend()
        fig.tight_layout()
        fig.savefig(out / fname)
        plt.close(fig)

    def heat(ax, M, title, cmap, norm=None, fmt="{:.2f}"):
        M = M.sort_index(ascending=False)
        im = ax.imshow(M.to_numpy(), aspect="auto", cmap=cmap, norm=norm)
        ax.set_xticks(range(M.shape[1]), M.columns)
        ax.set_yticks(range(M.shape[0]), M.index)
        ax.grid(False)
        hi = np.nanmax(np.abs(M.to_numpy()))
        for (r, c), v in np.ndenumerate(M.to_numpy()):
            ax.text(c, r, fmt.format(v), ha="center", va="center", fontsize=5.5,
                    color="#ffffff" if norm is None and v > 0.65 * hi else INK)
        ax.set_title(title)
        ax.set_xlabel("horizon h (s)")
        plt.colorbar(im, ax=ax, shrink=.85)

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
    heat(axs[0], by_hq.pivot(index="q", columns="h", values="lgbm_mae_bps"), "LightGBM MAE (bps)", SEQ)
    heat(axs[1], by_hq.pivot(index="q", columns="h", values="pers_mae_bps"), "Persistence MAE (bps)", SEQ)
    axs[0].set_ylabel("sell quantity q")
    fig.tight_layout()
    fig.savefig(out / "3_error_heatmap.png")
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, col, ttl in zip(axs, ("mae_improvement_pct", "rmse_improvement_pct"),
                            ("MAE improvement over persistence (%)", "RMSE improvement over persistence (%)")):
        M = by_hq.pivot(index="q", columns="h", values=col)
        lim = max(np.nanmax(np.abs(M.to_numpy())), 1)
        heat(ax, M, ttl, DIV, norm=TwoSlopeNorm(0, -lim, lim), fmt="{:.1f}")
    axs[0].set_ylabel("sell quantity q")
    fig.tight_layout()
    fig.savefig(out / "4_improvement_heatmap.png")
    plt.close(fig)

    cur = np.broadcast_to(day.cur_cost[None], day.y.shape)
    mask = day.fut_full & np.isfinite(cur)
    rng = np.random.default_rng(0)
    idx = rng.choice(mask.sum(), size=min(300_000, mask.sum()), replace=False)
    y, pl, pp = day.y[mask][idx], pred[mask][idx], cur[mask][idx]
    lo, hi = np.percentile(y, [0.5, 99.5])
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
    for ax, p, ttl in zip(axs, (pl, pp), ("LightGBM", "Persistence")):
        ax.hexbin(p, y, gridsize=70, extent=(lo, hi, lo, hi), bins="log", cmap=SEQ, mincnt=1)
        ax.plot([lo, hi], [lo, hi], color=INK2, lw=1, ls="--")
        ax.set_xlabel("predicted normalised proceeds (bps)")
        ax.set_title(f"{ttl}: actual vs predicted (validation, 300k sample)")
    axs[0].set_ylabel("actual normalised proceeds (bps)")
    fig.tight_layout()
    fig.savefig(out / "5_actual_vs_predicted.png")
    plt.close(fig)

    imp = pd.DataFrame({"feature": names, "gain": booster.feature_importance("gain"),
                        "splits": booster.feature_importance("split")}).sort_values("gain", ascending=False)
    imp["gain_share"] = imp["gain"] / imp["gain"].sum()
    top = imp.head(25).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 6.5))
    ax.barh(top["feature"], top["gain_share"], color=BLUE, height=.7)
    ax.set_xlabel("share of total split gain")
    ax.set_title("Feature importance (top 25, gain)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out / "6_feature_importance.png")
    plt.close(fig)
    return imp


# --------------------------------------------------------------------------------------------- main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    timing = {}
    t0 = time.perf_counter()
    days = {d: PF.make_day(d) for d in T.DEV_DAYS}          # test days are never loaded
    timing["make_days_s"] = time.perf_counter() - t0
    names = days[VAL_DAY].names + FE.REQUEST_FEATURES
    pd.concat([PF.exclusion_table(d) for d in days.values()]).to_csv(OUT / "exclusions.csv", index=False)

    t0 = time.perf_counter()
    Xtr, ytr = stack([days[d] for d in TRAIN_DAYS], K_TRAIN, SEED)
    Xes, yes = stack([days[VAL_DAY]], K_ES, SEED + 100)
    timing["assemble_s"] = time.perf_counter() - t0
    print(f"train rows {len(ytr):,} x {Xtr.shape[1]}  ({Xtr.nbytes / 1e6:.0f} MB); early-stop rows {len(yes):,}", flush=True)
    dtr = lgb.Dataset(Xtr, ytr, init_score=Xtr[:, CUR], feature_name=names, free_raw_data=False)
    des = lgb.Dataset(Xes, yes, init_score=Xes[:, CUR], reference=dtr, free_raw_data=False)
    pers_es = {"val_rmse_bps": float(np.sqrt(np.mean((Xes[:, CUR] - yes) ** 2))),
               "val_mae_bps": float(np.mean(np.abs(Xes[:, CUR] - yes)))}
    print("persistence on early-stop rows", pers_es, flush=True)

    hp, best = [], None
    for g in GRID:
        params = {**BASE, **g}
        t0 = time.perf_counter()
        b = lgb.train(params, dtr, num_boost_round=3000, valid_sets=[des], valid_names=["val"],
                      callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(500)])
        sec = time.perf_counter() - t0
        r = {**g, "best_iteration": b.best_iteration, "val_rmse_bps": float(np.sqrt(b.best_score["val"]["l2"])),
             "val_mae_bps": float(b.best_score["val"]["l1"]), "train_seconds": sec}
        hp.append(r)
        print(r, flush=True)
        if best is None or r["val_rmse_bps"] < best[0]["val_rmse_bps"]:
            best = (r, b, params)
    pd.DataFrame(hp + [{"num_leaves": "persistence", **pers_es}]).to_csv(OUT / "hyperparameter_search.csv", index=False)
    chosen, booster, params = best

    cfg = {"horizons": list(PF.HORIZONS), "quantities": list(PF.QUANTITIES), "feature_names": names,
           "target": "1e4 * (R_{t+h}(q) / (q * best_bid_t) - 1), fully fillable future sales only",
           "params": params, "num_boost_round": chosen["best_iteration"], "k_train": K_TRAIN, "k_es": K_ES,
           "seed": SEED, "window": list(T.ANALYSIS_WINDOW), "predict_threads": 1, "residual": True}
    val_model = PF.LGBMProceedsForecaster(booster, {**cfg, "train_days": list(TRAIN_DAYS), "role": "validation"})
    val_model.save(VAL_MODEL_DIR)

    t0 = time.perf_counter()
    pred = predict_full(booster, days[VAL_DAY])
    timing["predict_full_val_s"] = time.perf_counter() - t0
    timing["predict_full_val_rows"] = int(pred.size)
    overall, by_hq, by_h, by_q, excl = evaluate(days[VAL_DAY], pred)
    by_hq.to_csv(OUT / "val_metrics_by_h_q.csv", index=False)
    by_h.to_csv(OUT / "val_metrics_by_h.csv", index=False)
    by_q.to_csv(OUT / "val_metrics_by_q.csv", index=False)
    shapes = shape_checks(days[VAL_DAY], pred)
    imp = plots(days[VAL_DAY], pred, by_h, by_q, by_hq, booster, names, OUT / "plots")
    imp.to_csv(OUT / "feature_importance.csv", index=False)
    timing.update(latency(val_model, days[VAL_DAY]))

    # refit on all development days with the early-stopped number of rounds
    t0 = time.perf_counter()
    Xall, yall = stack([days[d] for d in T.DEV_DAYS], K_TRAIN, SEED + 7)
    final = lgb.train(params, lgb.Dataset(Xall, yall, init_score=Xall[:, CUR], feature_name=names),
                      num_boost_round=max(chosen["best_iteration"], 1))
    timing["final_fit_s"] = time.perf_counter() - t0
    timing["final_fit_rows"] = int(len(yall))
    PF.LGBMProceedsForecaster(final, {**cfg, "train_days": list(T.DEV_DAYS), "role": "final"}).save(MODEL_DIR)
    timing["model_file_mb"] = (MODEL_DIR / "model.txt").stat().st_size / 1e6

    summary = {"train_days": TRAIN_DAYS, "val_day": VAL_DAY, "chosen": chosen, "overall": overall,
               "eligibility": excl, "shape_checks": shapes, "timing": timing,
               "train_rows": int(len(ytr)), "es_rows": int(len(yes))}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps({k: summary[k] for k in ("chosen", "overall", "eligibility", "timing")}, indent=1, default=float))
    print(json.dumps(shapes, indent=1))


if __name__ == "__main__":
    main()
