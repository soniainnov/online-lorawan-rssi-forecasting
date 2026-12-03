"""EXP01 (RQ1) – static forecasters vs naive baselines and periodically updated models, per horizon.

Target x(t+h) per node, x = cfg["target"] (`rssi` or `margin`; see common/data.py for the causal convention).
Protocol (the paper):
- warm-up = first `warmup_days` of the series. Training pairs must have their target bin fully
  observed before the end of the warm-up.
- test = every issue time t >= end of warm-up (test-then-train; static models are never updated).
- all methods are scored on the SAME rows: target, x(t) and the seasonal-naive value all present.
Methods
- Persistence      : x(t+h) = x(t)
- Node mean        : mean of x for that node over the warm-up (static per-node level)
- Seasonal naive   : margin of the same time of day on the last observed day
- Static ridge     : ridge regression trained on the warm-up only (pooled over nodes, node one-hot)
- Static GBRT      : HistGradientBoosting trained on the warm-up only
- Periodic retrain : same GBRT, refit every `retrain_every_h` on all pairs observed so far
- Sliding window   : same GBRT, refit every `retrain_every_h` on the last `sliding_window_days`
Outputs (results/tables/): exp01_scores.csv, exp01_summary.csv, exp01_daily.csv,
exp01_predictions_seed0.csv; (results/logs/): exp01_env.json, exp01_gonogo.md;
(data/processed/): goldoni2022_<step>.csv.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from common.data import load_series, make_features
from common.env import environment

STATIC = ["Static ridge", "Static GBRT"]
UPDATED = ["Periodic retrain", "Sliding window"]


def _gbrt(cfg, seed):
    return HistGradientBoostingRegressor(random_state=seed, **cfg["models"]["gbrt"])


def _ridge(cfg):
    return make_pipeline(SimpleImputer(strategy="mean"), StandardScaler(), Ridge(**cfg["models"]["ridge"]))


def _retrained(cfg, seed, pool, test, X, y, target_end, step, window):
    """Refit at each retrain time r on pool rows whose target bin ended by r (and, if window, recent)."""
    every = pd.Timedelta(hours=cfg["protocol"]["retrain_every_h"])
    out = pd.Series(np.nan, index=test.index)
    r = test["time"].min()
    while r <= test["time"].max():
        block = test.index[(test["time"] >= r) & (test["time"] < r + every)]
        if len(block):
            ok = target_end <= r
            if window is not None:
                ok &= target_end > r - window
            model = _gbrt(cfg, seed).fit(X.loc[ok[ok].index], y.loc[ok[ok].index])
            out.loc[block] = model.predict(X.loc[block])
        r += every
    return out


def split(F, h, warm_end, step):
    """Training pool (target and x(t) observed), warm-up train set, common test set, target bin end."""
    pool = F[F[f"y_h{h}"].notna() & F["tgt_lag0h"].notna()]
    target_end = pool["time"] + pd.Timedelta(hours=h) + pd.Timedelta(step)
    train = pool[target_end <= warm_end]
    test = pool[(pool["time"] >= warm_end) & pool[f"sn_h{h}"].notna()]
    return pool, train, test, target_end


def _one_run(cfg, h, seed, pool, train, test, Xp, target_end, step, window):
    """All methods for one horizon and one seed; returns the long error table rows."""
    y_col = f"y_h{h}"
    with threadpool_limits(1):
        preds = {
            "Persistence": test["tgt_lag0h"],
            "Node mean": test["node"].map(train.groupby("node")[y_col].mean()),
            "Seasonal naive": test[f"sn_h{h}"],
            "Static ridge": pd.Series(_ridge(cfg).fit(Xp.loc[train.index], train[y_col])
                                      .predict(Xp.loc[test.index]), index=test.index),
            "Static GBRT": pd.Series(_gbrt(cfg, seed).fit(Xp.loc[train.index], train[y_col])
                                     .predict(Xp.loc[test.index]), index=test.index),
            "Periodic retrain": _retrained(cfg, seed, pool, test, Xp, pool[y_col], target_end, step, None),
            "Sliding window": _retrained(cfg, seed, pool, test, Xp, pool[y_col], target_end, step, window),
        }
    return pd.concat([pd.DataFrame({"method": m, "seed": seed, "horizon_h": h,
                                    "node": test["node"].to_numpy(), "time": test["time"].array,
                                    "y": test[y_col].to_numpy(), "yhat": yhat.to_numpy()})
                      for m, yhat in preds.items()], ignore_index=True)


def _rmse(e):
    return float(np.sqrt(np.mean(np.square(e))))


def run(cfg, root, seeds):
    t_start = time.time()
    step, snr_min = cfg["data"]["step"], cfg["data"]["snr_min_db"]
    horizons, P = cfg["horizons_h"], cfg["protocol"]
    tables, logs, proc = (root / cfg["output"][k] for k in ("tables", "logs", "processed"))
    for d in (tables, logs, proc):
        d.mkdir(parents=True, exist_ok=True)

    series = load_series(step, snr_min)
    series.to_csv(proc / f"goldoni2022_{step}.csv", index=False)
    F, feats = make_features(series, step, horizons, cfg["target"])
    warm_end = F["time"].min() + pd.Timedelta(days=P["warmup_days"])
    window = pd.Timedelta(days=P["sliding_window_days"])
    X = F[feats]
    print(f"EXP01: {F['node'].nunique()} nodes, {F['time'].nunique()} bins of {step}, "
          f"warm-up ends {warm_end}, seeds {seeds}")

    jobs, n_rows = [], {}
    for h in horizons:
        pool, train, test, target_end = split(F, h, warm_end, step)
        n_rows[h] = {"train": len(train), "test": len(test)}
        print(f"  h={h:>2} h: {len(train)} train pairs, {len(test)} test pairs")
        jobs += [(cfg, h, seed, pool, train, test, X.loc[pool.index], target_end, step, window)
                 for seed in seeds]

    # one process per (horizon, seed); each fit single-threaded (faster than threading on this data size)
    records = Parallel(n_jobs=min(len(jobs), cfg.get("n_jobs", -1)), verbose=5)(
        delayed(_one_run)(*j) for j in jobs)
    E = pd.concat(records, ignore_index=True)
    E["err"] = E["yhat"] - E["y"]
    assert E["err"].notna().all(), "missing predictions"
    E["day"] = ((E["time"] - warm_end) / pd.Timedelta(days=1)).astype(int)
    keys = ["method", "seed", "horizon_h"]

    scores = (E.groupby(keys + ["node"])["err"]
               .agg(n="size", MAE=lambda e: e.abs().mean(), RMSE=_rmse).reset_index())
    pooled = E.groupby(keys)["err"].agg(MAE=lambda e: e.abs().mean(), RMSE=_rmse).reset_index()
    summ = pooled.groupby(["method", "horizon_h"]).agg(
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
        RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"), n_seeds=("seed", "nunique")).reset_index()
    pers = summ[summ["method"] == "Persistence"].set_index("horizon_h")["RMSE_mean"]
    summ["skill_RMSE_vs_persistence"] = 1 - summ["RMSE_mean"] / summ["horizon_h"].map(pers)
    daily = (E.groupby(keys + ["day"])
              .agg(date=("time", "min"), n=("err", "size"),
                   MAE=("err", lambda e: e.abs().mean()), RMSE=("err", _rmse)).reset_index())
    daily["date"] = daily["date"].dt.floor("D").dt.date

    scores.round(4).to_csv(tables / "exp01_scores.csv", index=False)
    summ.round(4).to_csv(tables / "exp01_summary.csv", index=False)
    daily.round(4).to_csv(tables / "exp01_daily.csv", index=False)
    E[E["seed"] == seeds[0]].drop(columns=["err", "day"]).round({"y": 4, "yhat": 4}).to_csv(
        tables / "exp01_predictions_seed0.csv", index=False)

    _gonogo(E, summ, P, cfg["target"], logs / "exp01_gonogo.md")
    (logs / "exp01_env.json").write_text(json.dumps(dict(
        env=environment(), config=cfg, seeds=seeds, warmup_end=str(warm_end), rows=n_rows,
        features=feats, runtime_s=round(time.time() - t_start, 1),
        notes=["Seasonal naive equals persistence at h = 24 h by construction.",
               "Ridge and HistGradientBoosting without early stopping are deterministic: "
               "seed std is expected to be 0 for all methods in EXP01."]),
        indent=2, default=str))
    print(summ.round(3).to_string(index=False))
    print(f"EXP01 done in {time.time() - t_start:.0f} s")


def _gonogo(E, summ, P, target, path):
    """P1 go/no-go (the paper), computed from the scores only; wording is factual."""
    last = E["day"] >= E["day"].max() + 1 - P["gonogo_last_days"]
    tail = (E[last].groupby(["method", "seed", "horizon_h"])["err"].agg(_rmse)
            .groupby(["method", "horizon_h"]).mean().unstack("horizon_h"))
    s = summ.set_index(["method", "horizon_h"])["RMSE_mean"].unstack("horizon_h")
    learned = STATIC + UPDATED
    beats = {h: [m for m in learned if s.loc[m, h] < s.loc["Persistence", h]] for h in s.columns}
    degr = {h: tail.loc["Static GBRT", h] > min(tail.loc[m, h] for m in UPDATED) for h in tail.columns}
    lines = ["# EXP01 go/no-go check (generated by code/src/exp01/static_vs_naive.py)", "",
             "Source: results/tables/exp01_summary.csv, exp01_daily.csv", "",
             "## C1 – a learned model beats persistence (mean RMSE, whole test period) at >= 1 horizon"]
    lines += [f"- h = {h} h: {', '.join(beats[h]) or 'none'}" for h in s.columns]
    lines += [f"- **C1 met: {any(beats.values())}**", "",
              f"## C2 – static GBRT worse than an updated GBRT over the last {P['gonogo_last_days']} test days",
              "", f"RMSE (target = {target}, dB), mean over seeds:", "", tail.round(3).to_string(), ""]
    lines += [f"- h = {h} h: static worse than updated = {bool(v)}" for h, v in degr.items()]
    lines += [f"- **C2 met: {any(degr.values())}**", "",
              "These are mechanical checks; read them together with the daily RMSE curves before deciding."]
    path.write_text("\n".join(lines) + "\n")
