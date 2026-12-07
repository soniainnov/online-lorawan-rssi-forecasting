"""EXP09 – causal ARIMAX baseline under the main prequential protocol (expert review of v05, item M5).

Per device: regression on the temperature with ARIMA errors (statsmodels SARIMAX, as EXP00), order selected once
on the warm-up (pmdarima.auto_arima, EXP00 settings), coefficients re-estimated every 24 h on all past data (same
blocks as the daily ridge of EXP03/EXP07: test issue times in [r, r + 24 h) use the fit on bins known by r).
Forecast of y(t+h) issued when bin t is known: beta * x(t) + Z T^(h-1) a(t+1|t), where a(t+1|t) is the Kalman
predicted state of the ARIMA error u = y - beta * x filtered with the refit's coefficients over observations up to t,
and the temperature x(t) is held constant over the horizon (no future weather). Missing bins are skipped by the filter.
Scored on the same test rows as EXP03 (exp01.split), natural data and the five injected-drift scenarios x 5 seeds.
Outputs (results/tables/): exp09_arimax_summary.csv, exp09_arimax_scores_node.csv, exp09_arimax_orders.csv;
results/logs/exp09_env.json.
"""
import json
import time
import warnings

import numpy as np
import pandas as pd
import pmdarima as pm
from joblib import Parallel, delayed
from statsmodels.tsa.statespace.sarimax import SARIMAX

from common.data import load_series, make_features
from common.env import environment
from drift.inject import inject
from exp01.static_vs_naive import _rmse, split

NAME = "ARIMAX (temperature), daily refit"


def _exog(g, cols, warm):
    X = g[cols].astype(float).ffill()
    return X.fillna(X[warm].mean())


def select_orders(base, cfg, warm_end):
    A = cfg["arimax"]
    out = {}
    for node, g in base.groupby("node"):
        g = g.sort_values("time")
        warm = (g["time"] < warm_end).to_numpy()
        y = g.loc[warm, "rssi"]
        first = y.first_valid_index()
        y = y.loc[first:].ffill()
        X = _exog(g, A["exog"], warm).loc[y.index].to_numpy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            auto = pm.auto_arima(y.to_numpy(), X=X, seasonal=False, stepwise=True, suppress_warnings=True,
                                 error_action="ignore", with_intercept="auto", **A["select"])
        out[node] = dict(order=tuple(int(v) for v in auto.order), const=bool(auto.with_intercept and auto.order[1] == 0))
    return out


def _node_forecasts(g, order, const, A, warm_end, test_times, horizons, every):
    """g: hourly series of one device (regular grid). Returns {h: Series(index=issue time, yhat)}."""
    g = g.sort_values("time").reset_index(drop=True)
    warm = (g["time"] < warm_end).to_numpy()
    y = g["rssi"].to_numpy(float)
    X = _exog(g, A["exog"], warm).to_numpy()
    if const:
        X = np.column_stack([np.ones(len(X)), X])
    start = int(np.argmax(~np.isnan(y)))
    times = g["time"]
    kw = dict(order=order, enforce_stationarity=False, enforce_invertibility=False)
    out = {h: {} for h in horizons}
    prev = None
    r = test_times.min()
    T_end = test_times.max()
    while r <= T_end:
        block = test_times[(test_times >= r) & (test_times < r + every)]
        if len(block):
            known = np.where((times + pd.Timedelta(hours=1) <= r).to_numpy())[0]
            sl = slice(start, known.max() + 1)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = SARIMAX(y[sl], exog=X[sl], **kw)
                res = m.fit(start_params=prev, disp=False, maxiter=A["maxiter"])
            prev = res.params
            nx = X.shape[1]
            beta = np.asarray(res.params[:nx])
            u = y[start:] - X[start:] @ beta
            mu = SARIMAX(u, **kw)
            pu = np.asarray(res.params[nx:])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fu = mu.filter(pu)
            Z, Tm = (np.asarray(mu.ssm[k]) for k in ("design", "transition"))
            Z, Tm = (M[:, :, 0] if M.ndim == 3 else M for M in (Z, Tm))
            Tp = {h: np.linalg.matrix_power(Tm, h - 1) for h in horizons}
            pos = pd.Series(np.arange(len(g)), index=g["time"])
            for t in block:
                i = int(pos[t]) - start
                a = fu.predicted_state[:, i + 1]
                for h in horizons:
                    out[h][t] = float(X[start + i] @ beta + (Z @ Tp[h] @ a)[0])
        r += every
    return {h: pd.Series(v) for h, v in out.items()}


def _scenario_seed(cfg, base, name, spec, si, seed, warm_end, earliest, latest, orders):
    step, horizons, A = cfg["data"]["step"], cfg["horizons_h"], cfg["arimax"]
    s, ev = inject(base, spec, np.random.default_rng([seed, si]), earliest, latest, step, cfg["drift"]["column"])
    F, feats = make_features(s, step, horizons, cfg["target"])
    tests = {h: split(F, h, warm_end, step)[2] for h in horizons}
    every = pd.Timedelta(hours=A["refit_every_h"])
    E = []
    fc = {}
    for node, g in s.groupby("node"):
        tt = pd.Series(sorted(set().union(*[set(tests[h].loc[tests[h]["node"] == node, "time"]) for h in horizons])))
        fc[node] = _node_forecasts(g, orders[node]["order"], orders[node]["const"], A, warm_end, tt, horizons, every)
    for h in horizons:
        te = tests[h]
        yhat = np.array([fc[n][h][t] for n, t in zip(te["node"], te["time"])])
        E.append(pd.DataFrame({"method": NAME, "seed": seed, "horizon_h": h, "node": te["node"].to_numpy(),
                               "time": te["time"].array, "y": te[f"y_h{h}"].to_numpy(), "yhat": yhat}))
    E = pd.concat(E, ignore_index=True)
    E["scenario"] = name
    return E, ev.assign(scenario=name, seed=seed)


def run(cfg, root, seeds):
    t0 = time.time()
    P, D = cfg["protocol"], cfg["drift"]
    tables, logs = root / cfg["output"]["tables"], root / cfg["output"]["logs"]
    base = load_series(cfg["data"]["step"], cfg["data"]["snr_min_db"])
    ts, te = base["time"].min(), base["time"].max()
    warm_end = ts + pd.Timedelta(days=P["warmup_days"])
    earliest = warm_end + pd.Timedelta(days=D["min_after_warmup_days"])
    latest = te - pd.Timedelta(days=D["min_before_end_days"])
    orders = select_orders(base, cfg, warm_end)
    print("orders:", orders, flush=True)
    jobs = [(cfg, base, n, sp, si, sd, warm_end, earliest, latest, orders)
            for si, (n, sp) in enumerate(D["scenarios"].items()) for sd in seeds]
    print(f"EXP09: {len(jobs)} scenario x seed jobs", flush=True)
    res = Parallel(n_jobs=min(len(jobs), cfg.get("n_jobs", -1)), verbose=5)(delayed(_scenario_seed)(*j) for j in jobs)
    E = pd.concat([r[0] for r in res], ignore_index=True)
    ev = pd.concat([r[1] for r in res if len(r[1])], ignore_index=True)
    E["err"] = E["yhat"] - E["y"]
    assert E["err"].notna().all(), "missing predictions"
    E["target_time"] = E["time"] + pd.to_timedelta(E["horizon_h"], unit="h")
    first = ev.groupby(["scenario", "seed", "node"])["t_start"].min().rename("t_change").reset_index()
    E = E.merge(first, on=["scenario", "seed", "node"], how="left")
    E["post"] = E["t_change"].notna() & (E["target_time"] >= E["t_change"])
    E = pd.concat([E[E["scenario"] == "none"].assign(subset="overall"), E[E["post"]].assign(subset="post")],
                  ignore_index=True)
    keys = ["scenario", "subset", "method", "seed", "horizon_h"]
    agg = dict(n=("err", "size"), MAE=("err", lambda e: e.abs().mean()), RMSE=("err", _rmse))
    sc = E.groupby(keys).agg(**agg).reset_index()
    summ = sc.groupby(["scenario", "subset", "method", "horizon_h"]).agg(
        RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"), MAE_mean=("MAE", "mean")).reset_index()
    node = E.groupby(keys + ["node"]).agg(**agg).reset_index()
    # same test rows as EXP03: row counts must match exp03_scores_node
    e3 = pd.read_csv(tables / "exp03_scores_node.csv")
    e3 = e3[e3["method"] == "Persistence"].set_index(["scenario", "subset", "seed", "horizon_h", "node"])["n"]
    mine = node.set_index(["scenario", "subset", "seed", "horizon_h", "node"])["n"]
    com = mine.index.intersection(e3.index)
    rows_match = bool((mine[com] == e3[com]).all()) and len(com) == len(mine)
    summ.round(4).to_csv(tables / "exp09_arimax_summary.csv", index=False)
    node.round(4).to_csv(tables / "exp09_arimax_scores_node.csv", index=False)
    pd.DataFrame([dict(node=k, order=str(v["order"]), constant=v["const"]) for k, v in orders.items()]).to_csv(
        tables / "exp09_arimax_orders.csv", index=False)
    (logs / "exp09_env.json").write_text(json.dumps(dict(
        env=environment(), pmdarima=pm.__version__, config=cfg, seeds=seeds, orders=orders,
        same_test_rows_as_exp03=rows_match, n_cells_compared=len(com), runtime_s=round(time.time() - t0, 1)),
        indent=2, default=str))
    print(summ.pivot_table(index=["scenario", "subset"], columns="horizon_h", values="RMSE_mean").round(3).to_string())
    print("same test rows as EXP03:", rows_match)
    print(f"EXP09 done in {time.time() - t0:.0f} s")
