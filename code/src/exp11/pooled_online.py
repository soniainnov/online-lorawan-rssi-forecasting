"""EXP11 – pooled online forecaster (option A, designed after the EXP10 result; disclosed in EXP11.yaml).

One RLS model (wamie.moe.RLS) shared by all devices: inputs = the causal features + one-hot device indicator
(the pooled batch ridge inputs), standardised with warm-up statistics (missing -> 0 after standardisation, i.e. the
warm-up mean), residual target z = y(t+h) - r(t). Warm-up pairs are fitted in label-arrival order; in the test period,
at each issue time, all labels that have arrived (any device) are processed first (prequential), then forecasts are
issued. Same test rows as EXP03 (exp01.split). lam = 1 is ridge regression on all past labels of all devices,
computed recursively in constant memory ((p+1) + (p+1)^2 values for the whole gateway).
Outputs (results/tables/): exp11_summary.csv, exp11_scores_node.csv; results/logs/exp11_env.json.
"""
import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common.data import load_series, make_features
from common.env import environment
from drift.inject import inject
from exp01.static_vs_naive import _rmse, split
from wamie.moe import RLS


def name(lam):
    return f"Pooled recursive ridge (RLS, lambda = {lam:g})"


def pooled_rls_preds(F, feats, h, pool, train, test, target_end, lam, delta):
    X = F.loc[pool.index, feats].astype(float)
    mu, sd = X.loc[train.index].mean(), X.loc[train.index].std().replace(0, 1).fillna(1)
    X = ((X - mu) / sd).fillna(0.0).to_numpy()
    r = (pool[f"y_h{h}"] - pool["tgt_lag0h"]).to_numpy()
    ends = target_end.to_numpy()
    pos = {k: i for i, k in enumerate(pool.index)}
    is_train = pool.index.isin(train.index)
    m = RLS(X.shape[1], lam, delta)
    tr = np.where(is_train)[0]
    for i in tr[np.argsort(ends[tr], kind="stable")]:
        m.update(X[i], r[i])
    upd = np.where(~is_train)[0]
    upd = upd[np.argsort(ends[upd], kind="stable")]
    tst = test.sort_values(["time", "node"])
    out = pd.Series(np.nan, index=test.index)
    j = 0
    for k, t in zip(tst.index, tst["time"].to_numpy()):
        while j < len(upd) and ends[upd[j]] <= t:
            m.update(X[upd[j]], r[upd[j]])
            j += 1
        i = pos[k]
        out.loc[k] = m.predict(X[i]) + pool["tgt_lag0h"].to_numpy()[i]
    return out, (X.shape[1] + 1) + (X.shape[1] + 1) ** 2


def _scenario_seed(cfg, base, nm, spec, si, seed, warm_end, earliest, latest):
    step, horizons, C = cfg["data"]["step"], cfg["horizons_h"], cfg["pooled"]
    s, ev = inject(base, spec, np.random.default_rng([seed, si]), earliest, latest, step, cfg["drift"]["column"])
    F, feats = make_features(s, step, horizons, cfg["target"])
    E, nvals = [], None
    for h in horizons:
        pool, train, test, target_end = split(F, h, warm_end, step)
        for lam in C["lams"]:
            p, nvals = pooled_rls_preds(F, feats, h, pool, train, test, target_end, lam, C["delta"])
            E.append(pd.DataFrame({"method": name(lam), "seed": seed, "horizon_h": h, "node": test["node"].to_numpy(),
                                   "time": test["time"].array, "y": test[f"y_h{h}"].to_numpy(),
                                   "yhat": p.to_numpy()}))
    E = pd.concat(E, ignore_index=True)
    E["scenario"] = nm
    return E, ev.assign(scenario=nm, seed=seed), nvals


def run(cfg, root, seeds):
    t0 = time.time()
    P, D = cfg["protocol"], cfg["drift"]
    tables, logs = root / cfg["output"]["tables"], root / cfg["output"]["logs"]
    base = load_series(cfg["data"]["step"], cfg["data"]["snr_min_db"])
    ts, te = base["time"].min(), base["time"].max()
    warm_end = ts + pd.Timedelta(days=P["warmup_days"])
    earliest = warm_end + pd.Timedelta(days=D["min_after_warmup_days"])
    latest = te - pd.Timedelta(days=D["min_before_end_days"])
    jobs = [(cfg, base, n, sp, si, sd, warm_end, earliest, latest)
            for si, (n, sp) in enumerate(D["scenarios"].items()) for sd in seeds]
    res = Parallel(n_jobs=min(len(jobs), cfg.get("n_jobs", -1)), verbose=0)(delayed(_scenario_seed)(*j) for j in jobs)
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
    summ.round(4).to_csv(tables / "exp11_summary.csv", index=False)
    node.round(4).to_csv(tables / "exp11_scores_node.csv", index=False)
    (logs / "exp11_env.json").write_text(json.dumps(dict(
        env=environment(), config=cfg, seeds=seeds, stored_values_whole_gateway=res[0][2],
        runtime_s=round(time.time() - t0, 1)), indent=2, default=str))
    print(summ.pivot_table(index=["scenario", "subset", "method"], columns="horizon_h", values="RMSE_mean").round(3).to_string())
    print("stored values (whole gateway):", res[0][2])
    print(f"EXP11 done in {time.time() - t0:.0f} s")
