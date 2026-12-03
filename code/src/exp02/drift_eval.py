"""EXP02 (RQ1) – the EXP01 methods on series with injected drift (code/src/drift/inject.py).

For each scenario x seed: inject drift into the hourly series, rebuild the causal features, then run
exactly the EXP01 methods and protocol (exp01.static_vs_naive.split / _one_run). The `none` scenario
must reproduce EXP01; the check is written to the log.
Scores
- overall : all test rows
- post    : affected nodes only, rows whose target bin starts at or after that node's first change point
- by day relative to the change point (affected nodes, from -pre_days on) for recovery curves
Outputs (results/tables/): exp02_summary.csv, exp02_scores.csv, exp02_daily_rel.csv,
exp02_drift_points.csv; (results/logs/): exp02_env.json;
(data/processed/drift/): <scenario>_seed<k>.csv (injected series) and change_points.csv.
"""
import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common.data import load_series, make_features
from common.env import environment
from drift.inject import inject
from exp01.static_vs_naive import _one_run, _rmse, split


def _scenario_seed(cfg, base, name, spec, si, seed, warm_end, earliest, latest, out_dir):
    step, horizons = cfg["data"]["step"], cfg["horizons_h"]
    window = pd.Timedelta(days=cfg["protocol"]["sliding_window_days"])
    rng = np.random.default_rng([seed, si])
    s, ev = inject(base, spec, rng, earliest, latest, step, cfg["drift"]["column"])
    s.to_csv(out_dir / f"{name}_seed{seed}.csv", index=False)
    F, feats = make_features(s, step, horizons, cfg["target"])
    X = F[feats]
    E = []
    for h in horizons:
        pool, train, test, target_end = split(F, h, warm_end, step)
        E.append(_one_run(cfg, h, seed, pool, train, test, X.loc[pool.index], target_end, step, window))
    E = pd.concat(E, ignore_index=True)
    E["scenario"] = name
    ev = ev.assign(scenario=name, seed=seed)
    return E, ev


def run(cfg, root, seeds):
    t_start = time.time()
    step, P, D = cfg["data"]["step"], cfg["protocol"], cfg["drift"]
    tables, logs = root / cfg["output"]["tables"], root / cfg["output"]["logs"]
    drift_dir = root / cfg["output"]["processed"] / "drift"
    for d in (tables, logs, drift_dir):
        d.mkdir(parents=True, exist_ok=True)

    base = load_series(step, cfg["data"]["snr_min_db"])
    t0, t1 = base["time"].min(), base["time"].max()
    warm_end = t0 + pd.Timedelta(days=P["warmup_days"])
    earliest = warm_end + pd.Timedelta(days=D["min_after_warmup_days"])
    latest = t1 - pd.Timedelta(days=D["min_before_end_days"])
    scen = list(D["scenarios"].items())
    print(f"EXP02: {len(scen)} scenarios x {len(seeds)} seeds; change points in [{earliest}, {latest}]")

    jobs = [(cfg, base, name, spec, si, seed, warm_end, earliest, latest, drift_dir)
            for si, (name, spec) in enumerate(scen) for seed in seeds]
    res = Parallel(n_jobs=min(len(jobs), cfg.get("n_jobs", -1)), verbose=5)(
        delayed(_scenario_seed)(*j) for j in jobs)
    E = pd.concat([r[0] for r in res], ignore_index=True)
    ev = pd.concat([r[1] for r in res if len(r[1])], ignore_index=True)
    ev.to_csv(drift_dir / "change_points.csv", index=False)
    ev.to_csv(tables / "exp02_drift_points.csv", index=False)

    E["err"] = E["yhat"] - E["y"]
    assert E["err"].notna().all(), "missing predictions"
    E["target_time"] = E["time"] + pd.to_timedelta(E["horizon_h"], unit="h")
    first = ev.groupby(["scenario", "seed", "node"])["t_start"].min().rename("t_change").reset_index()
    E = E.merge(first, on=["scenario", "seed", "node"], how="left")
    E["post"] = E["t_change"].notna() & (E["target_time"] >= E["t_change"])

    keys = ["scenario", "method", "seed", "horizon_h"]
    agg = dict(n=("err", "size"), MAE=("err", lambda e: e.abs().mean()), RMSE=("err", _rmse))
    overall = E.groupby(keys).agg(**agg).reset_index().assign(subset="overall")
    post = E[E["post"]].groupby(keys).agg(**agg).reset_index().assign(subset="post")
    scores = pd.concat([overall, post], ignore_index=True)
    summ = scores.groupby(["scenario", "subset", "method", "horizon_h"]).agg(
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
        RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"), n_seeds=("seed", "nunique")).reset_index()
    pers = summ[summ["method"] == "Persistence"].set_index(["scenario", "subset", "horizon_h"])["RMSE_mean"]
    summ["skill_RMSE_vs_persistence"] = 1 - summ["RMSE_mean"] / pd.Series(
        list(zip(summ["scenario"], summ["subset"], summ["horizon_h"]))).map(pers).values

    A = E[E["t_change"].notna()].copy()
    A["day_rel"] = np.floor((A["target_time"] - A["t_change"]) / pd.Timedelta(days=1)).astype(int)
    A = A[A["day_rel"] >= -D["pre_days"]]
    daily = A.groupby(keys + ["day_rel"]).agg(**agg).reset_index()

    scores.round(4).to_csv(tables / "exp02_scores.csv", index=False)
    summ.round(4).to_csv(tables / "exp02_summary.csv", index=False)
    daily.round(4).to_csv(tables / "exp02_daily_rel.csv", index=False)

    check = _check_none_vs_exp01(summ, tables / "exp01_summary.csv")
    (logs / "exp02_env.json").write_text(json.dumps(dict(
        env=environment(), config=cfg, seeds=seeds, warmup_end=str(warm_end),
        change_point_window=[str(earliest), str(latest)], none_vs_exp01=check,
        runtime_s=round(time.time() - t_start, 1)), indent=2, default=str))
    print("none vs EXP01:", check)
    show = summ[summ["subset"] == "post"].pivot_table(
        index=["scenario", "method"], columns="horizon_h", values="RMSE_mean")
    print("Post-drift RMSE (affected nodes, mean over seeds):")
    print(show.round(3).to_string())
    print(f"EXP02 done in {time.time() - t_start:.0f} s")


def _check_none_vs_exp01(summ, exp01_path):
    if not exp01_path.exists():
        return "exp01_summary.csv not found"
    ref = pd.read_csv(exp01_path).set_index(["method", "horizon_h"])["RMSE_mean"]
    ours = summ[(summ["scenario"] == "none") & (summ["subset"] == "overall")].set_index(
        ["method", "horizon_h"])["RMSE_mean"].round(4)
    diff = (ours - ref.reindex(ours.index)).abs()
    return {"max_abs_RMSE_diff": float(diff.max()), "methods_compared": int(diff.notna().sum())}
