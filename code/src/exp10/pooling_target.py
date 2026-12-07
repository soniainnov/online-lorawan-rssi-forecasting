"""EXP10 – pooled vs per-device batch ridge and level vs residual target (expert review of v05, items S1, S2).

Daily ridge refitted every 24 h on all past labels (exp07._ridge_daily), in a 2 x 2 design: pooled over devices
(causal features + one-hot device, as EXP01-EXP07) or one model per device (causal features only); level target
y(t+h) or residual target z = y(t+h) - r(t) (forecast r(t) + z_hat). Plus the online MoE (EXP03 settings) with the
level target instead of the residual (moe.residual: false). Same test rows as EXP03 (exp01.split).
Outputs (results/tables/): exp10_summary.csv, exp10_scores_node.csv; results/logs/exp10_env.json.
"""
import copy
import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

from common.data import load_series, make_features
from common.env import environment
from drift.inject import inject
from exp01.static_vs_naive import _rmse, split
from exp03.drift_aware_moe import OURS, _moe_runs
from exp07.ablation import _ridge_daily

MOE_LEVEL = "Online MoE, level target"


def _rname(pool_mode, target):
    return f"Daily ridge, all history, {'pooled' if pool_mode == 'pooled' else 'per device'}, {target} target"


def _scenario_seed(cfg, base, name, spec, si, seed, warm_end, earliest, latest):
    step, horizons = cfg["data"]["step"], cfg["horizons_h"]
    s, ev = inject(base, spec, np.random.default_rng([seed, si]), earliest, latest, step, cfg["drift"]["column"])
    F, feats = make_features(s, step, horizons, cfg["target"])
    causal = [c for c in feats if not c.startswith("node_")]
    E = []
    for h in horizons:
        pool, train, test, target_end = split(F, h, warm_end, step)
        y = pool[f"y_h{h}"]
        preds = {}
        with threadpool_limits(1):
            for pm_, tg in cfg["pooling_target"]["ridge_variants"]:
                yt = y - pool["tgt_lag0h"] if tg == "residual" else y
                if pm_ == "pooled":
                    p = _ridge_daily(cfg, pool, test, F.loc[pool.index, feats], yt, target_end, None)
                else:
                    p = pd.Series(np.nan, index=test.index)
                    for node in sorted(pool["node"].unique()):
                        pi, ti = pool.index[pool["node"] == node], test.index[test["node"] == node]
                        p.loc[ti] = _ridge_daily(cfg, pool.loc[pi], test.loc[ti], F.loc[pi, causal], yt.loc[pi],
                                                 target_end.loc[pi], None)
                preds[_rname(pm_, tg)] = p + (test["tgt_lag0h"] if tg == "residual" else 0.0)
        if cfg["pooling_target"]["moe_level_target"]:
            c = copy.deepcopy(cfg)
            c["moe"]["residual"] = False
            o, _, _ = _moe_runs(c, h, pool, train, test, target_end, feats, methods=[OURS])
            preds[MOE_LEVEL] = o[OURS]
        E.append(pd.concat([pd.DataFrame({"method": m, "seed": seed, "horizon_h": h, "node": test["node"].to_numpy(),
                                          "time": test["time"].array, "y": test[f"y_h{h}"].to_numpy(),
                                          "yhat": p.to_numpy()}) for m, p in preds.items()], ignore_index=True))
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
    jobs = [(cfg, base, n, sp, si, sd, warm_end, earliest, latest)
            for si, (n, sp) in enumerate(D["scenarios"].items()) for sd in seeds]
    print(f"EXP10: {len(jobs)} scenario x seed jobs", flush=True)
    res = Parallel(n_jobs=min(len(jobs), cfg.get("n_jobs", 8)), verbose=5)(delayed(_scenario_seed)(*j) for j in jobs)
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
    e7 = pd.read_csv(tables / "exp07_summary.csv")
    e7 = e7[e7["method"] == "Periodic retrain (ridge)"].set_index(["scenario", "subset", "horizon_h"])["RMSE_mean"]
    mine = summ[summ["method"] == _rname("pooled", "level")].set_index(["scenario", "subset", "horizon_h"])["RMSE_mean"]
    chk = float((mine - e7.reindex(mine.index)).abs().max())
    summ.round(4).to_csv(tables / "exp10_summary.csv", index=False)
    node.round(4).to_csv(tables / "exp10_scores_node.csv", index=False)
    (logs / "exp10_env.json").write_text(json.dumps(dict(
        env=environment(), config=cfg, seeds=seeds, exp07_daily_ridge_reproduction_max_abs_RMSE_diff=chk,
        runtime_s=round(time.time() - t0, 1)), indent=2, default=str))
    print(summ.pivot_table(index=["scenario", "subset", "method"], columns="horizon_h", values="RMSE_mean").round(3).to_string())
    print("reproduction of exp07 daily ridge:", chk)
    print(f"EXP10 done in {time.time() - t0:.0f} s")
