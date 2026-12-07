"""EXP12 – margin-based decision-level evaluation (option B, expert review M4).

Methods (same test rows as EXP03): persistence, daily ridge on all history pooled over devices (exp07._ridge_daily),
the online MoE (exp03._moe_runs, lam = 0.999), the per-device recursive ridge (single RLS, lam = 1) and the pooled
recursive ridge (exp11, lam = 1). Event: y(t+h) < median_warmup_i - drop; alarm: yhat < the same threshold.
Outputs (results/tables/): exp12_margin_decision.csv (pooled tp/fp/fn, precision, recall, F1 per scenario/subset/
method/horizon/drop), exp12_margin_device_f1.csv (per-device F1 averaged over seeds and drift types);
results/logs/exp12_env.json.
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
from exp01.static_vs_naive import split
from exp03.drift_aware_moe import OURS, _moe_runs
from exp07.ablation import _ridge_daily
from exp11.pooled_online import pooled_rls_preds

SINGLE = {"order": ["all"], "all": ["tgt_*", "margin_lag0h", "temp", "hum", "bar", "rain", "rain_sum6h", "bar_d3h",
                                     "hod_sin", "hod_cos"]}


def _scenario_seed(cfg, base, nm, spec, si, seed, warm_end, earliest, latest):
    step, horizons = cfg["data"]["step"], cfg["horizons_h"]
    s, ev = inject(base, spec, np.random.default_rng([seed, si]), earliest, latest, step, cfg["drift"]["column"])
    F, feats = make_features(s, step, horizons, cfg["target"])
    med = s[s["time"] < warm_end].groupby("node")[cfg["drift"]["column"]].median()
    E = []
    for h in horizons:
        pool, train, test, target_end = split(F, h, warm_end, step)
        preds = {"Persistence": test["tgt_lag0h"]}
        with threadpool_limits(1):
            preds["Daily ridge (pooled)"] = _ridge_daily(cfg, pool, test, F.loc[pool.index, feats], pool[f"y_h{h}"],
                                                         target_end, None)
        preds["Online MoE"] = _moe_runs(cfg, h, pool, train, test, target_end, feats, methods=[OURS])[0][OURS]
        c = copy.deepcopy(cfg)
        c["moe"].update(groups=copy.deepcopy(SINGLE), lam=1.0)
        preds["Recursive ridge (per device)"] = _moe_runs(c, h, pool, train, test, target_end, feats, methods=[OURS])[0][OURS]
        preds["Pooled recursive ridge"] = pooled_rls_preds(F, feats, h, pool, train, test, target_end, 1.0,
                                                           cfg["pooled"]["delta"])[0]
        E.append(pd.concat([pd.DataFrame({"method": m, "seed": seed, "horizon_h": h, "node": test["node"].to_numpy(),
                                          "time": test["time"].array, "y": test[f"y_h{h}"].to_numpy(),
                                          "yhat": p.to_numpy(), "med": test["node"].map(med).to_numpy()})
                            for m, p in preds.items()], ignore_index=True))
    E = pd.concat(E, ignore_index=True)
    E["scenario"] = nm
    return E, ev.assign(scenario=nm, seed=seed)


def _prf(g):
    tp, fp, fn = int((g["event"] & g["alarm"]).sum()), int((~g["event"] & g["alarm"]).sum()), int((g["event"] & ~g["alarm"]).sum())
    return pd.Series(dict(n=len(g), events=int(g["event"].sum()), tp=tp, fp=fp, fn=fn,
                          precision=tp / (tp + fp) if tp + fp else np.nan, recall=tp / (tp + fn) if tp + fn else np.nan,
                          f1=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan))


def run(cfg, root, seeds):
    t0 = time.time()
    P, D, M = cfg["protocol"], cfg["drift"], cfg["decision_margin"]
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
    assert E["yhat"].notna().all() and E["y"].notna().all()
    E["target_time"] = E["time"] + pd.to_timedelta(E["horizon_h"], unit="h")
    first = ev.groupby(["scenario", "seed", "node"])["t_start"].min().rename("t_change").reset_index()
    E = E.merge(first, on=["scenario", "seed", "node"], how="left")
    E["post"] = E["t_change"].notna() & (E["target_time"] >= E["t_change"])
    E = pd.concat([E[E["scenario"] == "none"].assign(subset="overall"), E[E["post"]].assign(subset="post")],
                  ignore_index=True)
    E["condition"] = np.where(E["scenario"] == "none", "natural", "drift")
    rows, dev = [], []
    for d in M["drop_db"]:
        thr = E["med"] - d
        G = E.assign(event=E["y"] < thr, alarm=E["yhat"] < thr, drop_db=d)
        for keys in (["condition", "method", "horizon_h", "drop_db"], ["condition", "scenario", "method", "horizon_h", "drop_db"]):
            r = G.groupby(keys).apply(_prf, include_groups=False).reset_index()
            if "scenario" not in keys:
                r["scenario"] = "all"
            rows.append(r)
        f = G.groupby(["condition", "method", "horizon_h", "drop_db", "scenario", "seed", "node"]).apply(
            _prf, include_groups=False).reset_index()
        dev.append(f.groupby(["condition", "method", "horizon_h", "drop_db", "node"])["f1"].mean().reset_index())
    R = pd.concat(rows, ignore_index=True)
    V = pd.concat(dev, ignore_index=True)
    R.round(4).to_csv(tables / "exp12_margin_decision.csv", index=False)
    V.round(4).to_csv(tables / "exp12_margin_device_f1.csv", index=False)
    (logs / "exp12_env.json").write_text(json.dumps(dict(env=environment(), config=cfg, seeds=seeds,
                                                         runtime_s=round(time.time() - t0, 1)), indent=2, default=str))
    show = R[(R["scenario"] == "all") & (R["drop_db"] == M["primary_db"])]
    print(show.pivot_table(index=["condition", "method"], columns="horizon_h", values=["f1"]).round(3).to_string())
    print(show.pivot_table(index=["condition", "method"], columns="horizon_h", values=["events", "n"]).to_string())
    print(f"EXP12 done in {time.time() - t0:.0f} s")
