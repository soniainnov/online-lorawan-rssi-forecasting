"""EXP07 – ablations of the forecaster, a bounded-memory batch baseline, and a decision-level evaluation.

For each scenario x seed (scenarios and change points exactly as EXP02/EXP03) and horizon, on the SAME test rows
as EXP03 (exp01.split):
- "Drift-aware MoE (ours)": the EXP03 forecaster (re-run; must reproduce exp03_summary.csv, checked in the log);
- ablations (EXP07.yaml ablation.variants): same RLS settings and residual target, with
  (a) "Single RLS (all features)": one expert on all 20 features (no mixture, no gate),
  (b) "MoE without weather": experts RF, time and RF+time; no weather feature anywhere,
  (c) "MoE, uniform gate": the 5 experts with equal fixed weights;
- "Persistence", "Periodic retrain (ridge)" (ridge refitted every 24 h on all past labels, as EXP03) and
  "Sliding window (ridge)" (ridge refitted every 24 h on the last `ridge_window_days` days: bounded memory).
Decision level: a link dip is y(t+h) below the device's `quantile` of hourly RSSI over the warm-up (computed on
the warm-up bins of that device, possibly with injected drift if the change were in the warm-up -- it never is).
A method raises an alarm when its forecast is below the same threshold. Precision, recall and F1 are pooled
over devices and seeds per scenario/subset/horizon; under injected drift on affected devices after the change.
Outputs (results/tables/): exp07_summary.csv, exp07_scores_node.csv, exp07_paired_tests_holm.csv (each method vs
ours, Wilcoxon over devices x seeds, Holm over the whole family), exp07_decision.csv; results/logs/exp07_env.json.
"""
import copy
import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from common.data import load_series, make_features
from common.env import environment
from drift.inject import inject
from exp01.static_vs_naive import _rmse, split
from exp03.drift_aware_moe import OURS, _moe_runs

ORDER = [OURS, "Single RLS (all features)", "MoE without weather", "MoE, uniform gate",
         "Periodic retrain (ridge)", "Sliding window (ridge)", "Persistence"]


def _holm(pv):
    pv = np.asarray(pv, dtype=float)
    order = np.argsort(pv)
    adj = np.maximum.accumulate((len(pv) - np.arange(len(pv))) * pv[order])
    out = np.empty_like(adj)
    out[order] = np.minimum(adj, 1.0)
    return out


def _ridge_daily(cfg, pool, test, X, y, target_end, window):
    every = pd.Timedelta(hours=cfg["protocol"]["retrain_every_h"])
    out = pd.Series(np.nan, index=test.index)
    r = test["time"].min()
    while r <= test["time"].max():
        block = test.index[(test["time"] >= r) & (test["time"] < r + every)]
        if len(block):
            ok = target_end <= r
            if window is not None:
                ok &= target_end > r - window
            ok = ok[ok].index
            m = make_pipeline(SimpleImputer(strategy="mean"), StandardScaler(), Ridge(**cfg["models"]["ridge"]))
            out.loc[block] = m.fit(X.loc[ok], y.loc[ok]).predict(X.loc[block])
        r += every
    return out


def _variant_cfg(cfg, over):
    c = copy.deepcopy(cfg)
    c["moe"].update(copy.deepcopy(over))
    return c


def _scenario_seed(cfg, base, name, spec, si, seed, warm_end, earliest, latest):
    step, horizons = cfg["data"]["step"], cfg["horizons_h"]
    A = cfg["ablation"]
    s, ev = inject(base, spec, np.random.default_rng([seed, si]), earliest, latest, step, cfg["drift"]["column"])
    F, feats = make_features(s, step, horizons, cfg["target"])
    q = cfg["decision"]["quantile"]
    thr = s[s["time"] < warm_end].groupby("node")[cfg["drift"]["column"]].quantile(q)
    E = []
    for h in horizons:
        pool, train, test, target_end = split(F, h, warm_end, step)
        Xp, y = F.loc[pool.index, feats], pool[f"y_h{h}"]
        preds = {"Persistence": test["tgt_lag0h"]}
        with threadpool_limits(1):
            preds["Periodic retrain (ridge)"] = _ridge_daily(cfg, pool, test, Xp, y, target_end, None)
            preds["Sliding window (ridge)"] = _ridge_daily(cfg, pool, test, Xp, y, target_end,
                                                           pd.Timedelta(days=A["ridge_window_days"]))
        out, _, _ = _moe_runs(cfg, h, pool, train, test, target_end, feats, methods=[OURS])
        preds[OURS] = out[OURS]
        for vname, over in A["variants"].items():
            o, _, _ = _moe_runs(_variant_cfg(cfg, over), h, pool, train, test, target_end, feats, methods=[OURS])
            preds[vname] = o[OURS]
        E.append(pd.concat([pd.DataFrame({"method": m, "seed": seed, "horizon_h": h, "node": test["node"].to_numpy(),
                                          "time": test["time"].array, "y": test[f"y_h{h}"].to_numpy(),
                                          "yhat": p.to_numpy(), "thr": test["node"].map(thr).to_numpy()})
                            for m, p in preds.items()], ignore_index=True))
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
    print(f"EXP07: {len(jobs)} scenario x seed jobs")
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

    rows = []
    for (s_, sub, h), g in node.groupby(["scenario", "subset", "horizon_h"]):
        if s_ == "none":
            g = g[g["seed"] == seeds[0]]
        p = g.pivot_table(index=["seed", "node"], columns="method", values="RMSE")
        for m in [c for c in p.columns if c != OURS]:
            d = (p[m] - p[OURS]).dropna()
            rows.append(dict(scenario=s_, subset=sub, horizon_h=h, method=m, n_pairs=len(d),
                             median_diff_RMSE_vs_ours=d.median(), method_better_share=(d < 0).mean(),
                             p_wilcoxon=wilcoxon(d).pvalue if (d != 0).any() else 1.0))
    T = pd.DataFrame(rows)
    T["p_holm"] = _holm(T["p_wilcoxon"])

    E["event"], E["alarm"] = E["y"] < E["thr"], E["yhat"] < E["thr"]
    dec = E.groupby(["scenario", "subset", "method", "horizon_h"]).apply(lambda g: pd.Series(dict(
        n=len(g), events=int(g["event"].sum()), tp=int((g["event"] & g["alarm"]).sum()),
        fp=int((~g["event"] & g["alarm"]).sum()), fn=int((g["event"] & ~g["alarm"]).sum()))),
        include_groups=False).reset_index()
    dec["precision"] = dec["tp"] / (dec["tp"] + dec["fp"]).replace(0, np.nan)
    dec["recall"] = dec["tp"] / (dec["tp"] + dec["fn"]).replace(0, np.nan)
    dec["f1"] = 2 * dec["tp"] / (2 * dec["tp"] + dec["fp"] + dec["fn"]).replace(0, np.nan)

    summ.round(4).to_csv(tables / "exp07_summary.csv", index=False)
    node.round(4).to_csv(tables / "exp07_scores_node.csv", index=False)
    T.round(6).to_csv(tables / "exp07_paired_tests_holm.csv", index=False)
    dec.round(4).to_csv(tables / "exp07_decision.csv", index=False)

    e3 = pd.read_csv(tables / "exp03_summary.csv").set_index(["scenario", "subset", "method", "horizon_h"])["RMSE_mean"]
    mine = summ.set_index(["scenario", "subset", "method", "horizon_h"])["RMSE_mean"]
    common = mine.index.intersection(e3.index)
    check = float((mine[common] - e3[common]).abs().max())
    W = cfg["ablation"]["ridge_window_days"]
    p_feat = 28
    nw = W * 24 * 8
    (logs / "exp07_env.json").write_text(json.dumps(dict(
        env=environment(), config=cfg, seeds=seeds, exp03_reproduction_max_abs_RMSE_diff=check, n_compared=len(common),
        window_ridge_counts=dict(stored_values_per_device=W * 24 * p_feat, rows_pooled=nw,
                                 ops_per_label=(nw * p_feat ** 2 + p_feat ** 3 / 3 + nw * p_feat) / cfg["ablation"]["labels_per_day"]),
        runtime_s=round(time.time() - t0, 1)), indent=2, default=str))
    show = summ.pivot_table(index=["scenario", "subset", "method"], columns="horizon_h", values="RMSE_mean")
    print(show.round(3).to_string())
    print(T.round(4).to_string(index=False))
    print(dec[["scenario", "subset", "method", "horizon_h", "events", "precision", "recall", "f1"]].round(3).to_string(index=False))
    print("EXP03 reproduction max |dRMSE|:", check, "over", len(common))
    print(f"EXP07 done in {time.time() - t0:.0f} s")
