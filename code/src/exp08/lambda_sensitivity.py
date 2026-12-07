"""EXP08 – forgetting-factor sensitivity of the online forecaster and a recursive ridge baseline
(expert review of v05, items M2 and M1).

For each scenario x seed (scenarios and change points exactly as EXP02/EXP03/EXP07) and horizon, on the SAME test
rows as EXP03 (exp01.split), the per-device online forecaster of exp03 (_moe_runs, same residual target, label
timing, standardisation and warm-up) is run with lam in lambda.grid for two models:
- "Online MoE": the five-expert mixture of the paper (lam = 0.999 reproduces exp03 "Drift-aware MoE (ours)");
- "Single RLS (all features)": one RLS expert on all 20 features (lam = 0.999 reproduces exp07).
"Single RLS (all features)" with lam = 1 is the "Recursive ridge (RLS, lambda = 1), all history" baseline of M1:
per device, updated with every label, no forgetting, constant memory; with P0 = I/delta it is ridge regression on
all past labels of the device (penalty delta, bias included, features standardised with warm-up statistics).
Daily batch ridge (all history; 14-day window) per-device scores are read from exp07_scores_node.csv (same test
rows) for the comparison.

Statistics (review item S3): RMSE per device is first averaged over seeds (and, for "all drift", over the five
drift types), then methods are compared over devices with a two-sided Wilcoxon signed-rank test; Holm correction
over the whole family.
Outputs (results/tables/): exp08_lambda_summary.csv, exp08_lambda_scores_node.csv, exp08_lambda_tests.csv;
results/logs/exp08_env.json.
"""
import copy
import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon

from common.data import load_series, make_features
from common.env import environment
from drift.inject import inject
from exp01.static_vs_naive import _rmse, split
from exp03.drift_aware_moe import OURS, _moe_runs

REC_RIDGE = "Recursive ridge (RLS, lambda = 1), all history"
DAILY = {"Periodic retrain (ridge)": "Daily ridge, all history", "Sliding window (ridge)": "Daily ridge, 14-day window"}


def _holm(pv):
    pv = np.asarray(pv, dtype=float)
    order = np.argsort(pv)
    adj = np.maximum.accumulate((len(pv) - np.arange(len(pv))) * pv[order])
    out = np.empty_like(adj)
    out[order] = np.minimum(adj, 1.0)
    return out


def _name(model, lam):
    return f"{model}, lambda={lam:g}"


def _scenario_seed(cfg, base, name, spec, si, seed, warm_end, earliest, latest):
    step, horizons, L = cfg["data"]["step"], cfg["horizons_h"], cfg["lambda"]
    s, ev = inject(base, spec, np.random.default_rng([seed, si]), earliest, latest, step, cfg["drift"]["column"])
    F, feats = make_features(s, step, horizons, cfg["target"])
    E = []
    for h in horizons:
        pool, train, test, target_end = split(F, h, warm_end, step)
        for model, over in L["models"].items():
            for lam in L["grid"]:
                c = copy.deepcopy(cfg)
                c["moe"].update(copy.deepcopy(over))
                c["moe"]["lam"] = lam
                o, _, _ = _moe_runs(c, h, pool, train, test, target_end, feats, methods=[OURS])
                E.append(pd.DataFrame({"model": model, "lam": lam, "seed": seed, "horizon_h": h,
                                       "node": test["node"].to_numpy(), "time": test["time"].array,
                                       "y": test[f"y_h{h}"].to_numpy(), "yhat": o[OURS].to_numpy()}))
    E = pd.concat(E, ignore_index=True)
    E["scenario"] = name
    return E, ev.assign(scenario=name, seed=seed)


def run(cfg, root, seeds):
    t0 = time.time()
    P, D, L = cfg["protocol"], cfg["drift"], cfg["lambda"]
    tables, logs = root / cfg["output"]["tables"], root / cfg["output"]["logs"]
    base = load_series(cfg["data"]["step"], cfg["data"]["snr_min_db"])
    ts, te = base["time"].min(), base["time"].max()
    warm_end = ts + pd.Timedelta(days=P["warmup_days"])
    earliest = warm_end + pd.Timedelta(days=D["min_after_warmup_days"])
    latest = te - pd.Timedelta(days=D["min_before_end_days"])
    jobs = [(cfg, base, n, sp, si, sd, warm_end, earliest, latest)
            for si, (n, sp) in enumerate(D["scenarios"].items()) for sd in seeds]
    print(f"EXP08: {len(jobs)} scenario x seed jobs, {len(L['models']) * len(L['grid'])} model/lambda runs each")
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
    E["method"] = [_name(m, l) for m, l in zip(E["model"], E["lam"])]
    E.loc[(E["model"] == "Single RLS (all features)") & (E["lam"] == 1.0), "method"] = REC_RIDGE

    keys = ["scenario", "subset", "model", "lam", "method", "seed", "horizon_h"]
    agg = dict(n=("err", "size"), MAE=("err", lambda e: e.abs().mean()), RMSE=("err", _rmse))
    sc = E.groupby(keys).agg(**agg).reset_index()
    summ = sc.groupby(keys[:-2] + ["horizon_h"]).agg(RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"),
                                                       MAE_mean=("MAE", "mean")).reset_index()
    node = E.groupby(keys + ["node"]).agg(**agg).reset_index()

    # reproduction checks against exp03 (MoE, 0.999) and exp07 (single RLS, 0.999)
    e7 = pd.read_csv(tables / "exp07_summary.csv").set_index(["scenario", "subset", "method", "horizon_h"])["RMSE_mean"]
    chk = {}
    for model, ref in [("Online MoE", OURS), ("Single RLS (all features)", "Single RLS (all features)")]:
        mine = summ[(summ["model"] == model) & (summ["lam"] == L["reference"])].assign(method=ref)
        mine = mine.set_index(["scenario", "subset", "method", "horizon_h"])["RMSE_mean"]
        com = mine.index.intersection(e7.index)
        chk[model] = dict(max_abs_RMSE_diff=float((mine[com] - e7[com]).abs().max()), n_compared=len(com))

    # batch ridge baselines from exp07, same test rows
    n7 = pd.read_csv(tables / "exp07_scores_node.csv")
    n7 = n7[n7["method"].isin(DAILY)].assign(method=lambda d: d["method"].map(DAILY), model="Batch ridge", lam=np.nan)
    allnode = pd.concat([node, n7[node.columns]], ignore_index=True)
    allnode.round(4).to_csv(tables / "exp08_lambda_scores_node.csv", index=False)

    # per-device means: natural data; each drift type; all drift types pooled
    dev = allnode.groupby(["scenario", "subset", "method", "horizon_h", "node"])["RMSE"].mean().reset_index()
    pooled = (allnode[allnode["subset"] == "post"].groupby(["method", "horizon_h", "node"])["RMSE"].mean()
              .reset_index().assign(scenario="all drift", subset="post"))
    dev = pd.concat([dev, pooled], ignore_index=True)
    ours = _name("Online MoE", L["reference"])
    pairs = [(m, ours) for m in dev["method"].unique() if m != ours] + [(REC_RIDGE, "Daily ridge, all history")]
    rows = []
    for (s_, sub, h), g in dev.groupby(["scenario", "subset", "horizon_h"]):
        p = g.pivot_table(index="node", columns="method", values="RMSE")
        for a, b in pairs:
            d = (p[a] - p[b]).dropna()
            rows.append(dict(scenario=s_, subset=sub, horizon_h=h, method=a, vs=b, n_devices=len(d),
                             mean_RMSE_method=p[a].mean(), mean_RMSE_vs=p[b].mean(),
                             median_diff_RMSE=d.median(), n_method_better=int((d < 0).sum()),
                             p_wilcoxon=wilcoxon(d).pvalue if (d != 0).any() else 1.0))
    T = pd.DataFrame(rows)
    T["p_holm"] = _holm(T["p_wilcoxon"])

    summ.round(4).to_csv(tables / "exp08_lambda_summary.csv", index=False)
    T.round(6).to_csv(tables / "exp08_lambda_tests.csv", index=False)
    (logs / "exp08_env.json").write_text(json.dumps(dict(
        env=environment(), config=cfg, seeds=seeds, reproduction=chk, n_tests=len(T),
        runtime_s=round(time.time() - t0, 1)), indent=2, default=str))
    show = summ.pivot_table(index=["scenario", "subset", "method"], columns="horizon_h", values="RMSE_mean")
    print(show.round(3).to_string())
    print("reproduction:", chk)
    print(f"EXP08 done in {time.time() - t0:.0f} s")
