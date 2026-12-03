"""RQ1 checks: forecast bias / out-of-range inputs of static models after injected drift, and paired tests.

(a) For every drift type x seed x horizon in checks.horizons_h, inject drift exactly as EXP02 (same rng), fit
    Static GBRT and Static ridge on the warm-up exactly as EXP01, and on the affected devices after the change point
    report: n, RMSE, bias = mean(forecast - actual) (positive = forecast too high, i.e. stuck at the pre-drift
    level after a drop), and below_range = share of test rows whose current RSSI x(t) is below the minimum x seen
    for that device in the warm-up training pairs. Persistence is included as a reference.
(b) From results/tables/exp03_scores_node.csv (subset post): two-sided Wilcoxon signed-rank tests over
    (seed, device) pairs of per-device RMSE for each (method, baseline, horizon) in checks.tests and each drift
    type, Holm-corrected over that family. EXP03 re-runs the EXP01 methods; consistency with
    exp02_summary.csv is checked and logged.
Outputs: results/tables/rq1_bias.csv, rq1_bias_summary.csv, rq1_paired_tests_holm.csv; results/logs/rq1chk_env.json.
"""
import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from threadpoolctl import threadpool_limits

from common.data import load_series, make_features
from common.env import environment
from drift.inject import inject
from exp01.static_vs_naive import _gbrt, _ridge, split


def _holm(pv):
    pv = np.asarray(pv, dtype=float)
    order = np.argsort(pv)
    adj = np.maximum.accumulate((len(pv) - np.arange(len(pv))) * pv[order])
    out = np.empty_like(adj)
    out[order] = np.minimum(adj, 1.0)
    return out


def _one(cfg, base, name, spec, si, seed, warm_end, earliest, latest):
    step = cfg["data"]["step"]
    s, ev = inject(base, spec, np.random.default_rng([seed, si]), earliest, latest, step, cfg["drift"]["column"])
    hs = cfg["checks"]["horizons_h"]
    F, feats = make_features(s, step, hs, cfg["target"])
    tc = ev.groupby("node")["t_start"].min()
    rows = []
    for h in hs:
        pool, train, test, _ = split(F, h, warm_end, step)
        Xp, y = F.loc[pool.index, feats], f"y_h{h}"
        with threadpool_limits(1):
            pred = {"Static GBRT": _gbrt(cfg, seed).fit(Xp.loc[train.index], train[y]).predict(Xp.loc[test.index]),
                    "Static ridge": _ridge(cfg).fit(Xp.loc[train.index], train[y]).predict(Xp.loc[test.index]),
                    "Persistence": test["tgt_lag0h"].to_numpy()}
        lo = train.groupby("node")["tgt_lag0h"].min()
        post = test["node"].map(tc).notna() & (test["time"] + pd.Timedelta(hours=h) >= test["node"].map(tc))
        below = (test["tgt_lag0h"] < test["node"].map(lo))[post]
        for m, p in pred.items():
            e = (pd.Series(p, index=test.index) - test[y])[post]
            rows.append(dict(scenario=name, seed=seed, horizon_h=h, method=m, n=len(e), rmse=float(np.sqrt((e ** 2).mean())),
                             bias=float(e.mean()), below_range=float(below.mean())))
    return rows


def run(cfg, root, seeds):
    t0 = time.time()
    P, D, C = cfg["protocol"], cfg["drift"], cfg["checks"]
    tables, logs = root / cfg["output"]["tables"], root / cfg["output"]["logs"]
    base = load_series(cfg["data"]["step"], cfg["data"]["snr_min_db"])
    ts, te = base["time"].min(), base["time"].max()
    warm_end = ts + pd.Timedelta(days=P["warmup_days"])
    earliest = warm_end + pd.Timedelta(days=D["min_after_warmup_days"])
    latest = te - pd.Timedelta(days=D["min_before_end_days"])
    jobs = [(cfg, base, n, sp, si, sd, warm_end, earliest, latest)
            for si, (n, sp) in enumerate(D["scenarios"].items()) if sp["type"] != "none" for sd in seeds]
    res = Parallel(n_jobs=-1)(delayed(_one)(*j) for j in jobs)
    B = pd.DataFrame([r for rr in res for r in rr])
    B.round(4).to_csv(tables / "rq1_bias.csv", index=False)
    S = B.groupby(["scenario", "horizon_h", "method"]).agg(rmse=("rmse", "mean"), bias=("bias", "mean"),
                                                           below_range=("below_range", "mean")).reset_index()
    S.round(4).to_csv(tables / "rq1_bias_summary.csv", index=False)

    # (b) paired tests from EXP03 per-device scores
    N = pd.read_csv(tables / "exp03_scores_node.csv")
    N = N[(N["subset"] == "post") & (N["scenario"] != "none")]
    rows = []
    for m, b, h in C["tests"]:
        for sc, g in N[N["horizon_h"] == h].groupby("scenario"):
            p = g.pivot_table(index=["seed", "node"], columns="method", values="RMSE")
            d = (p[m] - p[b]).dropna()
            rows.append(dict(method=m, baseline=b, horizon_h=h, scenario=sc, n_pairs=len(d),
                             median_diff_RMSE=d.median(), method_worse_share=(d > 0).mean(),
                             p_wilcoxon=wilcoxon(d).pvalue if (d != 0).any() else 1.0))
    T = pd.DataFrame(rows)
    T["p_holm"] = _holm(T["p_wilcoxon"])
    T.round(6).to_csv(tables / "rq1_paired_tests_holm.csv", index=False)

    # consistency: EXP03 re-run of EXP01 methods vs EXP02 summary (post subset)
    e2 = pd.read_csv(tables / "exp02_summary.csv").query("subset == 'post'").set_index(["scenario", "method", "horizon_h"])["RMSE_mean"]
    e3 = pd.read_csv(tables / "exp03_summary.csv").query("subset == 'post'").set_index(["scenario", "method", "horizon_h"])["RMSE_mean"]
    common = e2.index.intersection(e3.index)
    diff = float((e2[common] - e3[common]).abs().max())
    (logs / "rq1chk_env.json").write_text(json.dumps(dict(env=environment(), config=cfg, seeds=seeds,
        exp02_vs_exp03_max_abs_RMSE_diff=diff, n_compared=len(common), runtime_s=round(time.time() - t0, 1)),
        indent=2, default=str))
    print(S.round(3).to_string(index=False))
    print(T.round(4).to_string(index=False))
    print("EXP02 vs EXP03 max |dRMSE|:", diff, "over", len(common))
