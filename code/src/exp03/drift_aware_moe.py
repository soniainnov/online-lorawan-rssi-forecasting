"""EXP03 (RQ2) – drift-aware MoE vs. all baselines, prequential, on natural data and injected drift.

For each scenario x seed (scenarios and change points exactly as EXP02: same inject() and rng [seed, i]):
build the causal features, then for each horizon run on the SAME test rows (exp01.split):
- the EXP01 methods (exp01._one_run): Persistence, Node mean, Seasonal naive, Static ridge, Static GBRT,
  Periodic retrain (GBRT), Sliding window (GBRT);
- Periodic retrain (ridge): ridge refit every retrain_every_h on all labels observed so far;
- Static MoE: per-node MoE (wamie.moe) fitted on the warm-up, then frozen;
- Drift-aware MoE (ours): experts (RLS with forgetting) and gate updated with every label; a drift detector
  per node runs on the prequential |error| as a link MONITOR: its alarms are recorded (exp03_alarms.csv, for
  EXP04 and for the gateway's management loop) but do not change the model (decision 30 Nov 2026);
- MoE + reset on alarm (ablation): same, but each alarm resets the node's expert covariances and gate
  (wamie.moe.NodeMoE.reset). Seed-0 checks before this run showed that resets hurt; reported as an ablation.
Label timing: the pair issued at t (target bin t+h) is used for updates only once its target bin has ended,
i.e. at t + h + step, the convention of exp01._retrained. MoE experts learn the residual y - x(t).
Outputs (results/tables/): exp03_summary.csv, exp03_scores_node.csv, exp03_daily_rel.csv,
exp03_prequential.csv (scenario none, by test day), exp03_paired_tests.csv, exp03_alarms.csv;
(results/logs/): exp03_env.json.
"""
import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.linear_model import Ridge
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from common.data import load_series, make_features
from common.env import environment
from drift.detectors import make_detector
from drift.inject import inject
from exp01.static_vs_naive import _one_run, _rmse, split
from wamie.moe import NodeMoE

OURS = "Drift-aware MoE (ours)"
RESET = "MoE + reset on alarm"
MOE = ["Static MoE", OURS, RESET]


def _groups(feats, spec):
    cols = []
    for name in spec["order"]:
        pats = spec[name]
        cols.append([c for c in feats if any(c == p or (p.endswith("*") and c.startswith(p[:-1])) for p in pats)])
    allc = list(dict.fromkeys(c for g in cols for c in g))
    return allc, [np.array([allc.index(c) for c in g]) for g in cols]


def _moe_runs(cfg, h, pool, train, test, target_end, feats, stream=None, methods=None):
    """Return {method: yhat Series on test}, alarms list, update timing (s per update, n_updates).

    stream: optional list; if given, (node, label_time, |error|) of OURS is appended for every label processed
    after the warm-up (prequential error, before the update). Used by EXP04; EXP03 outputs are unchanged.
    methods: optional subset of MOE to run (default: all)."""
    M = cfg["moe"]
    allc, groups = _groups(feats, M["groups"])
    y_col = f"y_h{h}"
    X = pool[allc].astype(float)
    mu, sd = X.loc[train.index].mean(), X.loc[train.index].std().replace(0, 1).fillna(1)
    X = ((X - mu) / sd).fillna(0.0).to_numpy()
    base_lvl = pool["tgt_lag0h"].to_numpy() if M.get("residual", True) else np.zeros(len(pool))  # EXP10 ablation
    r = pool[y_col].to_numpy() - base_lvl
    pos = {k: i for i, k in enumerate(pool.index)}
    is_train = pool.index.isin(train.index)
    ends = target_end.to_numpy()
    out = {m: pd.Series(np.nan, index=test.index) for m in (methods or MOE)}
    alarms, t_upd, n_upd = [], 0.0, 0
    for node in sorted(pool["node"].unique()):
        nd = (pool["node"] == node).to_numpy()
        tr = np.where(nd & is_train)[0]
        tr = tr[np.argsort(ends[tr], kind="stable")]
        upd = np.where(nd & ~is_train)[0]
        upd = upd[np.argsort(ends[upd], kind="stable")]
        tst = test[test["node"] == node].sort_values("time")
        tpos = np.array([pos[k] for k in tst.index])
        ttime = tst["time"].to_numpy()
        for m in (methods or MOE):
            moe = NodeMoE(groups, M)
            for i in tr:
                moe.update(X[i], r[i])
            det = make_detector(M["detector"]) if m in (OURS, RESET) else None
            pred = np.empty(len(tpos))
            j = 0
            for q, (i, t) in enumerate(zip(tpos, ttime)):
                if m != "Static MoE":
                    while j < len(upd) and ends[upd[j]] <= t:
                        k = upd[j]
                        t0 = time.perf_counter()
                        e = moe.predict(X[k]) - r[k]
                        if stream is not None and m == OURS:
                            stream.append((node, ends[k], abs(e)))
                        moe.update(X[k], r[k])
                        if det is not None and det.update(abs(e)):
                            if m == RESET:
                                moe.reset()
                            else:
                                alarms.append((node, ends[k]))
                        if m == OURS:
                            t_upd += time.perf_counter() - t0
                            n_upd += 1
                        j += 1
                pred[q] = moe.predict(X[i])
            out[m].loc[tst.index] = pred + base_lvl[tpos]
    n_params = NodeMoE(groups, M).n_params()
    return out, alarms, (t_upd / max(n_upd, 1), n_upd, n_params, len(allc))


def _ridge_retrained(cfg, pool, test, X, y, target_end):
    every = pd.Timedelta(hours=cfg["protocol"]["retrain_every_h"])
    out = pd.Series(np.nan, index=test.index)
    r = test["time"].min()
    while r <= test["time"].max():
        block = test.index[(test["time"] >= r) & (test["time"] < r + every)]
        if len(block):
            ok = (target_end <= r)
            ok = ok[ok].index
            model = make_pipeline(SimpleImputer(strategy="mean"), StandardScaler(), Ridge(**cfg["models"]["ridge"]))
            out.loc[block] = model.fit(X.loc[ok], y.loc[ok]).predict(X.loc[block])
        r += every
    return out


def _scenario_seed(cfg, base, name, spec, si, seed, warm_end, earliest, latest):
    step, horizons = cfg["data"]["step"], cfg["horizons_h"]
    window = pd.Timedelta(days=cfg["protocol"]["sliding_window_days"])
    rng = np.random.default_rng([seed, si])
    s, ev = inject(base, spec, rng, earliest, latest, step, cfg["drift"]["column"])
    F, feats = make_features(s, step, horizons, cfg["target"])
    X = F[feats]
    E, A, T = [], [], []
    for h in horizons:
        pool, train, test, target_end = split(F, h, warm_end, step)
        E.append(_one_run(cfg, h, seed, pool, train, test, X.loc[pool.index], target_end, step, window))
        with threadpool_limits(1):
            extra = {"Periodic retrain (ridge)": _ridge_retrained(cfg, pool, test, X.loc[pool.index],
                                                                  pool[f"y_h{h}"], target_end)}
        moe, alarms, timing = _moe_runs(cfg, h, pool, train, test, target_end, feats)
        extra.update(moe)
        E.append(pd.concat([pd.DataFrame({"method": m, "seed": seed, "horizon_h": h,
                                          "node": test["node"].to_numpy(), "time": test["time"].array,
                                          "y": test[f"y_h{h}"].to_numpy(), "yhat": p.to_numpy()})
                            for m, p in extra.items()], ignore_index=True))
        A += [(name, seed, h, n, t) for n, t in alarms]
        T.append(dict(scenario=name, seed=seed, horizon_h=h, update_s=timing[0], n_updates=timing[1],
                      floats_per_node=timing[2], n_features=timing[3]))
    E = pd.concat(E, ignore_index=True)
    E["scenario"] = name
    return E, ev.assign(scenario=name, seed=seed), A, T


def _paired(scores, seeds):
    rows = []
    for (sc, sub, h), g in scores.groupby(["scenario", "subset", "horizon_h"]):
        if sc == "none":
            g = g[g["seed"] == seeds[0]]  # all seeds are identical without injected drift
        p = g.pivot_table(index=["seed", "node"], columns="method", values="RMSE")
        if OURS not in p:
            continue
        for b in [c for c in p.columns if c != OURS]:
            d = (p[OURS] - p[b]).dropna()
            if len(d) < 5:
                continue
            stat = wilcoxon(d) if (d != 0).any() else None
            rows.append(dict(scenario=sc, subset=sub, horizon_h=h, baseline=b, n_pairs=len(d),
                             median_diff_RMSE=d.median(), ours_better_share=(d < 0).mean(),
                             p_wilcoxon=stat.pvalue if stat else 1.0))
    return pd.DataFrame(rows)


def run(cfg, root, seeds):
    t_start = time.time()
    P, D = cfg["protocol"], cfg["drift"]
    tables, logs = root / cfg["output"]["tables"], root / cfg["output"]["logs"]
    for d in (tables, logs):
        d.mkdir(parents=True, exist_ok=True)
    base = load_series(cfg["data"]["step"], cfg["data"]["snr_min_db"])
    t0, t1 = base["time"].min(), base["time"].max()
    warm_end = t0 + pd.Timedelta(days=P["warmup_days"])
    earliest = warm_end + pd.Timedelta(days=D["min_after_warmup_days"])
    latest = t1 - pd.Timedelta(days=D["min_before_end_days"])
    scen = list(D["scenarios"].items())
    print(f"EXP03: {len(scen)} scenarios x {len(seeds)} seeds")
    jobs = [(cfg, base, name, spec, si, seed, warm_end, earliest, latest)
            for si, (name, spec) in enumerate(scen) for seed in seeds]
    res = Parallel(n_jobs=min(len(jobs), cfg.get("n_jobs", -1)), verbose=5)(delayed(_scenario_seed)(*j) for j in jobs)
    E = pd.concat([r[0] for r in res], ignore_index=True)
    ev = pd.concat([r[1] for r in res if len(r[1])], ignore_index=True)
    alarms = pd.DataFrame([a for r in res for a in r[2]], columns=["scenario", "seed", "horizon_h", "node", "t_alarm"])
    timing = pd.DataFrame([t for r in res for t in r[3]])

    E["err"] = E["yhat"] - E["y"]
    assert E["err"].notna().all(), "missing predictions"
    E["target_time"] = E["time"] + pd.to_timedelta(E["horizon_h"], unit="h")
    first = ev.groupby(["scenario", "seed", "node"])["t_start"].min().rename("t_change").reset_index()
    E = E.merge(first, on=["scenario", "seed", "node"], how="left")
    E["post"] = E["t_change"].notna() & (E["target_time"] >= E["t_change"])

    keys = ["scenario", "method", "seed", "horizon_h"]
    agg = dict(n=("err", "size"), MAE=("err", lambda e: e.abs().mean()), RMSE=("err", _rmse))
    scores = pd.concat([E.groupby(keys).agg(**agg).reset_index().assign(subset="overall"),
                        E[E["post"]].groupby(keys).agg(**agg).reset_index().assign(subset="post")], ignore_index=True)
    summ = scores.groupby(["scenario", "subset", "method", "horizon_h"]).agg(
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"), RMSE_mean=("RMSE", "mean"),
        RMSE_std=("RMSE", "std"), n_seeds=("seed", "nunique")).reset_index()
    pers = summ[summ["method"] == "Persistence"].set_index(["scenario", "subset", "horizon_h"])["RMSE_mean"]
    summ["skill_RMSE_vs_persistence"] = 1 - summ["RMSE_mean"] / pd.Series(
        list(zip(summ["scenario"], summ["subset"], summ["horizon_h"]))).map(pers).values

    node_scores = pd.concat([E.groupby(keys + ["node"]).agg(**agg).reset_index().assign(subset="overall"),
                             E[E["post"]].groupby(keys + ["node"]).agg(**agg).reset_index().assign(subset="post")],
                            ignore_index=True)
    paired = _paired(node_scores, seeds)

    A = E[E["t_change"].notna()].copy()
    A["day_rel"] = np.floor((A["target_time"] - A["t_change"]) / pd.Timedelta(days=1)).astype(int)
    daily_rel = A[A["day_rel"] >= -D["pre_days"]].groupby(keys + ["day_rel"]).agg(**agg).reset_index()
    N = E[E["scenario"] == "none"].copy()
    N["day"] = ((N["time"] - warm_end) / pd.Timedelta(days=1)).astype(int)
    preq = N.groupby(keys + ["day"]).agg(**agg).reset_index()

    for df, fn in [(summ, "summary"), (node_scores, "scores_node"), (daily_rel, "daily_rel"),
                   (preq, "prequential"), (paired, "paired_tests"), (alarms, "alarms")]:
        df.round(6 if fn == "paired_tests" else 4).to_csv(tables / f"exp03_{fn}.csv", index=False)
    (logs / "exp03_env.json").write_text(json.dumps(dict(
        env=environment(), config=cfg, seeds=seeds, warmup_end=str(warm_end),
        moe_update_us_mean=round(1e6 * timing["update_s"].mean(), 1),
        moe_floats_per_node=int(timing["floats_per_node"].iloc[0]), moe_n_features=int(timing["n_features"].iloc[0]),
        alarms_per_scenario=alarms.groupby("scenario").size().to_dict(),
        runtime_s=round(time.time() - t_start, 1),
        notes=["Update latency measured on the experiment machine (single thread, Python/numpy), "
               "not on a gateway; EXP05 does the edge profile."]), indent=2, default=str))
    show = summ[summ["subset"].eq("post") | summ["scenario"].eq("none")]
    show = show[show["method"].isin(["Persistence", "Static ridge", "Periodic retrain", "Periodic retrain (ridge)"] + MOE)]
    print(show.pivot_table(index=["scenario", "subset", "method"], columns="horizon_h", values="RMSE_mean").round(3).to_string())
    print(f"EXP03 done in {time.time() - t_start:.0f} s")
