"""EXP05 (RQ2) – cost of keeping the forecaster up to date: ours (per-device RLS mixture, wamie.moe) vs. the daily
batch refits of EXP03 (ridge, GBRT). No gateway hardware is available (the paper), so we report
(a) hardware-independent counts derived from the algorithms and (b) single-thread wall-clock time and peak Python
memory (tracemalloc) on the development laptop, labelled as such.

Counts
- Ours, per device: state = sum_k [(d_k+1) + (d_k+1)^2] + K values; nothing else is stored. One RLS update of an
  expert with n = d_k + 1 coefficients costs 4 n^2 + 4 n multiply/add operations (P z, z.Pz, gain, weight update,
  outer product, covariance update and scaling); the gate adds O(K).
- Batch ridge refit on N stored rows of p features: forming X'X costs N p^2, solving costs ~p^3/3 (plus N p for
  standardisation); stored history = N p values. A daily refit is amortised over `labels_per_day` labels.
Timing (natural data, h = 24 h, same features and pipelines as EXP03)
- Ours: time of NodeMoE.update per label over the whole test period, all devices (threads limited to 1).
- Ridge / GBRT: time of one refit on the history available after `history_days` days.
Time and memory are measured in SEPARATE passes (tracemalloc slows Python down); summaries use medians over
repetitions (laptop scheduling noise), with the inter-quartile range as spread.
Outputs (results/tables/): exp05_cost_curve.csv (method, seed, history_days, n_rows, fit_s, peak_mb, stored_values),
exp05_cost_summary.csv; (results/logs/): exp05_env.json.
"""
import json
import time
import tracemalloc

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from common.data import load_series, make_features
from common.env import environment
from exp01.static_vs_naive import split
from exp03.drift_aware_moe import OURS, _groups
from wamie.moe import NodeMoE

RIDGE, GBRT = "Periodic retrain (ridge)", "Periodic retrain"


def _ours_timing(cfg, pool, train, target_end, feats, h, trace=False):
    """Replay all labels (warm-up fit + test updates) through per-device NodeMoE; time update() only.
    trace=False: timing pass (no tracemalloc, which slows Python down); trace=True: memory pass (peak only)."""
    M = cfg["moe"]
    allc, groups = _groups(feats, M["groups"])
    X = pool[allc].astype(float)
    mu, sd = X.loc[train.index].mean(), X.loc[train.index].std().replace(0, 1).fillna(1)
    X = ((X - mu) / sd).fillna(0.0).to_numpy()
    r = (pool[f"y_h{h}"] - pool["tgt_lag0h"]).to_numpy()
    ends = target_end.to_numpy()
    tot, n = 0.0, 0
    if trace:
        tracemalloc.start()
    for node in sorted(pool["node"].unique()):
        idx = np.where((pool["node"] == node).to_numpy())[0]
        idx = idx[np.argsort(ends[idx], kind="stable")]
        moe = NodeMoE(groups, M)
        for i in idx:
            t0 = time.perf_counter()
            moe.update(X[i], r[i])
            tot += time.perf_counter() - t0
            n += 1
    peak = np.nan
    if trace:
        peak = tracemalloc.get_traced_memory()[1] / 2**20
        tracemalloc.stop()
    return tot / n, n, peak, moe.n_params(), [len(g) for g in groups]


def _model(method, cfg, seed):
    if method == RIDGE:
        return make_pipeline(SimpleImputer(strategy="mean"), StandardScaler(), Ridge(**cfg["models"]["ridge"]))
    return HistGradientBoostingRegressor(random_state=seed, **cfg["models"]["gbrt"])


def _fit(method, cfg, seed, X, y):
    """Timing pass without tracemalloc, then a separate memory pass with it."""
    m = _model(method, cfg, seed)
    t0 = time.perf_counter()
    m.fit(X, y)
    dt = time.perf_counter() - t0
    m = _model(method, cfg, seed)
    tracemalloc.start()
    m.fit(X, y)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return dt, peak / 2**20


def run(cfg, root, seeds):
    t_start = time.time()
    C, P = cfg["cost"], cfg["protocol"]
    h = C["horizon_h"]
    tables, logs = root / cfg["output"]["tables"], root / cfg["output"]["logs"]
    step = cfg["data"]["step"]
    base = load_series(step, cfg["data"]["snr_min_db"])
    t0 = base["time"].min()
    warm_end = t0 + pd.Timedelta(days=P["warmup_days"])
    F, feats = make_features(base, step, [h], cfg["target"])
    pool, train, test, target_end = split(F, h, warm_end, step)
    Xp, yp = F.loc[pool.index, feats], pool[f"y_h{h}"]
    p = len(feats)

    rows, ours = [], []
    with threadpool_limits(1):
        for seed in seeds:
            us, n_upd, _, n_params, dks = _ours_timing(cfg, pool, train, target_end, feats, h)
            _, _, peak, _, _ = _ours_timing(cfg, pool, train, target_end, feats, h, trace=True)
            ours.append(dict(seed=seed, update_us=1e6 * us, n_updates=n_upd, peak_mb=peak))
            for d in C["history_days"]:
                ok = (target_end <= t0 + pd.Timedelta(days=d)).to_numpy()
                for m in [RIDGE, GBRT]:
                    dt, pk = _fit(m, cfg, seed, Xp[ok], yp[ok])
                    rows.append(dict(method=m, seed=seed, history_days=d, n_rows=int(ok.sum()), fit_s=dt,
                                     peak_mb=pk, stored_values=int(ok.sum()) * p))
            print(f"  seed {seed}: ours {1e6 * us:.1f} us/update; refits done")
    curve = pd.DataFrame(rows)
    O = pd.DataFrame(ours)

    ops_rls = sum(4 * (dk + 1) ** 2 + 4 * (dk + 1) for dk in dks)
    n_dev = pool["node"].nunique()
    last = curve[curve["history_days"] == max(C["history_days"])]
    Nmax = int(last["n_rows"].iloc[0])
    ops_ridge = Nmax * p ** 2 + p ** 3 / 3 + Nmax * p
    L = C["labels_per_day"]
    # medians over the repetitions (robust to OS scheduling noise on a laptop); IQR reported as spread
    iqr = lambda s: s.quantile(0.75) - s.quantile(0.25)  # noqa: E731
    summ = [dict(method=OURS, stored_values=n_params * n_dev, stored_values_per_device=n_params,
                 ops_per_label=ops_rls, time_per_label_us=O["update_us"].median(),
                 time_per_label_us_iqr=iqr(O["update_us"]), refit_s=np.nan, peak_mb=O["peak_mb"].median(),
                 grows_with_history=False)]
    for m in [RIDGE, GBRT]:
        g = last[last["method"] == m]
        summ.append(dict(method=m, stored_values=Nmax * p, stored_values_per_device=Nmax * p / n_dev,
                         ops_per_label=ops_ridge / L if m == RIDGE else np.nan,
                         time_per_label_us=1e6 * g["fit_s"].median() / L, time_per_label_us_iqr=1e6 * iqr(g["fit_s"]) / L,
                         refit_s=g["fit_s"].median(), peak_mb=g["peak_mb"].median(), grows_with_history=True))
    S = pd.DataFrame(summ)
    curve.round(6).to_csv(tables / "exp05_cost_curve.csv", index=False)
    S.round(4).to_csv(tables / "exp05_cost_summary.csv", index=False)
    import platform
    (logs / "exp05_env.json").write_text(json.dumps(dict(
        env=environment(), machine=platform.machine(), processor=platform.processor(), config=cfg, seeds=seeds,
        n_features_batch=p, n_devices=n_dev, expert_dims=dks, history_rows_max=Nmax,
        notes=["Laptop timings, single thread (threadpoolctl), not gateway measurements.",
               "tracemalloc counts Python/numpy allocations during the measured call, not process RSS."],
        runtime_s=round(time.time() - t_start, 1)), indent=2, default=str))
    print(S.round(3).to_string(index=False))
    print(f"EXP05 done in {time.time() - t_start:.0f} s")
