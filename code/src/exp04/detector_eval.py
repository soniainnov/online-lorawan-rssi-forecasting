"""EXP04 (RQ2) – drift detectors as link monitors on the prequential error of the forecaster.

1. For every scenario x seed x horizon (scenarios and change points exactly as EXP02/EXP03), run the EXP03
   forecaster ("Drift-aware MoE (ours)", exp03._moe_runs) and record its prequential |error| per device and label
   (label time = end of the target bin, when the gateway would know it).
2. Normalise each device stream by its mean |error| over the first `calibration_days` test days; detectors start
   after that (all injected change points are later: EXP02 min_after_warmup_days = 7).
3. Run every detector setting of the grid of each signal, fed hourly (every value) or daily (mean per UTC day, at
   the end of the day). The detectors never change the forecaster. Signals (EXP04.yaml monitor.signals):
   - error : |prequential error| / calibration-week mean |error| (per device and horizon)
   - level : RSSI of the device (hourly bin, known at bin end), standardised by its calibration-week mean and std;
             horizon-independent (horizon_h = 0). Added after the error results; grid fixed before its run.
Metrics per detector setting x input x horizon (x drift type):
- detection_rate : share of affected (seed, device) streams with >= 1 alarm in [t_change, t_change + window]
- delay_median_d : median days from t_change to the first such alarm (detected streams only)
- chance_rate    : matched null: share of the same (seed, device, horizon) streams of the natural data (scenario
                   none, no injected drift) with >= 1 alarm in the same window [t_change, t_change + window].
                   detection_rate - chance_rate = lift (alarms that the injected drift adds)
- fa_per_30d     : alarms per 30 stream-days on the natural data (scenario none). An UPPER BOUND on false alarms:
                   the public data contain natural drift, so some of these alarms may be true.
- fa_per_30d_pre : same, on all drift scenarios before t_change on affected devices and on unaffected devices
Outputs: results/tables/exp04_detectors.csv (by drift type), exp04_detectors_pooled.csv (pooled over drift types),
results/logs/exp04_env.json.
"""
import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common.data import load_series, make_features
from common.env import environment
from drift.detectors import make_detector
from drift.inject import inject
from exp01.static_vs_naive import split
from exp03.drift_aware_moe import OURS, _moe_runs


def _streams(cfg, base, name, spec, si, seed, warm_end, earliest, latest):
    step, horizons = cfg["data"]["step"], cfg["horizons_h"]
    s, ev = inject(base, spec, np.random.default_rng([seed, si]), earliest, latest, step, cfg["drift"]["column"])
    F, feats = make_features(s, step, horizons, cfg["target"])
    rows = []
    for h in horizons:
        pool, train, test, target_end = split(F, h, warm_end, step)
        st = []
        _moe_runs(cfg, h, pool, train, test, target_end, feats, stream=st, methods=[OURS])
        rows.append(pd.DataFrame(st, columns=["node", "t", "ae"]).assign(horizon_h=h))
    out = pd.concat(rows, ignore_index=True).assign(signal="error")
    lv = s[s["time"] >= warm_end].dropna(subset=[cfg["drift"]["column"]])
    lv = pd.DataFrame({"node": lv["node"], "t": lv["time"] + pd.Timedelta(step),
                       "ae": lv[cfg["drift"]["column"]], "horizon_h": 0, "signal": "level"})
    out = pd.concat([out, lv], ignore_index=True).assign(scenario=name, seed=seed)
    return out, ev.assign(scenario=name, seed=seed)


def _settings(M):
    out = []
    for sig, sg in M["signals"].items():
        for name, g in sg["grid"].items():
            for inp in M["inputs"]:
                vals = g["values"][inp] if isinstance(g["values"], dict) else g["values"]
                for v in vals:
                    params = dict(g["fixed"][inp])
                    params[g["param"]] = v
                    out.append(dict(signal=sig, detector=name, input=inp, param=g["param"], value=v, params=params))
    return out


def _run_setting(setting, streams):
    """streams: list of (key, times ndarray, values ndarray). Returns list of (key, alarm_times)."""
    res = []
    for key, times, vals in streams:
        det = make_detector({"name": setting["detector"], "params": setting["params"]})
        res.append((key, [t for t, v in zip(times, vals) if det.update(v)]))
    return res


def run(cfg, root, seeds):
    t_start = time.time()
    P, D, M = cfg["protocol"], cfg["drift"], cfg["monitor"]
    tables, logs = root / cfg["output"]["tables"], root / cfg["output"]["logs"]
    base = load_series(cfg["data"]["step"], cfg["data"]["snr_min_db"])
    t0, t1 = base["time"].min(), base["time"].max()
    warm_end = t0 + pd.Timedelta(days=P["warmup_days"])
    earliest = warm_end + pd.Timedelta(days=D["min_after_warmup_days"])
    latest = t1 - pd.Timedelta(days=D["min_before_end_days"])
    cal_end = warm_end + pd.Timedelta(days=M["calibration_days"])
    assert cal_end <= earliest, "calibration must end before the earliest change point"
    scen = list(D["scenarios"].items())
    print(f"EXP04: {len(scen)} scenarios x {len(seeds)} seeds; detectors start {cal_end}")

    jobs = [(cfg, base, name, spec, si, seed, warm_end, earliest, latest)
            for si, (name, spec) in enumerate(scen) for seed in seeds]
    res = Parallel(n_jobs=min(len(jobs), cfg.get("n_jobs", -1)), verbose=5)(delayed(_streams)(*j) for j in jobs)
    S = pd.concat([r[0] for r in res], ignore_index=True)
    ev = pd.concat([r[1] for r in res if len(r[1])], ignore_index=True)
    tchg = ev.groupby(["scenario", "seed", "node"])["t_start"].min()

    # normalise per stream with its calibration week; keep post-calibration values only
    keys = ["scenario", "seed", "horizon_h", "node"]
    S["t"] = pd.to_datetime(S["t"], utc=True)
    stream_sets, span_end = {}, {}
    for sig, Sg in S.groupby("signal"):
        Sg = Sg.copy()
        cal = Sg[Sg["t"] < cal_end].groupby(keys)["ae"].agg(["mean", "std"])
        Sg = Sg.join(cal, on=keys)
        Sg = Sg[Sg["t"] >= cal_end].copy()
        Sg["x"] = Sg["ae"] / Sg["mean"] if sig == "error" else (Sg["ae"] - Sg["mean"]) / Sg["std"]
        daily = Sg.assign(day=Sg["t"].dt.floor("D")).groupby(keys + ["day"])["x"].mean().reset_index()
        daily["t"] = daily["day"] + pd.Timedelta(days=1)
        for inp, df in [("hourly", Sg), ("daily", daily)]:
            stream_sets[(sig, inp)] = [(k, g["t"].to_numpy(), g["x"].to_numpy())
                                       for k, g in df.sort_values("t").groupby(keys)]
        span_end.update({(sig,) + k: g["t"].max() for k, g in Sg.groupby(keys)})

    settings = _settings(M)
    print(f"  {len(settings)} detector settings; streams per set: "
          + ", ".join(f"{k}={len(v)}" for k, v in stream_sets.items()))
    alarms = Parallel(n_jobs=cfg.get("n_jobs", -1), verbose=5)(
        delayed(_run_setting)(st, stream_sets[(st["signal"], st["input"])]) for st in settings)

    W = pd.Timedelta(days=M["detection_window_days"])
    rows = []
    for st, res_st in zip(settings, alarms):
        null = {(seed, h, node): pd.to_datetime(pd.Series(al), utc=True)
                for (sc, seed, h, node), al in res_st if sc == "none"}
        for key, al in res_st:
            sc, seed, h, node = key
            al = pd.to_datetime(pd.Series(al), utc=True) if len(al) else pd.Series([], dtype="datetime64[ns, UTC]")
            tc = tchg.get((sc, seed, node))
            end = span_end[(st["signal"],) + key]
            if tc is None:  # natural data or unaffected device: every alarm counts as (upper-bound) false alarm
                clean_days, fa = (end - cal_end) / pd.Timedelta(days=1), len(al)
                det, delay, chance = np.nan, np.nan, np.nan
            else:
                clean_days = (tc - cal_end) / pd.Timedelta(days=1)
                fa = int((al < tc).sum())
                hit = al[(al >= tc) & (al <= tc + W)]
                det = float(len(hit) > 0)
                delay = (hit.min() - tc) / pd.Timedelta(days=1) if len(hit) else np.nan
                na = null.get((seed, h, node), pd.Series([], dtype="datetime64[ns, UTC]"))
                chance = float(((na >= tc) & (na <= tc + W)).any())
            rows.append(dict(signal=st["signal"], detector=st["detector"], input=st["input"], param=st["param"], value=st["value"],
                             scenario=sc, seed=seed, horizon_h=h, node=node, affected=tc is not None,
                             n_alarms=len(al), clean_days=clean_days, false_alarms=fa, detected=det, delay_d=delay,
                             chance=chance))
    R = pd.DataFrame(rows)

    g = ["signal", "detector", "input", "param", "value", "horizon_h"]

    def _summ(df, by):
        aff = df[df["affected"]]
        out = aff.groupby(by).agg(detection_rate=("detected", "mean"), chance_rate=("chance", "mean"),
                                  delay_median_d=("delay_d", "median"), n_affected_streams=("detected", "size"))
        out["lift"] = out["detection_rate"] - out["chance_rate"]
        pre = df[df["scenario"] != "none"].groupby(by).apply(
            lambda x: 30 * x["false_alarms"].sum() / x["clean_days"].sum(), include_groups=False).rename("fa_per_30d_pre")
        return out.join(pre)

    nat = R[R["scenario"] == "none"].groupby(g).apply(
        lambda x: 30 * x["false_alarms"].sum() / x["clean_days"].sum(), include_groups=False).rename("fa_per_30d")
    by_type = _summ(R[R["scenario"] != "none"], g + ["scenario"]).reset_index().join(nat, on=g)
    pooled = _summ(R[R["scenario"] != "none"], g).reset_index().join(nat, on=g)
    num = {c: 4 for c in ["detection_rate", "chance_rate", "lift", "delay_median_d", "fa_per_30d", "fa_per_30d_pre"]}
    by_type.round(num).to_csv(tables / "exp04_detectors.csv", index=False)  # `value` kept unrounded (1e-6 ... 1e-2)
    pooled.round(num).to_csv(tables / "exp04_detectors_pooled.csv", index=False)
    (logs / "exp04_env.json").write_text(json.dumps(dict(
        env=environment(), config=cfg, seeds=seeds, calibration_end=str(cal_end),
        n_streams={f"{a}/{b}": len(v) for (a, b), v in stream_sets.items()}, runtime_s=round(time.time() - t_start, 1)), indent=2, default=str))
    print(pooled.round(3).to_string(index=False))
    print(f"EXP04 done in {time.time() - t_start:.0f} s")
