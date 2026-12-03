"""Synthetic drift injection on the regular per-node series (output of common.data.load_series).

Drift is an additive offset (dB) on one signal column (default `rssi`); the clean value is kept in
`<col>_clean` and the offset in `drift_offset`. SNR/margin is left unchanged by default: on these
short links SNR is saturated (the paper), so a few dB of extra loss would not
move it. Change points are drawn on the bin grid inside [earliest, latest] (set by the caller),
with a numpy Generator, so every scenario is reproducible from (seed, scenario index).

Types (parameters in the experiment config):
  none      : no change (sanity reference)
  abrupt    : offset delta_db from t0 on, on n_nodes random nodes (e.g. new obstruction)
  gradual   : linear ramp 0 -> delta_db over ramp_days from t0, then constant (e.g. vegetation growth)
  recurring : delta_db during [t0 + k*period, t0 + k*period + duration), k = 0, 1, ... (recurring blockage)
  gateway   : from t0 on, every node gets its own offset ~ N(mean_db, std_db) (gateway/antenna change)
  weather   : concept drift in P(rssi | weather): from t0 on, on n_nodes random nodes, add
              slope_db_per_c * (temp(t) - T_ref(t)), T_ref(t) = trailing 7-day mean temperature (so the seasonal
              trend adds no level shift; the RSSI response to temperature swings changes, e.g. wet foliage / new antenna)
Returns (series_with_drift, events) where events has one row per (node, episode):
  type, node, t_start, t_end, delta_db  (t_end = end of ramp / episode / series; for `weather`,
  delta_db holds the slope in dB per degC).
"""
import numpy as np
import pandas as pd


def inject(series, spec, rng, earliest, latest, step, col="rssi"):
    kind = spec["type"]
    out = series.copy()
    out[f"{col}_clean"] = out[col]
    out["drift_offset"] = 0.0
    if kind == "none":
        return out, pd.DataFrame(columns=["type", "node", "t_start", "t_end", "delta_db"])

    nodes = sorted(out["node"].unique())
    end = out["time"].max()
    ramp = pd.Timedelta(days=spec.get("ramp_days", 0))
    grid = pd.date_range(earliest, latest - ramp, freq=step)
    if len(grid) == 0:
        raise ValueError(f"{kind}: no admissible change point between {earliest} and {latest - ramp}")
    t0 = grid[rng.integers(len(grid))]

    if kind == "gateway":
        hit = nodes
        deltas = dict(zip(hit, rng.normal(spec["mean_db"], spec["std_db"], len(hit))))
    else:
        hit = sorted(rng.choice(nodes, size=spec["n_nodes"], replace=False))
        deltas = {n: spec["slope_db_per_c"] if kind == "weather" else spec["delta_db"] for n in hit}

    events = []
    t = out["time"]
    for n in hit:
        on = (out["node"] == n) & (t >= t0)
        d = deltas[n]
        if kind in ("abrupt", "gateway"):
            off = np.where(on, d, 0.0)
            events.append((kind, n, t0, end, d))
        elif kind == "gradual":
            frac = ((t - t0) / ramp).clip(0, 1)
            off = np.where(on, d * frac, 0.0)
            events.append((kind, n, t0, t0 + ramp, d))
        elif kind == "weather":
            # anomaly w.r.t. the trailing 7-day mean temperature of the same node (time-based window)
            nd = out["node"] == n
            tr = (out.loc[nd].set_index("time")["temp"].rolling("7D", min_periods=1).mean().values)
            t_ref = pd.Series(np.nan, index=out.index)
            t_ref.loc[nd] = tr
            off = np.where(on, d * (out["temp"] - t_ref), 0.0)
            off = np.nan_to_num(off)  # bins without weather keep their clean value
            events.append((kind, n, t0, end, d))
        elif kind == "recurring":
            period, dur = pd.Timedelta(days=spec["period_days"]), pd.Timedelta(days=spec["duration_days"])
            phase = (t - t0) % period
            off = np.where(on & (phase < dur), d, 0.0)
            k = 0
            while t0 + k * period <= end:
                s = t0 + k * period
                events.append((kind, n, s, min(s + dur, end), d))
                k += 1
        else:
            raise ValueError(f"unknown drift type {kind}")
        out["drift_offset"] += off
    out[col] = out[f"{col}_clean"] + out["drift_offset"]
    return out, pd.DataFrame(events, columns=["type", "node", "t_start", "t_end", "delta_db"])
