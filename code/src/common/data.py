"""Goldoni et al. 2022 dataset: regular per-node series and causal forecasting features.

Conventions
- Raw uplinks (data/raw/goldoni2022/sensors_data.csv, ~5 min) are averaged per node into bins of
  length `step`, labelled by the bin start t (UTC). Bin t covers [t, t+step) and is known at t+step.
- The forecast is issued at the end of bin t. Features use bins <= t only; the target for horizon h
  is the mean margin of bin t+h. This keeps every feature strictly causal.
- Weather (10 min) is averaged into the same bins (observed weather, no forecast).
- Link margin m = SNR - snr_min_db (snr_min_db comes from the experiment config).
- Bins without any uplink stay NaN (the grid is not interpolated).
"""
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw" / "goldoni2022"
LOCAL_TZ = "Europe/Rome"  # site: Rio Saliceto, Italy (hour-of-day features)

TARGET_LAGS_H = [0, 1, 2, 3, 6, 12, 24]
TARGETS = {"margin": "rssi", "rssi": "margin"}  # target -> companion signal used as a lag-0 feature
WEATHER = ["temp", "hum", "bar", "rain"]


def _steps(hours, step):
    n = pd.Timedelta(hours=hours) / pd.Timedelta(step)
    if abs(n - round(n)) > 1e-9:
        raise ValueError(f"{hours} h is not a multiple of step {step}")
    return int(round(n))


def load_series(step, snr_min_db):
    """Return one row per (node, bin) on a regular grid: node, time, rssi, snr, margin, n_uplinks, weather."""
    s = pd.read_csv(RAW / "sensors_data.csv", sep=";", usecols=["nodeid", "timestamp", "gtw_rssi", "gtw_snr"])
    s["time"] = pd.to_datetime(s["timestamp"], unit="s", utc=True).dt.floor(step)
    g = (s.groupby(["nodeid", "time"])
          .agg(rssi=("gtw_rssi", "mean"), snr=("gtw_snr", "mean"), n_uplinks=("gtw_snr", "size"))
          .reset_index().rename(columns={"nodeid": "node"}))
    grid = pd.date_range(g["time"].min(), g["time"].max(), freq=step)
    idx = pd.MultiIndex.from_product([sorted(g["node"].unique()), grid], names=["node", "time"])
    g = g.set_index(["node", "time"]).reindex(idx)
    g["n_uplinks"] = g["n_uplinks"].fillna(0).astype(int)
    g["margin"] = g["snr"] - snr_min_db

    w = pd.read_csv(RAW / "weather_data.csv", sep=";")
    w["time"] = pd.to_datetime(w["Timestamp"], unit="s", utc=True).dt.floor(step)
    w = (w.groupby("time")[["Temp", "Hum", "Bar", "Rain"]].mean()
          .rename(columns=str.lower).reindex(grid))
    w.index.name = "time"
    return g.reset_index().merge(w.reset_index(), on="time", how="left")


def make_features(df, step, horizons_h, target="margin"):
    """Causal features at issue time t plus targets y_h{h} = x(t+h) and seasonal-naive sn_h{h}.

    x is the target signal (`margin` or `rssi`, per-node bin mean). Target-history features are
    named tgt_*; the companion signal (margin when the target is RSSI, and vice versa) enters at lag 0 only.

    Seasonal naive = target of the same time of day on the most recent day already observed:
    x(t + h - 24*ceil(h/24) h). For h = 24 h it equals persistence.
    """
    rows = []
    for node, d in df.groupby("node", sort=True):
        d = d.sort_values("time").reset_index(drop=True)
        m = d[target]
        f = pd.DataFrame({"node": node, "time": d["time"]})
        for L in TARGET_LAGS_H:
            f[f"tgt_lag{L}h"] = m.shift(_steps(L, step))
        f[f"{TARGETS[target]}_lag0h"] = d[TARGETS[target]]
        f["tgt_mean6h"] = m.rolling(_steps(6, step), min_periods=1).mean()
        f["tgt_mean24h"] = m.rolling(_steps(24, step), min_periods=1).mean()
        f["tgt_std24h"] = m.rolling(_steps(24, step), min_periods=2).std()
        f["tgt_d1h"] = m - m.shift(_steps(1, step))
        for c in WEATHER:
            f[c] = d[c]
        f["rain_sum6h"] = d["rain"].rolling(_steps(6, step), min_periods=1).sum()
        f["bar_d3h"] = d["bar"] - d["bar"].shift(_steps(3, step))
        local = d["time"].dt.tz_convert(LOCAL_TZ)
        hod = local.dt.hour + local.dt.minute / 60
        f["hod_sin"], f["hod_cos"] = np.sin(2 * np.pi * hod / 24), np.cos(2 * np.pi * hod / 24)
        for h in horizons_h:
            k = _steps(h, step)
            f[f"y_h{h}"] = m.shift(-k)
            f[f"sn_h{h}"] = m.shift(-k + _steps(24 * ceil(h / 24), step))
        rows.append(f)
    F = pd.concat(rows, ignore_index=True)
    onehot = pd.get_dummies(F["node"], prefix="node", dtype=float)
    F = pd.concat([F, onehot], axis=1)
    feat_cols = ([c for c in F.columns if c.startswith("tgt_") or c == f"{TARGETS[target]}_lag0h"] + WEATHER
                 + ["rain_sum6h", "bar_d3h", "hod_sin", "hod_cos"] + list(onehot.columns))
    return F, feat_cols
