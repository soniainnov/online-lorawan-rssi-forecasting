"""Per-node RSSI and SNR statistics of the Goldoni et al. 2022 dataset (justifies RSSI as the primary target).

Usage (from the project root):  python3 code/src/data_stats/rssi_snr_stats.py
Data settings (step, snr_min_db) are read from experiments/configs/EXP01.yaml so the hourly statistics use
exactly the binning of the experiments (common.data.load_series). Deterministic: no seeds needed.

Outputs
- results/tables/data_rssi_snr_stats.csv : one row per node + one row "all"
    node, n_uplinks, rssi_mean, rssi_std, rssi_min, rssi_max, snr_mean, snr_std, snr_min, snr_max,
    snr_p05, snr_p95,
    n_bins, rssi_h_std, snr_h_std, corr_h_rssi_snr, rssi_temp_slope_db_per_c, corr_h_rssi_temp
    (hourly = 1-h bins, NaN bins dropped; slope = least-squares slope of hourly RSSI on hourly temperature)
- results/logs/data_stats_env.json : environment and settings
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

SRC = Path(__file__).resolve().parents[1]
ROOT = SRC.parents[1]
sys.path.insert(0, str(SRC))
from common.data import RAW, load_series  # noqa: E402
from common.env import environment  # noqa: E402


def _raw_stats(g):
    r, s = g["gtw_rssi"], g["gtw_snr"]
    return pd.Series(dict(
        n_uplinks=len(g),
        rssi_mean=r.mean(), rssi_std=r.std(), rssi_min=r.min(), rssi_max=r.max(),
        snr_mean=s.mean(), snr_std=s.std(), snr_min=s.min(), snr_max=s.max(),
        snr_p05=s.quantile(0.05), snr_p95=s.quantile(0.95)))


def _hourly_stats(g):
    g = g.dropna(subset=["rssi", "snr"])
    w = g.dropna(subset=["temp"])
    return pd.Series(dict(n_bins=len(g), rssi_h_std=g["rssi"].std(), snr_h_std=g["snr"].std(),
                          corr_h_rssi_snr=g["rssi"].corr(g["snr"]),
                          rssi_temp_slope_db_per_c=np.polyfit(w["temp"], w["rssi"], 1)[0],
                          corr_h_rssi_temp=w["rssi"].corr(w["temp"])))


def main():
    cfg = yaml.safe_load((ROOT / "experiments" / "configs" / "EXP01.yaml").read_text())["data"]
    raw = pd.read_csv(RAW / "sensors_data.csv", sep=";", usecols=["nodeid", "gtw_rssi", "gtw_snr"])
    raw = raw.rename(columns={"nodeid": "node"})
    hourly = load_series(cfg["step"], cfg["snr_min_db"])

    per_node = raw.groupby("node").apply(_raw_stats, include_groups=False)
    per_node = per_node.join(hourly.groupby("node").apply(_hourly_stats, include_groups=False))
    overall = _raw_stats(raw).to_frame("all").T.join(_hourly_stats(hourly).to_frame("all").T)
    out = pd.concat([per_node, overall]).rename_axis("node").reset_index()
    out["n_uplinks"] = out["n_uplinks"].astype(int)
    out["n_bins"] = out["n_bins"].astype(int)

    tables, logs = ROOT / "results" / "tables", ROOT / "results" / "logs"
    tables.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    out.round(4).to_csv(tables / "data_rssi_snr_stats.csv", index=False)
    (logs / "data_stats_env.json").write_text(json.dumps(dict(
        env=environment(packages=("numpy", "pandas", "yaml")), step=cfg["step"], snr_min_db=cfg["snr_min_db"],
        source="data/raw/goldoni2022/sensors_data.csv"), indent=2))
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
