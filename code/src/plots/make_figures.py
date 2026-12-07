"""Build every paper figure from CSV files in results/tables/.

Usage:  python code/src/plots/make_figures.py [--only F2 F3]
Each figure reads ONE csv (documented below) and writes results/figures/<id>.pdf (+ .png preview).
No numbers are generated here: if a CSV is missing, the figure is skipped with a message.

Expected CSV schemas (written by the experiment scripts):
  F00a exp00_arimax_temp_vs_paper.csv : node, MAE_ours, MAE_paper, RMSE_ours, RMSE_paper, ...
  F00b exp00_predictions.csv          : node, model, timestamp, actual, forecast
  F00c exp00_rojasguerra_all_models.csv : node, model, mode, MAE, ...
  F01 exp01_daily.csv       : method, seed, horizon_h, day, date, n, MAE, RMSE
  F02 exp02_daily_rel.csv   : scenario, method, seed, horizon_h, day_rel, n, MAE, RMSE
  F03 exp03_scores_node.csv : scenario, method, seed, horizon_h, node, n, MAE, RMSE, subset
  F04 exp04_detectors_pooled.csv : signal, detector, input, value, horizon_h, lift, fa_per_30d, ...
  F2  exp03_prequential.csv : method, seed, t, rmse            [+ drift_points.csv: t]
  F3  exp04_detectors.csv   : detector, seed, delay, false_alarms
  F4  exp05_edge_cost.csv   : method, seed, rmse, ram_mb, update_ms
  F5  exp06_new_site.csv    : method, seed, k, rmse
  F6  exp07_ablation.csv    : variant, seed, rmse
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from plots.style import COL, FULL, MARKERS, color, use_ieee  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
TABLES, FIGS = ROOT / "results" / "tables", ROOT / "results" / "figures"
# Display labels: the EXP01 updated models are GBRT; say so now that a ridge variant exists (EXP03).
GBRT_LABELS = {  # display names, identical to Table I (code/src/tables/make_tables.py T1_METHODS)
    "Periodic retrain": "Daily GBRT, all history", "Sliding window": "Daily GBRT, 14-day window",
    "Periodic retrain (ridge)": "Daily ridge, all history", "Sliding window (ridge)": "Daily ridge, 14-day window",
    "MoE + reset on alarm": "MoE, reset on alarm", "Static MoE": "MoE, frozen after warm-up",
    "Drift-aware MoE (ours)": "Online MoE"}  # v06: study framing (expert review M3), as Table I


def _load(name):
    p = TABLES / name
    if not p.exists():
        print(f"  skip: {p.relative_to(ROOT)} not found")
        return None
    return pd.read_csv(p)


def _save(fig, fid):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{fid}.pdf")
    fig.savefig(FIGS / f"{fid}.png")
    plt.close(fig)
    print(f"  wrote results/figures/{fid}.pdf")


def f2_prequential():
    """Prequential RMSE over time, mean +/- std over seeds, drift points marked."""
    df = _load("exp03_prequential.csv")
    if df is None:
        return
    fig, ax = plt.subplots(figsize=(FULL, 2.2))
    for m, g in df.groupby("method"):
        s = g.groupby("t")["rmse"].agg(["mean", "std"]).reset_index()
        ax.plot(s["t"], s["mean"], label=m, color=color(m))
        ax.fill_between(s["t"], s["mean"] - s["std"], s["mean"] + s["std"], color=color(m), alpha=0.15)
    dp = _load("drift_points.csv")
    if dp is not None:
        for t in dp["t"]:
            ax.axvline(t, color="k", ls="--", lw=0.6)
    ax.set_xlabel("Time (samples)")
    ax.set_ylabel("Prequential RMSE")
    ax.legend(ncol=4, loc="upper left", frameon=False)
    _save(fig, "F2_prequential_rmse")


def f3_detectors():
    """Detection delay and false alarms per detector (bars, mean +/- std)."""
    df = _load("exp04_detectors.csv")
    if df is None:
        return
    s = df.groupby("detector").agg(["mean", "std"])
    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.8))
    for ax, col, lab in zip(axes, ["delay", "false_alarms"], ["Detection delay (samples)", "False alarms"]):
        ax.bar(s.index, s[(col, "mean")], yerr=s[(col, "std")], capsize=2, color="#0072B2")
        ax.set_ylabel(lab)
        ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    _save(fig, "F3_detectors")


def f4_edge_cost():
    """Accuracy vs edge cost: RMSE vs peak RAM, marker size ~ update latency."""
    df = _load("exp05_edge_cost.csv")
    if df is None:
        return
    s = df.groupby("method")[["rmse", "ram_mb", "update_ms"]].mean().reset_index()
    fig, ax = plt.subplots(figsize=(COL, 2.2))
    for i, r in s.iterrows():
        ax.scatter(r["ram_mb"], r["rmse"], s=20 + r["update_ms"], color=color(r["method"]),
                   marker=MARKERS[i % len(MARKERS)], label=r["method"], edgecolor="k", lw=0.3)
    ax.set_xlabel("Peak RAM (MB)")
    ax.set_ylabel("RMSE")
    ax.legend(frameon=False, fontsize=6)
    _save(fig, "F4_edge_cost")


def f5_new_site():
    """New-site adaptation: RMSE vs number of labelled samples k."""
    df = _load("exp06_new_site.csv")
    if df is None:
        return
    fig, ax = plt.subplots(figsize=(COL, 2.0))
    for i, (m, g) in enumerate(df.groupby("method")):
        s = g.groupby("k")["rmse"].agg(["mean", "std"]).reset_index()
        ax.errorbar(s["k"], s["mean"], yerr=s["std"], label=m, color=color(m),
                    marker=MARKERS[i % len(MARKERS)], capsize=2)
    ax.set_xscale("log")
    ax.set_xlabel("Labelled samples at new site ($k$)")
    ax.set_ylabel("RMSE")
    ax.legend(frameon=False)
    _save(fig, "F5_new_site")


def f6_ablation():
    """Ablation study (horizontal bars)."""
    df = _load("exp07_ablation.csv")
    if df is None:
        return
    s = df.groupby("variant")["rmse"].agg(["mean", "std"]).sort_values("mean")
    fig, ax = plt.subplots(figsize=(COL, 1.8))
    ax.barh(s.index, s["mean"], xerr=s["std"], capsize=2, color="#0072B2")
    ax.set_xlabel("RMSE")
    _save(fig, "F6_ablation")


def f00a_replication():
    """EXP00: our ARIMAX_Temp errors vs the published Table 7 of Rojas Guerra et al. (2024), per node."""
    df = _load("exp00_arimax_temp_vs_paper.csv")
    if df is None:
        return
    import numpy as np
    x = np.arange(len(df))
    w = 0.38
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.1))
    for ax, m, lab in zip(axes, ["MAE", "RMSE"], ["MAE (dB)", "RMSE (dB)"]):
        ax.bar(x - w / 2, df[f"{m}_paper"], w, label="Rojas Guerra et al. (2024), Table 7", color="#999999")
        ax.bar(x + w / 2, df[f"{m}_ours"], w, label="This replication (Python)", color="#0072B2")
        for xi, (a, b) in enumerate(zip(df[f"{m}_paper"], df[f"{m}_ours"])):
            ax.text(xi + w / 2, b, f"{100 * (b - a) / a:+.1f}%", ha="center", va="bottom", fontsize=5.5)
        ax.set_xticks(x)
        ax.set_xticklabels([f"N{int(n):02d}" for n in df["node"]])
        ax.set_ylabel(lab)
        ax.grid(axis="x", visible=False)
    axes[0].legend(frameon=False, loc="upper right")
    fig.suptitle("ARIMAX$_\\mathrm{Temp}$, one-step-ahead RSSI forecast, 374-h test set", fontsize=8, y=1.02)
    fig.tight_layout()
    _save(fig, "F00a_replication_vs_paper")


def f00b_forecasts():
    """EXP00: actual vs one-step-ahead ARIMAX_Temp forecast, last 100 h of the test set, 8 nodes."""
    df = _load("exp00_predictions.csv")
    if df is None:
        return
    df = df[df["model"] == "ARIMAX_Temp"].copy()
    df["time"] = pd.to_datetime(df["timestamp"], unit="s")
    fig, axes = plt.subplots(4, 2, figsize=(FULL, 6.0), sharex=True)
    for ax, (n, g) in zip(axes.ravel(), df.groupby("node")):
        g = g.tail(100)
        ax.plot(g["time"], g["actual"], color="#000000", lw=0.9, label="Measured RSSI")
        ax.plot(g["time"], g["forecast"], color="#0072B2", lw=0.9, ls="--", label="ARIMAX$_\\mathrm{Temp}$ forecast")
        mae = (g["actual"] - g["forecast"]).abs().mean()
        ax.set_title(f"Node {int(n):02d}  (MAE last 100 h = {mae:.2f} dB)", fontsize=7)
        ax.set_ylabel("RSSI (dBm)")
    for ax in axes[-1]:
        ax.tick_params(axis="x", rotation=30)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    _save(fig, "F00b_forecast_vs_actual")


def f00c_model_comparison():
    """EXP00: MAE per node for persistence, ARIMA, ARIMAX_Temp and ARIMAX_All (same test set)."""
    df = _load("exp00_rojasguerra_all_models.csv")
    if df is None:
        return
    import numpy as np
    df = df[df["mode"] == "continuous"]
    models = ["Persistence", "ARIMA", "ARIMAX_Temp", "ARIMAX_All"]
    labels = ["Persistence", "ARIMA (no weather)", "ARIMAX$_\\mathrm{Temp}$", "ARIMAX$_\\mathrm{All}$"]
    colors = ["#000000", "#999999", "#0072B2", "#56B4E9"]
    t = df.pivot(index="node", columns="model", values="MAE")[models]
    x = np.arange(len(t) + 1)
    w = 0.2
    fig, ax = plt.subplots(figsize=(FULL, 2.1))
    for k, (m, lab, c) in enumerate(zip(models, labels, colors)):
        vals = list(t[m]) + [t[m].mean()]
        ax.bar(x + (k - 1.5) * w, vals, w, label=lab, color=c)
    ax.set_xticks(x)
    ax.set_xticklabels([f"N{int(n):02d}" for n in t.index] + ["Mean"])
    ax.set_ylabel("MAE (dB)")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    _save(fig, "F00c_models_vs_persistence")


def f01_static_degradation():
    """EXP01: weekly RMSE over the test period per horizon, mean +/- std over seeds.

    Weekly RMSE is recomputed exactly from daily values: sqrt(sum(n * RMSE^2) / sum(n)).
    Bins are 7 test days; the trailing partial week is merged into the last full week.
    Node mean and seasonal naive are left out (far off scale; reported in exp01_summary.csv).
    """
    df = _load("exp01_daily.csv")
    if df is None:
        return
    methods = ["Persistence", "Static ridge", "Static GBRT", "Periodic retrain", "Sliding window"]
    df = df[df["method"].isin(methods)].copy()
    last_full = (df["day"].max() + 1) // 7 - 1
    df["week"] = (df["day"] // 7).clip(upper=last_full)
    df["sse"] = df["n"] * df["RMSE"] ** 2
    w = df.groupby(["method", "seed", "horizon_h", "week"])[["sse", "n"]].sum()
    w["rmse"] = (w["sse"] / w["n"]) ** 0.5
    s = w.groupby(["method", "horizon_h", "week"])["rmse"].agg(["mean", "std"]).fillna(0).reset_index()
    horizons = sorted(s["horizon_h"].unique())
    fig, axes = plt.subplots(1, len(horizons), figsize=(FULL, 2.0), sharex=True)
    for ax, h in zip(axes, horizons):
        for k, m in enumerate(methods):
            g = s[(s["method"] == m) & (s["horizon_h"] == h)]
            ls = "--" if m == "Persistence" else "-"
            ax.plot(g["week"], g["mean"], ls=ls, marker=MARKERS[k], color=color(m), label=GBRT_LABELS.get(m, m))
            ax.fill_between(g["week"], g["mean"] - g["std"], g["mean"] + g["std"], color=color(m), alpha=0.15)
        ax.set_title(f"$h$ = {h} h", fontsize=8)
        ax.set_xlabel("Test week")
    axes[0].set_ylabel("Weekly RMSE of RSSI (dB)")
    hd, lb = axes[0].get_legend_handles_labels()
    fig.legend(hd, lb, loc="upper center", ncol=len(methods), frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    _save(fig, "F01_static_degradation")


def f02_drift_recovery():
    """EXP02: RMSE of RSSI on affected nodes vs days since the change point, one panel per drift type.

    Daily values are pooled into 3-day bins exactly: sqrt(sum(n * RMSE^2) / sum(n)), per seed, then
    mean +/- std over seeds (each seed has its own change point and affected nodes). Only bins reached
    by every seed are drawn.
    Main figure: h = 1 h (F02_drift_recovery); other horizons are written as F02_drift_recovery_h<h>.
    Node mean and seasonal naive are left out (far off scale; reported in exp02_summary.csv).
    """
    df = _load("exp02_daily_rel.csv")
    if df is None:
        return
    methods = ["Persistence", "Static ridge", "Static GBRT", "Periodic retrain", "Sliding window"]
    scen = [s for s in ["abrupt", "gradual", "recurring", "gateway", "weather"] if s in set(df["scenario"])]
    df = df[df["method"].isin(methods) & df["scenario"].isin(scen)].copy()
    df["bin"] = (df["day_rel"] // 3) * 3
    df["sse"] = df["n"] * df["RMSE"] ** 2
    w = df.groupby(["scenario", "method", "seed", "horizon_h", "bin"])[["sse", "n"]].sum()
    w["rmse"] = (w["sse"] / w["n"]) ** 0.5
    s = w.groupby(["scenario", "method", "horizon_h", "bin"])["rmse"].agg(["mean", "std", "count"]).reset_index()
    s = s[s["count"] == df["seed"].nunique()]  # drop late bins not reached by every seed (fewer days after late change points)
    s["std"] = s["std"].fillna(0)
    for h in sorted(s["horizon_h"].unique()):
        YMAX = 5.5 if h == 1 else None
        fig, axes = plt.subplots(1, len(scen), figsize=(FULL, 1.9), sharey=True)
        for ax, sc in zip(axes, scen):
            for k, m in enumerate(methods):
                g = s[(s["scenario"] == sc) & (s["method"] == m) & (s["horizon_h"] == h)]
                ls = "--" if m == "Persistence" else "-"
                ax.plot(g["bin"], g["mean"], ls=ls, marker=MARKERS[k], markevery=2, color=color(m),
                        label=GBRT_LABELS.get(m, m), lw=1.5, markersize=4.5)
                ax.fill_between(g["bin"], g["mean"] - g["std"], g["mean"] + g["std"], color=color(m), alpha=0.15)
            ax.axvline(0, color="k", lw=0.6, ls=":")
            ax.set_title({"gateway": "Gateway change", "weather": "Weather response"}.get(sc, sc.capitalize()), fontsize=8)
            if YMAX:
                ax.set_ylim(0, YMAX)  # highest mean curve 4.96 dB; only the widest std bands are clipped
        axes[0].set_ylabel(f"RMSE (dB), $h$ = {h} h")
        axes[len(axes) // 2].set_xlabel("Days since change point")
        hd, lb = axes[0].get_legend_handles_labels()
        fig.legend(hd, lb, loc="upper center", ncol=len(methods), frameon=False, bbox_to_anchor=(0.5, 1.03))
        fig.tight_layout(rect=(0, 0, 1, 0.95), w_pad=0.4)
        _save(fig, "F02_drift_recovery" if h == 1 else f"F02_drift_recovery_h{h}")


def f03_skill():
    """EXP03: RMSE skill vs persistence (%), annotated heatmap: methods x scenarios, one panel per horizon.

    Per-seed pooled RMSE is recomputed exactly from per-node values: sqrt(sum(n * RMSE^2) / sum(n)).
    Natural data: subset "overall" of scenario "none"; injected drift: subset "post" (affected nodes,
    target after the change point). Skill = 1 - RMSE_method / RMSE_persistence (same seed, same rows),
    mean over seeds. Diverging colour scale centred on 0 and clipped at +/-CLIP % (values printed unclipped).
    """
    import numpy as np
    from matplotlib.colors import TwoSlopeNorm
    df = _load("exp03_scores_node.csv")
    if df is None:
        return
    methods = ["Drift-aware MoE (ours)", "Periodic retrain (ridge)", "Periodic retrain", "Static ridge",
               "MoE + reset on alarm"]
    scen = ["none", "abrupt", "gradual", "recurring", "gateway", "weather"]
    labels = ["Natural", "Abrupt", "Gradual", "Recurring", "Gateway", "Weather"]
    clip = 20
    df = df[((df["scenario"] == "none") & (df["subset"] == "overall")) |
            ((df["scenario"] != "none") & (df["subset"] == "post"))].copy()
    df["sse"] = df["n"] * df["RMSE"] ** 2
    p = df.groupby(["scenario", "method", "seed", "horizon_h"])[["sse", "n"]].sum()
    p["rmse"] = (p["sse"] / p["n"]) ** 0.5
    p = p["rmse"].unstack("method")
    sk = ((1 - p[methods].div(p["Persistence"], axis=0)) * 100).groupby(["scenario", "horizon_h"]).mean()
    horizons = sorted(df["horizon_h"].unique())
    cmap = plt.get_cmap("RdBu")
    norm = TwoSlopeNorm(vmin=-clip, vcenter=0, vmax=clip)
    fig, axes = plt.subplots(1, len(horizons), figsize=(FULL, 1.45), sharey=True)
    for ax, h in zip(axes, horizons):
        M = np.array([[sk.loc[(sc, h), m] for sc in scen] for m in methods])
        im = ax.imshow(np.clip(M, -clip, clip), cmap=cmap, norm=norm, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M[i, j]
                ink = "white" if abs(v) >= 0.8 * clip else "black"
                txt = "0" if round(v) == 0 else f"{v:+.0f}".replace("-", "\u2212")
                ax.text(j, i, txt, ha="center", va="center", fontsize=6.5, color=ink,
                        fontweight="bold" if i == 0 else "normal")
        ax.axvline(0.5, color="white", lw=2)            # separate natural data from injected drift
        ax.axhline(0.5, color="white", lw=2)            # separate ours from the baselines
        ax.set_xticks(range(len(scen)))
        ax.set_xticklabels(labels, rotation=35, ha="right")
        ax.set_yticks(range(len(methods)))
        ax.set_yticklabels([GBRT_LABELS.get(m, m) for m in methods])
        ax.tick_params(length=0)
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f"$h$ = {h} h", fontsize=8)
    axes[0].get_yticklabels()[0].set_fontweight("bold")
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.015, extend="both")
    cb.set_label("Skill vs. persistence (%)", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    cb.outline.set_visible(False)
    _save(fig, "F03_skill_vs_persistence")


def f04_monitor_tradeoff():
    """EXP04: detection lift over chance vs. false alarms, over the whole detector grid (no selected setting).

    One panel per monitored signal/horizon: forecaster error at h = 1, 6, 24 h, and the RSSI level.
    x = alarms per 30 days on natural data (upper bound on false alarms: the public data contain natural drift);
    y = detection rate minus matched chance rate (pooled over the drift types, all seeds).
    One curve per detector x input; points = grid values (exp04_detectors_pooled.csv).
    Colours: detector (ADWIN blue, Page-Hinkley vermillion); daily input = lighter, dashed, open markers.
    """
    df = _load("exp04_detectors_pooled.csv")
    if df is None:
        return
    series = [("ADWIN", "hourly", "#0072B2", "-", "o", True), ("ADWIN", "daily", "#56B4E9", "--", "s", False),
              ("PageHinkley", "hourly", "#D55E00", "-", "^", True), ("PageHinkley", "daily", "#E69F00", "--", "D", False)]
    XMAX = 3.1  # 11 grid points lie beyond 3 alarms / 30 d, all with lift <= 0.025
    panels = [("error", 1, "Error monitor, $h$ = 1 h"), ("error", 6, "Error monitor, $h$ = 6 h"),
              ("error", 24, "Error monitor, $h$ = 24 h"), ("level", 0, "Level monitor")]
    fig, axes = plt.subplots(1, len(panels), figsize=(FULL, 1.9), sharey=True)
    for ax, (sig, h, title) in zip(axes, panels):
        for det, inp, c, ls, mk, filled in series:
            g = df[(df["signal"] == sig) & (df["horizon_h"] == h) & (df["detector"] == det) & (df["input"] == inp)]
            g = g.sort_values("fa_per_30d")
            lab = f"{'Page-Hinkley' if det == 'PageHinkley' else det}, {inp}"
            ax.plot(g["fa_per_30d"], g["lift"], ls=ls, marker=mk, color=c, label=lab,
                    markerfacecolor=c if filled else "white", markeredgecolor=c, markersize=5, lw=1.5)
        ax.axhline(0, color="k", lw=0.6, ls=":")
        ax.set_xlim(-0.2, XMAX)   # points beyond XMAX have lift ~ 0 (checked in the caption source)
        ax.set_title(title, fontsize=8)
        ax.set_xticks([0, 1, 2, 3])
    axes[0].set_ylabel("Detection $-$ chance")
    axes[1].set_xlabel("Alarms per 30 days on the data without injected drift")
    axes[1].xaxis.set_label_coords(1.03, -0.2)  # centred under the four panels
    hd, lb = axes[0].get_legend_handles_labels()
    fig.legend(hd, lb, loc="upper center", ncol=len(series), frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.95), w_pad=0.4)
    _save(fig, "F04_monitor_tradeoff")


FIGURES = {"F01": f01_static_degradation, "F02": f02_drift_recovery, "F03": f03_skill, "F04": f04_monitor_tradeoff, "F00a": f00a_replication, "F00b": f00b_forecasts, "F00c": f00c_model_comparison, "F2": f2_prequential, "F3": f3_detectors, "F4": f4_edge_cost, "F5": f5_new_site, "F6": f6_ablation}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=list(FIGURES))
    args = ap.parse_args()
    use_ieee()
    for fid in args.only:
        print(fid)
        FIGURES[fid]()
