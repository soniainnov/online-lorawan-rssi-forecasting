"""EXP00 – Replication of Rojas Guerra et al. (2024), Computer Networks 243:110258, Section 4.1–4.2.

Protocol copied from the authors' R code (literature/code/RojasGuerra2024/Section_4-1_4-2.R):
- data: data/raw/goldoni2022/combined_hourly_data.csv, rows 1..1870 (hourly means)
- missing RSSI_03..06 (1 h each) and RSSI_08[335] -> mean of the whole series (as the authors do)
- RSSI_08: leading missing hours (node starts ~150 h later) are dropped
- split: first n = round(0.8*1870) = 1496 h train, last 374 h test
- per node: auto.arima(RSSI_train, xreg = [temp, hum, bar, rain], allowdrift = FALSE)
    ARIMAX_All  : order from auto.arima, all 4 regressors
    ARIMAX_Main : same order, regressors with p < 0.05
    ARIMAX_Temp : same order, temperature only (the paper's benchmark)
    ARIMA       : same order, no regressor
- test: Arima(RSSI_test, xreg = X_test, model = fit) -> one-step-ahead fitted values with FIXED
  coefficients, filter restarted on the test series; weather at the forecast hour is used (contemporaneous xreg)
- metrics: forecast::accuracy(RSSI_test, fitted) -> NB the authors pass the test series as the
  "forecast" and the fitted values as the "actual", so MAPE = mean(|test - fitted| / |fitted|) * 100.
  We reproduce this (MAPE_paper) and also report the usual MAPE (denominator = actual).

Differences from the original (Python instead of R; R could not be installed on this machine):
- order selection with pmdarima.auto_arima (stepwise, AICc, KPSS for d, non-seasonal), which
  re-implements forecast::auto.arima; MLE in statsmodels instead of R's CSS-ML.
Usage: python code/src/exp00/replicate_rojasguerra2024.py
"""
import json
import platform
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pmdarima as pm
import statsmodels
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data/raw/goldoni2022/combined_hourly_data.csv"
OUT_T, OUT_L = ROOT / "results/tables", ROOT / "results/logs"
WEATHER = ["temp", "hum", "bar", "rain"]

# Published Table 7 (ARIMAX_Temp, test set) – checked against the PDF on 29 Nov 2026
PAPER = {
    1: (0.514, 0.921, 0.665, 0.781), 2: (1.475, 1.790, 2.034, 0.854),
    3: (0.479, 0.715, 0.602, 0.839), 4: (0.554, 0.717, 0.695, 0.899),
    5: (0.903, 1.225, 1.190, 0.944), 6: (0.807, 1.353, 1.160, 0.932),
    7: (0.406, 0.661, 0.540, 0.745), 8: (0.865, 1.012, 1.111, 0.959),
}


def load():
    d = pd.read_csv(DATA, sep=";").iloc[:1870].reset_index(drop=True)
    for c in ["RSSI_03", "RSSI_04", "RSSI_05", "RSSI_06"]:
        d[c] = d[c].fillna(d[c].mean())
    d.loc[334, "RSSI_08"] = d["RSSI_08"].mean() if pd.isna(d.loc[334, "RSSI_08"]) else d.loc[334, "RSSI_08"]
    return d


def fit(y, X, order, trend):
    m = SARIMAX(y, exog=X, order=order, trend=trend, enforce_stationarity=False, enforce_invertibility=False)
    return m.fit(disp=False, maxiter=500)


def one_step_test(res, y_test, X_test, order, trend, y_train=None, X_train=None, mode="restart"):
    """One-step-ahead predictions on the test period with FIXED parameters.

    mode="restart": filter restarted on the test series only, as R's Arima(newdata, model=fit).
        With d >= 1, R's diffuse initialisation gives a residual of ~0 at the first d points
        (fitted ~ actual); statsmodels' exact diffuse start gives fitted = 0 there, so we set the
        first d fitted values to the actual values to mimic R.
    mode="continuous": filter run over train + test, predictions taken on the test part
        (the filter keeps its training history; standard one-step-ahead evaluation).
    """
    kw = dict(order=order, trend=trend, enforce_stationarity=False, enforce_invertibility=False)
    if mode == "restart":
        f = np.asarray(SARIMAX(y_test, exog=X_test, **kw).filter(res.params).fittedvalues).copy()
        f[:order[1]] = np.asarray(y_test)[:order[1]]
        return f
    y = np.concatenate([y_train, y_test])
    X = None if X_test is None else np.vstack([X_train, X_test])
    f = np.asarray(SARIMAX(y, exog=X, **kw).filter(res.params).fittedvalues)
    return f[len(y_train):]


def metrics(y, f):
    y, f = np.asarray(y), np.asarray(f)
    e = y - f
    return dict(MAE=np.mean(np.abs(e)), RMSE=np.sqrt(np.mean(e**2)),
                MAPE_paper=np.mean(np.abs(e) / np.abs(f)) * 100,
                MAPE=np.mean(np.abs(e) / np.abs(y)) * 100, COR=np.corrcoef(y, f)[0, 1])


def main():
    d = load()
    n = round(len(d) * 0.8)
    rows, orders, preds = [], {}, []
    for i in range(1, 9):
        col = f"RSSI_0{i}"
        start = d[col].first_valid_index()
        tr, te = d.iloc[start:n], d.iloc[n:]
        Xtr, Xte = tr[WEATHER].to_numpy(), te[WEATHER].to_numpy()
        auto = pm.auto_arima(tr[col].to_numpy(), X=Xtr, seasonal=False, stepwise=True,
                             information_criterion="aicc", test="kpss", max_p=5, max_q=5,
                             with_intercept="auto", suppress_warnings=True, error_action="ignore")
        order = auto.order
        trend = "c" if (auto.with_intercept and order[1] == 0) else None
        r_all = fit(tr[col].to_numpy(), Xtr, order, trend)
        names = r_all.model.param_names
        sig = [w for j, w in enumerate(WEATHER) if r_all.pvalues[names.index(f"x{j+1}")] < 0.05]
        orders[col] = dict(order=order, intercept=bool(trend), significant=sig,
                           coef={w: float(r_all.params[names.index(f'x{j+1}')]) for j, w in enumerate(WEATHER)})
        variants = {"ARIMAX_All": WEATHER, "ARIMAX_Main": sig, "ARIMAX_Temp": ["temp"], "ARIMA": []}
        for v, regs in variants.items():
            Xa = tr[regs].to_numpy() if regs else None
            Xb = te[regs].to_numpy() if regs else None
            r = r_all if v == "ARIMAX_All" else fit(tr[col].to_numpy(), Xa, order, trend)
            for mode in ("restart", "continuous"):
                f = one_step_test(r, te[col].to_numpy(), Xb, order, trend, tr[col].to_numpy(), Xa, mode)
                rows.append(dict(node=i, model=v, mode=mode, order=str(order), **metrics(te[col], f)))
                if mode == "continuous":
                    preds.append(pd.DataFrame(dict(node=i, model=v, timestamp=te["timestamp"].to_numpy(),
                                                   actual=te[col].to_numpy(), forecast=f)))
        # Persistence baseline on the same test hours: forecast(t+1) = measured RSSI(t)
        yfull = d[col].to_numpy()
        fp = yfull[n - 1:len(d) - 1]
        rows.append(dict(node=i, model="Persistence", mode="continuous", order="-", **metrics(te[col], fp)))
        preds.append(pd.DataFrame(dict(node=i, model="Persistence", timestamp=te["timestamp"].to_numpy(),
                                       actual=te[col].to_numpy(), forecast=fp)))
        print(col, order, "sig:", sig, flush=True)

    res = pd.DataFrame(rows)
    OUT_T.mkdir(parents=True, exist_ok=True); OUT_L.mkdir(parents=True, exist_ok=True)
    res.round(4).to_csv(OUT_T / "exp00_rojasguerra_all_models.csv", index=False)
    pd.concat(preds).round(4).to_csv(OUT_T / "exp00_predictions.csv", index=False)

    t = res[(res.model == "ARIMAX_Temp") & (res["mode"] == "continuous")].set_index("node")  # continuous = matches the paper (see log)
    cmp = pd.DataFrame({
        "node": range(1, 9),
        "MAE_ours": t.MAE.values, "MAE_paper": [PAPER[i][0] for i in range(1, 9)],
        "MAPE_ours(paper def.)": t.MAPE_paper.values, "MAPE_paper": [PAPER[i][1] for i in range(1, 9)],
        "RMSE_ours": t.RMSE.values, "RMSE_paper": [PAPER[i][2] for i in range(1, 9)],
        "COR_ours": t.COR.values, "COR_paper": [PAPER[i][3] for i in range(1, 9)],
    })
    cmp["MAE_reldiff_%"] = 100 * (cmp.MAE_ours - cmp.MAE_paper) / cmp.MAE_paper
    cmp["RMSE_reldiff_%"] = 100 * (cmp.RMSE_ours - cmp.RMSE_paper) / cmp.RMSE_paper
    cmp.round(4).to_csv(OUT_T / "exp00_arimax_temp_vs_paper.csv", index=False)

    env = dict(python=sys.version.split()[0], platform=platform.platform(), pandas=pd.__version__,
               numpy=np.__version__, statsmodels=statsmodels.__version__, pmdarima=pm.__version__)
    (OUT_L / "exp00_orders_and_env.json").write_text(json.dumps(dict(env=env, orders=orders), indent=2, default=str))
    print(cmp.round(3).to_string(index=False))
    s = res.groupby(["model", "mode"])[["MAE", "RMSE", "MAPE_paper"]].mean().round(3)
    s.to_csv(OUT_T / "exp00_summary_by_model.csv")
    print(s.to_string())


if __name__ == "__main__":
    main()
