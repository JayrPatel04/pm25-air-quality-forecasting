"""Daily PM2.5 forecasting with SARIMAX + lagged meteorology, backtested from rolling origins.

Setup
-----
* target: daily mean log1p(PM2.5) per station, weekly seasonal AR term
* exogenous: daily mean RH and wind speed of the previous day (same lag structure the regression found)
* exogenous values over the horizon are the observed ones ("perfect prognosis"). In deployment they
  come from a weather forecast, e.g. Open-Meteo's forecast endpoint (see ingestion/openmeteo.py), so
  real-world skill is somewhat lower; this is stated in the report rather than hidden.
* baselines: persistence (last observed day) and seasonal naive (same weekday last week)
* metric: MAE / RMSE in ug/m3 per horizon, and RMSE skill score vs persistence
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from pm25.analysis.temporal import best_stations
from pm25.config import Config
from pm25.utils.io import get_logger, update_metrics, write_json

log = get_logger("pm25.forecast")


def daily_frame(panel: pd.DataFrame, station: str) -> pd.DataFrame:
    s = panel[panel["station_id"] == station].set_index("ts_utc")[["pm25", "rh", "ws"]]
    d = s.resample("D").mean()
    d = d.interpolate(limit=3).dropna()
    d["y"] = np.log1p(d["pm25"])
    d["rh_l1"], d["ws_l1"] = d["rh"].shift(1), d["ws"].shift(1)
    return d.dropna()


def backtest_station(d: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    h = cfg.forecast.horizon_days
    n = len(d)
    origins = np.linspace(int(n * 0.6), n - h, cfg.forecast.n_origins).astype(int)
    rows = []
    exog_cols = ["rh_l1", "ws_l1"]
    for o in origins:
        train, test = d.iloc[:o], d.iloc[o : o + h]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = SARIMAX(
                train["y"],
                exog=train[exog_cols],
                order=cfg.forecast.order,
                seasonal_order=cfg.forecast.seasonal_order,
                trend="c",
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            res = model.fit(disp=False, maxiter=200)
            fc = res.get_forecast(steps=len(test), exog=test[exog_cols])
        sigma2 = fc.var_pred_mean.to_numpy()
        pred = np.expm1(fc.predicted_mean.to_numpy() + sigma2 / 2)  # lognormal mean correction
        ci = fc.conf_int(alpha=0.2)
        last = train["pm25"].iloc[-1]
        week_ago = d["pm25"].shift(7).iloc[o : o + h].to_numpy()
        for k in range(len(test)):
            rows.append(
                {
                    "origin": train.index[-1],
                    "date": test.index[k],
                    "horizon": k + 1,
                    "actual": test["pm25"].iloc[k],
                    "sarimax": pred[k],
                    "lo80": np.expm1(ci.iloc[k, 0]),
                    "hi80": np.expm1(ci.iloc[k, 1]),
                    "persistence": last,
                    "seasonal_naive": week_ago[k],
                }
            )
    return pd.DataFrame(rows)


def _scores(df: pd.DataFrame) -> dict:
    out = {}
    for m in ("sarimax", "persistence", "seasonal_naive"):
        e = df[m] - df["actual"]
        out[m] = {"mae": round(float(e.abs().mean()), 2), "rmse": round(float(np.sqrt((e**2).mean())), 2)}
    out["skill_vs_persistence"] = round(1 - out["sarimax"]["rmse"] / out["persistence"]["rmse"], 3)
    out["coverage_80"] = round(float(((df["actual"] >= df["lo80"]) & (df["actual"] <= df["hi80"])).mean()), 3)
    return out


def run_forecast(cfg: Config) -> dict:
    panel = pd.read_parquet(cfg.paths.features / "panel.parquet")
    stations = best_stations(panel, cfg.forecast.stations)
    frames = []
    for sid in stations:
        bt = backtest_station(daily_frame(panel, sid), cfg)
        bt["station_id"] = sid
        frames.append(bt)
        log.info("backtested %s (%d forecasts)", sid, len(bt))
    allbt = pd.concat(frames, ignore_index=True)
    allbt.to_parquet(cfg.paths.features / "forecast_backtest.parquet")
    by_h = {int(h): _scores(g) for h, g in allbt.groupby("horizon")}
    overall = _scores(allbt)
    results = {
        "stations": stations,
        "overall": overall,
        "by_horizon": by_h,
        "setup": "Daily SARIMAX, exog = previous-day RH and wind, perfect-prognosis exogenous inputs",
    }
    write_json(results, cfg.paths.reports / "tables" / "forecast_results.json")
    update_metrics(
        cfg.paths.reports / "metrics.json",
        "forecast",
        {
            "sarimax_mae": overall["sarimax"]["mae"],
            "persistence_mae": overall["persistence"]["mae"],
            "seasonal_naive_mae": overall["seasonal_naive"]["mae"],
            "skill_vs_persistence": overall["skill_vs_persistence"],
            "interval80_coverage": overall["coverage_80"],
            "day1_mae": by_h[1]["sarimax"]["mae"],
        },
    )
    return results
