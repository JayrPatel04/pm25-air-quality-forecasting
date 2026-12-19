"""Temporal structure of PM2.5 with SciPy and Statsmodels.

What each test answers
----------------------
Welch periodogram (scipy.signal)        which cycles dominate (24 h, 12 h, weekly)?
STL decomposition (statsmodels)         how strong are the diurnal season and trend per station?
ADF + KPSS (statsmodels)                is daily PM2.5 stationary? (decides differencing for SARIMAX)
ACF / PACF (statsmodels)                how long does PM2.5 persist?
Lagged cross-correlation (statsmodels)  at which lags do RH and wind relate to PM2.5 *after* removing
                                        station-hour-month climatology? This is the evidence that
                                        motivated the lag features.
Spearman + Kruskal-Wallis (scipy.stats) monotone association at the peak lag; seasonal differences.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import signal, stats
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf, adfuller, ccf, kpss, pacf

from pm25.config import Config
from pm25.utils.io import get_logger, update_metrics, write_json

log = get_logger("pm25.analysis")
SEASONS = {
    12: "winter",
    1: "winter",
    2: "winter",
    3: "pre-monsoon",
    4: "pre-monsoon",
    5: "pre-monsoon",
    6: "monsoon",
    7: "monsoon",
    8: "monsoon",
    9: "monsoon",
    10: "post-monsoon",
    11: "post-monsoon",
}


def best_stations(panel: pd.DataFrame, n: int) -> list[str]:
    cov = panel.groupby("station_id")["pm25"].apply(lambda s: s.notna().mean())
    return cov.sort_values(ascending=False).head(n).index.tolist()


def anomalies(panel: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Subtract each station's hour-of-day x month climatology (removes shared seasonality)."""
    local = panel["ts_utc"].dt.tz_convert("Asia/Kolkata")
    keys = [panel["station_id"], local.dt.hour, local.dt.month]
    out = panel[["station_id", "ts_utc"]].copy()
    for c in cols:
        x = np.log1p(panel[c]) if c == "pm25" else panel[c]
        out[c] = x - x.groupby(keys).transform("mean")
    return out


def periodogram(s: pd.Series) -> dict:
    """Welch spectrum + spectral peak detection.

    Air-pollution series have a red-noise spectrum (power rises towards low frequencies), so the
    highest bins are not "cycles". Cycles are local peaks that stand out from their neighbourhood:
    ``scipy.signal.find_peaks`` on log power, ranked by prominence.
    """
    x = s.interpolate(limit=6).dropna().to_numpy()
    freqs, power = signal.welch(x - x.mean(), fs=1.0, nperseg=min(len(x), 24 * 56))
    mask = freqs > 0
    periods, pw = 1 / freqs[mask], power[mask]
    peaks, props = signal.find_peaks(np.log10(pw), prominence=0.2)
    order = peaks[np.argsort(props["prominences"])[::-1]][:5]
    return {
        "periods_h": periods.tolist(),
        "power": pw.tolist(),
        "top_periods_h": [round(float(periods[i]), 1) for i in order],
    }


def stl_strength(s: pd.Series, period: int = 24) -> dict:
    x = s.interpolate(limit=6).dropna()
    x = np.log1p(x.iloc[: min(len(x), 24 * 120)])
    res = STL(x.to_numpy(), period=period, robust=True).fit()
    r, sea, tr = res.resid, res.seasonal, res.trend
    return {
        "seasonal_strength": round(float(max(0, 1 - np.var(r) / np.var(sea + r))), 3),
        "trend_strength": round(float(max(0, 1 - np.var(r) / np.var(tr + r))), 3),
    }


def stationarity(s: pd.Series) -> dict:
    daily = s.resample("D").mean().dropna()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adf_stat, adf_p, *_ = adfuller(daily, autolag="AIC")
        kpss_stat, kpss_p, *_ = kpss(daily, regression="c", nlags="auto")
    return {
        "adf_p": round(float(adf_p), 4),
        "kpss_p": round(float(kpss_p), 4),
        "verdict": "stationary"
        if adf_p < 0.05 and kpss_p > 0.05
        else "non-stationary"
        if adf_p > 0.05 and kpss_p < 0.05
        else "inconclusive",
    }


def lagged_ccf(anom: pd.DataFrame, var: str, max_lag: int) -> np.ndarray:
    """Mean over stations of corr(pm25_t, var_{t-k}), k = 0..max_lag, on climatology anomalies."""
    curves = []
    for _, g in anom.groupby("station_id"):
        g = g.sort_values("ts_utc")
        pair = g[["pm25", var]].interpolate(limit=3).dropna()
        if len(pair) < 24 * 30:
            continue
        curves.append(ccf(pair["pm25"].to_numpy(), pair[var].to_numpy(), adjusted=False, nlags=max_lag + 1))
    return np.mean(curves, axis=0) if curves else np.full(max_lag + 1, np.nan)


def run_analysis(cfg: Config) -> dict:
    panel = pd.read_parquet(cfg.paths.features / "panel.parquet")
    max_lag = cfg.analysis.max_lag_hours
    chosen = best_stations(panel, cfg.analysis.stations)

    per_station = {}
    for sid in chosen:
        s = panel[panel["station_id"] == sid].set_index("ts_utc")["pm25"]
        per_station[sid] = {
            **stl_strength(s),
            **stationarity(s),
            "top_periods_h": periodogram(s)["top_periods_h"],
        }
    ref = panel[panel["station_id"] == chosen[0]].set_index("ts_utc")["pm25"]
    ref_x = np.log1p(ref.interpolate(limit=6).dropna())
    acf_vals = acf(ref_x, nlags=72, missing="drop")
    pacf_vals = pacf(ref_x.to_numpy(), nlags=48)

    anom = anomalies(panel, ["pm25", "rh", "ws"])
    n_eff = anom["pm25"].notna().sum() / max(1, anom["station_id"].nunique())
    ci = 1.96 / np.sqrt(n_eff)
    curves = {v: lagged_ccf(anom, v, max_lag) for v in ("rh", "ws")}
    peaks = {}
    for v, c in curves.items():
        k = int(np.nanargmax(np.abs(c)))
        peaks[v] = {
            "peak_lag_h": k,
            "corr_at_peak": round(float(c[k]), 3),
            "corr_at_lag0": round(float(c[0]), 3),
        }

    # Spearman on raw values at the peak lag (pooled) and seasonal Kruskal-Wallis
    spearman = {}
    for v, pk in peaks.items():
        shifted = panel.groupby("station_id")[v].shift(pk["peak_lag_h"])
        ok = panel["pm25"].notna() & shifted.notna()
        rho, p = stats.spearmanr(panel.loc[ok, "pm25"], shifted[ok])
        spearman[v] = {"lag_h": pk["peak_lag_h"], "rho": round(float(rho), 3), "p_value": float(p)}
    season = panel["ts_utc"].dt.tz_convert("Asia/Kolkata").dt.month.map(SEASONS)
    groups = [g.dropna().to_numpy() for _, g in panel["pm25"].groupby(season)]
    kw_stat, kw_p = stats.kruskal(*groups)
    seasonal_median = panel.groupby(season)["pm25"].median().round(1).to_dict()

    results = {
        "stations_analysed": chosen,
        "per_station": per_station,
        "acf_reference_station": acf_vals.round(4).tolist(),
        "pacf_reference_station": pacf_vals.round(4).tolist(),
        "ccf": {v: c.round(4).tolist() for v, c in curves.items()},
        "ccf_ci95": round(float(ci), 4),
        "ccf_peaks": peaks,
        "spearman_at_peak_lag": spearman,
        "kruskal_seasons": {
            "H": round(float(kw_stat), 1),
            "p_value": float(kw_p),
            "median_by_season": seasonal_median,
        },
        "periodogram_reference": periodogram(ref),
    }
    write_json(results, cfg.paths.reports / "tables" / "temporal_analysis.json")
    update_metrics(
        cfg.paths.reports / "metrics.json",
        "temporal",
        {
            "rh_peak_lag_h": peaks["rh"]["peak_lag_h"],
            "ws_peak_lag_h": peaks["ws"]["peak_lag_h"],
            "rh_corr_peak_vs_lag0": [peaks["rh"]["corr_at_peak"], peaks["rh"]["corr_at_lag0"]],
            "ws_corr_peak_vs_lag0": [peaks["ws"]["corr_at_peak"], peaks["ws"]["corr_at_lag0"]],
            "median_seasonal_strength_24h": float(
                np.median([v["seasonal_strength"] for v in per_station.values()])
            ),
            "dominant_period_h": results["periodogram_reference"]["top_periods_h"][0],
            "kruskal_p_value": float(kw_p),
        },
    )
    log.info(
        "CCF peaks: RH lag %dh (r=%.2f vs %.2f at 0h), WS lag %dh (r=%.2f vs %.2f at 0h)",
        peaks["rh"]["peak_lag_h"],
        peaks["rh"]["corr_at_peak"],
        peaks["rh"]["corr_at_lag0"],
        peaks["ws"]["peak_lag_h"],
        peaks["ws"]["corr_at_peak"],
        peaks["ws"]["corr_at_lag0"],
    )
    return results
