"""Station-hour panel and feature engineering.

Panel: one row per AQ station per hour on a *regular* hourly grid (gaps become NaN rows), so that a lag
of k rows is always a lag of k hours. Meteorology comes from the station's own sensors where available and
from the nearest paired meteorology source otherwise; ``met_source`` records which one was used.

Features
--------
baseline   contemporaneous RH, wind speed, temperature + calendar (hour, weekday, day-of-year harmonics)
           + station fixed effects (absorbed by the within estimator)
lagged     baseline + lagged RH / wind (1..24 h), trailing rolling means, and a stagnation index
           (share of calm hours in the last 24 h)

Only past and present meteorology is used. PM2.5 lags are deliberately *not* features of the
regression, so the R2 gain measures the delayed meteorological effect rather than autocorrelation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pm25.config import Config, Features
from pm25.etl.storage import read_measurements, read_stations
from pm25.utils.io import get_logger, update_metrics

log = get_logger("pm25.features")
MET = ["rh", "ws", "temp"]


def build_panel(cfg: Config) -> pd.DataFrame:
    meas = read_measurements(cfg.paths.processed)
    stations = read_stations(cfg.paths.processed)
    wide = meas.pivot_table(
        index=["station_id", "ts_utc"], columns="parameter", values="value", observed=True
    )
    wide = wide.reset_index()
    aq = stations[(stations["kind"] == "aq")]
    aq = aq[aq["station_id"].isin(wide.loc[wide.get("pm25").notna(), "station_id"].unique())]

    frames = []
    for _, st in aq.iterrows():
        own = wide[wide["station_id"] == st["station_id"]].set_index("ts_utc").sort_index()
        full = pd.date_range(own.index.min(), own.index.max(), freq="h", tz="UTC")
        own = own.reindex(full)
        paired = None
        if isinstance(st.get("met_station_id"), str):
            paired = wide[wide["station_id"] == st["met_station_id"]].set_index("ts_utc").reindex(full)
        out = pd.DataFrame(index=full)
        out["pm25"] = own.get("pm25")
        for v in MET:
            own_v = own[v] if v in own else pd.Series(np.nan, index=full)
            pair_v = paired[v] if paired is not None and v in paired else pd.Series(np.nan, index=full)
            out[v] = own_v.fillna(pair_v)
            out[f"{v}_from_paired"] = own_v.isna() & pair_v.notna()
        out["station_id"] = st["station_id"]
        out["grid_cell"] = st["grid_cell"]
        out["met_distance_km"] = st.get("met_distance_km", np.nan)
        frames.append(out.rename_axis("ts_utc").reset_index())
    panel = pd.concat(frames, ignore_index=True)
    panel["met_source"] = np.where(panel["rh_from_paired"] | panel["ws_from_paired"], "paired", "own")
    path = cfg.paths.features / "panel.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(path, compression="zstd")
    log.info("panel: %d stations, %d station-hours", panel["station_id"].nunique(), len(panel))
    return panel


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    local = df["ts_utc"].dt.tz_convert("Asia/Kolkata")
    hour, doy = local.dt.hour, local.dt.dayofyear
    df["hour_sin"], df["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    df["hour2_sin"], df["hour2_cos"] = np.sin(4 * np.pi * hour / 24), np.cos(4 * np.pi * hour / 24)
    df["doy_sin"], df["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    df["doy2_sin"], df["doy2_cos"] = np.sin(4 * np.pi * doy / 365.25), np.cos(4 * np.pi * doy / 365.25)
    df["weekend"] = (local.dt.dayofweek >= 5).astype("int8")
    return df


def add_lag_features(df: pd.DataFrame, cfg: Features) -> tuple[pd.DataFrame, list[str]]:
    """Lags and trailing windows per station on the regular hourly grid. Returns new column names."""
    df = df.sort_values(["station_id", "ts_utc"]).reset_index(drop=True)
    g = df.groupby("station_id", sort=False)
    new_cols: dict[str, pd.Series] = {}
    for v in cfg.met_vars:
        for k in cfg.lags_hours:
            new_cols[f"{v}_lag{k}"] = g[v].shift(k)
        for w in cfg.rolling_hours:
            new_cols[f"{v}_roll{w}"] = g[v].transform(
                lambda s, w=w: s.rolling(w, min_periods=max(2, w // 2)).mean()
            )
    calm = (df["ws"] < cfg.calm_threshold_ms).astype(float).where(df["ws"].notna())
    new_cols["calm_share24"] = calm.groupby(df["station_id"]).transform(
        lambda s: s.rolling(24, min_periods=12).mean()
    )
    df = pd.concat([df, pd.DataFrame(new_cols)], axis=1)
    return df, list(new_cols)


BASE_COLS = [
    "rh",
    "ws",
    "temp",
    "hour_sin",
    "hour_cos",
    "hour2_sin",
    "hour2_cos",
    "doy_sin",
    "doy_cos",
    "doy2_sin",
    "doy2_cos",
    "weekend",
]


def model_frame(panel: pd.DataFrame, cfg: Features) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Rows where *both* models have complete inputs, so baseline and lagged are scored on identical data."""
    df = add_time_features(panel.copy())
    df, lag_cols = add_lag_features(df, cfg)
    df = df.dropna(subset=["pm25", *BASE_COLS, *lag_cols]).reset_index(drop=True)
    # Station fixed effects are absorbed by the within estimator in models.regression, not dummies.
    baseline = list(BASE_COLS)
    lagged = baseline + lag_cols
    return df, baseline, lagged


def run_features(cfg: Config) -> pd.DataFrame:
    panel = build_panel(cfg)
    update_metrics(
        cfg.paths.reports / "metrics.json",
        "panel",
        {
            "aq_stations": int(panel["station_id"].nunique()),
            "station_hours": int(len(panel)),
            "pm25_coverage_pct": round(100 * panel["pm25"].notna().mean(), 2),
            "met_from_paired_pct": round(100 * (panel["met_source"] == "paired").mean(), 2),
        },
    )
    return panel
