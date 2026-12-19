# Methodology

This document explains the decisions behind each stage and how every reported number is measured.

## 1. Collection

| Collector | Source | Why this route |
|---|---|---|
| `cpcb_selenium` | CPCB CCR portal (national CAAQMS network) | No public API. The data sits behind an Angular form with a captcha, so Selenium drives the form after one manual captcha per session. |
| `openaq` | OpenAQ v3 REST API | Hourly means for government and research monitors, with units in every record. Paginated (1000 records per page) and rate limited. |
| `openmeteo` | Open-Meteo archive API | Reanalysis humidity, wind and temperature for stations without their own met sensors. |
| `files` | State boards, municipal portals, low-cost sensor exports | Manual downloads, registered with a format and station list. |

Every download is stored verbatim under `data/raw/<source_id>/` and listed in `data/raw/manifest.json`
(format, provider, native interval, timezone, stations, unit overrides). The ETL reads only the manifest,
so parsing can be repeated without re-downloading, and adding a source is a configuration change.

## 2. ETL

Processing is **per source** (memory bounded by the largest source, not the collection), then compacted.

1. **Parse** with the format's parser into one long layout: `source_id, station_id, ts_utc, parameter_raw, value, unit_raw`.
   Time zones are resolved here: IST naive strings, UTC ISO strings, ISO with `+05:30`, epoch seconds, and
   local times with a UTC offset field all become UTC.
2. **Standardise**: parameter aliases (`PM2.5`, `pm2.5_atm`, `PM2.5 [mg/m3]` -> `pm25`) and unit conversion to
   canonical units (ug/m3, %, m/s, degC). A value whose unit belongs to the wrong family is rejected and counted.
3. **Clean at native resolution**: missing markers, logger sentinels, physical bounds, exact duplicates.
4. **Hourly means** (period start), keeping an hour only if at least 50% of expected native readings exist.
5. **Hourly QC**: Hampel filter (25 h window, 4 scaled MADs, with a floor so flat windows do not flag
   everything) for spikes, and runs of 6+ identical consecutive hours for stuck sensors.
6. **Spatial organisation (GeoPandas)**: station dimension as a GeoDataFrame; each station is joined to a
   0.25 degree grid cell; optional district join from a boundary file; each air-quality station is paired to
   its nearest meteorology source with `sjoin_nearest` in EPSG:7755 (metric CRS valid across India), capped at 60 km.
7. **Store**: hourly fact table sorted by grid cell, station, parameter and time, written as zstd Parquet in
   `year=` partitions with dictionary-encoded ids, float32 values and millisecond timestamps. Station
   attributes are stored once in a GeoParquet dimension.

**Size reduction** is measured as bytes on disk: `1 - size(data/processed) / size(data/raw)`. The report also
gives the lossless step on its own (cleaned native-resolution Parquet, no aggregation), so a reader can see
how much comes from encoding and how much from hourly aggregation.

**Record count** is the number of long-format values parsed from raw files before any cleaning. Every cleaning
rule reports what it removed (`reports/tables/cleaning_funnel.json`).

## 3. Panel and features

The station-hour panel puts each air-quality station on a regular hourly grid, so lag k always means k hours.
Humidity, wind and temperature come from the station's own sensors when present, else from the paired source.

| Block | Features |
|---|---|
| Baseline | same-hour RH, wind speed, temperature; hour-of-day and day-of-year harmonics; weekend flag; station fixed effects |
| Lag block | RH and wind at lags 1, 2, 3, 6, 9, 12, 18, 24 h; trailing 6/12/24 h means; share of calm hours (< 1 m/s) in the last 24 h |

PM2.5 lags are deliberately excluded from the regression, so its R2 measures meteorology, not autocorrelation.

## 4. Temporal analysis

* **Welch periodogram + `scipy.signal.find_peaks`** on log power: cycles are peaks by prominence, because the
  spectrum is red (highest power at the lowest frequencies).
* **STL** (period 24, robust) gives seasonal and trend strength per station.
* **ADF and KPSS** on daily means: both agreeing decides stationarity, which sets the SARIMAX differencing.
* **ACF / PACF** for persistence.
* **Lagged cross-correlation** between PM2.5 and RH / wind after removing each station's hour x month climatology.
* **Spearman** at the peak lag and **Kruskal-Wallis** across seasons.

## 5. Regression experiment

An ablation: two models, same rows, same target (log1p PM2.5), same calendar terms and station fixed effects;
only the lag block differs.

* **Estimator**: OLS with station fixed effects via the within transformation (demean per station, fit,
  recover intercepts). Equivalent to station dummies with far fewer columns. HC1 robust standard errors.
* **Back-transform**: Duan's smearing estimator, so predictions are unbiased in ug/m3. R2, RMSE and MAE are
  always computed on the ug/m3 scale.
* **Validation**: a final chronological hold-out (last 20% of time, 24 h embargo) never used for any choice;
  plus 5-fold rolling-origin cross-validation (expanding window, 24 h embargo). Random K-fold would leak
  because neighbouring hours are correlated and lags overlap.
* **Significance**: nested-model F-test for the lag block; AIC/BIC.
* **Diagnostics**: cross-correlation between hold-out residuals and past RH / wind. The baseline's residuals
  keep correlating with meteorology from hours earlier (the missed delayed effect); the lagged model's do not.
* **Reference**: gradient boosting on the same features, to show how much a linear model leaves behind.

## 6. Forecasting

Daily SARIMAX(1,0,1)(1,0,0,7) on log1p daily means with previous-day RH and wind as exogenous inputs, evaluated
from rolling origins over the last 40% of the series, 7-day horizon, against persistence and seasonal-naive.
The backtest uses observed meteorology over the horizon ("perfect prognosis"). In operation these inputs come
from a weather forecast (`fetch_forecast` in `ingestion/openmeteo.py`), so real-world skill will be somewhat
lower. The report states this next to the number.

## 7. Extensions

* Humidity correction for low-cost sensors (a kappa-Koehler growth factor fitted against co-located
  reference monitors).
* Boundary-layer height and precipitation from Open-Meteo as additional lagged drivers.
* Operational forecasting with Open-Meteo forecast meteorology feeding the SARIMAX exogenous inputs daily.
