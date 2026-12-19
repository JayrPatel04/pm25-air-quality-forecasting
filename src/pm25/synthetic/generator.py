"""Offline demo data: 50 sources in 6 real-world raw formats, written exactly as the collectors would.

Why this exists
---------------
The real collection (CPCB portal via Selenium, OpenAQ, Open-Meteo) needs a captcha, API keys and hours of
downloading, so CI and first-time users need something that runs anywhere in minutes. The generator
reproduces the *structure* of the real problem, not its numbers:

* heterogeneous formats, units (ug/m3 vs mg/m3, km/h vs m/s, degF), time zones (IST naive, UTC, epoch,
  ISO with offsets), resolutions (10-min, 15-min, hourly) and missing-value markers
* realistic defects: outages, sentinels, spikes, stuck sensors, duplicate uploads
* PM2.5 physics with a **delayed** meteorological response: humidity and wind act through causal
  exponential kernels (hours-long memory: hygroscopic growth, stagnation and accumulation), plus
  seasonality, diurnal cycles, regional transport and persistent noise

Numbers produced from this data are demo numbers. Results for the real dataset come from running the
same pipeline on data collected with ``pm25 collect``.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from pm25.etl.schema import Manifest, RawFile, SourceEntry, StationMeta
from pm25.utils.io import get_logger

log = get_logger("pm25.synthetic")
IST = "Asia/Kolkata"


@dataclass(frozen=True)
class Region:
    name: str
    lat: float
    lon: float
    pm_base: float  # annual typical PM2.5, ug/m3
    winter_amp: float  # log-amplitude of the winter peak
    temp_base: float
    rh_base: float
    ws_base: float


REGIONS = [
    Region("delhi", 28.61, 77.21, 95, 0.55, 25, 55, 2.0),
    Region("lucknow", 26.85, 80.95, 85, 0.50, 26, 60, 1.8),
    Region("patna", 25.59, 85.14, 88, 0.55, 26, 62, 1.7),
    Region("kolkata", 22.57, 88.36, 62, 0.50, 27, 72, 2.2),
    Region("ahmedabad", 23.02, 72.57, 55, 0.35, 28, 50, 2.6),
    Region("mumbai", 19.08, 72.88, 42, 0.40, 28, 72, 3.0),
    Region("pune", 18.52, 73.86, 40, 0.35, 25, 60, 2.6),
    Region("hyderabad", 17.39, 78.49, 40, 0.30, 27, 58, 2.8),
    Region("bengaluru", 12.97, 77.59, 32, 0.25, 24, 65, 3.0),
    Region("chennai", 13.08, 80.27, 33, 0.25, 29, 70, 3.2),
]

# format, number of sources, stations per source, native interval (min)
SOURCE_PLAN = [
    ("cpcb_export", 14, 1, 15),
    ("openaq_json", 10, 1, 60),
    ("openmeteo_json", 12, 1, 60),
    ("board_csv", 6, 2, 60),
    ("long_csv", 4, 2, 60),
    ("lowcost_csv", 4, 2, 10),
]


# ------------------------------------------------------------------------------------------- physics
def _ar1(rng: np.random.Generator, n: int, phi: float, sd: float) -> np.ndarray:
    return lfilter([1.0], [1.0, -phi], rng.normal(0, sd, n))


def _ewm(x: np.ndarray, tau_hours: float) -> np.ndarray:
    """Causal exponentially weighted mean: memory of past hours only."""
    a = 1 - np.exp(-1 / tau_hours)
    y = lfilter([a], [1, -(1 - a)], x - x[0]) + x[0]
    return y


def _z(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() + 1e-9)


def regional_met(region: Region, idx_utc: pd.DatetimeIndex, rng: np.random.Generator) -> pd.DataFrame:
    local = idx_utc.tz_convert(IST)
    h = local.hour.to_numpy() + local.minute.to_numpy() / 60
    doy = local.dayofyear.to_numpy()
    n = len(idx_utc)
    monsoon = np.exp(-(((doy - 215) / 40) ** 2))
    synoptic = _ar1(rng, n, 0.995, 0.025)  # multi-day regimes: stagnant + humid vs windy + dry
    temp = (
        region.temp_base
        + 7 * np.cos(2 * np.pi * (doy - 140) / 365)
        + 5 * np.sin(2 * np.pi * (h - 9) / 24)
        + _ar1(rng, n, 0.95, 0.6)
    )
    rh = (
        region.rh_base
        + 22 * monsoon
        - 12 * np.sin(2 * np.pi * (h - 9) / 24)
        + 40 * synoptic
        + _ar1(rng, n, 0.93, 3.0)
    )
    log_ws = (
        np.log(region.ws_base)
        + 0.35 * np.sin(2 * np.pi * (h - 10) / 24)
        + 0.25 * monsoon
        - 3.0 * synoptic
        + _ar1(rng, n, 0.85, 0.25)
    )
    wd = (200 + 60 * np.sin(2 * np.pi * doy / 365) + _ar1(rng, n, 0.97, 8)) % 360
    return pd.DataFrame(
        {"temp": temp, "rh": np.clip(rh, 8, 100), "ws": np.clip(np.exp(log_ws), 0.05, 20), "wd": wd},
        index=idx_utc,
    )


def station_series(
    region: Region, met: pd.DataFrame, regional_noise: np.ndarray, rng: np.random.Generator
) -> pd.DataFrame:
    """Hourly 'true' station values. PM2.5 responds to meteorology mostly through lagged kernels."""
    idx = met.index
    local = idx.tz_convert(IST)
    h = local.hour.to_numpy()
    doy = local.dayofyear.to_numpy()
    n = len(idx)
    rh = np.clip(met["rh"].to_numpy() + rng.normal(0, 2.0, n), 5, 100)
    ws = np.clip(met["ws"].to_numpy() * np.exp(rng.normal(0, 0.08, n)), 0.05, 20)
    temp = met["temp"].to_numpy() + rng.normal(0, 0.4, n)

    k_rh = _z(_ewm(rh, tau_hours=9.0))  # hygroscopic growth + secondary formation, slow
    k_ws = _z(_ewm(np.log(ws), tau_hours=6.0))  # ventilation: stagnant hours accumulate pollution
    calm = _z(_ewm((ws < 1.0).astype(float), 12.0))
    season = region.winter_amp * np.cos(2 * np.pi * (doy - 10) / 365)
    diurnal = 0.14 * np.cos(2 * np.pi * (h - 22) / 24) + 0.07 * np.cos(2 * np.pi * (h - 8) / 12)
    station_offset = rng.normal(0, 0.15)
    log_pm = (
        np.log(region.pm_base)
        + station_offset
        + season
        + diurnal
        + 0.30 * k_rh
        - 0.34 * k_ws
        + 0.08 * calm
        + 0.04 * _z(rh)
        - 0.05 * _z(np.log(ws))
        + regional_noise
        + _ar1(rng, n, 0.85, 0.10)
        + rng.normal(0, 0.07, n)
    )
    pm25 = np.exp(log_pm)
    pm10 = pm25 * np.clip(1.75 + 0.25 * rng.standard_normal(n) + 0.3 * (ws > 4), 1.2, 3.5)
    no2 = np.exp(
        np.log(28)
        + 0.3 * season
        + 0.25 * np.cos(2 * np.pi * (h - 20) / 24)
        - 0.2 * k_ws
        + _ar1(rng, n, 0.8, 0.12)
    )
    return pd.DataFrame(
        {"pm25": pm25, "pm10": pm10, "no2": no2, "rh": rh, "ws": ws, "wd": met["wd"], "temp": temp}, index=idx
    )


def to_native(hourly: pd.DataFrame, freq_minutes: int, rng: np.random.Generator) -> pd.DataFrame:
    if freq_minutes >= 60:
        return hourly.copy()
    idx = pd.date_range(
        hourly.index[0], hourly.index[-1] + pd.Timedelta(minutes=60 - freq_minutes), freq=f"{freq_minutes}min"
    )
    out = hourly.reindex(idx).interpolate(limit_direction="both")
    for c in out.columns:
        if c in ("pm25", "pm10", "no2"):
            out[c] = out[c] * np.exp(rng.normal(0, 0.04, len(out)))
    return out


def inject_defects(
    df: pd.DataFrame, cols: list[str], freq_minutes: int, rng: np.random.Generator
) -> pd.DataFrame:
    df = df.copy()
    n = len(df)
    per_hour = max(1, 60 // freq_minutes)
    for _ in range(rng.integers(0, 5)):  # outages: 6 h - 4 days
        start, length = rng.integers(0, n), rng.integers(6, 96) * per_hour
        df.iloc[start : start + length, [df.columns.get_loc(c) for c in cols]] = np.nan
    for c in cols:
        v = df[c].to_numpy(copy=True)
        v[rng.random(n) < 0.02] = np.nan  # random gaps
        sent = rng.random(n) < 0.002
        v[sent] = rng.choice([-999.0, 9999.0], sent.sum())  # logger sentinels
        if c in ("pm25", "pm10"):
            spk = rng.random(n) < 0.001
            v[spk] = v[spk] * rng.uniform(5, 10, spk.sum())  # spikes
        df[c] = v
    if rng.random() < 0.3 and "pm25" in cols:  # stuck sensor
        start, length = rng.integers(0, n - 50 * per_hour), rng.integers(8, 30) * per_hour
        stuck = float(np.nan_to_num(df["pm25"].iloc[start], nan=50.0))
        df.iloc[start : start + length, df.columns.get_loc("pm25")] = round(stuck, 1)
    return df


# ------------------------------------------------------------------------------------------- writers
def _write_cpcb(path: Path, name: str, region: Region, native: pd.DataFrame, cols: list[str], rng) -> None:
    names = {"pm25": "PM2.5", "pm10": "PM10", "no2": "NO2", "rh": "RH", "ws": "WS", "wd": "WD", "temp": "AT"}
    units = {
        "pm25": "ug/m3",
        "pm10": "ug/m3",
        "no2": "ug/m3",
        "rh": "%",
        "ws": "m/s",
        "wd": "deg",
        "temp": "degree C",
    }
    local = native.index.tz_convert(IST).tz_localize(None)
    body = native[cols].rename(columns=names)
    body.insert(0, "To Date", (local + pd.Timedelta(minutes=15)).strftime("%d-%m-%Y %H:%M"))
    body.insert(0, "From Date", local.strftime("%d-%m-%Y %H:%M"))
    buf = StringIO()
    body.to_csv(buf, index=False, header=False, float_format="%.2f", na_rep=rng.choice(["NA", "None"]))
    preamble = [
        "Central Control Room for Air Quality Management - All India",
        f"State,{region.name.title()}",
        f"City,{region.name.title()}",
        f"Station,{name}",
        f"Report Period,{local[0]:%d-%m-%Y} to {local[-1]:%d-%m-%Y}",
        "",
        ",".join(body.columns),
        ",," + ",".join(units[c] for c in cols),
    ]
    path.write_text("\n".join(preamble) + "\n" + buf.getvalue())


def _write_openaq(path: Path, hourly: pd.DataFrame, param: str, sensor_id: int) -> None:
    units = {"pm25": "µg/m³", "pm10": "µg/m³"}
    s = hourly[param].dropna()
    results = []
    for ts, v in zip(s.index, s.to_numpy(), strict=True):
        frm, to = (
            ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
            (ts + pd.Timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )
        results.append(
            {
                "value": round(float(v), 2),
                "parameter": {"id": 2 if param == "pm25" else 1, "name": param, "units": units[param]},
                "period": {
                    "label": "1hour",
                    "interval": "01:00:00",
                    "datetimeFrom": {"utc": frm},
                    "datetimeTo": {"utc": to},
                },
                "coverage": {"expectedCount": 1, "observedCount": 1, "percentComplete": 100.0},
            }
        )
    path.write_text(
        json.dumps(
            {
                "meta": {
                    "name": "openaq-api",
                    "page": 1,
                    "limit": 1000,
                    "found": len(results),
                    "sensor_id": sensor_id,
                },
                "results": results,
            }
        )
    )


def _write_openmeteo(path: Path, lat: float, lon: float, hourly: pd.DataFrame) -> None:
    local = hourly.index.tz_convert(IST).tz_localize(None)

    def arr(x, k=1.0, nd=1):
        return [None if np.isnan(v) else round(float(v) * k, nd) for v in x]

    payload = {
        "latitude": round(lat, 4),
        "longitude": round(lon, 4),
        "elevation": 200.0,
        "utc_offset_seconds": 19800,
        "timezone": IST,
        "timezone_abbreviation": "IST",
        "hourly_units": {
            "time": "iso8601",
            "temperature_2m": "°C",
            "relative_humidity_2m": "%",
            "wind_speed_10m": "km/h",
            "wind_direction_10m": "°",
        },
        "hourly": {
            "time": list(local.strftime("%Y-%m-%dT%H:%M")),
            "temperature_2m": arr(hourly["temp"].to_numpy()),
            "relative_humidity_2m": arr(hourly["rh"].to_numpy(), nd=0),
            "wind_speed_10m": arr(hourly["ws"].to_numpy(), 3.6),
            "wind_direction_10m": arr(hourly["wd"].to_numpy(), nd=0),
        },
    }
    path.write_text(json.dumps(payload))


def _write_board(path: Path, frames: dict[str, pd.DataFrame]) -> None:
    rows = []
    for code, df in frames.items():
        local = df.index.tz_convert(IST).tz_localize(None)
        out = pd.DataFrame(
            {
                "Station": code,
                "Date": local.strftime("%d/%m/%Y"),
                "Time": local.strftime("%H:%M"),
                "PM2.5 [mg/m3]": (df["pm25"] / 1000).map(lambda v: f"{v:.4f}"),
                "PM10 [mg/m3]": (df["pm10"] / 1000).map(lambda v: f"{v:.4f}"),
                "NO2 [ug/m3]": df["no2"].map(lambda v: f"{v:.1f}"),
                "Temp [degC]": df["temp"].map(lambda v: f"{v:.1f}"),
                "RH [%]": df["rh"].map(lambda v: f"{v:.0f}"),
            }
        )
        rows.append(out)
    out = pd.concat(rows).replace("nan", "-")
    for c in out.columns[3:]:
        out[c] = out[c].str.replace(".", ",", regex=False)
    out.to_csv(path, sep=";", index=False)


def _write_long(path: Path, frames: dict[str, pd.DataFrame], rng) -> None:
    spec = [
        ("pm25", "PM2.5", "µg/m³"),
        ("pm10", "PM10", "µg/m³"),
        ("no2", "NO2", "µg/m³"),
        ("rh", "relative_humidity", "%"),
        ("ws", "wind_speed", "m/s"),
    ]
    parts = []
    for code, df in frames.items():
        iso = df.index.tz_convert(IST).strftime("%Y-%m-%dT%H:%M:%S+05:30")
        for col, name, unit in spec:
            parts.append(
                pd.DataFrame(
                    {
                        "station_code": code,
                        "datetime": iso,
                        "pollutant": name,
                        "concentration": df[col].round(2),
                        "unit": unit,
                    }
                )
            )
    out = pd.concat(parts, ignore_index=True)
    dups = out.sample(frac=0.01, random_state=int(rng.integers(1e9)))
    pd.concat([out, dups]).to_csv(path, index=False)


def _write_lowcost(path: Path, frames: dict[str, pd.DataFrame], rng) -> None:
    parts = []
    for code, df in frames.items():
        parts.append(
            pd.DataFrame(
                {
                    "sensor_index": code,
                    "time_stamp": (df.index - pd.Timestamp("1970-01-01", tz="UTC"))
                    // pd.Timedelta(seconds=1),
                    "pm2.5_atm": df["pm25"].round(1),
                    "humidity": df["rh"].round(0),
                    "temperature": (df["temp"] * 9 / 5 + 32).round(0),
                }
            )
        )
    out = pd.concat(parts, ignore_index=True)
    dups = out.sample(frac=0.03, random_state=int(rng.integers(1e9)))
    pd.concat([out, dups]).sort_values(["sensor_index", "time_stamp"]).to_csv(path, index=False)


# ---------------------------------------------------------------------------------------------- main
def generate(
    raw_dir: Path, start: str = "2023-01-01", days: int = 730, seed: int = 42, n_sources_scale: float = 1.0
) -> Manifest:
    """Write demo raw data + manifest.json into ``raw_dir``. ``n_sources_scale`` < 1 shrinks for tests."""
    rng = np.random.default_rng(seed)
    raw_dir = Path(raw_dir)
    shutil.rmtree(raw_dir, ignore_errors=True)
    raw_dir.mkdir(parents=True)
    idx = pd.date_range(pd.Timestamp(start, tz=IST).tz_convert("UTC"), periods=days * 24, freq="h")

    met = {r.name: regional_met(r, idx, rng) for r in REGIONS}
    reg_noise = {r.name: _ar1(rng, len(idx), 0.97, 0.05) for r in REGIONS}
    manifest = Manifest(created_by="pm25.synthetic.generator")
    region_cycle = 0

    for fmt, n_src, n_st, freq in SOURCE_PLAN:
        n_src = max(1, round(n_src * n_sources_scale))
        for i in range(n_src):
            region = REGIONS[region_cycle % len(REGIONS)]
            region_cycle += 1
            sid = f"{fmt.split('_')[0]}_{region.name}_{i:02d}"
            folder = raw_dir / sid
            folder.mkdir()
            stations, files = [], []
            hourly_by_station = {}
            for k in range(n_st):
                lat = region.lat + rng.normal(0, 0.12)
                lon = region.lon + rng.normal(0, 0.12)
                local_code = (
                    f"ST{k + 1:02d}" if fmt != "lowcost_csv" else str(100000 + int(rng.integers(899999)))
                )
                kind = "met" if fmt == "openmeteo_json" else "aq"
                st_id = f"{sid}:{local_code}"
                stations.append(
                    StationMeta(
                        st_id,
                        f"{region.name.title()} {fmt.split('_')[0].upper()} {k + 1}",
                        round(lat, 5),
                        round(lon, 5),
                        kind,
                    )
                )
                if kind == "met":
                    m = met[region.name].copy()
                    m["rh"] = np.clip(m["rh"] + rng.normal(0, 1.5, len(m)), 5, 100)
                    hourly_by_station[local_code] = m
                else:
                    hourly_by_station[local_code] = station_series(
                        region, met[region.name], reg_noise[region.name], rng
                    )

            manifest_tz, overrides = "UTC", {}
            if fmt == "cpcb_export":
                code, hourly = next(iter(hourly_by_station.items()))
                cols = (
                    ["pm25", "pm10", "no2", "rh", "ws", "wd", "temp"]
                    if i % 7 < 4
                    else ["pm25", "pm10", "no2"]
                )
                native = inject_defects(to_native(hourly, freq, rng), cols, freq, rng)
                for month, part in native.groupby(
                    native.index.tz_convert(IST).tz_localize(None).to_period("M")
                ):
                    p = folder / f"{code}_{month}.csv"
                    _write_cpcb(p, stations[0].name, region, part, cols, rng)
                    files.append(RawFile(str(p.relative_to(raw_dir))))
                manifest_tz = IST
            elif fmt == "openaq_json":
                code, hourly = next(iter(hourly_by_station.items()))
                hourly = inject_defects(hourly, ["pm25", "pm10"], 60, rng)
                for param in ("pm25", "pm10"):
                    for q, part in hourly.groupby(hourly.index.quarter):
                        p = folder / f"sensor_{param}_q{q}.json"
                        _write_openaq(p, part, param, int(rng.integers(1e6, 9e6)))
                        files.append(RawFile(str(p.relative_to(raw_dir))))
            elif fmt == "openmeteo_json":
                code, hourly = next(iter(hourly_by_station.items()))
                hourly = (
                    inject_defects(hourly, ["rh", "ws", "temp"], 60, rng) if rng.random() < 0.3 else hourly
                )
                p = folder / "archive.json"
                _write_openmeteo(p, stations[0].lat, stations[0].lon, hourly)
                files.append(RawFile(str(p.relative_to(raw_dir))))
            elif fmt == "board_csv":
                frames = {
                    c: inject_defects(h, ["pm25", "pm10", "no2", "temp", "rh"], 60, rng)
                    for c, h in hourly_by_station.items()
                }
                p = folder / "export.csv"
                _write_board(p, frames)
                files.append(RawFile(str(p.relative_to(raw_dir))))
                manifest_tz = IST
            elif fmt == "long_csv":
                frames = {
                    c: inject_defects(h, ["pm25", "pm10", "no2", "rh", "ws"], 60, rng)
                    for c, h in hourly_by_station.items()
                }
                p = folder / "measurements_long.csv"
                _write_long(p, frames, rng)
                files.append(RawFile(str(p.relative_to(raw_dir))))
            elif fmt == "lowcost_csv":
                frames = {
                    c: inject_defects(to_native(h, freq, rng), ["pm25", "rh", "temp"], freq, rng)
                    for c, h in hourly_by_station.items()
                }
                p = folder / "sensor_dump.csv"
                _write_lowcost(p, frames, rng)
                files.append(RawFile(str(p.relative_to(raw_dir))))
                overrides = {"pm2.5_atm": "ug/m3", "humidity": "%", "temperature": "degF"}

            manifest.upsert(
                SourceEntry(
                    source_id=sid,
                    format=fmt,
                    kind="met" if fmt == "openmeteo_json" else "aq",
                    provider={
                        "cpcb_export": "CPCB CCR",
                        "openaq_json": "OpenAQ",
                        "openmeteo_json": "Open-Meteo",
                        "board_csv": "State PCB",
                        "long_csv": "Municipal network",
                        "lowcost_csv": "Low-cost sensor network",
                    }[fmt],
                    freq_minutes=freq,
                    timezone=manifest_tz,
                    files=files,
                    stations=stations,
                    unit_overrides=overrides,
                )
            )
            log.info("wrote %-26s (%s, %d files)", sid, fmt, len(files))

    manifest.save(raw_dir / "manifest.json")
    return manifest
