"""Open-Meteo collectors (https://open-meteo.com, no API key).

* historical archive (ERA5-based reanalysis) for model training: ``archive-api.open-meteo.com/v1/archive``
* forecast endpoint for operational forecasting: supplies the exogenous RH / wind inputs that the
  SARIMAX backtest assumes are known ("perfect prognosis")
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from pm25.etl.schema import RawFile, SourceEntry, StationMeta
from pm25.ingestion.http import RateLimitedSession
from pm25.utils.io import get_logger

log = get_logger("pm25.ingestion.openmeteo")
ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
FORECAST = "https://api.open-meteo.com/v1/forecast"
HOURLY = "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m"


def year_chunks(start: date, end: date) -> list[tuple[date, date]]:
    chunks, cur = [], start
    while cur <= end:
        stop = min(date(cur.year, 12, 31), end)
        chunks.append((cur, stop))
        cur = date(cur.year + 1, 1, 1)
    return chunks


def fetch_archive(session, lat: float, lon: float, start: date, end: date, tz: str = "Asia/Kolkata") -> dict:
    return session.get_json(
        ARCHIVE,
        params={
            "latitude": lat,
            "longitude": lon,
            "start_date": str(start),
            "end_date": str(end),
            "hourly": HOURLY,
            "timezone": tz,
        },
    )


def fetch_forecast(session, lat: float, lon: float, days: int = 7, tz: str = "Asia/Kolkata") -> dict:
    return session.get_json(
        FORECAST,
        params={"latitude": lat, "longitude": lon, "hourly": HOURLY, "forecast_days": days, "timezone": tz},
    )


def collect_openmeteo(
    source_id: str, params: dict, start: date, end: date, raw_dir: Path, session=None
) -> SourceEntry:
    session = session or RateLimitedSession(min_interval_s=0.5)
    out = raw_dir / source_id
    out.mkdir(parents=True, exist_ok=True)
    stations, files = [], []
    for i, (lat, lon) in enumerate(params["points"]):
        st_id = f"{source_id}:P{i:02d}"
        stations.append(
            StationMeta(
                st_id, params.get("names", [f"grid point {i}"] * len(params["points"]))[i], lat, lon, "met"
            )
        )
        for a, b in year_chunks(start, end):
            path = out / f"P{i:02d}_{a.year}.json"
            path.write_text(json.dumps(fetch_archive(session, lat, lon, a, b)))
            files.append(RawFile(str(path.relative_to(raw_dir)), station_id=st_id))
    log.info("%s: %d points, %d files", source_id, len(stations), len(files))
    return SourceEntry(
        source_id=source_id,
        format="openmeteo_json",
        kind="met",
        provider="Open-Meteo",
        freq_minutes=60,
        timezone="UTC",
        files=files,
        stations=stations,
    )
