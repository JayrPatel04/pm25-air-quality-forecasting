"""OpenAQ v3 collector (https://docs.openaq.org).

* ``/v3/locations`` discovers monitoring locations in a bounding box that report PM2.5 / PM10
* ``/v3/sensors/{id}/hours`` returns hourly means; pages of up to 1000 records are saved verbatim
  so the raw layer stays reproducible and the parser can be re-run without re-downloading

Requires a free API key in the ``OPENAQ_API_KEY`` environment variable (sent as ``X-API-Key``).
"""

from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path

from pm25.etl.schema import RawFile, SourceEntry, StationMeta
from pm25.ingestion.http import RateLimitedSession
from pm25.utils.io import get_logger

log = get_logger("pm25.ingestion.openaq")
BASE = "https://api.openaq.org/v3"
PARAMETER_IDS = {"pm10": 1, "pm25": 2}


def session_from_env() -> RateLimitedSession:
    key = os.environ.get("OPENAQ_API_KEY")
    if not key:
        raise RuntimeError("Set OPENAQ_API_KEY (free key from https://explore.openaq.org/register)")
    return RateLimitedSession(min_interval_s=1.1, headers={"X-API-Key": key})  # stays under 60 req/min


def discover_locations(session, bbox: list[float], parameters: list[str], limit: int = 1000) -> list[dict]:
    """bbox = [min_lon, min_lat, max_lon, max_lat]."""
    params = {
        "bbox": ",".join(map(str, bbox)),
        "limit": limit,
        "parameters_id": ",".join(str(PARAMETER_IDS[p]) for p in parameters),
    }
    return session.get_json(f"{BASE}/locations", params=params).get("results", [])


def fetch_sensor_hours(
    session, sensor_id: int, start: date, end: date, out_dir: Path, limit: int = 1000
) -> list[Path]:
    paths, page = [], 1
    while True:
        payload = session.get_json(
            f"{BASE}/sensors/{sensor_id}/hours",
            params={
                "datetime_from": f"{start}T00:00:00Z",
                "datetime_to": f"{end}T23:59:59Z",
                "limit": limit,
                "page": page,
            },
        )
        results = payload.get("results", [])
        if not results:
            break
        path = out_dir / f"sensor_{sensor_id}_p{page:04d}.json"
        path.write_text(json.dumps(payload))
        paths.append(path)
        if len(results) < limit:
            break
        page += 1
    return paths


def collect_openaq(
    source_id: str, params: dict, start: date, end: date, raw_dir: Path, session=None
) -> SourceEntry:
    session = session or session_from_env()
    out = raw_dir / source_id
    out.mkdir(parents=True, exist_ok=True)
    wanted = params.get("parameters", ["pm25", "pm10"])
    locations = discover_locations(session, params["bbox"], wanted)[: params.get("max_locations", 50)]
    stations, files = [], []
    for loc in locations:
        st_id = f"{source_id}:{loc['id']}"
        coords = loc.get("coordinates") or {}
        stations.append(
            StationMeta(
                st_id, loc.get("name", str(loc["id"])), coords.get("latitude"), coords.get("longitude"), "aq"
            )
        )
        for sensor in loc.get("sensors", []):
            if sensor["parameter"]["name"] in wanted:
                for p in fetch_sensor_hours(session, sensor["id"], start, end, out):
                    files.append(RawFile(str(p.relative_to(raw_dir)), station_id=st_id))
        log.info("%s: location %s done (%d files so far)", source_id, loc["id"], len(files))
    return SourceEntry(
        source_id=source_id,
        format="openaq_json",
        kind="aq",
        provider="OpenAQ",
        freq_minutes=60,
        timezone="UTC",
        files=files,
        stations=stations,
    )
