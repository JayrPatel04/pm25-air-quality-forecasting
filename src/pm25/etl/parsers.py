"""One parser per raw format. Each returns the shared long layout (see ``schema.LONG_COLUMNS``).

Formats handled
---------------
cpcb_export     CPCB CCR "advanced search" export (CSV or XLSX): metadata preamble, a header row that
                starts with "From Date", an optional units row, 15-min or hourly rows in IST, "NA"/"None".
openaq_json     OpenAQ v3 ``/sensors/{id}/hours`` pages, UTC ISO timestamps, unit inside each record.
openmeteo_json  Open-Meteo archive response: column arrays under ``hourly``, local time + utc offset.
board_csv       State-board style export: ';' separated, decimal comma, dd/mm/yyyy + HH:MM local time,
                units in header brackets e.g. "PM2.5 [mg/m3]", '-' for missing.
long_csv        Tidy long CSV: station_code, ISO datetime with offset, pollutant, concentration, unit.
lowcost_csv     Low-cost sensor dump: epoch seconds, columns without units (taken from manifest overrides),
                frequent duplicate rows from re-uploads.

Parsers do not clean values: they keep strings such as "NA" so that the cleaning stage can count them.
"""

from __future__ import annotations

import csv
import io
import json
import re
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from pm25.etl.schema import LONG_COLUMNS, SourceEntry

Parser = Callable[[Path, SourceEntry, str | None], pd.DataFrame]
PARSERS: dict[str, Parser] = {}


def register(name: str):
    def deco(fn: Parser) -> Parser:
        PARSERS[name] = fn
        return fn

    return deco


def _finish(df: pd.DataFrame, source: SourceEntry, station_id: str) -> pd.DataFrame:
    df["source_id"] = source.source_id
    df["station_id"] = station_id
    return df[LONG_COLUMNS]


def _localise(ts: pd.Series, tz: str) -> pd.Series:
    """Naive local timestamps -> UTC. DST gaps do not exist in Asia/Kolkata but are handled anyway."""
    return ts.dt.tz_localize(tz, ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")


def _melt(wide: pd.DataFrame, ts: pd.Series, units: dict[str, str]) -> pd.DataFrame:
    wide = wide.copy()
    wide["ts_utc"] = pd.DatetimeIndex(ts).tz_convert("UTC")  # keeps tz (.values would drop it)
    long = wide.melt(id_vars="ts_utc", var_name="parameter_raw", value_name="value")
    long["unit_raw"] = long["parameter_raw"].map(units).fillna("")
    return long


def _station_for(source: SourceEntry, station_id: str | None) -> str:
    if station_id:
        return station_id
    if len(source.stations) == 1:
        return source.stations[0].station_id
    raise ValueError(
        f"{source.source_id}: file has no station_id and source has {len(source.stations)} stations"
    )


# ------------------------------------------------------------------------------------------------ CPCB
@register("cpcb_export")
def parse_cpcb(path: Path, source: SourceEntry, station_id: str | None) -> pd.DataFrame:
    if path.suffix.lower() in {".xlsx", ".xls"}:
        raw = pd.read_excel(path, header=None, dtype=str)
        rows = raw.fillna("").astype(str).values.tolist()
    else:
        with open(path, newline="", encoding="utf-8-sig") as fh:
            rows = list(csv.reader(fh))
    header_idx = next(i for i, r in enumerate(rows) if r and r[0].strip().lower() == "from date")
    header = [h.strip() for h in rows[header_idx]]
    body_start = header_idx + 1
    units: dict[str, str] = {}
    # Optional units row: first two cells empty, the rest look like units.
    if body_start < len(rows) and not rows[body_start][0].strip():
        units = {h: u.strip() for h, u in zip(header[2:], rows[body_start][2:], strict=False)}
        body_start += 1
    body = pd.DataFrame([r[: len(header)] for r in rows[body_start:] if r and r[0].strip()], columns=header)
    ts = pd.to_datetime(body["From Date"], format="%d-%m-%Y %H:%M", errors="coerce")
    wide = body.drop(columns=["From Date", "To Date"])
    out = _melt(wide, _localise(ts, source.timezone), units)
    return _finish(out, source, _station_for(source, station_id))


# ---------------------------------------------------------------------------------------------- OpenAQ
@register("openaq_json")
def parse_openaq(path: Path, source: SourceEntry, station_id: str | None) -> pd.DataFrame:
    payload = json.loads(path.read_text())
    recs = payload.get("results", [])
    df = pd.DataFrame(
        {
            "ts_utc": [r["period"]["datetimeFrom"]["utc"] for r in recs],
            "parameter_raw": [r["parameter"]["name"] for r in recs],
            "value": [r.get("value") for r in recs],
            "unit_raw": [r["parameter"].get("units", "") for r in recs],
        }
    )
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True, errors="coerce")
    return _finish(df, source, _station_for(source, station_id))


# ------------------------------------------------------------------------------------------ Open-Meteo
@register("openmeteo_json")
def parse_openmeteo(path: Path, source: SourceEntry, station_id: str | None) -> pd.DataFrame:
    payload = json.loads(path.read_text())
    hourly = dict(payload["hourly"])
    units = {k: v for k, v in payload.get("hourly_units", {}).items() if k != "time"}
    offset = pd.Timedelta(seconds=int(payload.get("utc_offset_seconds", 0)))
    ts = (pd.to_datetime(pd.Series(hourly.pop("time"))) - offset).dt.tz_localize("UTC")
    out = _melt(pd.DataFrame(hourly), ts, units)
    return _finish(out, source, _station_for(source, station_id))


# --------------------------------------------------------------------------------------- State boards
_BRACKET_UNIT = re.compile(r"^(?P<name>.*?)\s*\[(?P<unit>[^\]]*)\]\s*$")


@register("board_csv")
def parse_board(path: Path, source: SourceEntry, station_id: str | None) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";", dtype=str, keep_default_na=False)
    ts = pd.to_datetime(df.pop("Date") + " " + df.pop("Time"), format="%d/%m/%Y %H:%M", errors="coerce")
    ts = _localise(ts, source.timezone)
    local_station = df.pop("Station")
    frames = []
    for code, idx in local_station.groupby(local_station).groups.items():
        part = df.loc[idx]
        units, rename = {}, {}
        for col in part.columns:
            m = _BRACKET_UNIT.match(col)
            name = m.group("name") if m else col
            rename[col] = name
            units[name] = m.group("unit") if m else ""
        part = part.rename(columns=rename).apply(lambda s: s.str.replace(",", ".", regex=False))
        long = _melt(part, ts.loc[idx], units)
        frames.append(_finish(long, source, f"{source.source_id}:{code}"))
    return pd.concat(frames, ignore_index=True)


# -------------------------------------------------------------------------------------------- Long CSV
@register("long_csv")
def parse_long(path: Path, source: SourceEntry, station_id: str | None) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    out = pd.DataFrame(
        {
            "ts_utc": pd.to_datetime(df["datetime"], utc=True, errors="coerce", format="ISO8601"),
            "parameter_raw": df["pollutant"],
            "value": df["concentration"],
            "unit_raw": df["unit"],
            "station_id": source.source_id + ":" + df["station_code"],
        }
    )
    out["source_id"] = source.source_id
    return out[LONG_COLUMNS]


# ------------------------------------------------------------------------------------ Low-cost sensors
@register("lowcost_csv")
def parse_lowcost(path: Path, source: SourceEntry, station_id: str | None) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    ts = pd.to_datetime(pd.to_numeric(df.pop("time_stamp"), errors="coerce"), unit="s", utc=True)
    sensor = df.pop("sensor_index")
    frames = []
    for code, idx in sensor.groupby(sensor).groups.items():
        long = _melt(df.loc[idx], ts.loc[idx], source.unit_overrides)
        frames.append(_finish(long, source, f"{source.source_id}:{code}"))
    return pd.concat(frames, ignore_index=True)


def parse_file(path: Path, source: SourceEntry, station_id: str | None = None) -> pd.DataFrame:
    try:
        parser = PARSERS[source.format]
    except KeyError as exc:
        raise ValueError(
            f"No parser registered for format '{source.format}'. Known: {sorted(PARSERS)}"
        ) from exc
    df = parser(path, source, station_id)
    df["value"] = df["value"].astype("string")
    return df


def sniff_text(path: Path, n: int = 2048) -> str:
    """First bytes of a file, used by the collectors to sanity-check downloads."""
    with open(path, "rb") as fh:
        return io.TextIOWrapper(io.BytesIO(fh.read(n)), encoding="utf-8", errors="replace").read()
