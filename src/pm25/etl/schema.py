"""Canonical schema, parameter aliases, unit conversions and the raw-data manifest.

Every source, whatever its format, is parsed into the same *long* layout::

    source_id | station_id | ts_utc | parameter_raw | value | unit_raw

and then standardised to canonical parameter names and units. Keeping the mapping tables here (and not
inside parsers) means adding a 51st source is a manifest entry, not a code change.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from pm25.utils.io import read_json, write_json

LONG_COLUMNS = ["source_id", "station_id", "ts_utc", "parameter_raw", "value", "unit_raw"]

CANONICAL_UNITS = {
    "pm25": "ug/m3",
    "pm10": "ug/m3",
    "no2": "ug/m3",
    "rh": "%",
    "ws": "m/s",
    "wd": "deg",
    "temp": "degC",
}

# Raw names are normalised (lower case, spaces/underscores/brackets removed) before lookup.
_PARAM_ALIASES = {
    "pm25": "pm25",
    "pm2.5": "pm25",
    "pm2_5": "pm25",
    "pm2.5atm": "pm25",
    "pm25atm": "pm25",
    "pm2.5cf1": "pm25",
    "particulatematter2.5": "pm25",
    "pm10": "pm10",
    "pm10atm": "pm10",
    "no2": "no2",
    "nitrogendioxide": "no2",
    "rh": "rh",
    "humidity": "rh",
    "relativehumidity": "rh",
    "relativehumidity2m": "rh",
    "ws": "ws",
    "windspeed": "ws",
    "windspeed10m": "ws",
    "wspd": "ws",
    "wd": "wd",
    "winddirection": "wd",
    "winddirection10m": "wd",
    "at": "temp",
    "temp": "temp",
    "temperature": "temp",
    "temperature2m": "temp",
    "airtemperature": "temp",
}

# unit alias -> (canonical unit, multiplier, offset)   canonical = raw * multiplier + offset
_UNIT_RULES: dict[str, tuple[str, float, float]] = {
    "ug/m3": ("ug/m3", 1.0, 0.0),
    "mg/m3": ("ug/m3", 1000.0, 0.0),
    "%": ("%", 1.0, 0.0),
    "percent": ("%", 1.0, 0.0),
    "m/s": ("m/s", 1.0, 0.0),
    "km/h": ("m/s", 1 / 3.6, 0.0),
    "kmh": ("m/s", 1 / 3.6, 0.0),
    "mph": ("m/s", 0.44704, 0.0),
    "kn": ("m/s", 0.514444, 0.0),
    "degc": ("degC", 1.0, 0.0),
    "c": ("degC", 1.0, 0.0),
    "degreec": ("degC", 1.0, 0.0),
    "degf": ("degC", 5 / 9, -32 * 5 / 9),
    "f": ("degC", 5 / 9, -32 * 5 / 9),
    "deg": ("deg", 1.0, 0.0),
    "degree": ("deg", 1.0, 0.0),
}


def normalise_param(name: str) -> str | None:
    key = re.sub(r"[\s_\[\]()]", "", str(name).strip().lower())
    key = re.sub(r"(ug/m3|mg/m3|µg/m³|%|m/s|km/h|degc|degf|deg)$", "", key)
    return _PARAM_ALIASES.get(key)


def normalise_unit(unit: str | None) -> str:
    if unit is None:
        return ""
    u = str(unit).strip().lower()
    u = u.replace("µ", "u").replace("μ", "u").replace("³", "3").replace("°", "deg").replace(" ", "")
    u = u.replace("degreec", "degc").replace("degreesc", "degc")
    return u


def unit_rule(unit: str | None) -> tuple[str, float, float] | None:
    return _UNIT_RULES.get(normalise_unit(unit))


# --------------------------------------------------------------------------------------------- manifest
@dataclass
class StationMeta:
    station_id: str  # globally unique: "<source_id>:<local id>"
    name: str
    lat: float
    lon: float
    kind: str = "aq"  # "aq" (pollutants, maybe met too) or "met" (meteorology only)


@dataclass
class RawFile:
    path: str  # relative to data/raw
    station_id: str | None = None


@dataclass
class SourceEntry:
    source_id: str
    format: str  # parser key, see pm25.etl.parsers.PARSERS
    kind: str  # aq | met
    provider: str
    freq_minutes: int  # native sampling interval, used for hourly coverage
    timezone: str = "UTC"  # timezone of naive timestamps in the files
    files: list[RawFile] = field(default_factory=list)
    stations: list[StationMeta] = field(default_factory=list)
    unit_overrides: dict[str, str] = field(default_factory=dict)  # for files that do not state units


@dataclass
class Manifest:
    sources: list[SourceEntry] = field(default_factory=list)
    created_by: str = "pm25"

    def save(self, path: Path) -> None:
        write_json(asdict(self), path)

    @classmethod
    def load(cls, path: Path) -> Manifest:
        data = read_json(path)
        sources = []
        for s in data["sources"]:
            s = dict(s)
            s["files"] = [RawFile(**f) for f in s.get("files", [])]
            s["stations"] = [StationMeta(**m) for m in s.get("stations", [])]
            sources.append(SourceEntry(**s))
        return cls(sources=sources, created_by=data.get("created_by", "pm25"))

    def upsert(self, entry: SourceEntry) -> None:
        self.sources = [s for s in self.sources if s.source_id != entry.source_id] + [entry]
