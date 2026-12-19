"""Each raw format parses into the shared long layout with correct UTC timestamps and units."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from pm25.etl.parsers import parse_file
from pm25.etl.schema import LONG_COLUMNS, SourceEntry, StationMeta, normalise_param, unit_rule


def src(fmt, tz="UTC", stations=1, overrides=None):
    return SourceEntry(
        source_id="s1",
        format=fmt,
        kind="aq",
        provider="t",
        freq_minutes=60,
        timezone=tz,
        stations=[StationMeta(f"s1:ST{i + 1:02d}", "x", 19.0, 72.8) for i in range(stations)],
        unit_overrides=overrides or {},
    )


CPCB = """Central Control Room for Air Quality Management - All India
State,Maharashtra
Station,Bandra
,
From Date,To Date,PM2.5,RH,WS
,,ug/m3,%,m/s
01-01-2024 05:30,01-01-2024 05:45,41.5,NA,1.2
01-01-2024 05:45,01-01-2024 06:00,None,80,1.1
"""


def test_cpcb_export_csv(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text(CPCB)
    df = parse_file(p, src("cpcb_export", tz="Asia/Kolkata"))
    assert list(df.columns) == LONG_COLUMNS
    assert len(df) == 6
    first = df[df["parameter_raw"] == "PM2.5"].iloc[0]
    assert first["ts_utc"] == pd.Timestamp("2024-01-01 00:00", tz="UTC")  # 05:30 IST
    assert first["unit_raw"] == "ug/m3" and first["value"] == "41.5"
    assert set(df["station_id"]) == {"s1:ST01"}


def test_cpcb_export_xlsx(tmp_path):
    rows = [r.split(",") for r in CPCB.strip().splitlines()]
    width = max(len(r) for r in rows)
    pd.DataFrame([r + [""] * (width - len(r)) for r in rows]).to_excel(
        tmp_path / "a.xlsx", header=False, index=False
    )
    df = parse_file(tmp_path / "a.xlsx", src("cpcb_export", tz="Asia/Kolkata"))
    assert len(df) == 6
    assert df["ts_utc"].min() == pd.Timestamp("2024-01-01 00:00", tz="UTC")


def test_openaq_json(tmp_path):
    rec = {
        "value": 12.3,
        "parameter": {"name": "pm25", "units": "µg/m³"},
        "period": {"datetimeFrom": {"utc": "2024-03-01T10:00:00Z"}},
    }
    (tmp_path / "o.json").write_text(json.dumps({"results": [rec, rec | {"value": 15.0}]}))
    df = parse_file(tmp_path / "o.json", src("openaq_json"), "s1:ST01")
    assert len(df) == 2 and df["unit_raw"].iloc[0] == "µg/m³"
    assert df["ts_utc"].iloc[0] == pd.Timestamp("2024-03-01 10:00", tz="UTC")


def test_openmeteo_json_offset(tmp_path):
    payload = {
        "utc_offset_seconds": 19800,
        "hourly_units": {"time": "iso8601", "wind_speed_10m": "km/h"},
        "hourly": {"time": ["2024-01-01T05:30", "2024-01-01T06:30"], "wind_speed_10m": [3.6, None]},
    }
    (tmp_path / "m.json").write_text(json.dumps(payload))
    df = parse_file(tmp_path / "m.json", src("openmeteo_json"))
    assert df["ts_utc"].iloc[0] == pd.Timestamp("2024-01-01 00:00", tz="UTC")
    assert df["unit_raw"].iloc[0] == "km/h"


def test_board_csv_decimal_comma_and_units(tmp_path):
    (tmp_path / "b.csv").write_text(
        "Station;Date;Time;PM2.5 [mg/m3];RH [%]\nST01;01/01/2024;05:30;0,0452;-\nST02;01/01/2024;05:30;0,0300;70\n"
    )
    df = parse_file(tmp_path / "b.csv", src("board_csv", tz="Asia/Kolkata", stations=2))
    pm = df[(df["parameter_raw"] == "PM2.5") & (df["station_id"] == "s1:ST01")].iloc[0]
    assert pm["value"] == "0.0452" and pm["unit_raw"] == "mg/m3"
    assert set(df["station_id"]) == {"s1:ST01", "s1:ST02"}


def test_long_csv_offsets(tmp_path):
    (tmp_path / "l.csv").write_text(
        "station_code,datetime,pollutant,concentration,unit\nST01,2024-01-01T05:30:00+05:30,PM2.5,40,µg/m³\n"
    )
    df = parse_file(tmp_path / "l.csv", src("long_csv"))
    assert df["ts_utc"].iloc[0] == pd.Timestamp("2024-01-01 00:00", tz="UTC")


def test_lowcost_epoch_and_overrides(tmp_path):
    (tmp_path / "c.csv").write_text("sensor_index,time_stamp,pm2.5_atm,temperature\n9,1704067200,20.5,77\n")
    df = parse_file(tmp_path / "c.csv", src("lowcost_csv", overrides={"temperature": "degF"}))
    assert df["ts_utc"].iloc[0] == pd.Timestamp("2024-01-01 00:00", tz="UTC")
    assert df.loc[df["parameter_raw"] == "temperature", "unit_raw"].iloc[0] == "degF"
    assert set(df["station_id"]) == {"s1:9"}


def test_unknown_format_raises(tmp_path):
    (tmp_path / "x").write_text("")
    with pytest.raises(ValueError, match="No parser"):
        parse_file(tmp_path / "x", src("nope"))


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("PM2.5", "pm25"),
        ("pm2.5_atm", "pm25"),
        ("PM2.5 [mg/m3]", "pm25"),
        ("relative_humidity_2m", "rh"),
        ("RH [%]", "rh"),
        ("AT", "temp"),
        ("Temp [degC]", "temp"),
        ("wind_speed", "ws"),
        ("CO", None),
    ],
)
def test_param_aliases(raw, expected):
    assert normalise_param(raw) == expected


@pytest.mark.parametrize(
    "unit,value,expected",
    [
        ("mg/m3", 0.05, 50.0),
        ("km/h", 36, 10.0),
        ("°F", 212, 100.0),
        ("µg/m³", 7, 7.0),
        ("degree C", 30, 30.0),
    ],
)
def test_unit_rules(unit, value, expected):
    _, mult, off = unit_rule(unit)
    assert value * mult + off == pytest.approx(expected)
