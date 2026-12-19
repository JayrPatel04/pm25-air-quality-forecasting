"""Cleaning rules count and remove exactly what they should; spatial pairing respects distance caps."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pm25.config import Cleaning, Spatial
from pm25.etl.clean import clean_native, flatline_flags, hampel_flags, qc_hourly, standardise, to_hourly
from pm25.etl.spatial import build_station_dimension

CLEAN = Cleaning(bounds={"pm25": (0.5, 1000), "rh": (1, 100), "ws": (0, 40), "temp": (-20, 55)})


def long(rows):
    return pd.DataFrame(
        rows, columns=["source_id", "station_id", "ts_utc", "parameter_raw", "value", "unit_raw"]
    )


def test_standardise_converts_units_and_counts_markers():
    t = pd.Timestamp("2024-01-01", tz="UTC")
    df = long(
        [
            ("s", "a", t, "PM2.5 [mg/m3]", "0.05", "mg/m3"),
            ("s", "a", t, "wind_speed_10m", "36", "km/h"),
            ("s", "a", t, "temperature", "212", "degF"),
            ("s", "a", t, "PM2.5", "NA", "ug/m3"),
            ("s", "a", t, "CO", "1", "mg/m3"),
        ]
    )
    out, c = standardise(df)
    v = out.set_index("parameter")["value"]
    assert v["ws"] == 10 and v["temp"] == 100
    assert np.isclose(out.loc[out["parameter"] == "pm25", "value"].dropna().iloc[0], 50)
    assert c["unknown_parameter"] == 1 and c["non_numeric"] == 1


def test_standardise_rejects_wrong_unit_family():
    df = long([("s", "a", pd.Timestamp("2024-01-01", tz="UTC"), "PM2.5", "5", "km/h")])
    out, c = standardise(df)
    assert out.empty and c["unit_mismatch"] == 1


def test_clean_native_rules():
    t = pd.date_range("2024-01-01", periods=6, freq="h", tz="UTC")
    df = pd.DataFrame(
        {
            "source_id": "s",
            "station_id": "a",
            "parameter": "pm25",
            "ts_utc": list(t) + [t[0]],
            "value": [10, -999, 5000, np.nan, 20, 30, 10],
        }
    )
    out, c = clean_native(df, CLEAN)
    assert (c["sentinel"], c["out_of_bounds"], c["missing"], c["duplicate"]) == (1, 1, 1, 1)
    assert sorted(out["value"]) == [10, 20, 30]


def test_hourly_coverage():
    t = pd.date_range("2024-01-01", periods=5, freq="15min", tz="UTC")  # 4 readings in hour 0, 1 in hour 1
    df = pd.DataFrame(
        {"source_id": "s", "station_id": "a", "parameter": "pm25", "ts_utc": t, "value": [1, 2, 3, 4, 9]}
    )
    out, c = to_hourly(df, freq_minutes=15, min_coverage=0.5)
    assert len(out) == 1 and out["value"].iloc[0] == 2.5 and out["n_obs"].iloc[0] == 4
    assert c["low_hourly_coverage"] == 1


def test_hampel_flags_spike_only():
    idx = pd.date_range("2024-01-01", periods=72, freq="h", tz="UTC")
    s = pd.Series(50 + 5 * np.sin(np.arange(72) / 4), index=idx)
    s.iloc[30] = 400
    flags = hampel_flags(s, 25, 4.0)
    assert flags.sum() == 1 and flags.iloc[30]


def test_flatline_requires_consecutive_hours():
    t = pd.date_range("2024-01-01", periods=8, freq="h", tz="UTC")
    df = pd.DataFrame(
        {"station_id": "a", "parameter": "pm25", "ts_utc": t, "value": [5, 7, 7, 7, 7, 7, 7, 9]}
    )
    assert flatline_flags(df, 6).sum() == 6
    df.loc[4, "ts_utc"] += pd.Timedelta(hours=10)  # breaks the run in time
    assert flatline_flags(df, 6).sum() == 0


def test_qc_hourly_counts():
    t = pd.date_range("2024-01-01", periods=48, freq="h", tz="UTC")
    v = 40 + np.random.default_rng(0).normal(0, 2, 48)
    v[20] = 500
    df = pd.DataFrame(
        {"source_id": "s", "station_id": "a", "parameter": "pm25", "ts_utc": t, "value": v, "n_obs": 4}
    )
    out, c = qc_hourly(df, CLEAN)
    assert c["hampel_spike"] == 1 and len(out) == 47


def test_station_dimension_grid_and_pairing():
    st = pd.DataFrame(
        [
            {"station_id": "aq1", "name": "A", "lat": 19.07, "lon": 72.88, "kind": "aq"},
            {"station_id": "aq2", "name": "B", "lat": 28.60, "lon": 77.20, "kind": "aq"},
            {"station_id": "met1", "name": "M", "lat": 19.10, "lon": 72.90, "kind": "met"},
        ]
    )
    dim = build_station_dimension(st, Spatial(met_pairing_max_km=60)).set_index("station_id")
    assert dim.loc["aq1", "met_station_id"] == "met1"
    assert 2 < dim.loc["aq1", "met_distance_km"] < 5
    assert pd.isna(dim.loc["aq2", "met_station_id"])  # ~1150 km away: beyond the cap
    assert dim.loc["aq1", "grid_cell"] == "g_19.00_72.75"
