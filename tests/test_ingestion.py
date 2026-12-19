"""Collectors without the network: pure helpers plus fake HTTP sessions, then a parse round-trip."""

from __future__ import annotations

import threading
import time
from datetime import date

import pytest

from pm25.etl.parsers import parse_file
from pm25.ingestion.cpcb_selenium import date_windows, wait_for_download
from pm25.ingestion.openaq import collect_openaq
from pm25.ingestion.openmeteo import collect_openmeteo, year_chunks


def test_date_windows_cover_range_without_overlap():
    w = date_windows(date(2024, 1, 1), date(2024, 12, 31), 90)
    assert w[0][0] == date(2024, 1, 1) and w[-1][1] == date(2024, 12, 31)
    assert all((b - a).days < 90 for a, b in w)
    assert all((w[i + 1][0] - w[i][1]).days == 1 for i in range(len(w) - 1))


def test_year_chunks():
    assert year_chunks(date(2023, 6, 1), date(2024, 2, 1)) == [
        (date(2023, 6, 1), date(2023, 12, 31)),
        (date(2024, 1, 1), date(2024, 2, 1)),
    ]


def test_wait_for_download_ignores_partial_files(tmp_path):
    before = set()

    def writer():
        (tmp_path / "data.xlsx.crdownload").write_text("partial")
        time.sleep(0.3)
        (tmp_path / "data.xlsx.crdownload").rename(tmp_path / "data.xlsx")

    threading.Thread(target=writer).start()
    assert wait_for_download(tmp_path, before, timeout_s=5, poll_s=0.05).name == "data.xlsx"


def test_wait_for_download_times_out(tmp_path):
    with pytest.raises(TimeoutError):
        wait_for_download(tmp_path, set(), timeout_s=0.2, poll_s=0.05)


class FakeOpenAQ:
    def __init__(self):
        self.calls = []

    def get_json(self, url, params=None):
        self.calls.append((url, params))
        if url.endswith("/locations"):
            return {
                "results": [
                    {
                        "id": 77,
                        "name": "Bandra",
                        "coordinates": {"latitude": 19.06, "longitude": 72.84},
                        "sensors": [
                            {"id": 5, "parameter": {"name": "pm25"}},
                            {"id": 6, "parameter": {"name": "o3"}},
                        ],
                    }
                ]
            }
        page = params["page"]
        n = params["limit"] if page == 1 else 3  # first page full -> a second page is requested
        rec = {
            "value": 30.0,
            "parameter": {"name": "pm25", "units": "µg/m³"},
            "period": {"datetimeFrom": {"utc": "2024-01-01T00:00:00Z"}},
        }
        return {"results": [rec] * n}


def test_openaq_paginates_and_filters_parameters(tmp_path):
    fake = FakeOpenAQ()
    entry = collect_openaq(
        "oaq",
        {"bbox": [72, 18, 73, 19], "parameters": ["pm25"]},
        date(2024, 1, 1),
        date(2024, 1, 31),
        tmp_path,
        session=fake,
    )
    sensor_calls = [c for c in fake.calls if "/sensors/" in c[0]]
    assert all("/sensors/5/" in c[0] for c in sensor_calls) and len(sensor_calls) == 2
    assert len(entry.files) == 2 and entry.stations[0].station_id == "oaq:77"
    df = parse_file(tmp_path / entry.files[0].path, entry, entry.files[0].station_id)
    assert len(df) == 1000 and set(df["station_id"]) == {"oaq:77"}


class FakeMeteo:
    def get_json(self, url, params=None):
        assert "archive" in url
        return {
            "utc_offset_seconds": 19800,
            "hourly_units": {"time": "iso8601", "relative_humidity_2m": "%"},
            "hourly": {"time": [f"{params['start_date']}T05:30"], "relative_humidity_2m": [70]},
        }


def test_openmeteo_one_file_per_point_per_year(tmp_path):
    entry = collect_openmeteo(
        "om",
        {"points": [[19.0, 72.8], [28.6, 77.2]]},
        date(2023, 6, 1),
        date(2024, 3, 1),
        tmp_path,
        session=FakeMeteo(),
    )
    assert len(entry.files) == 4 and entry.kind == "met"
    df = parse_file(tmp_path / entry.files[0].path, entry, entry.files[0].station_id)
    assert str(df["ts_utc"].iloc[0]) == "2023-06-01 00:00:00+00:00"
