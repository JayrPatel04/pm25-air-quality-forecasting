"""End to end on a small demo dataset: every stage runs and every reported number is consistent."""

from __future__ import annotations

import json

import pandas as pd

from pm25.etl.schema import Manifest


def test_etl_metrics_are_consistent(pipeline_run):
    e, cfg = pipeline_run["etl"], pipeline_run["cfg"]
    manifest = Manifest.load(cfg.paths.raw / "manifest.json")
    assert e["n_sources"] == len(manifest.sources) == 10
    assert e["n_formats"] == 6
    f = e["funnel"]
    assert f["raw_records"] >= f["native_valid_records"] >= f["hourly_records"] > 0
    # funnel adds up: every raw record is either valid or removed by a counted rule
    removed = sum(
        f[k]
        for k in (
            "non_numeric",
            "sentinel",
            "out_of_bounds",
            "missing",
            "duplicate",
            "unknown_parameter",
            "unit_mismatch",
            "bad_timestamp",
        )
        if k in f
    )
    missing_already_counted = f["non_numeric"]  # non-numeric strings become NaN and are also in "missing"
    assert f["raw_records"] == f["native_valid_records"] + removed - missing_already_counted
    assert 0 < e["dataset_size_reduction_pct"] < 100
    assert e["processed_bytes"] < e["native_parquet_bytes"] < e["raw_bytes"]


def test_curated_store_schema(pipeline_run):
    cfg = pipeline_run["cfg"]
    m = pd.read_parquet(cfg.paths.processed / "measurements")
    assert {"station_id", "parameter", "ts_utc", "value", "n_obs"} <= set(m.columns)
    assert str(m["ts_utc"].dt.tz) == "UTC"
    assert not m.duplicated(["station_id", "parameter", "ts_utc"]).any()
    lo, hi = cfg.cleaning.bounds["pm25"]
    pm = m[m["parameter"] == "pm25"]["value"]
    assert pm.between(lo, hi).all()


def test_panel_is_regular_hourly(pipeline_run):
    panel = pipeline_run["panel"]
    for _, g in panel.groupby("station_id"):
        assert (g["ts_utc"].diff().dropna() == pd.Timedelta(hours=1)).all()


def test_lagged_model_beats_baseline(pipeline_run):
    reg = pipeline_run["reg"]
    assert reg["lagged"]["holdout"]["r2"] > reg["baseline"]["holdout"]["r2"]
    assert reg["nested_f_test"]["p_value"] < 0.01
    # the baseline leaves delayed structure in its residuals, the lagged model mostly removes it
    base = abs(pd.Series(reg["residual_ccf"]["baseline"]["ws"][3:13])).mean()
    lag = abs(pd.Series(reg["residual_ccf"]["lagged"]["ws"][3:13])).mean()
    assert lag < base


def test_forecast_and_report(pipeline_run):
    fc, cfg = pipeline_run["fc"], pipeline_run["cfg"]
    assert set(fc["overall"]) >= {"sarimax", "persistence", "seasonal_naive"}
    metrics = json.loads((cfg.paths.reports / "metrics.json").read_text())
    assert {"etl", "panel", "temporal", "regression", "forecast"} <= set(metrics)
    md = pipeline_run["results_md"].read_text()
    assert str(metrics["regression"]["lagged_r2_holdout"]) in md
    assert len(list(cfg.paths.figures.glob("*.png"))) >= 12
