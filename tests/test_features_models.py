"""Lag features are true time lags, splits never leak, the estimator recovers known coefficients."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pm25.config import Features
from pm25.features.build import add_lag_features
from pm25.models.evaluation import holdout_split, r2, rolling_origin_splits
from pm25.models.regression import FixedEffectsLogOLS, nested_f_test


def test_lags_do_not_cross_stations():
    t = pd.date_range("2024-01-01", periods=5, freq="h", tz="UTC")
    df = pd.DataFrame(
        {
            "station_id": ["a"] * 5 + ["b"] * 5,
            "ts_utc": list(t) * 2,
            "rh": list(range(5)) + list(range(100, 105)),
            "ws": 2.0,
        }
    )
    out, cols = add_lag_features(df, Features(met_vars=["rh"], lags_hours=[1, 2], rolling_hours=[2]))
    b = out[out["station_id"] == "b"]
    assert np.isnan(b["rh_lag1"].iloc[0]) and b["rh_lag1"].iloc[1] == 100
    assert "calm_share24" in cols


def test_lags_are_time_lags_on_regular_grid():
    # the panel reindexes to a full hourly grid, so a missing hour becomes a NaN row, not a skipped row
    t = pd.date_range("2024-01-01", periods=4, freq="h", tz="UTC")
    df = pd.DataFrame({"station_id": "a", "ts_utc": t, "rh": [10, np.nan, 30, 40], "ws": 2.0})
    out, _ = add_lag_features(df, Features(met_vars=["rh"], lags_hours=[2], rolling_hours=[2]))
    assert out["rh_lag2"].iloc[2] == 10 and out["rh_lag2"].iloc[3] != out["rh"].iloc[2]


def test_holdout_split_is_chronological_with_gap():
    ts = pd.Series(pd.date_range("2024-01-01", periods=1000, freq="h", tz="UTC"))
    tr, te = holdout_split(ts, 0.2, 24)
    assert ts.iloc[tr].max() < ts.iloc[te].min() - pd.Timedelta(hours=23)
    assert len(te) == 200


def test_rolling_origin_folds_never_train_on_future():
    ts = pd.Series(pd.date_range("2024-01-01", periods=2000, freq="h", tz="UTC"))
    folds = list(rolling_origin_splits(ts, 4, 24))
    assert len(folds) == 4
    for tr, te in folds:
        assert ts.iloc[tr].max() + pd.Timedelta(hours=24) <= ts.iloc[te].min()


def test_fixed_effects_recovers_coefficients_and_f_test():
    rng = np.random.default_rng(0)
    n, groups = 6000, np.repeat(["a", "b", "c"], 2000)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    alpha = pd.Series(groups).map({"a": 2.0, "b": 3.0, "c": 4.0}).to_numpy()
    z = alpha + 0.5 * x1 - 0.3 * x2 + rng.normal(0, 0.1, n)
    y = np.expm1(z)
    X = pd.DataFrame({"x1": x1, "x2": x2})
    g = pd.Series(groups)
    full = FixedEffectsLogOLS().fit(X, y, g)
    assert full.res.params["x1"] == pytest.approx(0.5, abs=0.01)
    assert full.res.params["x2"] == pytest.approx(-0.3, abs=0.01)
    assert full.alpha["c"] - full.alpha["a"] == pytest.approx(2.0, abs=0.02)
    assert r2(y, full.predict(X, g)) > 0.95
    restricted = FixedEffectsLogOLS().fit(X[["x1"]], y, g)
    assert nested_f_test(restricted, full)["p_value"] < 1e-10
