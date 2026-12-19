"""Standardisation and quality control.

Every rule returns how many records it touched, so the run report can show a full cleaning funnel
(raw records -> valid native records -> hourly means -> QC-passed hourly means).
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from pm25.config import Cleaning
from pm25.etl.schema import CANONICAL_UNITS, normalise_param, normalise_unit, unit_rule


# ------------------------------------------------------------------------------------- standardisation
def standardise(
    df: pd.DataFrame, unit_overrides: dict[str, str] | None = None
) -> tuple[pd.DataFrame, Counter]:
    """Map raw parameter names to canonical ones, convert units, coerce values to float."""
    counts: Counter = Counter()
    df = df.copy()
    raw_names = df["parameter_raw"].astype(str)
    lookup = {name: normalise_param(name) for name in raw_names.unique()}
    df["parameter"] = raw_names.map(lookup)
    unknown = df["parameter"].isna()
    counts["unknown_parameter"] = int(unknown.sum())
    df = df[~unknown]

    df["value_num"] = pd.to_numeric(df["value"], errors="coerce")
    counts["non_numeric"] = int((df["value_num"].isna() & df["value"].notna()).sum())

    overrides = {normalise_param(k) or k: v for k, v in (unit_overrides or {}).items()}
    out = np.full(len(df), np.nan, dtype="float64")
    keep = np.zeros(len(df), dtype=bool)
    for (param, unit), idx in df.groupby(
        ["parameter", "unit_raw"], dropna=False, observed=True
    ).indices.items():
        unit = unit if normalise_unit(unit) else overrides.get(param, "")
        target = CANONICAL_UNITS[param]
        rule = unit_rule(unit) if normalise_unit(unit) else (target, 1.0, 0.0)
        if not normalise_unit(unit):
            counts["unit_assumed_canonical"] += len(idx)
        if rule is None or rule[0] != target:
            counts["unit_mismatch"] += len(idx)
            continue
        _, mult, off = rule
        out[idx] = df["value_num"].to_numpy()[idx] * mult + off
        keep[idx] = True
    df["value"] = out
    df = df[keep].drop(columns=["value_num", "parameter_raw", "unit_raw"])
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)
    bad_ts = df["ts_utc"].isna()
    counts["bad_timestamp"] = int(bad_ts.sum())
    return df[~bad_ts], counts


# ------------------------------------------------------------------------------------- native cleaning
def clean_native(df: pd.DataFrame, cfg: Cleaning) -> tuple[pd.DataFrame, Counter]:
    """Sentinels, physical bounds, missing values and exact duplicates at native resolution."""
    counts: Counter = Counter()
    v = df["value"]
    sentinel = v.isin(cfg.sentinels)
    counts["sentinel"] = int(sentinel.sum())
    df = df.assign(value=v.mask(sentinel))

    lo = df["parameter"].map({k: b[0] for k, b in cfg.bounds.items()})
    hi = df["parameter"].map({k: b[1] for k, b in cfg.bounds.items()})
    out_of_bounds = df["value"].notna() & lo.notna() & ((df["value"] < lo) | (df["value"] > hi))
    counts["out_of_bounds"] = int(out_of_bounds.sum())
    df = df.assign(value=df["value"].mask(out_of_bounds))

    missing = df["value"].isna()
    counts["missing"] = int(missing.sum()) - counts["sentinel"] - counts["out_of_bounds"]
    df = df[~missing]

    dup = df.duplicated(subset=["station_id", "parameter", "ts_utc"], keep="first")
    counts["duplicate"] = int(dup.sum())
    return df[~dup], counts


# --------------------------------------------------------------------------------- hourly aggregation
def to_hourly(df: pd.DataFrame, freq_minutes: int, min_coverage: float) -> tuple[pd.DataFrame, Counter]:
    """Average native readings into hourly means (period start), dropping poorly covered hours."""
    counts: Counter = Counter()
    expected = max(1, round(60 / freq_minutes))
    hourly = (
        df.assign(ts_utc=df["ts_utc"].dt.floor("h"))
        .groupby(["source_id", "station_id", "parameter", "ts_utc"], observed=True)["value"]
        .agg(value="mean", n_obs="count")
        .reset_index()
    )
    low = hourly["n_obs"] / expected < min_coverage
    counts["low_hourly_coverage"] = int(low.sum())
    return hourly[~low].reset_index(drop=True), counts


# --------------------------------------------------------------------------------------- hourly QC
def hampel_flags(s: pd.Series, window_hours: int, n_sigmas: float) -> pd.Series:
    """Hampel identifier on a time-indexed series (gaps allowed). True = outlier."""
    w = f"{window_hours}h"
    med = s.rolling(w, center=True, min_periods=5).median()
    mad = (s - med).abs().rolling(w, center=True, min_periods=5).median() * 1.4826
    floor = 0.05 * med.abs() + 1.0  # avoids flagging everything when the window is almost constant
    return ((s - med).abs() > n_sigmas * np.maximum(mad, floor)).fillna(False)


def flatline_flags(df: pd.DataFrame, min_hours: int) -> pd.Series:
    """True for readings inside runs of >= min_hours identical consecutive hourly values."""
    d = df.sort_values(["station_id", "parameter", "ts_utc"])
    same = (
        (d["value"] == d["value"].shift())
        & (d["station_id"] == d["station_id"].shift())
        & (d["parameter"] == d["parameter"].shift())
        & (d["ts_utc"] - d["ts_utc"].shift() == pd.Timedelta(hours=1))
    )
    run_id = (~same).cumsum()
    run_len = run_id.map(run_id.value_counts())
    return (run_len >= min_hours).reindex(df.index)


def qc_hourly(hourly: pd.DataFrame, cfg: Cleaning) -> tuple[pd.DataFrame, Counter]:
    counts: Counter = Counter()
    flag = pd.Series(False, index=hourly.index)

    fl = flatline_flags(hourly, cfg.flatline_hours) & hourly["parameter"].isin(cfg.flatline_parameters)
    counts["flatline"] = int(fl.sum())
    flag |= fl

    sel = hourly["parameter"].isin(cfg.hampel.parameters) & ~flag
    spikes = pd.Series(False, index=hourly.index)
    for _, grp in hourly[sel].groupby(["station_id", "parameter"], observed=True):
        s = grp.set_index("ts_utc")["value"].sort_index()
        f = hampel_flags(s, cfg.hampel.window_hours, cfg.hampel.n_sigmas)
        spikes.loc[grp.sort_values("ts_utc").index] = f.to_numpy()
    counts["hampel_spike"] = int(spikes.sum())
    flag |= spikes
    return hourly[~flag].reset_index(drop=True), counts
