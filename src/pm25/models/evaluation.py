"""Time-aware validation and metrics.

Random K-fold would leak: neighbouring hours are highly correlated and lag features overlap. We use
rolling-origin (expanding window) folds with an embargo gap, plus one final chronological hold-out block
that is never used for model selection.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd


def r2(y: np.ndarray, p: np.ndarray) -> float:
    ss_res = float(np.sum((y - p) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return 1 - ss_res / ss_tot


def regression_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    err = p - y
    return {
        "r2": round(r2(y, p), 4),
        "rmse": round(float(np.sqrt(np.mean(err**2))), 3),
        "mae": round(float(np.mean(np.abs(err))), 3),
        "bias": round(float(np.mean(err)), 3),
        "n": int(len(y)),
    }


def holdout_split(ts: pd.Series, fraction: float, gap_hours: int) -> tuple[np.ndarray, np.ndarray]:
    """Train = everything before (cutoff - gap), test = everything from cutoff on."""
    times = np.sort(ts.unique())
    cutoff = times[int(len(times) * (1 - fraction))]
    gap = np.timedelta64(gap_hours, "h")
    t = ts.to_numpy()
    return np.where(t < cutoff - gap)[0], np.where(t >= cutoff)[0]


def rolling_origin_splits(
    ts: pd.Series, n_splits: int, gap_hours: int, min_train_fraction: float = 0.5
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window folds over the time axis (shared by all stations)."""
    times = np.sort(ts.unique())
    t = ts.to_numpy()
    gap = np.timedelta64(gap_hours, "h")
    start = int(len(times) * min_train_fraction)
    edges = np.linspace(start, len(times), n_splits + 1).astype(int)
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        lo, hi = times[a], times[min(b, len(times) - 1)]
        train = np.where(t < lo - gap)[0]
        test = np.where((t >= lo) & ((t < hi) if b < len(times) else True))[0]
        if len(train) and len(test):
            yield train, test
