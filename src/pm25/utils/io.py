"""Small shared helpers: logging, timing, directory sizes, JSON."""

from __future__ import annotations

import json
import logging
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np


def get_logger(name: str = "pm25") -> logging.Logger:
    root = logging.getLogger("pm25")
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%H:%M:%S")
        )
        root.addHandler(handler)
        root.setLevel(logging.INFO)
        root.propagate = False
    return logging.getLogger(name)


@contextmanager
def timed(label: str, logger: logging.Logger | None = None):
    log = logger or get_logger()
    t0 = time.perf_counter()
    yield
    log.info("%s finished in %.1fs", label, time.perf_counter() - t0)


def dir_size_bytes(path: Path, exclude: tuple[str, ...] = ()) -> int:
    """Total size of all files under ``path`` (recursively), skipping names in ``exclude``."""
    path = Path(path)
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file() and p.name not in exclude)


def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


class _NumpyEncoder(json.JSONEncoder):
    def default(self, o: Any):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, cls=_NumpyEncoder))


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text())


def update_metrics(path: Path, section: str, values: dict) -> None:
    """Merge one stage's numbers into reports/metrics.json so every stage reports independently."""
    metrics = read_json(path) if path.exists() else {}
    metrics[section] = values
    write_json(metrics, path)
