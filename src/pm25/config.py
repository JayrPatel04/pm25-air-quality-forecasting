"""Typed configuration loaded from YAML.

Validation happens once at load time, so a typo in configs/pipeline.yaml fails fast instead of
surfacing as a KeyError deep inside a stage.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class Paths(BaseModel):
    raw: Path = Path("data/raw")
    interim: Path = Path("data/interim")
    processed: Path = Path("data/processed")
    features: Path = Path("data/features")
    reports: Path = Path("reports")

    def resolve(self, root: Path) -> Paths:
        return Paths(**{k: (root / v if not Path(v).is_absolute() else Path(v)) for k, v in self})

    @property
    def figures(self) -> Path:
        return self.reports / "figures"

    def ensure(self) -> None:
        for p in (self.raw, self.interim, self.processed, self.features, self.reports, self.figures):
            p.mkdir(parents=True, exist_ok=True)


class Spatial(BaseModel):
    projected_crs: str = "EPSG:7755"
    grid_size_deg: float = 0.25
    met_pairing_max_km: float = 60.0
    boundaries: Path | None = None


class Hampel(BaseModel):
    parameters: list[str] = ["pm25", "pm10"]
    window_hours: int = 25
    n_sigmas: float = 4.0


class Cleaning(BaseModel):
    sentinels: list[float] = [-999, -9999, 999, 9999, 99999, -1]
    bounds: dict[str, tuple[float, float]] = Field(default_factory=dict)
    hourly_min_coverage: float = 0.5
    hampel: Hampel = Hampel()
    flatline_hours: int = 6
    flatline_parameters: list[str] = ["pm25", "pm10", "no2", "temp"]


class Storage(BaseModel):
    compression: str = "zstd"
    compression_level: int = 9
    row_group_size: int = 1_000_000


class Features(BaseModel):
    met_vars: list[str] = ["rh", "ws"]
    lags_hours: list[int] = [1, 2, 3, 6, 9, 12, 18, 24]
    rolling_hours: list[int] = [6, 12, 24]
    calm_threshold_ms: float = 1.0


class ModelCfg(BaseModel):
    target_transform: str = "log1p"
    n_splits: int = 5
    gap_hours: int = 24
    holdout_fraction: float = 0.2
    hgb_reference: bool = True
    max_train_rows: int | None = 2_000_000


class Analysis(BaseModel):
    max_lag_hours: int = 48
    stations: int = 6


class Forecast(BaseModel):
    horizon_days: int = 7
    n_origins: int = 8
    stations: int = 3
    order: tuple[int, int, int] = (1, 0, 1)
    seasonal_order: tuple[int, int, int, int] = (1, 0, 0, 7)


class Config(BaseModel):
    paths: Paths = Paths()
    spatial: Spatial = Spatial()
    cleaning: Cleaning = Cleaning()
    storage: Storage = Storage()
    features: Features = Features()
    model: ModelCfg = ModelCfg()
    analysis: Analysis = Analysis()
    forecast: Forecast = Forecast()


def load_config(path: str | Path = "configs/pipeline.yaml", root: str | Path | None = None) -> Config:
    """Load and validate the pipeline config. Relative paths resolve against ``root`` (default: cwd)."""
    path = Path(path)
    data = yaml.safe_load(path.read_text()) if path.exists() else {}
    cfg = Config(**(data or {}))
    cfg.paths = cfg.paths.resolve(Path(root) if root else Path.cwd())
    return cfg
