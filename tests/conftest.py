from __future__ import annotations

from pathlib import Path

import pytest

from pm25.config import Config, Paths

ROOT = Path(__file__).resolve().parents[1]


def tiny_config(tmp: Path) -> Config:
    cfg = Config()
    cfg.paths = Paths(
        raw=tmp / "raw",
        interim=tmp / "interim",
        processed=tmp / "processed",
        features=tmp / "features",
        reports=tmp / "reports",
    )
    import yaml

    full = yaml.safe_load((ROOT / "configs/pipeline.yaml").read_text())
    cfg.cleaning = Config(**full).cleaning
    cfg.model.n_splits = 3
    cfg.model.hgb_reference = False
    cfg.analysis.stations = 3
    cfg.forecast.n_origins = 3
    cfg.forecast.stations = 2
    return cfg


@pytest.fixture(scope="session")
def pipeline_run(tmp_path_factory):
    """Whole pipeline once on a small demo dataset (10 sources, 120 days); shared by e2e tests."""
    from pm25.analysis.temporal import run_analysis
    from pm25.etl.pipeline import run_etl
    from pm25.features.build import run_features
    from pm25.models.forecast import run_forecast
    from pm25.models.regression import run_regression
    from pm25.reporting.report import run_report
    from pm25.synthetic.generator import generate

    tmp = tmp_path_factory.mktemp("run")
    cfg = tiny_config(tmp)
    cfg.paths.ensure()
    generate(cfg.paths.raw, start="2024-01-01", days=120, seed=7, n_sources_scale=0.2)
    out = {"cfg": cfg, "tmp": tmp, "etl": run_etl(cfg)}
    out["panel"] = run_features(cfg)
    out["temporal"] = run_analysis(cfg)
    out["reg"] = run_regression(cfg)
    out["fc"] = run_forecast(cfg)
    out["results_md"] = run_report(cfg, docs_dir=tmp / "docs")
    return out
