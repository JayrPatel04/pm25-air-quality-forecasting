"""Command line entry point: ``pm25 <stage>``. Run ``pm25 --help`` for the list."""

from __future__ import annotations

from pathlib import Path

import typer

from pm25.config import load_config
from pm25.utils.io import get_logger, timed

app = typer.Typer(add_completion=False, help="PM2.5 air-quality pipeline", no_args_is_help=True)
log = get_logger("pm25")
CFG = typer.Option("configs/pipeline.yaml", "--config", "-c", help="pipeline config")


@app.command("generate-demo")
def generate_demo(
    config: Path = CFG, days: int = 730, seed: int = 42, scale: float = 1.0, start: str = "2023-01-01"
) -> None:
    """Write offline demo raw data (50 sources, 6 formats) into data/raw."""
    from pm25.synthetic.generator import generate

    cfg = load_config(config)
    with timed("generate-demo", log):
        generate(cfg.paths.raw, start=start, days=days, seed=seed, n_sources_scale=scale)


@app.command()
def collect(
    sources: Path = typer.Option("configs/sources.yaml", help="real source list"),
    config: Path = CFG,
    only: str = typer.Option(None, help="comma separated source ids"),
) -> None:
    """Download real data (CPCB via Selenium, OpenAQ, Open-Meteo) into data/raw."""
    from pm25.ingestion.collect import run_collection

    cfg = load_config(config)
    with timed("collect", log):
        run_collection(sources, cfg, only=only.split(",") if only else None)


@app.command()
def etl(config: Path = CFG) -> None:
    """Parse, standardise, clean, spatially organise and store."""
    from pm25.etl.pipeline import run_etl

    with timed("etl", log):
        run_etl(load_config(config))


@app.command()
def features(config: Path = CFG) -> None:
    """Build the station-hour panel (own + nearest-paired meteorology)."""
    from pm25.features.build import run_features

    with timed("features", log):
        run_features(load_config(config))


@app.command()
def analyze(config: Path = CFG) -> None:
    """Temporal analysis: periodogram, STL, ADF/KPSS, ACF/PACF, lagged cross-correlation."""
    from pm25.analysis.temporal import run_analysis

    with timed("analyze", log):
        run_analysis(load_config(config))


@app.command()
def train(config: Path = CFG) -> None:
    """Baseline vs lagged-meteorology regression with time-series validation."""
    from pm25.models.regression import run_regression

    with timed("train", log):
        run_regression(load_config(config))


@app.command()
def forecast(config: Path = CFG) -> None:
    """Daily SARIMAX backtest against persistence and seasonal-naive baselines."""
    from pm25.models.forecast import run_forecast

    with timed("forecast", log):
        run_forecast(load_config(config))


@app.command()
def report(config: Path = CFG) -> None:
    """Figures + docs/RESULTS.md from the stage outputs."""
    from pm25.reporting.report import run_report

    with timed("report", log):
        run_report(load_config(config))


@app.command("run-all")
def run_all(
    config: Path = CFG, demo: bool = typer.Option(False, help="generate demo data first"), days: int = 730
) -> None:
    """Every stage in order."""
    if demo:
        generate_demo(config=config, days=days, seed=42, scale=1.0, start="2023-01-01")
    for stage in (etl, features, analyze, train, forecast, report):
        stage(config=config)


if __name__ == "__main__":
    app()
