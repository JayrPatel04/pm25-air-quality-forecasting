"""ETL orchestrator: raw files -> curated hourly store, one source at a time.

Memory is bounded by the largest single source rather than the whole collection, which is what lets
the same code handle a few million demo records or a few hundred million real ones. Hourly staging
parts are compacted and globally sorted at the end (hourly data is roughly 4-10x smaller than native).
"""

from __future__ import annotations

import shutil
from collections import Counter

import pandas as pd

from pm25.config import Config
from pm25.etl.clean import clean_native, qc_hourly, standardise, to_hourly
from pm25.etl.parsers import parse_file
from pm25.etl.schema import Manifest
from pm25.etl.spatial import build_station_dimension
from pm25.etl.storage import compact, write_fact_by_year, write_parquet, write_stations
from pm25.utils.io import dir_size_bytes, get_logger, human_bytes, update_metrics, write_json

log = get_logger("pm25.etl")


def run_etl(cfg: Config) -> dict:
    paths = cfg.paths
    paths.ensure()
    manifest = Manifest.load(paths.raw / "manifest.json")
    native_dir = paths.interim / "native"
    staging_dir = paths.interim / "hourly_staging"
    for d in (native_dir, staging_dir, paths.processed / "measurements"):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)

    funnel: Counter = Counter()
    per_source = []
    for src in manifest.sources:
        frames = [parse_file(paths.raw / f.path, src, f.station_id) for f in src.files]
        raw = pd.concat(frames, ignore_index=True)
        n_raw = len(raw)
        std, c_std = standardise(raw, src.unit_overrides)
        native, c_nat = clean_native(std, cfg.cleaning)
        write_parquet(compact(native), native_dir / f"{src.source_id}.parquet", cfg.storage)
        hourly, c_hr = to_hourly(native, src.freq_minutes, cfg.cleaning.hourly_min_coverage)
        hourly, c_qc = qc_hourly(hourly, cfg.cleaning)
        write_parquet(compact(hourly), staging_dir / f"{src.source_id}.parquet", cfg.storage)

        funnel.update(c_std)
        funnel.update(c_nat)
        funnel.update(c_hr)
        funnel.update(c_qc)
        funnel["raw_records"] += n_raw
        funnel["native_valid_records"] += len(native)
        funnel["hourly_records"] += len(hourly)
        per_source.append(
            {
                "source_id": src.source_id,
                "provider": src.provider,
                "format": src.format,
                "kind": src.kind,
                "stations": len(src.stations),
                "raw_files": len(src.files),
                "raw_bytes": sum((paths.raw / f.path).stat().st_size for f in src.files),
                "raw_records": n_raw,
                "valid_native_records": len(native),
                "hourly_records": len(hourly),
                "parameters": ",".join(sorted(native["parameter"].unique())),
            }
        )
        log.info(
            "%-28s %-15s raw=%9d valid=%9d hourly=%8d",
            src.source_id,
            src.format,
            n_raw,
            len(native),
            len(hourly),
        )

    # ---- station dimension (GeoPandas) -------------------------------------------------------------
    stations = pd.DataFrame([vars(m) for s in manifest.sources for m in s.stations])
    observed = set()
    for p in staging_dir.glob("*.parquet"):
        observed.update(pd.read_parquet(p, columns=["station_id"])["station_id"].astype(str).unique())
    stations = stations[stations["station_id"].isin(observed)]
    dim = build_station_dimension(stations, cfg.spatial)
    write_stations(dim, paths.processed / "stations.parquet")

    # ---- compaction: global spatial-temporal sort, year partitions --------------------------------
    hourly = pd.concat([pd.read_parquet(p) for p in sorted(staging_dir.glob("*.parquet"))], ignore_index=True)
    hourly["station_id"] = hourly["station_id"].astype(str)
    hourly = hourly.merge(dim[["station_id", "grid_cell"]], on="station_id", how="left")
    hourly = hourly.sort_values(["grid_cell", "station_id", "parameter", "ts_utc"], kind="stable")
    write_fact_by_year(compact(hourly), paths.processed / "measurements", cfg.storage)
    shutil.rmtree(staging_dir, ignore_errors=True)

    # ---- metrics -----------------------------------------------------------------------------------
    raw_bytes = dir_size_bytes(paths.raw, exclude=("manifest.json",))
    native_bytes = dir_size_bytes(native_dir)
    processed_bytes = dir_size_bytes(paths.processed)
    metrics = {
        "n_sources": len(manifest.sources),
        "n_formats": len({s.format for s in manifest.sources}),
        "n_providers": len({s.provider for s in manifest.sources}),
        "n_stations": int(len(dim)),
        "n_aq_stations": int((dim["kind"] == "aq").sum()),
        "n_grid_cells": int(dim["grid_cell"].nunique()),
        "date_start": str(hourly["ts_utc"].min()),
        "date_end": str(hourly["ts_utc"].max()),
        "raw_records": funnel["raw_records"],
        "native_valid_records": funnel["native_valid_records"],
        "hourly_records": funnel["hourly_records"],
        "raw_bytes": raw_bytes,
        "native_parquet_bytes": native_bytes,
        "processed_bytes": processed_bytes,
        "native_size_reduction_pct": round(100 * (1 - native_bytes / raw_bytes), 2),
        "dataset_size_reduction_pct": round(100 * (1 - processed_bytes / raw_bytes), 2),
        "funnel": dict(funnel),
    }
    update_metrics(paths.reports / "metrics.json", "etl", metrics)
    tables = paths.reports / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(per_source).to_csv(tables / "source_summary.csv", index=False)
    write_json(dict(funnel), tables / "cleaning_funnel.json")
    log.info(
        "ETL done: %d sources, %s raw records, %s -> %s (%.1f%% smaller)",
        metrics["n_sources"],
        f"{metrics['raw_records']:,}",
        human_bytes(raw_bytes),
        human_bytes(processed_bytes),
        metrics["dataset_size_reduction_pct"],
    )
    return metrics
