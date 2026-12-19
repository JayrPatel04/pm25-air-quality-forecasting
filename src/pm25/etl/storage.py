"""Columnar storage. Most of the size reduction comes from here, and each step is deliberate:

* Parquet instead of CSV/JSON text: values stored as binary, not formatted strings
* compact dtypes: float32 values (sensor precision is ~0.1 ug/m3), millisecond UTC timestamps, uint8 counts
* dictionary encoding for station / parameter ids (a few hundred distinct strings repeated millions of times)
* sorting by grid cell -> station -> parameter -> time, so neighbouring rows are similar and
  run-length / delta encoding plus zstd compress them well
* station attributes (name, coordinates, grid, district) live once in a dimension table, not per row
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pm25.config import Storage

FACT_COLUMNS = ["station_id", "parameter", "ts_utc", "value", "n_obs"]


def compact(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ("source_id", "station_id", "parameter", "grid_cell"):
        if col in out:
            out[col] = out[col].astype("category")
    out["ts_utc"] = out["ts_utc"].astype("datetime64[ms, UTC]")
    out["value"] = out["value"].astype("float32")
    if "n_obs" in out:
        out["n_obs"] = out["n_obs"].clip(upper=255).astype("uint8")
    return out


def write_parquet(df: pd.DataFrame, path: Path, cfg: Storage) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(
        table,
        path,
        compression=cfg.compression,
        compression_level=cfg.compression_level,
        use_dictionary=True,
        row_group_size=cfg.row_group_size,
    )


def write_fact_by_year(df: pd.DataFrame, root: Path, cfg: Storage) -> list[Path]:
    """Hive-style ``year=YYYY`` partitions; readers can prune whole years."""
    written = []
    years = df["ts_utc"].dt.year
    for year, part in df.groupby(years, observed=True):
        path = root / f"year={year}" / "part-0.parquet"
        write_parquet(part[FACT_COLUMNS], path, cfg)
        written.append(path)
    return written


def write_stations(gdf: gpd.GeoDataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_parquet(path, compression="zstd")


def read_measurements(processed: Path, parameters: list[str] | None = None) -> pd.DataFrame:
    filters = [("parameter", "in", parameters)] if parameters else None
    df = pq.read_table(processed / "measurements", filters=filters).to_pandas()
    for col in ("station_id", "parameter"):
        df[col] = df[col].astype(str)
    return df.drop(columns=[c for c in ("year",) if c in df])


def read_stations(processed: Path) -> gpd.GeoDataFrame:
    return gpd.read_parquet(processed / "stations.parquet")
