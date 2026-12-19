"""Spatial organisation with GeoPandas.

* builds the station dimension as a GeoDataFrame (EPSG:4326 storage, metric CRS for distances)
* assigns every station to a regular analysis grid cell (spatial join against generated polygons)
* optionally tags districts from a boundary file
* pairs every air-quality station with its nearest meteorology source (``sjoin_nearest``) so that
  stations without their own RH / wind sensors still get meteorology, with the distance recorded
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

from pm25.config import Spatial


def stations_gdf(stations: pd.DataFrame) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        stations.copy(), geometry=gpd.points_from_xy(stations["lon"], stations["lat"]), crs="EPSG:4326"
    )


def make_grid(bounds: tuple[float, float, float, float], size_deg: float) -> gpd.GeoDataFrame:
    minx, miny, maxx, maxy = bounds
    x0, y0 = np.floor(minx / size_deg) * size_deg, np.floor(miny / size_deg) * size_deg
    xs = np.arange(x0, maxx + size_deg, size_deg)
    ys = np.arange(y0, maxy + size_deg, size_deg)
    cells, ids = [], []
    for x in xs:
        for y in ys:
            cells.append(box(x, y, x + size_deg, y + size_deg))
            ids.append(f"g_{y:.2f}_{x:.2f}")
    return gpd.GeoDataFrame({"grid_cell": ids}, geometry=cells, crs="EPSG:4326")


def assign_grid(gdf: gpd.GeoDataFrame, size_deg: float) -> gpd.GeoDataFrame:
    grid = make_grid(tuple(gdf.total_bounds), size_deg)
    joined = gpd.sjoin(gdf, grid, how="left", predicate="within").drop(columns="index_right")
    return joined[~joined.index.duplicated(keep="first")]


def assign_districts(gdf: gpd.GeoDataFrame, boundaries: Path | None) -> gpd.GeoDataFrame:
    if not boundaries or not Path(boundaries).exists():
        gdf["district"] = pd.NA
        return gdf
    districts = gpd.read_file(boundaries).to_crs("EPSG:4326")
    name_col = next((c for c in districts.columns if c.lower() in {"district", "dist_name", "name"}), None)
    districts = districts[[name_col, "geometry"]].rename(columns={name_col: "district"})
    joined = gpd.sjoin(gdf, districts, how="left", predicate="within").drop(columns="index_right")
    return joined[~joined.index.duplicated(keep="first")]


def pair_meteorology(gdf: gpd.GeoDataFrame, cfg: Spatial) -> pd.DataFrame:
    """Nearest met-only station for every AQ station, within ``met_pairing_max_km``."""
    proj = gdf.to_crs(cfg.projected_crs)
    aq = proj[proj["kind"] == "aq"][["station_id", "geometry"]]
    met = proj[proj["kind"] == "met"][["station_id", "geometry"]].rename(
        columns={"station_id": "met_station_id"}
    )
    if aq.empty or met.empty:
        return pd.DataFrame(columns=["station_id", "met_station_id", "met_distance_km"])
    pairs = gpd.sjoin_nearest(
        aq, met, how="left", max_distance=cfg.met_pairing_max_km * 1000, distance_col="d"
    )
    pairs = pairs[~pairs.index.duplicated(keep="first")]
    pairs["met_distance_km"] = pairs["d"] / 1000
    return pd.DataFrame(pairs[["station_id", "met_station_id", "met_distance_km"]])


def build_station_dimension(stations: pd.DataFrame, cfg: Spatial) -> gpd.GeoDataFrame:
    gdf = stations_gdf(stations.drop_duplicates("station_id"))
    gdf = assign_grid(gdf, cfg.grid_size_deg)
    gdf = assign_districts(gdf, cfg.boundaries)
    pairs = pair_meteorology(gdf, cfg)
    gdf = gdf.merge(pairs, on="station_id", how="left")
    return gdf.sort_values(["grid_cell", "station_id"]).reset_index(drop=True)
