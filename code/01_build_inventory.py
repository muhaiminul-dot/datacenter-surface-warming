"""Step 1. Build data center sites, warehouse control candidates, study regions and ring mask.

Inputs (data/raw):
  osm_datacenters.gpkg   OSM features tagged telecom=data_center / building=data_center
                         (the same OSM source the PNNL IM3 Atlas is derived from)
  osm_warehouses.gpkg    OSM buildings tagged building=warehouse or building=industrial
  regions.gpkg           30 km boxes around data center clusters (written here if missing)
Outputs (data/processed):
  dc_sites.gpkg          data center building clusters >= 1 ha (EPSG:5070)
  control_candidates.gpkg warehouse/industrial building clusters >= 1 ha, same regions
  built_mask.gpkg        all data center + warehouse/industrial footprints (excluded from rings)

Both groups are defined the same way: building footprints merged when closer than 150 m,
kept if the merged footprint is at least 1 ha, inside the conterminous U.S.
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
from shapely.geometry import box

from common import get_logger, load_config, p, require

log = get_logger("inventory")
GAP = 150.0
MIN_AREA = 10_000.0


def merge_clusters(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    u = gdf.geometry.buffer(GAP / 2).union_all()
    m = gpd.GeoDataFrame(geometry=[u], crs=gdf.crs).explode(index_parts=False)
    m["geometry"] = m.geometry.buffer(-GAP / 2)
    m = m[~m.is_empty & m.is_valid].reset_index(drop=True)
    m["area_m2"] = m.geometry.area
    return m


def in_conus(gdf):
    ll = gdf.geometry.centroid.to_crs(4326)
    return gdf[(ll.x > -125) & (ll.x < -66.5) & (ll.y > 24.3) & (ll.y < 49.5)]


def main():
    cfg = load_config()
    raw, proc = p(cfg, "raw"), p(cfg, "processed")
    proc.mkdir(parents=True, exist_ok=True)

    dc = gpd.read_file(require(raw / "osm_datacenters.gpkg", "OSM data center extract")).to_crs(5070)
    dcb = dc[(dc.gtype == "polygon") & dc.building.notna() & (dc.building != "no")]
    sites = in_conus(merge_clusters(dcb))
    sites = sites[sites.area_m2 >= MIN_AREA].reset_index(drop=True)
    sites["site_id"] = [f"DC{i:04d}" for i in range(len(sites))]
    sites["group"] = "data_center"

    reg_path = raw / "regions.gpkg"
    if reg_path.exists():
        regions = gpd.read_file(reg_path).to_crs(5070)
    else:
        u = sites.geometry.centroid.buffer(30_000).union_all()
        regions = gpd.GeoDataFrame(geometry=[box(*g.bounds) for g in gpd.GeoSeries([u]).explode()], crs=5070)
        regions["region_id"] = [f"R{i:03d}" for i in range(len(regions))]
        regions.to_file(reg_path)
    sites = gpd.sjoin(sites, regions[["region_id", "geometry"]], predicate="within", how="left").drop(columns="index_right")

    wh = gpd.read_file(require(raw / "osm_warehouses.gpkg", "OSM warehouse extract")).to_crs(5070)
    wh = wh[wh.gtype == "polygon"]
    cand = in_conus(merge_clusters(wh))
    cand = cand[cand.area_m2 >= MIN_AREA]
    # drop clusters that touch a data center (within 300 m) and keep those within 30 km of one
    near_dc = sites.geometry.buffer(300).union_all()
    cand = cand[~cand.intersects(near_dc)]
    cand = cand[cand.intersects(sites.geometry.centroid.buffer(30_000).union_all())]
    cand = gpd.sjoin(cand, regions[["region_id", "geometry"]], predicate="within", how="inner").drop(columns="index_right")
    cand = cand.reset_index(drop=True)
    cand["site_id"] = [f"WH{i:05d}" for i in range(len(cand))]
    cand["group"] = "warehouse"

    built = gpd.GeoDataFrame(geometry=list(dcb.geometry) + list(wh.geometry), crs=5070)
    cols = ["site_id", "group", "region_id", "area_m2", "geometry"]
    sites[cols].to_file(proc / "dc_sites.gpkg", driver="GPKG")
    cand[cols].to_file(proc / "control_candidates.gpkg", driver="GPKG")
    built.to_file(proc / "built_mask.gpkg", driver="GPKG")
    log.info("data center sites: %d (%.1f km2); control candidates: %d; regions: %d",
             len(sites), sites.area_m2.sum() / 1e6, len(cand), regions.region_id.nunique())


if __name__ == "__main__":
    main()
