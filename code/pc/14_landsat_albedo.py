"""Step 14. Post-construction roof and surface properties: Landsat 8/9 albedo, NDVI and LST.

Mechanism test: if daytime LST at new buildings is set by absorbed sunlight, the site-minus-ring
LST should follow the site-minus-ring albedo and NDVI, and data center and warehouse sites with
the same surface properties should have the same LST.
Data : Landsat Collection 2 Level-2 surface reflectance and surface temperature, Landsat 8 and 9,
       June-August 2022-2025, scene cloud cover < 40 %, Microsoft Planetary Computer.
Albedo: shortwave broadband albedo, Liang (2001) coefficients applied to OLI bands 2, 4, 5, 6, 7
        (as used for OLI by Smith, 2010):
        a = 0.356 B2 + 0.130 B4 + 0.373 B5 + 0.085 B6 + 0.072 B7 - 0.0018
Zones : site footprint and the 1-2 km ring of step 04 (other built sites + 100 m removed);
        >= 60 % clear pixels in each zone.
Output: data/processed/landsat_surface_scenes.csv (one row per site and scene)
"""
from __future__ import annotations
import os, time, traceback, warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
P = os.path.join(ROOT, "data", "processed"); CK = os.path.join(P, "albedo_cells_v3"); os.makedirs(CK, exist_ok=True)
os.environ.update(GDAL_HTTP_MULTIRANGE="YES", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
                  VSI_CACHE="TRUE", GDAL_HTTP_MAX_RETRY="6", GDAL_HTTP_RETRY_DELAY="3", GDAL_CACHEMAX="256")
import importlib.util
# use the PROJ database shipped with rasterio (a system PROJ_LIB, e.g. from PostGIS, can break EPSG lookups)
_rd = os.path.join(os.path.dirname(importlib.util.find_spec("rasterio").origin), "proj_data")
if os.path.isdir(_rd):
    os.environ["PROJ_DATA"] = _rd; os.environ["PROJ_LIB"] = _rd
import geopandas as gpd
import rasterio, rasterio.windows, rasterio.crs
from rasterio.features import geometry_mask
from rasterio.warp import transform_bounds, transform_geom
from rasterio.windows import from_bounds
from shapely.geometry import box, mapping
import pystac_client, planetary_computer as pc
LOG = open(os.path.join(P, "albedo_log_v3.txt"), "a")
def say(*a):
    m = time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(str(x) for x in a); print(m, flush=True); LOG.write(m + "\n"); LOG.flush()
ALB = rasterio.crs.CRS.from_wkt('PROJCS["NAD83 / Conus Albers",GEOGCS["NAD83",DATUM["North_American_Datum_1983",SPHEROID["GRS 1980",6378137,298.257222101]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Albers_Conic_Equal_Area"],PARAMETER["latitude_of_center",23],PARAMETER["longitude_of_center",-96],PARAMETER["standard_parallel_1",29.5],PARAMETER["standard_parallel_2",45.5],PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1]]')
BANDS = ["blue", "red", "nir08", "swir16", "swir22", "lwir11", "qa_pixel"]
COEF = {"blue": 0.356, "red": 0.130, "nir08": 0.373, "swir16": 0.085, "swir22": 0.072}


def clear(q):
    bad = np.zeros(q.shape, bool)
    for b in (0, 1, 2, 3, 4, 5):
        bad |= ((q >> b) & 1).astype(bool)
    return ~bad


def process(item, cs):
    out = []
    hrefs = {b: pc.sign(item.assets[b].href) for b in BANDS}
    with rasterio.open(hrefs["qa_pixel"]) as s:
        crs = s.crs
        bb = transform_bounds(ALB, crs, *cs.ring_geom.total_bounds)
        win = from_bounds(*bb, transform=s.transform).round_offsets().round_lengths()
        win = win.intersection(rasterio.windows.Window(0, 0, s.width, s.height))
        if win.width < 3 or win.height < 3:
            return out
        q = s.read(1, window=win); tr = s.window_transform(win)
    arr = {}
    for b in BANDS[:-1]:
        with rasterio.open(hrefs[b]) as s:
            arr[b] = s.read(1, window=win).astype("float64")
    ok = clear(q) & (arr["red"] > 0) & (arr["nir08"] > 0) & (arr["lwir11"] > 0)
    sr = {b: arr[b] * 0.0000275 - 0.2 for b in COEF}
    alb = sum(COEF[b] * sr[b] for b in COEF) - 0.0018
    ndvi = (sr["nir08"] - sr["red"]) / np.maximum(sr["nir08"] + sr["red"], 1e-6)
    lst = arr["lwir11"] * 0.00341802 + 149.0 - 273.15
    for r in cs.itertuples():
        vals = {}
        for zone, geom in (("site", r.geometry), ("ring", r.ring_geom)):
            m = ~geometry_mask([transform_geom(ALB, crs, mapping(geom))], out_shape=q.shape, transform=tr, all_touched=False)
            n = m.sum(); good = m & ok
            if n < 4 or good.sum() / n < 0.6:
                vals = None; break
            vals[f"albedo_{zone}"] = float(np.median(alb[good])); vals[f"ndvi_{zone}"] = float(np.median(ndvi[good]))
            vals[f"lst_{zone}"] = float(np.median(lst[good])); vals[f"n_{zone}"] = int(good.sum())
        if vals:
            vals.update(site_id=r.site_id, date=item.datetime.date().isoformat(), platform=item.properties["platform"], scene=item.id, year=item.datetime.year)
            out.append(vals)
    return out


def main():
    sites = gpd.read_file(os.path.join(P, "study_sites.gpkg")).to_crs(5070)
    built = gpd.read_file(os.path.join(P, "built_mask.gpkg")).to_crs(5070)
    bgeom, sidx = built.geometry.values, built.sindex
    rings = []
    for g in sites.geometry:
        near = sidx.query(g.buffer(2100), predicate="intersects")
        mask = gpd.GeoSeries(bgeom[near], crs=5070).buffer(100).union_all() if len(near) else None
        ring = g.buffer(2000).difference(g.buffer(1000))
        rings.append(ring.difference(mask) if mask is not None else ring)
    sites["ring_geom"] = gpd.GeoSeries(rings, crs=5070, index=sites.index)
    ll = sites.geometry.centroid.to_crs(4326)
    sites["cell"] = np.floor(ll.y / 0.25).astype(int).astype(str) + "_" + np.floor(ll.x / 0.25).astype(int).astype(str)
    cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1")
    cells = sorted(sites.cell.unique())
    if os.environ.get("ALB_REVERSE"):
        cells = cells[::-1]
    say(len(sites), "sites in", len(cells), "cells"); nfail = [0]
    for ci, cell in enumerate(cells):
        fout = os.path.join(CK, f"{cell}.csv")
        if os.path.exists(fout):
            continue
        cs = sites[sites.cell == cell]
        bbox = list(gpd.GeoSeries([box(*cs.ring_geom.total_bounds)], crs=5070).to_crs(4326).total_bounds)
        items = []
        for attempt in range(5):
            try:
                items = list(cat.search(collections=["landsat-c2-l2"], bbox=bbox, datetime="2022-06-01/2025-08-31",
                                        query={"eo:cloud_cover": {"lt": 40}, "platform": {"in": ["landsat-8", "landsat-9"]}}).items())
                break
            except Exception as e:
                say("search retry", cell, e); time.sleep(5)
        keep, seen = [], set()
        for it in items:
            d = it.datetime
            if d.month not in (6, 7, 8):
                continue
            k = (it.properties["platform"], d.date())
            if k in seen:
                continue
            seen.add(k); keep.append(it)
        rows = []
        with ThreadPoolExecutor(max_workers=12) as ex:
            futs = [ex.submit(process, it, cs) for it in keep]
            for f in as_completed(futs):
                try:
                    rows.extend(f.result())
                except Exception as e:
                    nfail[0] += 1
                    if nfail[0] <= 8:
                        say("scene failed:", traceback.format_exc()[-900:])
        pd.DataFrame(rows).to_csv(fout, index=False)
        say(f"cell {ci + 1}/{len(cells)} {cell}: {len(cs)} sites, {len(keep)} scenes, {len(rows)} site-scenes")
    fs = [os.path.join(CK, f) for f in os.listdir(CK) if f.endswith(".csv")]
    allr = pd.concat([pd.read_csv(f) for f in fs if os.path.getsize(f) > 5], ignore_index=True)
    allr.to_csv(os.path.join(P, "landsat_surface_scenes.csv"), index=False)
    say("DONE", len(allr), "site-scenes,", allr.site_id.nunique(), "sites")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        say("FATAL", traceback.format_exc())
