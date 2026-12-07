"""Step 4. Summer land surface temperature for every study site and its background ring.

Landsat Collection 2 Level-2 Surface Temperature (Landsat 5, 7, 8, 9) is read from the
Microsoft Planetary Computer (no account needed). To keep the number of reads manageable,
sites are grouped into ~0.25 degree cells; for every summer scene one window covering the
cell is read and all sites in the cell are summarised from it.

Per site and scene:  median LST inside the site polygon, median LST in a 1-2 km ring that
excludes all mapped data centers and large warehouse/industrial buildings (+100 m), and
dLST = site - ring. Alternative rings 0.5-1 km (A) and 2-3 km (B) are stored for robustness.
The site and main ring each need needs >= 60 % clear pixels (QA_PIXEL: fill, dilated cloud,
cirrus, cloud, shadow, snow removed). Landsat 7 is used only before 2013.

Usage  : python 04_landsat_lst.py [sites.gpkg] [run_tag] [site_id_list.txt]
Inputs : data/processed/study_sites.gpkg  (site_id, group, geometry; EPSG:5070)
         data/processed/built_mask.gpkg   (polygons excluded from rings)
Output : data/processed/lst_scenes.parquet, data/processed/lst_annual.parquet
"""
from __future__ import annotations

import os
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

import geopandas as gpd
import numpy as np
import pandas as pd
import planetary_computer as pc
import pystac_client
import rasterio
from rasterio.features import geometry_mask
from rasterio.warp import transform_bounds, transform_geom
from rasterio.windows import from_bounds
from shapely.geometry import box, mapping

from common import get_logger, load_config, p, require

warnings.filterwarnings("ignore")
log = get_logger("lst")
os.environ.update(GDAL_HTTP_MULTIRANGE="YES", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                  GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES", VSI_CACHE="TRUE",
                  GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="2", GDAL_CACHEMAX="256",
                  VSI_CACHE_SIZE="50000000")
THERMAL = {"landsat-5": "lwir", "landsat-7": "lwir", "landsat-8": "lwir11", "landsat-9": "lwir11"}
BAD_BITS = (0, 1, 2, 3, 4, 5)  # fill, dilated cloud, cirrus, cloud, cloud shadow, snow


def clear(qa):
    bad = np.zeros(qa.shape, bool)
    for b in BAD_BITS:
        bad |= ((qa >> b) & 1).astype(bool)
    return ~bad


def process_item(item, cell_sites, cfg):
    plat = item.properties["platform"]
    href_t = pc.sign(item.assets[THERMAL[plat]].href)
    href_q = pc.sign(item.assets["qa_pixel"].href)
    out = []
    with rasterio.open(href_t) as st, rasterio.open(href_q) as qa:
        crs = st.crs
        bb = transform_bounds("EPSG:5070", crs, *cell_sites.ringB_geom.total_bounds)
        win = from_bounds(*bb, transform=st.transform).round_offsets().round_lengths()
        win = win.intersection(rasterio.windows.Window(0, 0, st.width, st.height))
        if win.width < 3 or win.height < 3:
            return out
        t = st.read(1, window=win).astype("float64")
        q = qa.read(1, window=win)
        tr = st.window_transform(win)
    ok = clear(q) & (t > 0)
    lst = t * cfg["landsat"]["st_scale"] + cfg["landsat"]["st_offset"] - 273.15
    for r in cell_sites.itertuples():
        vals = {}
        for zone, geom in (("site", r.geometry), ("ring", r.ring_geom), ("ringA", r.ringA_geom), ("ringB", r.ringB_geom)):
            g = transform_geom("EPSG:5070", crs, mapping(geom))
            m = ~geometry_mask([g], out_shape=t.shape, transform=tr, all_touched=False)
            n = m.sum()
            good = m & ok
            if n < 4 or good.sum() / n < 0.6:
                if zone in ("site", "ring"):
                    vals = None; break
                vals[zone] = np.nan
                continue
            vals[zone] = float(np.median(lst[good]))
            vals[f"n_{zone}"] = int(good.sum())
        if vals:
            vals.update(site_id=r.site_id, date=item.datetime.date().isoformat(), platform=plat,
                        scene=item.id, year=item.datetime.year)
            out.append(vals)
    return out


def main():
    import sys
    cfg = load_config()
    proc = p(cfg, "processed")
    sites_file = sys.argv[1] if len(sys.argv) > 1 else "study_sites.gpkg"
    tag = sys.argv[2] if len(sys.argv) > 2 else "main"
    sites = gpd.read_file(require(proc / sites_file, "build the study site table first"))
    if len(sys.argv) > 3:  # optional: only sites listed in a text file
        keep = set(open(sys.argv[3]).read().split())
        sites = sites[sites.site_id.isin(keep)]
    built = gpd.read_file(require(proc / "built_mask.gpkg", "built mask")).to_crs(5070)
    r_in, r_out = cfg["geometry"]["ring_inner_m"], cfg["geometry"]["ring_outer_m"]
    bgeom = built.geometry.values
    sidx = built.sindex
    ring_defs = {"ring_geom": (r_in, r_out), "ringA_geom": (500, 1000), "ringB_geom": (2000, 3000)}
    out_rings = {k: [] for k in ring_defs}
    for g in sites.geometry:
        near = sidx.query(g.buffer(3100), predicate="intersects")
        mask = gpd.GeoSeries(bgeom[near], crs=5070).buffer(100).union_all() if len(near) else None
        for k, (a, b) in ring_defs.items():
            ring = g.buffer(b).difference(g.buffer(a))
            out_rings[k].append(ring.difference(mask) if mask is not None else ring)
    for k in ring_defs:
        sites[k] = gpd.GeoSeries(out_rings[k], crs=sites.crs, index=sites.index)
    sites = sites.set_geometry("geometry")
    ll = sites.geometry.centroid.to_crs(4326)
    sites["cell"] = (np.floor(ll.y / 0.25).astype(int).astype(str) + "_" + np.floor(ll.x / 0.25).astype(int).astype(str))

    y0, y1 = cfg["study"]["start_year"] - 2, cfg["study"]["end_year"]
    months = set(cfg["study"]["summer_months"])
    cat = pystac_client.Client.open(cfg["landsat"]["stac_url"])
    cdir = proc / f"lst_cells_{tag}"
    cdir.mkdir(exist_ok=True)
    cells = sorted(sites.cell.unique())
    log.info("%d sites in %d cells", len(sites), len(cells))
    for ci, cell in enumerate(cells):
        fout = cdir / f"{cell}.parquet"
        if fout.exists():
            continue
        cs = sites[sites.cell == cell]
        bbox = list(gpd.GeoSeries([box(*cs.ringB_geom.total_bounds)], crs=5070).to_crs(4326).total_bounds)
        items = []
        for attempt in range(4):
            try:
                items = list(cat.search(collections=[cfg["landsat"]["collection"]], bbox=bbox,
                                        datetime=f"{y0}-06-01/{y1}-08-31",
                                        query={"eo:cloud_cover": {"lt": 60}}).items())
                break
            except Exception as ex:  # transient API errors
                log.warning("search retry %s: %s", cell, ex)
        keep, seen = [], set()
        for it in items:
            d, pl = it.datetime, it.properties["platform"]
            if d.month not in months or pl not in THERMAL:
                continue
            if pl == "landsat-7" and d.year >= 2013:
                continue
            key = (pl, d.date())
            if key in seen:
                continue
            seen.add(key)
            keep.append(it)
        rows = []
        with ThreadPoolExecutor(max_workers=16) as ex:
            futs = [ex.submit(process_item, it, cs, cfg) for it in keep]
            for f in as_completed(futs):
                try:
                    rows.extend(f.result())
                except Exception as e:
                    log.debug("scene failed: %s", e)
        pd.DataFrame(rows).to_parquet(fout, index=False)
        log.info("cell %d/%d %s: %d sites, %d scenes, %d site-scenes", ci + 1, len(cells), cell, len(cs), len(keep), len(rows))

    files = [f for d in proc.glob("lst_cells_*") for f in d.glob("*.parquet")]
    scenes = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    scenes = scenes.drop_duplicates(["site_id", "scene"])
    scenes["dlst"] = scenes["site"] - scenes["ring"]
    scenes["dlstA"] = scenes["site"] - scenes["ringA"]
    scenes["dlstB"] = scenes["site"] - scenes["ringB"]
    scenes.to_parquet(proc / "lst_scenes.parquet", index=False)
    annual = (scenes.groupby(["site_id", "year"])
              .agg(lst_site=("site", "median"), lst_ring=("ring", "median"), dlst=("dlst", "median"),
                   dlstA=("dlstA", "median"), dlstB=("dlstB", "median"),
                   n_scenes=("dlst", "size"), share_l7=("platform", lambda x: (x == "landsat-7").mean()))
              .reset_index())
    annual.to_parquet(proc / "lst_annual.parquet", index=False)
    log.info("annual panel: %d site-years, %d sites", len(annual), annual.site_id.nunique())


if __name__ == "__main__":
    main()
