"""Step 6. Land conversion totals, wetland loss and change in potential storm runoff.

Zone: building footprint + 100 m ("campus"), for data centers built 2010-2023.
Land cover and imperviousness: Annual NLCD, mean of the 3 years before construction vs 2024.
Runoff: NRCS TR-55 curve number. CN is the area-weighted CN of the NLCD class fractions for
the dominant hydrologic soil group (HSG) of the campus. HSG comes from the gNATSGO 10 m
map-unit raster (Planetary Computer, collection gnatsgo-rasters, asset mukey) joined to
muaggatt.hydgrpdcd. Dual groups (A/D, B/D, C/D) are treated as D.
    S = 25400/CN - 254 (mm);  Q = (P - 0.2S)^2 / (P + 0.8S) for P > 0.2S, else 0
P is a 2-year, 24-hour design storm (config: runoff.design_storm_mm).
Wetland loss: pre-construction share of NLCD woody + emergent herbaceous wetland (classes
90, 95) inside the campus zone, times campus area.

Output : results/tables/runoff_wetland_by_site.csv, results/tables/footprint_summary.csv
"""
from __future__ import annotations

import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import planetary_computer as pc
import pystac_client
import rasterio
import rasterio.windows
from rasterio.features import geometry_mask
from rasterio.warp import transform_geom
from rasterio.windows import from_bounds
from shapely.geometry import mapping

from common import get_logger, load_config, p, require

warnings.filterwarnings("ignore")
log = get_logger("runoff")

CN = {"water": (100, 100, 100, 100), "wetland": (78, 78, 78, 78),
      "dev_open": (49, 69, 79, 84), "dev_low": (61, 75, 83, 87), "dev_med": (77, 85, 90, 92),
      "dev_high": (89, 92, 94, 95), "barren": (77, 86, 91, 94), "forest": (30, 55, 70, 77),
      "shrub": (35, 56, 70, 77), "grass": (39, 61, 74, 80), "pasture": (39, 61, 74, 80),
      "crop": (67, 78, 85, 89)}
LC2CN = {"lc_water": "water", "lc_ice": "water", "lc_wetland_woody": "wetland", "lc_wetland_herb": "wetland",
         "lc_dev_open": "dev_open", "lc_dev_low": "dev_low", "lc_dev_med": "dev_med", "lc_dev_high": "dev_high",
         "lc_barren": "barren", "lc_forest_dec": "forest", "lc_forest_evg": "forest", "lc_forest_mix": "forest",
         "lc_shrub": "shrub", "lc_grass": "grass", "lc_pasture": "pasture", "lc_crop": "crop"}
HSG_IDX = {"A": 0, "B": 1, "C": 2, "D": 3, "A/D": 3, "B/D": 3, "C/D": 3}


def area_cn(row, h):
    w = {c: float(row.get(c, 0) or 0) for c in LC2CN}
    tot = sum(w.values())
    return np.nan if tot <= 0 else sum(v * CN[LC2CN[c]][h] for c, v in w.items()) / tot


def runoff(P, cn):
    if not np.isfinite(cn):
        return np.nan
    S = 25400.0 / cn - 254.0
    return (P - 0.2 * S) ** 2 / (P + 0.8 * S) if P > 0.2 * S else 0.0


def site_hsg(sites, lookup):
    cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=pc.sign_inplace)
    out = {}
    ll = sites.to_crs(4326)
    for sid, g, gl in zip(sites.site_id, sites.geometry, ll.geometry):
        try:
            from shapely.geometry import shape
            keys = []
            for it in cat.search(collections=["gnatsgo-rasters"], intersects=mapping(gl)).items():
                with rasterio.open(it.assets["mukey"].href) as src:
                    gg = transform_geom("EPSG:5070", src.crs, mapping(g))
                    win = from_bounds(*shape(gg).bounds, transform=src.transform).round_offsets().round_lengths()
                    try:
                        win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
                    except Exception:  # site does not overlap this tile's raster extent
                        continue
                    a = src.read(1, window=win)
                    m = ~geometry_mask([gg], out_shape=a.shape, transform=src.window_transform(win))
                    keys.extend(a[m & (a > 0)].tolist())
            hsg = lookup.reindex(keys).dropna()
            out[sid] = hsg.value_counts().idxmax() if len(hsg) else np.nan
        except Exception as e:
            log.warning("HSG failed for %s: %s", sid, e)
            out[sid] = np.nan
    return pd.Series(out, name="hsg")


def main():
    cfg = load_config()
    proc, raw = p(cfg, "processed"), p(cfg, "raw")
    dates = pd.read_csv(require(proc / "site_dates.csv", "run step 02"))
    lc = pd.read_parquet(proc / "landcover_panel.parquet")
    lc = lc[(lc.zone == "cp") & (lc.group == "data_center")]
    dc = gpd.read_file(proc / "dc_sites.gpkg")
    d = dates[(dates.group == "data_center") & dates.construction_year.between(2010, 2023)]
    camp = dc[dc.site_id.isin(d.site_id)].copy()
    camp["geometry"] = camp.geometry.buffer(100)
    lookup = pd.read_parquet(require(raw / "hsg_lookup.parquet", "gNATSGO muaggatt lookup"))
    lookup = lookup.dropna().astype({"mukey": "int64"}).set_index("mukey").hydgrpdcd
    hsg = site_hsg(camp, lookup)

    P = cfg["runoff"]["design_storm_mm"]
    rows = []
    last = lc.year.max()
    for _, r in d.iterrows():
        sid, cy = r.site_id, int(r.construction_year)
        g = lc[lc.site_id == sid]
        pre = g[g.year.between(cy - 3, cy - 1)].filter(like="lc_").mean()
        post = g[g.year == last].filter(like="lc_").mean()
        imp_pre = g[g.year.between(cy - 3, cy - 1)].imperv.mean()
        imp_post = g[g.year == last].imperv.mean()
        h = hsg.get(sid, np.nan)
        hi = HSG_IDX.get(h, 2)  # unknown soil group -> C (stated in Methods)
        area = float(camp.loc[camp.site_id == sid].geometry.area.iloc[0])
        cn0, cn1 = area_cn(pre, hi), area_cn(post, hi)
        q0, q1 = runoff(P, cn0), runoff(P, cn1)
        rows.append({"site_id": sid, "region_id": r.region_id, "construction_year": cy, "hsg": h,
                     "campus_ha": area / 1e4, "imperv_pre": imp_pre, "imperv_post": imp_post,
                     "forest_pre": pre.filter(regex="forest").sum(), "crop_pre": pre[["lc_crop", "lc_pasture"]].sum(),
                     "grass_shrub_pre": pre[["lc_grass", "lc_shrub"]].sum(),
                     "wetland_pre": pre[["lc_wetland_woody", "lc_wetland_herb"]].sum(),
                     "developed_pre": pre.filter(regex="lc_dev").sum(),
                     "cn_pre": cn0, "cn_post": cn1, "q_pre_mm": q0, "q_post_mm": q1,
                     "dV_m3": (q1 - q0) / 1000.0 * area})
    res = pd.DataFrame(rows)
    res["wetland_ha_lost"] = res.wetland_pre * res.campus_ha
    res["forest_ha_lost"] = res.forest_pre * res.campus_ha
    out = p(cfg, "results") / "tables"
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "runoff_wetland_by_site.csv", index=False)
    summ = {"n_sites": len(res), "campus_ha_total": res.campus_ha.sum(),
            "forest_ha_replaced": res.forest_ha_lost.sum(), "wetland_ha_replaced": res.wetland_ha_lost.sum(),
            "median_dCN": (res.cn_post - res.cn_pre).median(), "median_dQ_mm": (res.q_post_mm - res.q_pre_mm).median(),
            "total_dV_m3": res.dV_m3.sum(), "hsg_missing": int(res.hsg.isna().sum())}
    pd.Series(summ).to_csv(out / "footprint_summary.csv", header=["value"])
    log.info("%s", summ)


if __name__ == "__main__":
    main()
