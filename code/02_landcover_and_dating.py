"""Step 2. Land conversion and construction dating from Annual NLCD (Collection 1.1).

For every site (data centers and control candidates) and every year 2005-2024:
  - land cover class fractions (16 Anderson Level II classes)
  - mean fractional impervious surface
computed inside the building footprint ("footprint") and inside footprint + 100 m
("campus", used for runoff). Sites are rasterised once per region onto the NLCD grid
(pixel-centre rule) and statistics come from np.bincount, so each year is one pass.

Construction year = first year in which footprint-mean imperviousness rises by >= 15
percentage points above the mean of the previous three years (sensitivity 10, 20 pp).

Inputs : data/processed/dc_sites.gpkg, control_candidates.gpkg
         data/raw/annual_nlcd/<LndCov|FctImp>/<region_id>_<year>.tif  (regional crops)
Output : data/processed/landcover_panel.parquet, data/processed/site_dates.csv
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize

from common import get_logger, load_config, p, require

log = get_logger("landcover")
NLCD = {11: "water", 12: "ice", 21: "dev_open", 22: "dev_low", 23: "dev_med", 24: "dev_high",
        31: "barren", 41: "forest_dec", 42: "forest_evg", 43: "forest_mix", 52: "shrub",
        71: "grass", 81: "pasture", 82: "crop", 90: "wetland_woody", 95: "wetland_herb"}
YEARS = range(2005, 2025)


def label_raster(geoms_ids, shape, transform):
    return rasterize(((g, i) for g, i in geoms_ids), out_shape=shape, transform=transform,
                     fill=0, dtype="int32", all_touched=False)


def stats_for_region(rid, sites, nlcd_dir):
    out = []
    ref = nlcd_dir / "FctImp" / f"{rid}_2024.tif"
    with rasterio.open(ref) as src:
        shape, tr, crs = (src.height, src.width), src.transform, src.crs
    s = sites.to_crs(crs)
    idx = {sid: k + 1 for k, sid in enumerate(s.site_id)}
    n = len(idx) + 1
    lab_fp = label_raster(zip(s.geometry, [idx[x] for x in s.site_id]), shape, tr)
    lab_cp = label_raster(zip(s.geometry.buffer(100), [idx[x] for x in s.site_id]), shape, tr)
    inv = {v: k for k, v in idx.items()}
    zones = {}
    for zone, lab in (("fp", lab_fp), ("cp", lab_cp)):
        rr, cc = np.nonzero(lab)
        zones[zone] = (rr, cc, lab[rr, cc])
    for yr in YEARS:
        fi, fl = nlcd_dir / "FctImp" / f"{rid}_{yr}.tif", nlcd_dir / "LndCov" / f"{rid}_{yr}.tif"
        if not (fi.exists() and fl.exists()):
            continue
        with rasterio.open(fi) as a, rasterio.open(fl) as b:
            imp_full = a.read(1)
            lc_full = b.read(1)
        for zone, (rr, cc, ids) in zones.items():
            imp = imp_full[rr, cc].astype("float64")
            lc = lc_full[rr, cc]
            valid = imp <= 100
            cnt = np.bincount(ids[valid], minlength=n)
            ssum = np.bincount(ids[valid], weights=imp[valid], minlength=n)
            tot = np.bincount(ids, minlength=n)
            rec = {"imperv": np.divide(ssum, cnt, out=np.full(n, np.nan), where=cnt > 0), "npix": tot}
            for code, name in NLCD.items():
                c = np.bincount(ids[lc == code], minlength=n)
                rec[f"lc_{name}"] = np.divide(c, tot, out=np.zeros(n), where=tot > 0)
            df = pd.DataFrame(rec).iloc[1:]
            df["site_id"] = [inv[k] for k in range(1, n)]
            df["year"], df["zone"] = yr, zone
            out.append(df)
    return pd.concat(out, ignore_index=True) if out else None


def construction_year(g: pd.DataFrame, jump: float):
    g = g.sort_values("year")
    base = g.imperv.rolling(3, min_periods=2).mean().shift(1)
    hit = g[(g.imperv - base) >= jump]
    return int(hit.year.iloc[0]) if len(hit) else np.nan


def main():
    cfg = load_config()
    proc = p(cfg, "processed")
    nlcd_dir = p(cfg, "nlcd_dir")
    dc = gpd.read_file(require(proc / "dc_sites.gpkg", "run step 01"))
    ctl = gpd.read_file(require(proc / "control_candidates.gpkg", "run step 01"))
    sites = pd.concat([dc, ctl], ignore_index=True)
    sites = gpd.GeoDataFrame(sites, geometry="geometry", crs=dc.crs)
    frames = []
    for rid, g in sites.groupby("region_id"):
        r = stats_for_region(rid, g, nlcd_dir)
        if r is not None:
            frames.append(r)
        log.info("region %s: %d sites", rid, len(g))
    panel = pd.concat(frames, ignore_index=True).merge(sites[["site_id", "group", "region_id"]], on="site_id")
    panel = panel[panel.npix >= 4]  # at least 4 NLCD pixels (0.36 ha) inside the zone
    panel.to_parquet(proc / "landcover_panel.parquet", index=False)

    fp = panel[panel.zone == "fp"]
    dates = fp.groupby("site_id").apply(
        lambda g: pd.Series({f"cy_{j}pp": construction_year(g, j) for j in (10, 15, 20)}))
    dates["construction_year"] = dates["cy_15pp"]
    pre_rows = []
    for sid, cy in dates.construction_year.dropna().items():
        d = fp[(fp.site_id == sid) & fp.year.between(cy - 3, cy - 1)]
        if len(d):
            row = d.filter(like="lc_").mean().to_dict()
            row.update(site_id=sid, pre_impervious=d.imperv.mean())
            pre_rows.append(row)
    pre = pd.DataFrame(pre_rows)
    first = fp.groupby("site_id").apply(lambda g: g.sort_values("year").imperv.iloc[:3].mean()).rename("imperv_2005_07")
    last = fp[fp.year == fp.year.max()].set_index("site_id").imperv.rename("imperv_last")
    out = dates.join(first).join(last).reset_index()
    out = out.merge(pre, on="site_id", how="left").merge(sites[["site_id", "group", "region_id", "area_m2"]], on="site_id")
    out.to_csv(proc / "site_dates.csv", index=False)
    for grp, g in out.groupby("group"):
        log.info("%s: %d sites, %d dated (15 pp), %d dated 2010-2023", grp, len(g), g.construction_year.notna().sum(),
                 g.construction_year.between(2010, 2023).sum())


if __name__ == "__main__":
    main()
