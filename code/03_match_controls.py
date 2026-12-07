"""Step 3. Match each data center to warehouse / industrial-building controls.

Eligible units: sites whose construction year (15 pp rule) is 2010-2023, so that every
unit has at least two pre-construction summers (Landsat from 2008) and two post years.
Nearest-neighbour matching on Mahalanobis distance of: log footprint area, pre-construction
impervious, tree, crop/pasture and grass/shrub fractions, construction year; exact on study
region (the same 30 km metro box, which also fixes climate), and a size caliper (control
footprint within a factor of 2). With replacement; up to k controls.
Matches beyond the 95th percentile of distance are dropped (caliper).

Output : data/processed/matched_pairs.csv, data/processed/study_sites.gpkg,
         results/tables/balance_table.csv
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from common import get_logger, load_config, p, require

log = get_logger("matching")
COVS = ["log_area", "pre_impervious", "pre_tree", "pre_cropgrass", "pre_open", "construction_year"]


def smd(a, b):
    s = np.sqrt((a.var() + b.var()) / 2)
    return (a.mean() - b.mean()) / s if s > 0 else 0.0


def main():
    cfg = load_config()
    proc = p(cfg, "processed")
    d = pd.read_csv(require(proc / "site_dates.csv", "run step 02"))
    d = d[d.construction_year.between(2010, 2023)].copy()
    d["log_area"] = np.log(d.area_m2)
    d["pre_tree"] = d.filter(regex="^lc_forest").sum(axis=1)
    d["pre_cropgrass"] = d[["lc_crop", "lc_pasture", "lc_grass", "lc_shrub"]].sum(axis=1)
    d["pre_open"] = d[["lc_dev_open", "lc_barren"]].sum(axis=1)
    d = d.dropna(subset=COVS)
    t, c = d[d.group == "data_center"], d[d.group == "warehouse"]
    k = cfg["matching"]["n_controls_per_site"]
    VI = np.linalg.pinv(np.cov(d[COVS].values, rowvar=False))
    pairs = []
    for rid, tg in t.groupby("region_id"):
        cg = c[c.region_id == rid]
        if len(cg) < k:
            continue
        D = cdist(tg[COVS].values, cg[COVS].values, metric="mahalanobis", VI=VI)
        # size caliper: controls must be within a factor of 2 of the data center footprint
        D[np.abs(tg.log_area.values[:, None] - cg.log_area.values[None, :]) > np.log(2)] = np.inf
        for i, sid in enumerate(tg.site_id):
            for rank, j in enumerate(np.argsort(D[i])[:k]):
                if not np.isfinite(D[i, j]):
                    break
                pairs.append({"site_id": sid, "control_id": cg.site_id.iloc[j], "rank": rank, "dist": D[i, j]})
    pairs = pd.DataFrame(pairs)
    cut = pairs.dist.quantile(0.95)
    pairs = pairs[pairs.dist <= cut]
    pairs.to_csv(proc / "matched_pairs.csv", index=False)

    tm = t[t.site_id.isin(pairs.site_id)]
    w = pairs.control_id.value_counts()  # controls weighted by how often they are used
    cm = c.set_index("site_id").loc[w.index].assign(_w=w.values)
    cm_rep = cm.loc[cm.index.repeat(cm._w)]
    bal = pd.DataFrame({"covariate": COVS,
                        "mean_dc": [tm[v].mean() for v in COVS],
                        "mean_controls_matched": [cm_rep[v].mean() for v in COVS],
                        "mean_controls_all": [c[v].mean() for v in COVS],
                        "smd_unmatched": [smd(t[v], c[v]) for v in COVS],
                        "smd_matched": [smd(tm[v], cm_rep[v]) for v in COVS]})
    out = p(cfg, "results") / "tables"
    out.mkdir(parents=True, exist_ok=True)
    bal.to_csv(out / "balance_table.csv", index=False)

    geo = pd.concat([gpd.read_file(proc / "dc_sites.gpkg"), gpd.read_file(proc / "control_candidates.gpkg")])
    keep = set(pairs.site_id) | set(pairs.control_id)
    study = gpd.GeoDataFrame(geo[geo.site_id.isin(keep)], geometry="geometry", crs=5070)
    study.to_file(proc / "study_sites.gpkg", driver="GPKG")
    log.info("eligible DC %d, eligible controls %d; matched DC %d to %d unique controls (caliper %.2f)",
             len(t), len(c), pairs.site_id.nunique(), pairs.control_id.nunique(), cut)
    log.info("\n%s", bal.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
