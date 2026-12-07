"""Step 8. Descriptive land-conversion results.

For data centers and warehouses built 2010-2023 (15 pp rule): pre-construction land cover
of the building footprint, by construction period and region; rural share; runoff
sensitivity to the design storm.
Output: results/tables/landcover_replaced_by_group.csv, landcover_replaced_by_period.csv,
        top_regions.csv, runoff_storm_sensitivity.csv, inventory_summary.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import get_logger, load_config, p

log = get_logger("descriptive")
GROUPS = {"forest": "^lc_forest", "crop_pasture": "^lc_(crop|pasture)$", "grass_shrub": "^lc_(grass|shrub)$",
          "wetland": "^lc_wetland", "developed": "^lc_dev", "barren_water": "^lc_(barren|water|ice)$"}


def grouped(df):
    out = pd.DataFrame({k: df.filter(regex=v).sum(axis=1) for k, v in GROUPS.items()})
    return out


def wmean(df, w):
    return (df.mul(w, axis=0).sum() / w.sum())


def main():
    cfg = load_config()
    proc, out = p(cfg, "processed"), p(cfg, "results") / "tables"
    d = pd.read_csv(proc / "site_dates.csv")
    allsites = d.copy()
    d = d[d.construction_year.between(2010, 2023)].copy()
    g = grouped(d)
    d = pd.concat([d, g], axis=1)
    d["natural_or_ag"] = d[["forest", "crop_pasture", "grass_shrub", "wetland"]].sum(axis=1)
    d["greenfield"] = d.pre_impervious < 10  # footprint <10 % impervious before construction

    rows = []
    for grp, x in d.groupby("group"):
        r = {"group": grp, "n": len(x), "footprint_ha": x.area_m2.sum() / 1e4,
             "greenfield_share": x.greenfield.mean(), "pre_impervious_mean": x.pre_impervious.mean(),
             "post_impervious_mean": x.imperv_last.mean()}
        r.update({f"{k}_areaweighted": v for k, v in wmean(x[list(GROUPS)], x.area_m2).items()})
        r.update({f"{k}_ha": (x[k] * x.area_m2).sum() / 1e4 for k in GROUPS})
        rows.append(r)
    pd.DataFrame(rows).to_csv(out / "landcover_replaced_by_group.csv", index=False)

    d["period"] = pd.cut(d.construction_year, [2009, 2016, 2023], labels=["2010-2016", "2017-2023"])
    rows = []
    for (grp, per), x in d.groupby(["group", "period"], observed=True):
        r = {"group": grp, "period": per, "n": len(x), "greenfield_share": x.greenfield.mean(),
             "pre_impervious_mean": x.pre_impervious.mean()}
        r.update({k: v for k, v in wmean(x[list(GROUPS)], x.area_m2).items()})
        rows.append(r)
    per = pd.DataFrame(rows)
    per.to_csv(out / "landcover_replaced_by_period.csv", index=False)

    dc = d[d.group == "data_center"]
    top = (dc.groupby("region_id").agg(n=("site_id", "size"), footprint_ha=("area_m2", lambda a: a.sum() / 1e4),
                                       greenfield_share=("greenfield", "mean"))
           .sort_values("footprint_ha", ascending=False).head(10))
    top.to_csv(out / "top_regions.csv")

    # runoff sensitivity to design storm
    r = pd.read_csv(out / "runoff_wetland_by_site.csv")
    def q(P, cn):
        S = 25400.0 / cn - 254.0
        return np.where(P > 0.2 * S, (P - 0.2 * S) ** 2 / (P + 0.8 * S), 0.0)
    sens = []
    for P in (50, 75, 100):
        dq = q(P, r.cn_post) - q(P, r.cn_pre)
        sens.append({"storm_mm": P, "median_dQ_mm": float(np.nanmedian(dq)),
                     "total_dV_m3": float(np.nansum(dq / 1000 * r.campus_ha * 1e4)),
                     "dV_m3_per_ha_median": float(np.nanmedian(dq / 1000 * 1e4))})
    pd.DataFrame(sens).to_csv(out / "runoff_storm_sensitivity.csv", index=False)

    inv = {"dc_sites_total": int((allsites.group == "data_center").sum()),
           "dc_footprint_km2_total": allsites.loc[allsites.group == "data_center", "area_m2"].sum() / 1e6,
           "dc_dated_any": int(allsites[(allsites.group == "data_center")].construction_year.notna().sum()),
           "dc_built_2010_2023": int((dc.shape[0])),
           "dc_already_built_by_2007": int(((allsites.group == "data_center") & (allsites.imperv_2005_07 >= 50)).sum()),
           "wh_candidates": int((allsites.group == "warehouse").sum()),
           "wh_built_2010_2023": int((d.group == "warehouse").sum())}
    pd.Series(inv).to_csv(out / "inventory_summary.csv", header=["value"])

    # map figures (Fig 3, Fig 6): dominant class counts, Northern Virginia composition, runoff concentration
    keys = ["crop_pasture", "grass_shrub", "forest", "wetland", "developed"]
    dom = dc[keys].idxmax(axis=1).value_counts().to_dict()
    nova = dc[dc.region_id == "R060"]
    nova_comp = wmean(nova[keys], nova.area_m2).to_dict()
    rr = pd.read_csv(out / "runoff_wetland_by_site.csv")
    byreg = rr.groupby("region_id").dV_m3.sum()
    maps = {**{f"dominant_n_{k}": v for k, v in dom.items()},
            **{f"nova_share_{k}": v for k, v in nova_comp.items()},
            "nova_n": len(nova), "nova_greenfield_share": nova.greenfield.mean(),
            "nova_dV_m3": byreg.get("R060", 0.0), "nova_dV_share": byreg.get("R060", 0.0) / byreg.sum(),
            "top10_regions_dV_share": byreg.nlargest(10).sum() / byreg.sum(),
            "campuses_dq_gt_20mm": int(((rr.q_post_mm - rr.q_pre_mm) > 20).sum())}
    pd.Series(maps).to_csv(out / "map_figure_numbers.csv", header=["value"])
    log.info("%s", inv)
    log.info("\n%s", pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
