"""Step 9. Collect every number quoted in the manuscript into results/manuscript_numbers.json.
The manuscript text is checked against this file, not retyped from logs."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common import load_config, p


def main():
    cfg = load_config()
    proc, tab = p(cfg, "processed"), p(cfg, "results") / "tables"
    N = {}
    inv = pd.read_csv(tab / "inventory_summary.csv", index_col=0).value
    N["inventory"] = inv.to_dict()
    g = pd.read_csv(tab / "landcover_replaced_by_group.csv").set_index("group")
    N["landcover_by_group"] = g.round(4).to_dict(orient="index")
    N["landcover_by_period"] = pd.read_csv(tab / "landcover_replaced_by_period.csv").round(4).to_dict(orient="records")
    N["map_figures"] = pd.read_csv(tab / "map_figure_numbers.csv", index_col=0).value.round(4).to_dict()
    N["top_regions"] = pd.read_csv(tab / "top_regions.csv").round(3).to_dict(orient="records")
    N["balance"] = pd.read_csv(tab / "balance_table.csv").round(3).to_dict(orient="records")
    pairs = pd.read_csv(proc / "matched_pairs.csv")
    N["matching"] = {"n_dc_matched": int(pairs.site_id.nunique()), "n_controls_unique": int(pairs.control_id.nunique()),
                     "controls_per_dc": pairs.groupby("site_id").size().value_counts().sort_index().to_dict()}
    did = pd.read_csv(tab / "did_summary.csv")
    N["did"] = did.round(4).to_dict(orient="records")
    for name in ("dlst", "dlst_lcadj", "imperv_mean", "tree_frac"):
        f = tab / f"event_study_{name}.csv"
        if f.exists():
            N[f"event_{name}"] = pd.read_csv(f).round(4).to_dict(orient="records")
    N["raw_lst_change"] = pd.read_csv(tab / "raw_lst_change_by_group.csv", index_col=0).round(3).to_dict(orient="index")
    r = pd.read_csv(tab / "runoff_wetland_by_site.csv")
    r["dcn"], r["dq"] = r.cn_post - r.cn_pre, r.q_post_mm - r.q_pre_mm
    N["runoff"] = {"n": len(r), "campus_ha_total": r.campus_ha.sum(), "median_dcn": r.dcn.median(),
                   "iqr_dcn": [r.dcn.quantile(.25), r.dcn.quantile(.75)], "median_dq_mm": r.dq.median(),
                   "iqr_dq_mm": [r.dq.quantile(.25), r.dq.quantile(.75)], "total_dV_m3": r.dV_m3.sum(),
                   "dV_per_ha_median_m3": float((r.dq / 1000 * 1e4).median()),
                   "forest_ha": r.forest_ha_lost.sum(), "wetland_ha": r.wetland_ha_lost.sum(),
                   "imperv_pre_mean": r.imperv_pre.mean(), "imperv_post_mean": r.imperv_post.mean(),
                   "hsg_counts": r.hsg.fillna("unknown").value_counts().to_dict(),
                   "median_dq_by_hsg": r.groupby(r.hsg.fillna("unknown").replace({"A/D": "D", "B/D": "D", "C/D": "D"})).dq.median().round(2).to_dict()}
    N["runoff_storm_sensitivity"] = pd.read_csv(tab / "runoff_storm_sensitivity.csv").round(2).to_dict(orient="records")
    lst = pd.read_parquet(proc / "lst_annual.parquet")
    sc = pd.read_parquet(proc / "lst_scenes.parquet")
    N["lst_data"] = {"site_years": len(lst), "sites": int(lst.site_id.nunique()), "site_scenes": len(sc),
                     "scenes_unique": int(sc.scene.nunique()), "median_scenes_per_site_year": float(lst.n_scenes.median()),
                     "platform_share": sc.platform.value_counts(normalize=True).round(3).to_dict()}
    out = p(cfg, "results") / "manuscript_numbers.json"
    out.write_text(json.dumps(N, indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o)))
    print("wrote", out)


if __name__ == "__main__":
    main()
