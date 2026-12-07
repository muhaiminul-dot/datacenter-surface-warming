"""Step 10b. Site-level table for the machine-learning step (runs after 10a_export_for_ml.py)."""
import os
import pandas as pd, numpy as np
ROOT = os.environ.get("P3ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "data") + os.sep
OUT = os.path.join(ROOT, "results", "ml"); os.makedirs(OUT, exist_ok=True)
lst = pd.read_csv(D+"ml_csv/lst_annual.csv")
lc = pd.read_csv(D+"ml_csv/landcover_panel.csv")
dates = pd.read_csv(D+"processed/site_dates.csv")
sites = pd.concat([pd.read_csv(D+"ml_csv/dc_sites.csv"), pd.read_csv(D+"ml_csv/study_sites.csv")]).drop_duplicates("site_id")
pairs = pd.read_csv(D+"processed/matched_pairs.csv")
G = {"crop_pasture": ["lc_crop","lc_pasture"], "grass_shrub": ["lc_grass","lc_shrub"], "forest": ["lc_forest_dec","lc_forest_evg","lc_forest_mix"],
     "wetland": ["lc_wetland_woody","lc_wetland_herb"], "developed": ["lc_dev_open","lc_dev_low","lc_dev_med","lc_dev_high"], "barren_water": ["lc_barren","lc_water","lc_ice"]}
fp = lc[lc.zone=="fp"].copy()
for k,v in G.items(): fp[k] = fp[v].sum(axis=1)
fp = fp[["site_id","year","imperv"]+list(G)]
cy = dates.set_index("site_id").construction_year
rows=[]
lst_sites = set(lst.site_id)
for sid, g in fp[fp.site_id.isin(lst_sites)].groupby("site_id"):
    c = cy.get(sid)
    if pd.isna(c) or not (2010 <= c <= 2023): continue
    pre = g[(g.year>=c-3)&(g.year<=c-1)]; post = g[g.year>=c+2]
    l = lst[lst.site_id==sid].copy(); l["k"] = l.year-c
    lpre, lpost = l[l.k<=-2], l[l.k>=1]
    if len(pre)==0 or len(post)==0 or len(lpre)<2 or len(lpost)<2: continue
    r = {"site_id": sid, "construction_year": int(c), "n_pre_years": len(lpre), "n_post_years": len(lpost),
         "dlst_pre": lpre.dlst.mean(), "dlst_post": lpost.dlst.mean(), "ring_lst_pre": lpre.lst_ring.mean(),
         "share_l7": l.share_l7.mean(), "imperv_pre": pre.imperv.mean(), "imperv_post": post.imperv.mean()}
    for k in G: r[k+"_pre"] = pre[k].mean(); r[k+"_post"] = post[k].mean()
    rows.append(r)
S = pd.DataFrame(rows).merge(sites[["site_id","group","region_id","area_m2","cx","cy"]], on="site_id", how="left")
S["dc"] = (S.group=="data_center").astype(int)
S["dlst_change"] = S.dlst_post - S.dlst_pre
S["d_imperv"] = S.imperv_post - S.imperv_pre
S["d_tree"] = S.forest_post - S.forest_pre
S["d_veg"] = (S.crop_pasture_post+S.grass_shrub_post+S.forest_post+S.wetland_post) - (S.crop_pasture_pre+S.grass_shrub_pre+S.forest_pre+S.wetland_pre)
S["log_area"] = np.log(S.area_m2)
S["matched"] = S.site_id.isin(set(pairs.site_id)|set(pairs.control_id)).astype(int)
S.to_csv(os.path.join(OUT, "site_level.csv"), index=False)
print(S.shape, S.groupby("group").size().to_dict(), S.matched.sum())
print(S.groupby("group")[["dlst_change","d_imperv","d_tree","imperv_pre","ring_lst_pre"]].mean().round(2))
print(S.region_id.nunique())
