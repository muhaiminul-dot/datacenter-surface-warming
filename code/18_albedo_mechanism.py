"""Step 18. Surface-property mechanism: Landsat 8/9 albedo, NDVI and LST after construction.

For matched data centers and warehouses that were at least two years past construction in a
2022-2025 summer scene, site-minus-ring albedo, NDVI and LST are taken from the same scenes
(median over scenes). Tests:
  (a) within matched sets, do data center footprints differ from their controls in albedo, NDVI
      or LST? (set fixed effects, SEs clustered by set);
  (b) does site-minus-ring LST follow albedo and NDVI, and does a data center indicator add
      anything once they are known? (OLS with region fixed effects; SEs clustered by region).
Output: results/mechanism/*.csv, mechanism_numbers.json
"""
from __future__ import annotations
import json, os
import numpy as np, pandas as pd
ROOT = os.environ.get("P3ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "data", "processed")
OUT = os.path.join(ROOT, "results", "mechanism"); os.makedirs(OUT, exist_ok=True)


def cluster_ols(y, X, groups, fe=None):
    X = np.asarray(X, float); y = np.asarray(y, float)
    if fe is not None:
        df = pd.DataFrame(np.column_stack([y, X])); df = df - df.groupby(np.asarray(fe)).transform("mean")
        y, X = df.values[:, 0], df.values[:, 1:]
    else:
        X = np.column_stack([np.ones(len(y)), X])
    XtXi = np.linalg.pinv(X.T @ X); b = XtXi @ X.T @ y; e = y - X @ b
    uc, ci = np.unique(groups, return_inverse=True); S = np.zeros((len(uc), X.shape[1]))
    for j in range(X.shape[1]):
        S[:, j] = np.bincount(ci, weights=X[:, j] * e, minlength=len(uc))
    G = len(uc); V = G / (G - 1) * XtXi @ (S.T @ S) @ XtXi
    r2 = 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return b, np.sqrt(np.diag(V)), r2


def main():
    sc = pd.read_csv(os.path.join(D, "landsat_surface_scenes.csv"))
    dates = pd.read_csv(os.path.join(D, "site_dates.csv"))[["site_id", "construction_year", "group", "region_id", "area_m2"]]
    pairs = pd.read_csv(os.path.join(D, "matched_pairs.csv"))
    sc = sc.merge(dates, on="site_id", how="left")
    sc = sc[sc.year >= sc.construction_year + 2]
    for v in ("albedo", "ndvi", "lst"):
        sc[f"d_{v}"] = sc[f"{v}_site"] - sc[f"{v}_ring"]
    S = sc.groupby("site_id").agg(albedo_site=("albedo_site", "median"), albedo_ring=("albedo_ring", "median"), d_albedo=("d_albedo", "median"),
                                  ndvi_site=("ndvi_site", "median"), d_ndvi=("d_ndvi", "median"), d_lst=("d_lst", "median"),
                                  lst_ring=("lst_ring", "median"), n_scenes=("scene", "nunique")).reset_index()
    S = S[S.n_scenes >= 3].merge(dates, on="site_id", how="left"); S["dc"] = (S.group == "data_center").astype(int)
    S.to_csv(os.path.join(OUT, "surface_properties_by_site.csv"), index=False)
    res = {"n_sites": int(len(S)), "n_dc": int(S.dc.sum()), "median_scenes": float(S.n_scenes.median())}
    res["means"] = S.groupby("group")[["albedo_site", "albedo_ring", "d_albedo", "ndvi_site", "d_ndvi", "d_lst"]].mean().round(4).to_dict()
    # (a) matched-set comparison
    st = []
    for sid, g in pairs.groupby("site_id"):
        m = S[S.site_id.isin([sid] + g.control_id.tolist())].copy(); m["set_id"] = sid; st.append(m)
    st = pd.concat(st); st = st[st.groupby("set_id").dc.transform("nunique") == 2]
    comp = []
    for v in ("albedo_site", "d_albedo", "d_ndvi", "d_lst"):
        b, se, _ = cluster_ols(st[v], st[["dc"]], st.set_id.values, fe=st.set_id.values)
        comp.append({"variable": v, "dc_minus_wh": b[0], "se": se[0], "lo": b[0] - 1.96 * se[0], "hi": b[0] + 1.96 * se[0], "n_sets": int(st.set_id.nunique())})
    comp = pd.DataFrame(comp); comp.to_csv(os.path.join(OUT, "matched_surface_comparison.csv"), index=False); res["matched"] = comp.to_dict("records")
    # (b) LST on surface properties
    X1 = S[["d_albedo", "d_ndvi"]].values; X2 = np.column_stack([X1, S.dc.values])
    b1, se1, r21 = cluster_ols(S.d_lst, X1, S.region_id.values, fe=S.region_id.values)
    b2, se2, r22 = cluster_ols(S.d_lst, X2, S.region_id.values, fe=S.region_id.values)
    res["lst_on_surface"] = {"per_0.01_albedo": float(b1[0] * 0.01), "se_per_0.01_albedo": float(se1[0] * 0.01), "per_0.1_ndvi": float(b1[1] * 0.1), "se_per_0.1_ndvi": float(se1[1] * 0.1),
                             "within_r2": float(r21), "dc_given_surface": float(b2[2]), "dc_given_surface_se": float(se2[2]), "within_r2_with_dc": float(r22)}
    b0, se0, r20 = cluster_ols(S.d_lst, S[["dc"]].values, S.region_id.values, fe=S.region_id.values)
    res["lst_on_dc_only"] = {"dc": float(b0[0]), "se": float(se0[0])}
    json.dump(res, open(os.path.join(OUT, "mechanism_numbers.json"), "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
