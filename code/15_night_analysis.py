"""Step 15. Night-time (and daytime) MODIS test: distributed-lag event study of footprint dose.

Unit: 1 km MODIS pixel p, summer of year t. Treatment dose: the share of the pixel covered by
the footprint of a data center (DC) or a warehouse/industrial building (WH) that began
construction in 2007-2023 (Annual NLCD dating, step 02), by event time k = t - construction year
(binned at k <= -4 and k >= 6; k = -2 is the reference):
    X^G_{k,pt} = sum over sites s in group G of frac_ps * 1[k_st = k]
Model:  LST_pt = a_p + g_{region,t} + sum_k b^DC_k X^DC_{k,pt} + sum_k b^WH_k X^WH_{k,pt} + e_pt
a_p : pixel fixed effect (all existing buildings and surfaces); g_{region,t}: region-by-year
effect (weather, sensor drift, regional trends). b_k is the change in pixel LST per unit footprint
share, i.e. the change at a fully covered pixel. Standard errors clustered by study region.
Pooled effect: mean of b_k for k = 0..6 (construction and operation) and for k = 2..6 (operation).
Overpasses: Aqua 01:30 and 13:30, Terra 22:30 and 10:30 local solar time.
Output: results/night/night_event_study.csv, night_pooled.csv, night_numbers.json
"""
from __future__ import annotations
import json, os, sys
import numpy as np, pandas as pd
ROOT = os.environ.get("P3ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MOD = os.environ.get("P3MODIS", os.path.join(ROOT, "data", "modis"))
OUT = os.path.join(ROOT, "results", "night"); os.makedirs(OUT, exist_ok=True)
F, L, REF = 4, 6, -2
KS = [k for k in range(-F, L + 1) if k != REF]
BANDS = {"aqua_night": "Aqua night (01:30)", "terra_night": "Terra night (22:30)", "terra_day": "Terra day (10:30)", "aqua_day": "Aqua day (13:30)",
         "terra_ndiff": "Terra night minus day (22:30 - 10:30)", "aqua_ndiff": "Aqua night minus day (01:30 - 13:30)"}


def demean2(A, g1, g2, tol=1e-8, maxit=200, trend=None):
    """Remove pixel fixed effects (g1; optionally pixel-specific linear trends in `trend`) and
    region-by-year effects (g2) by alternating projections (columns of A)."""
    A = A.astype(float).copy()
    i1 = pd.factorize(g1)[0]; i2 = pd.factorize(g2)[0]; n1, n2 = i1.max() + 1, i2.max() + 1
    c1 = np.bincount(i1, minlength=n1); c2 = np.bincount(i2, minlength=n2)
    if trend is not None:
        tc = trend - (np.bincount(i1, weights=trend, minlength=n1) / c1)[i1]
        stt = np.bincount(i1, weights=tc * tc, minlength=n1); stt[stt == 0] = 1.0
    for it in range(maxit):
        m1 = np.vstack([np.bincount(i1, weights=A[:, j], minlength=n1) for j in range(A.shape[1])]).T / c1[:, None]
        A -= m1[i1]
        mx = np.abs(m1).max()
        if trend is not None:
            bt = np.vstack([np.bincount(i1, weights=A[:, j] * tc, minlength=n1) for j in range(A.shape[1])]).T / stt[:, None]
            A -= bt[i1] * tc[:, None]; mx = max(mx, np.abs(bt).max())
        m2 = np.vstack([np.bincount(i2, weights=A[:, j], minlength=n2) for j in range(A.shape[1])]).T / c2[:, None]
        A -= m2[i2]
        if mx < tol and np.abs(m2).max() < tol:
            break
    return A


def build_dose(panel, fr, dates, groups=("data_center", "warehouse"), gmap=None, lc=None):
    fr = fr.merge(dates[["site_id", "construction_year", "group"]], on="site_id", how="left")
    fr = fr[fr.construction_year.between(2007, 2023)].copy()
    if gmap is not None:
        fr["group"] = fr.site_id.map(gmap).fillna("other")
    pid = pd.Series(np.arange(len(panel.drop_duplicates(["grow", "gcol"]))), index=pd.MultiIndex.from_frame(panel.drop_duplicates(["grow", "gcol"])[["grow", "gcol"]]))
    years = np.sort(panel.year.unique()); yi = {y: i for i, y in enumerate(years)}
    npx = len(pid)
    X = {}
    for g in groups:
        f = fr[fr.group == g]
        idx = pid.reindex(pd.MultiIndex.from_frame(f[["grow", "gcol"]])).values
        ok = ~np.isnan(idx); f = f[ok]; idx = idx[ok].astype(int)
        arr = np.zeros((npx, len(years), len(KS)))
        for y in years:
            k = np.clip(y - f.construction_year.values, -F, L).astype(int)
            for j, kk in enumerate(KS):
                m = k == kk
                if m.any():
                    arr[:, yi[y], j] += np.bincount(idx[m], weights=f.frac.values[m], minlength=npx)
        X[g] = arr
    p_idx = pid.reindex(pd.MultiIndex.from_frame(panel[["grow", "gcol"]])).values.astype(int)
    t_idx = panel.year.map(yi).values
    out = {g: X[g][p_idx, t_idx, :] for g in groups}
    if lc is not None:
        # land-conversion doses: share-weighted change in footprint imperviousness (fraction) and tree cover
        f = fr.copy(); idx = pid.reindex(pd.MultiIndex.from_frame(f[["grow", "gcol"]])).values
        ok = ~np.isnan(idx); f = f[ok]; idx = idx[ok].astype(int)
        LCI = lc.set_index(["site_id", "year"])
        base = lc.merge(f[["site_id", "construction_year"]].drop_duplicates(), on="site_id")
        base = base[(base.year >= base.construction_year - 3) & (base.year <= base.construction_year - 1)].groupby("site_id")[["imperv", "tree"]].mean()
        cov = np.zeros((npx, len(years), 2))
        for y in years:
            yy = min(y, 2024)
            cur = LCI.xs(yy, level="year")[["imperv", "tree"]]
            dimp = (cur.imperv.reindex(f.site_id).values - base.imperv.reindex(f.site_id).values) / 100.0
            dtree = cur.tree.reindex(f.site_id).values - base.tree.reindex(f.site_id).values
            for j, v in enumerate((dimp, dtree)):
                v = np.nan_to_num(v); cov[:, yi[y], j] += np.bincount(idx, weights=f.frac.values * v, minlength=npx)
        out["_lc"] = cov[p_idx, t_idx, :]
    return out, p_idx


def fit(panel, Xd, p_idx, band, min_n=3, cluster="region_id", g_dc="data_center", g_wh="warehouse", trend=False):
    ok = panel[band].notna().values & (panel["n_" + band].values >= min_n)
    y = panel[band].values[ok]
    extra = [Xd[k][ok] for k in Xd if k not in (g_dc, g_wh)]
    X = np.hstack([Xd[g_dc][ok], Xd[g_wh][ok]] + extra)
    nmain = 2 * len(KS)
    keep = np.abs(X).sum(0) > 0
    pix = p_idx[ok]; ry = (panel.region_id.astype(str) + "_" + panel.year.astype(str)).values[ok]
    A = demean2(np.column_stack([y, X[:, keep]]), pix, ry, trend=panel.year.values[ok].astype(float) if trend else None)
    yw, Xw = A[:, 0], A[:, 1:]
    XtXi = np.linalg.pinv(Xw.T @ Xw); b = XtXi @ Xw.T @ yw; e = yw - Xw @ b
    cl = panel[cluster].values[ok]; uc, ci = np.unique(cl, return_inverse=True)
    S = np.zeros((len(uc), Xw.shape[1]))
    for j in range(Xw.shape[1]):
        S[:, j] = np.bincount(ci, weights=Xw[:, j] * e, minlength=len(uc))
    G = len(uc); n, k = Xw.shape
    V = G / (G - 1) * XtXi @ (S.T @ S) @ XtXi
    allnames = [f"DC_{kk}" for kk in KS] + [f"WH_{kk}" for kk in KS] + [f"X{i}" for i in range(X.shape[1] - nmain)]
    names = np.array(allnames)[keep]
    bf = pd.Series(np.nan, index=allnames); bf[names] = b
    Vf = pd.DataFrame(np.nan, index=bf.index, columns=bf.index); Vf.loc[names, names] = V
    return bf, Vf, int(n), int(len(np.unique(pix))), G


def lincomb(bf, Vf, w):
    w = pd.Series(w).reindex(bf.index).fillna(0.0)
    m = w != 0
    est = float(w[m] @ bf[m]); se = float(np.sqrt(w[m] @ Vf.loc[m, m].values @ w[m]))
    return est, se


def main():
    panel = pd.read_csv(os.path.join(MOD, "modis_pixel_panel.csv.gz"))
    fr = pd.read_csv(os.path.join(MOD, "modis_footprint_fractions.csv"))
    dates = pd.read_csv(os.environ.get("P3DATES", os.path.join(ROOT, "data", "processed", "site_dates.csv")))
    panel = panel.sort_values(["grow", "gcol", "year"]).reset_index(drop=True)
    for sat in ("terra", "aqua"):
        panel[f"{sat}_ndiff"] = panel[f"{sat}_night"] - panel[f"{sat}_day"]
        panel[f"n_{sat}_ndiff"] = np.minimum(panel[f"n_{sat}_night"], panel[f"n_{sat}_day"])
    Xd, p_idx = build_dose(panel, fr, dates)
    es, pooled, nums = [], [], {}
    frd = fr.merge(dates[["site_id", "construction_year", "group"]], on="site_id")
    frd = frd[frd.construction_year.between(2007, 2023)]
    for g in ("data_center", "warehouse"):
        pp = frd[frd.group == g].groupby(["grow", "gcol"]).frac.sum()
        nums[f"dose_{g}"] = {"pixels": int(len(pp)), "sum_frac": float(pp.sum()), "pixels_frac_ge_0.2": int((pp >= 0.2).sum()), "max_frac": float(pp.max()), "sites": int(frd[frd.group == g].site_id.nunique())}
    lcp = os.environ.get("P3LC", os.path.join(ROOT, "data", "ml_csv", "landcover_panel.csv"))
    lc = pd.read_csv(lcp); lc = lc[lc.zone == "fp"].copy(); lc["tree"] = lc.filter(regex="lc_forest").sum(axis=1); lc = lc[["site_id", "year", "imperv", "tree"]]
    pairs = pd.read_csv(os.environ.get("P3PAIRS", os.path.join(ROOT, "data", "processed", "matched_pairs.csv")))
    gm = {**{s_: "DCm" for s_ in pairs.site_id.unique()}, **{s_: "WHm" for s_ in pairs.control_id.unique()}}
    specs = {"all": dict(X=build_dose(panel, fr, dates), g=("data_center", "warehouse"), trend=False),
             "all_lc": dict(X=build_dose(panel, fr, dates, lc=lc), g=("data_center", "warehouse"), trend=False),
             "all_lc_trend": dict(X=None, g=("data_center", "warehouse"), trend=True),
             "matched_lc": dict(X=build_dose(panel, fr, dates, groups=("DCm", "WHm", "other"), gmap=gm, lc=lc), g=("DCm", "WHm"), trend=False)}
    specs["all_lc_trend"]["X"] = specs["all_lc"]["X"]
    for spec, cfg in specs.items():
        Xd, p_idx = cfg["X"]
        for band, lab in BANDS.items():
            if band not in panel:
                continue
            bf, Vf, n, npx, G = fit(panel, Xd, p_idx, band, g_dc=cfg["g"][0], g_wh=cfg["g"][1], trend=cfg["trend"])
            for kk in KS:
                for g in ("DC", "WH"):
                    nm = f"{g}_{kk}"; es.append({"spec": spec, "band": band, "group": g, "k": kk, "coef": bf[nm], "se": float(np.sqrt(Vf.loc[nm, nm])) if np.isfinite(bf[nm]) else np.nan})
                est, se = lincomb(bf, Vf, {f"DC_{kk}": 1, f"WH_{kk}": -1}); es.append({"spec": spec, "band": band, "group": "DC-WH", "k": kk, "coef": est, "se": se})
            for win, ks in (("k0_6", range(0, L + 1)), ("k2_6", range(2, L + 1)), ("pre_k-4_-3", (-4, -3))):
                ks = list(ks); w = 1 / len(ks)
                for g, wt in (("DC", {f"DC_{k}": w for k in ks}), ("WH", {f"WH_{k}": w for k in ks}),
                              ("DC-WH", {**{f"DC_{k}": w for k in ks}, **{f"WH_{k}": -w for k in ks}})):
                    est, se = lincomb(bf, Vf, wt)
                    pooled.append({"spec": spec, "band": band, "label": lab, "window": win, "group": g, "est": est, "se": se, "lo": est - 1.96 * se, "hi": est + 1.96 * se, "n_obs": n, "n_pixels": npx, "n_regions": G})
            print(spec, band, [(r["group"], round(r["est"], 2), round(r["se"], 2)) for r in pooled if r["spec"] == spec and r["band"] == band and r["window"] == "k2_6"], flush=True)
    pd.DataFrame(es).to_csv(os.path.join(OUT, "night_event_study.csv"), index=False)
    P = pd.DataFrame(pooled); P.to_csv(os.path.join(OUT, "night_pooled.csv"), index=False)
    nums["pooled"] = P.to_dict("records")
    json.dump(nums, open(os.path.join(OUT, "night_numbers.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
