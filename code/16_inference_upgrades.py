"""Step 16. Inference upgrades for the main event study (numpy re-implementation of step 05).

1. Replicates the main land-cover-adjusted event study (set fixed effects, k = -2 reference,
   baseline k <= -3, site-clustered SEs) and checks it against results/tables/did_summary.csv.
2. Standard errors clustered by study region (spatial dependence) and a wild cluster
   bootstrap by region (Rademacher, 999 draws).
3. Randomization inference: within each matched set the data center label is reassigned at
   random among the set's members (999 permutations).
4. Equivalence (TOST) at margins of 0.5, 1.0 and 2.0 degC; minimum detectable effect at 80 %
   power; leave-one-region-out estimates.
5. Dose-response: interaction of the data center excess with footprint area and with years
   since construction.
Output: results/inference/*.csv, inference_numbers.json
"""
from __future__ import annotations
import json, os
import numpy as np, pandas as pd
from scipy import stats
ROOT = os.environ.get("P3ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "data") + os.sep
OUT = os.path.join(ROOT, "results", "inference"); os.makedirs(OUT, exist_ok=True)
F, L, REF = 4, 6, -2
RNG = np.random.default_rng(2026)


def build_stack():
    pairs = pd.read_csv(D + "processed/matched_pairs.csv")
    dates = pd.read_csv(D + "processed/site_dates.csv")[["site_id", "construction_year", "region_id", "area_m2"]]
    lst = pd.read_csv(D + "ml_csv/lst_annual.csv")
    lc = pd.read_csv(D + "ml_csv/landcover_panel.csv"); lc = lc[lc.zone == "fp"].copy()
    lc["tree_frac"] = lc.filter(regex="lc_forest").sum(axis=1); lc = lc.rename(columns={"imperv": "imperv_mean"})
    panel = lst.merge(lc[["site_id", "year", "imperv_mean", "tree_frac"]], on=["site_id", "year"], how="left").merge(dates, on="site_id", how="left")
    st = []
    for sid, g in pairs.groupby("site_id"):
        s = panel[panel.site_id.isin([sid] + g.control_id.tolist())].copy(); s["set_id"] = sid; s["dc"] = (s.site_id == sid).astype(int); st.append(s)
    st = pd.concat(st, ignore_index=True).dropna(subset=["construction_year"])
    st["k"] = (st.year - st.construction_year).astype(int); st["unit"] = st.set_id + "_" + st.site_id
    st["set_region"] = st.set_id.map(dates.set_index("site_id").region_id)
    st["set_area"] = st.set_id.map(dates.set_index("site_id").area_m2)
    return st


def prep(st, y="dlst", covars=("imperv_mean", "tree_frac")):
    covars = list(covars)
    d = st.dropna(subset=[y] + covars).copy(); d["kb"] = d.k.clip(-F, L)
    pre = d[d.kb.between(-F, REF - 1)].groupby("unit")[[y] + covars].mean().add_suffix("_base")
    d = d.join(pre, on="unit").dropna(subset=[f"{y}_base"]); d["ystar"] = d[y] - d[f"{y}_base"]
    for c in covars:
        d[f"{c}_chg"] = d[c] - d[f"{c}_base"]
    return d.reset_index(drop=True)


def design(d, covars=("imperv_mean", "tree_frac"), dc_col="dc", extra=None):
    ks = [k for k in range(-F, L + 1) if k != REF]
    E = np.column_stack([(d.kb == k).values.astype(float) for k in ks])
    Dm = E * d[dc_col].values[:, None]
    cols = [E, Dm] + [d[[f"{c}_chg" for c in covars]].values] if covars else [E, Dm]
    if extra is not None:
        cols.append(extra)
    X = np.column_stack(cols)
    names = [f"E{k}" for k in ks] + [f"D{k}" for k in ks] + [f"{c}_chg" for c in covars] + ([f"x{i}" for i in range(extra.shape[1])] if extra is not None else [])
    return X, names, ks


def within(A, g):
    """Demean columns of A within groups g (set fixed effects)."""
    df = pd.DataFrame(A); return (df - df.groupby(g).transform("mean")).values


def ols(d, covars=("imperv_mean", "tree_frac"), dc_col="dc", extra=None, cluster="site_id", y="ystar"):
    X, names, ks = design(d, covars, dc_col, extra)
    g = d.set_id.values
    Xw = within(X, g); yw = within(d[[y]].values, g)[:, 0]
    keep = Xw.std(0) > 1e-12; Xw = Xw[:, keep]; names = [n for n, k in zip(names, keep) if k]
    XtX_inv = np.linalg.pinv(Xw.T @ Xw); b = XtX_inv @ Xw.T @ yw; e = yw - Xw @ b
    cl = d[cluster].values; G = len(np.unique(cl)); n, kx = Xw.shape
    kfe = len(np.unique(g))
    meat = np.zeros((kx, kx))
    for c_ in np.unique(cl):
        idx = cl == c_; s = Xw[idx].T @ e[idx]; meat += np.outer(s, s)
    adj = G / (G - 1) * (n - 1) / (n - kx - kfe)
    V = adj * XtX_inv @ meat @ XtX_inv
    post = [i for i, nm in enumerate(names) if nm.startswith("D") and int(nm[1:]) >= 0]
    w = np.zeros(len(names)); w[post] = 1 / len(post)
    est = float(w @ b); se = float(np.sqrt(w @ V @ w))
    return {"est": est, "se": se, "b": b, "V": V, "names": names, "w": w, "Xw": Xw, "yw": yw, "e": e, "XtX_inv": XtX_inv, "G": G}


def main():
    st = build_stack(); d = prep(st)
    ref = pd.read_csv(os.path.join(ROOT, "results", "tables", "did_summary.csv"))
    main_ref = ref[ref.spec == "main: land-cover adjusted"].iloc[0]
    r_site = ols(d, cluster="site_id"); r_reg = ols(d, cluster="set_region")
    tcrit = stats.norm.ppf(0.975)
    res = {"replication": {"est": r_site["est"], "se": r_site["se"], "ref_est": float(main_ref.mean_post_dc_minus_wh), "ref_se": float(main_ref.se),
                           "n_obs": int(len(d)), "n_dc": int(d[d.dc == 1].site_id.nunique()), "n_controls": int(d[d.dc == 0].site_id.nunique())}}
    res["region_cluster"] = {"est": r_reg["est"], "se": r_reg["se"], "lo": r_reg["est"] - tcrit * r_reg["se"], "hi": r_reg["est"] + tcrit * r_reg["se"], "n_regions": r_reg["G"]}
    print(res)
    # wild cluster bootstrap by region, null imposed (restricted residuals), Rademacher weights
    Xw, yw, w = r_reg["Xw"], r_reg["yw"], r_reg["w"]; cl = d.set_region.values; ucl = np.unique(cl)
    # restricted model: impose w'b = 0 via projection
    XtX_inv = r_reg["XtX_inv"]; b = r_reg["b"]
    br = b - XtX_inv @ w * (w @ b) / (w @ XtX_inv @ w)
    er = yw - Xw @ br; fit_r = Xw @ br
    idx_of = {c: np.where(cl == c)[0] for c in ucl}
    t_obs = r_reg["est"] / r_reg["se"]; tb = []
    def tstat(ystar):
        bb = XtX_inv @ Xw.T @ ystar; e = ystar - Xw @ bb
        meat = np.zeros((Xw.shape[1],) * 2)
        for c in ucl:
            ii = idx_of[c]; s = Xw[ii].T @ e[ii]; meat += np.outer(s, s)
        V = XtX_inv @ meat @ XtX_inv; return (w @ bb) / np.sqrt(w @ V @ w)
    for _ in range(999):
        s = RNG.choice([-1.0, 1.0], len(ucl)); m = np.zeros(len(yw))
        for c, sg in zip(ucl, s): m[idx_of[c]] = sg
        tb.append(tstat(fit_r + er * m))
    tb = np.array(tb); res["wild_bootstrap_region"] = {"p": float(np.mean(np.abs(tb) >= abs(t_obs))), "draws": 999}
    # bootstrap-t CI by inverting: use percentile of |t|
    q = np.quantile(np.abs(tb), 0.95); res["wild_bootstrap_region"].update(lo=r_reg["est"] - q * r_reg["se"], hi=r_reg["est"] + q * r_reg["se"])
    print(res["wild_bootstrap_region"])
    # randomization inference: permute DC label within sets
    sets = d.groupby("set_id").site_id.unique().to_dict(); perm = []
    for _ in range(999):
        newdc = {s: RNG.choice(m) for s, m in sets.items()}
        d["dc_perm"] = (d.site_id.values == d.set_id.map(newdc).values).astype(int)
        perm.append(ols(d, dc_col="dc_perm")["est"])
    perm = np.array(perm); res["randomization"] = {"p_two_sided": float(np.mean(np.abs(perm) >= abs(r_site["est"]))), "perm_sd": float(perm.std()),
                                                   "perm_q025": float(np.quantile(perm, 0.025)), "perm_q975": float(np.quantile(perm, 0.975)), "draws": 999}
    print(res["randomization"])
    # equivalence (TOST) and minimum detectable effect, for site and region clustering
    eq = []
    for lab, r in (("site", r_site), ("region", r_reg)):
        for m in (0.5, 1.0, 1.5, 2.0):
            p1 = 1 - stats.norm.cdf((r["est"] + m) / r["se"]); p2 = stats.norm.cdf((r["est"] - m) / r["se"])
            eq.append({"cluster": lab, "margin": m, "p_tost": float(max(p1, p2)), "ci90_lo": r["est"] - 1.645 * r["se"], "ci90_hi": r["est"] + 1.645 * r["se"]})
        res[f"mde80_{lab}"] = float((stats.norm.ppf(0.975) + stats.norm.ppf(0.8)) * r["se"])
        res[f"power_2C_{lab}"] = float(1 - stats.norm.cdf(1.96 - 2.0 / r["se"]) + stats.norm.cdf(-1.96 - 2.0 / r["se"]))
    pd.DataFrame(eq).to_csv(os.path.join(OUT, "equivalence_tests.csv"), index=False); res["equivalence"] = eq
    # leave one region out
    loro = []
    for rg in sorted(d.set_region.unique()):
        dd = d[d.set_region != rg].reset_index(drop=True)
        r = ols(dd); loro.append({"left_out": rg, "est": r["est"], "se": r["se"], "n_dc": int(dd[dd.dc == 1].site_id.nunique())})
    loro = pd.DataFrame(loro); loro.to_csv(os.path.join(OUT, "leave_one_region_out.csv"), index=False)
    res["loro"] = {"min": float(loro.est.min()), "max": float(loro.est.max()), "min_region": loro.loc[loro.est.idxmin(), "left_out"], "max_region": loro.loc[loro.est.idxmax(), "left_out"]}
    print(res["loro"])
    # dose-response: post-period DC excess x log footprint area (z) and x years since construction
    post = (d.kb >= 0).values.astype(float); za = ((np.log(d.set_area) - np.log(d.set_area).mean()) / np.log(d.set_area).std()).values
    ex = np.column_stack([post * za, post * d.dc.values * za, post * d.kb.clip(0, L).values, post * d.dc.values * d.kb.clip(0, L).values])
    rx = ols(d, extra=ex); nm = rx["names"]
    def coef(nmx):
        i = nm.index(nmx); return float(rx["b"][i]), float(np.sqrt(rx["V"][i, i]))
    res["dose"] = {"dc_x_logarea_per_sd": coef("x1"), "dc_x_years_since": coef("x3")}
    print(res["dose"])
    json.dump(res, open(os.path.join(OUT, "inference_numbers.json"), "w"), indent=1, default=float)
    pd.DataFrame({"perm_est": perm}).to_csv(os.path.join(OUT, "randomization_draws.csv"), index=False)


if __name__ == "__main__":
    main()
