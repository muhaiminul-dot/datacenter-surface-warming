"""Step 5. Event-study difference-in-differences.

Units: data centers and their matched warehouses. Event time k = year - construction_year.
Model (stacked by matched set, outcome relative to each unit's own pre-construction mean):
    Y*_ik = c + set_FE + sum_k b_k 1[k] + sum_k d_k 1[k] * DC_i + e_ik
b_k : warming path shared by all large new buildings (land-cover effect)
d_k : extra warming at data centers beyond matched warehouses (candidate waste-heat effect)
The reference year is event_study.reference (default -2: data-center sites are cleared in
the year before imperviousness jumps, so k = -1 is estimated as an anticipation year).
The baseline is k = -4..-3; leads before the reference test for pre-trends. Standard errors clustered by site.
Outcomes: dLST (site minus ring), imperv_mean, tree fraction. Main dLST specification adds the
change in footprint imperviousness and tree cover (relative to the unit's own pre-construction
mean) as time-varying covariates, so d_k is the data-center excess at equal land conversion.

Output : results/tables/event_study_<outcome>.csv, results/tables/did_summary.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from common import get_logger, load_config, p, require

log = get_logger("event_study")


def build_stack(cfg) -> pd.DataFrame:
    proc = p(cfg, "processed")
    pairs = pd.read_csv(require(proc / "matched_pairs.csv", "run 03"))
    dates = pd.read_csv(proc / "site_dates.csv")[["site_id", "construction_year"]]
    lst = pd.read_parquet(require(proc / "lst_annual.parquet", "run 04"))
    lc = pd.read_parquet(proc / "landcover_panel.parquet")
    lc = lc[lc.zone == "fp"].copy()
    lc["tree_frac"] = lc.filter(regex="lc_forest").sum(axis=1)
    lc = lc.rename(columns={"imperv": "imperv_mean"})
    panel = lst.merge(lc[["site_id", "year", "imperv_mean", "tree_frac"]], on=["site_id", "year"], how="left")
    panel = panel.merge(dates, on="site_id", how="left")

    stacks = []
    for sid, g in pairs.groupby("site_id"):
        members = [sid] + g.control_id.tolist()
        s = panel[panel.site_id.isin(members)].copy()
        s["set_id"] = sid
        s["dc"] = (s.site_id == sid).astype(int)
        stacks.append(s)
    st = pd.concat(stacks, ignore_index=True).dropna(subset=["construction_year"])
    st["k"] = (st.year - st.construction_year).astype(int)
    st["unit"] = st.set_id + "_" + st.site_id
    return st


def fit(st: pd.DataFrame, y: str, cfg, covars: list | None = None):
    """Event-time estimator, identified by construction.

    Each unit's outcome is expressed relative to its own pre-construction mean (k = -F..-2),
    which removes site-level differences. Regional weather and climate trends are already
    removed for LST because the outcome is site minus surrounding ring. Event-time endpoints
    are binned. Regression:  Y*_ik = c + sum_k b_k 1[k] + sum_k d_k 1[k] * DC + set FE + e
    with k = -1 as the reference, standard errors clustered by site.
    """
    F, L = cfg["event_study"]["leads"], cfg["event_study"]["lags"]
    REF = cfg["event_study"].get("reference", -1)  # omitted event year
    covars = covars or []
    d = st.dropna(subset=[y] + covars).copy()
    d["kb"] = d.k.clip(-F, L)
    pre = d[d.kb.between(-F, min(REF - 1, -2))].groupby("unit")[[y] + covars].mean().add_suffix("_base")
    d = d.join(pre, on="unit").dropna(subset=[f"{y}_base"])
    d["ystar"] = d[y] - d[f"{y}_base"]
    for c in covars:  # covariates expressed the same way: change from own pre-construction mean
        d[f"{c}_chg"] = d[c] - d[f"{c}_base"]
    ks = [k for k in range(-F, L + 1) if k != REF]
    for k in ks:
        tag = f"m{abs(k)}" if k < 0 else f"p{k}"
        d[f"E_{tag}"] = (d.kb == k).astype(int)
        d[f"D_{tag}"] = d[f"E_{tag}"] * d.dc
    terms = [c for c in d.columns if c.startswith(("E_", "D_"))]
    form = "ystar ~ " + " + ".join(terms + [f"{c}_chg" for c in covars]) + " + C(set_id)"
    m = smf.ols(form, data=d).fit(cov_type="cluster", cov_kwds={"groups": d["site_id"]})
    rows = []
    for t in terms:
        kind, tag = t.split("_")
        k = -int(tag[1:]) if tag[0] == "m" else int(tag[1:])
        ci = m.conf_int().loc[t]
        rows.append({"outcome": y, "term": "all_new_buildings" if kind == "E" else "dc_minus_warehouse",
                     "k": k, "coef": m.params[t], "se": m.bse[t], "lo": ci[0], "hi": ci[1], "p": m.pvalues[t]})
    res = pd.DataFrame(rows).sort_values(["term", "k"])
    post = [t for t in terms if t.startswith("D_p")]
    pre = [t for t in terms if t.startswith("D_m") and -int(t.split("_")[1][1:]) < REF]
    w = " + ".join(f"{1/len(post):.6f}*{t}" for t in post)
    tt = m.t_test(f"{w} = 0")
    ci = tt.conf_int()[0]
    pre_p = float(m.f_test(", ".join(f"{t} = 0" for t in pre)).pvalue) if pre else np.nan
    summary = {"outcome": y, "n_obs": int(m.nobs), "n_dc": int(d[d.dc == 1].site_id.nunique()),
               "n_controls": int(d[d.dc == 0].site_id.nunique()),
               "mean_post_dc_minus_wh": float(tt.effect[0]), "se": float(tt.sd[0][0]),
               "ci_lo": float(ci[0]), "ci_hi": float(ci[1]), "p": float(tt.pvalue),
               "pretrend_joint_p": pre_p}
    return res, summary


def main():
    cfg = load_config()
    proc = p(cfg, "processed")
    st = build_stack(cfg)
    out = p(cfg, "results") / "tables"
    out.mkdir(parents=True, exist_ok=True)
    sums = []

    def run(df, y, label, save=None, covars=None):
        if df.dc.nunique() < 2 or df[df.dc == 1].site_id.nunique() < 5:
            log.warning("skip %s: too few units", label)
            return
        try:
            res, s = fit(df, y, cfg, covars)
        except Exception as e:  # e.g. a subgroup without enough variation
            log.warning("skip %s: %s", label, e)
            return
        s["spec"] = label
        sums.append(s)
        if save:
            res.to_csv(out / f"event_study_{save}.csv", index=False)
        log.info("%-28s %s", label, {k: round(v, 3) if isinstance(v, float) else v for k, v in s.items() if k != "spec"})

    LC = ["imperv_mean", "tree_frac"]
    for y in ["dlst", "imperv_mean", "tree_frac"]:
        run(st, y, f"unadjusted:{y}", save=y)
    run(st, "dlst", "main: land-cover adjusted", save="dlst_lcadj", covars=LC)
    # completed sites: footprint >= 50 % impervious in every year from k = +2 on
    post = st[st.k >= 2].groupby("site_id").imperv_mean.min()
    done = set(post[post >= 50].index)
    comp = st[st.site_id.isin(done)]
    comp = comp[comp.set_id.isin(done)]
    run(comp, "dlst", "completed sites, unadjusted", save="dlst_completed")
    run(comp, "imperv_mean", "completed sites: imperviousness")
    # robustness (outcome dLST unless stated)
    run(st.assign(dlst=st.dlstA), "dlst", "ring 0.5-1 km", save="dlst_ringA", covars=LC)
    run(st.assign(dlst=st.dlstB), "dlst", "ring 2-3 km", save="dlst_ringB", covars=LC)
    run(st[st.share_l7.fillna(0) < 0.5], "dlst", "no Landsat 7 years", covars=LC)
    nearest = pd.read_csv(proc / "matched_pairs.csv").query("rank == 0").set_index("site_id").control_id
    run(st[(st.dc == 1) | (st.set_id.map(nearest) == st.site_id)], "dlst", "nearest control only", covars=LC)
    alt = pd.read_csv(proc / "site_dates.csv").set_index("site_id")
    for col in ("cy_10pp", "cy_20pp"):
        d = st.copy()
        d["construction_year"] = d.site_id.map(alt[col])
        d = d.dropna(subset=["construction_year"])
        d["k"] = (d.year - d.construction_year).astype(int)
        run(d, "dlst", f"dating threshold {col[3:5]} pp", covars=LC)
    d = st.copy()
    d["k"] = d.k + 3  # pretend construction happened 3 years earlier
    d = d[d.year < d.construction_year]  # use only true pre-construction years
    run(d, "dlst", "placebo: dates 3 yr early", covars=LC)
    # heterogeneity (sets defined by the data center; controls follow their set)
    dates = pd.read_csv(proc / "site_dates.csv").set_index("site_id")
    area = st.set_id.map(dates.area_m2)
    run(st[area >= 50_000], "dlst", "subgroup: footprint >= 5 ha", covars=LC)
    run(st[area < 50_000], "dlst", "subgroup: footprint < 5 ha", covars=LC)
    cyset = st.set_id.map(dates.construction_year)
    run(st[cyset >= 2017], "dlst", "subgroup: built 2017-2023", covars=LC)
    run(st[cyset < 2017], "dlst", "subgroup: built 2010-2016", covars=LC)
    nova = st.set_id.map(dates.region_id) == "R060"
    run(st[nova], "dlst", "subgroup: Northern Virginia", covars=LC)
    run(st[~nova], "dlst", "subgroup: outside N. Virginia", covars=LC)
    pd.DataFrame(sums).to_csv(out / "did_summary.csv", index=False)
    # raw unit-level change in site-minus-ring LST: mean of k >= 1 minus mean of k <= -2
    u = st.drop_duplicates(["site_id", "year"])
    raw = u.groupby("site_id").apply(lambda d: pd.Series({
        "dc": str(d.name).startswith("DC"), "dlst_pre": d[d.k <= -2].dlst.mean(), "dlst_post": d[d.k >= 1].dlst.mean(),
        "imperv_pre": d[d.k <= -2].imperv_mean.mean(), "imperv_post": d[d.k >= 1].imperv_mean.mean()}))
    raw["dlst_change"] = raw.dlst_post - raw.dlst_pre
    tab = raw.groupby("dc").agg(n=("dlst_change", "count"), dlst_pre_mean=("dlst_pre", "mean"),
                                dlst_post_mean=("dlst_post", "mean"), change_mean=("dlst_change", "mean"),
                                change_median=("dlst_change", "median"), change_sd=("dlst_change", "std"),
                                imperv_pre=("imperv_pre", "mean"), imperv_post=("imperv_post", "mean"))
    tab.index = tab.index.map({True: "data_center", False: "warehouse"})
    tab.to_csv(out / "raw_lst_change_by_group.csv")


if __name__ == "__main__":
    main()
