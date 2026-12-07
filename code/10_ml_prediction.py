"""Step 10. Machine-learning analyses: prediction, attribution, debiased ML and siting scenarios.

Input : site-level table built from lst_annual, landcover_panel and site_dates (sites that began
        construction 2010-2023 with >= 2 Landsat summers before (k <= -2) and after (k >= 1)).
Parts
  A. Predicting post-construction warming. Target: change in summer footprint-minus-ring LST
     (mean k >= 1 minus mean k <= -2). Ridge, random forest and gradient boosting, evaluated with
     leave-region-out cross-validation (grouped by study region, repeated 10x). Each model is fitted
     with and without a data-center indicator; the paired difference in out-of-region error tests
     whether knowing that a building is a data center improves prediction.
  B. Attribution. Permutation importance on held-out regions and Shapley values (Monte Carlo
     permutation estimator, interventional) for the random forest.
  C. Double/debiased machine learning (partially linear model, cross-fitted by region) for the
     data-center effect, with random-forest and gradient-boosting nuisance models, plus a best
     linear projection of the doubly robust score on site moderators (heterogeneity test).
  D. Siting scenarios. The land-only model predicts warming, and the NRCS curve-number method
     gives runoff, for each data center under its actual pre-construction land cover and under
     brownfield and cropland counterfactuals.
Output: results/ml/*.csv, results/figures/fig7_ml_*.png, figS3_ml_*.png
"""
from __future__ import annotations
import json, os, sys, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, mean_absolute_error
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("P3ROOT", os.path.dirname(HERE))
SITE = os.environ.get("P3SITE", os.path.join(ROOT, "results", "ml", "site_level.csv"))
OUT = os.path.join(ROOT, "results", "ml"); os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(42)

S = pd.read_csv(SITE)
LAND = ["imperv_pre", "d_imperv", "crop_pasture_pre", "grass_shrub_pre", "forest_pre", "wetland_pre", "developed_pre",
        "d_tree", "d_veg", "log_area", "construction_year", "cy", "cx", "ring_lst_pre", "share_l7"]
PRE = ["imperv_pre", "crop_pasture_pre", "grass_shrub_pre", "forest_pre", "wetland_pre", "developed_pre",
       "log_area", "construction_year", "cy", "cx", "ring_lst_pre", "dlst_pre", "share_l7"]
LABEL = {"imperv_pre": "Imperviousness before", "d_imperv": "Change in imperviousness", "crop_pasture_pre": "Crop/pasture before",
         "grass_shrub_pre": "Grass/shrub before", "forest_pre": "Forest before", "wetland_pre": "Wetland before",
         "developed_pre": "Developed before", "d_tree": "Change in tree cover", "d_veg": "Change in vegetated share",
         "log_area": "Footprint area (log)", "construction_year": "Construction year", "cy": "Latitude", "cx": "Longitude",
         "ring_lst_pre": "Background summer LST", "dlst_pre": "Site-ring LST before", "share_l7": "Landsat 7 share", "dc": "Data center (yes/no)"}
y = S.dlst_change.values; grp = S.region_id.values; D = S.dc.values

def models():
    return {"Ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30))),
            "Random forest": RandomForestRegressor(n_estimators=500, min_samples_leaf=5, max_features=0.5, n_jobs=-1, random_state=0),
            "Gradient boosting": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=10, l2_regularization=1.0, random_state=0)}

def group_folds(seed, k=5):
    regs = np.unique(grp); r = np.random.default_rng(seed).permutation(regs)
    fold_of = {g: i % k for i, g in enumerate(r)}
    f = np.array([fold_of[g] for g in grp])
    return [(np.where(f != i)[0], np.where(f == i)[0]) for i in range(k)]

# ---------------- A. prediction with and without the DC flag ----------------
REPS = int(os.environ.get("P3REPS", 10))
recs, oof_store = [], {}
for name in models():
    for feats, tag in [(LAND, "land"), (LAND + ["dc"], "land+dc")]:
        X = S[feats].values
        for rep in range(REPS):
            pred = np.zeros(len(y))
            for tr, te in group_folds(rep):
                m = models()[name]; m.fit(X[tr], y[tr]); pred[te] = m.predict(X[te])
            recs.append({"model": name, "features": tag, "rep": rep, "r2": r2_score(y, pred), "mae": mean_absolute_error(y, pred),
                         "rmse": float(np.sqrt(np.mean((y - pred) ** 2)))})
            if rep == 0: oof_store[(name, tag)] = pred
A = pd.DataFrame(recs)
base = A[A.features == "land"].set_index(["model", "rep"]); wdc = A[A.features == "land+dc"].set_index(["model", "rep"])
perf = A.groupby(["model", "features"]).agg(r2=("r2", "mean"), r2_sd=("r2", "std"), mae=("mae", "mean"), rmse=("rmse", "mean")).reset_index()
gain = (wdc[["r2", "mae"]] - base[["r2", "mae"]]).groupby("model").agg(["mean", "std", "min", "max"])
gain.columns = ["_".join(c) for c in gain.columns]
perf.to_csv(os.path.join(OUT, "ml_performance.csv"), index=False); gain.to_csv(os.path.join(OUT, "ml_dc_flag_gain.csv"))
null = {"mean_dlst_change": float(y.mean()), "sd": float(y.std()), "n_sites": int(len(y)), "n_dc": int(D.sum()), "n_regions": int(len(np.unique(grp)))}
print(perf.round(3)); print(gain.round(4))

# ---------------- B. attribution: permutation importance + Shapley (random forest) ----------------
feats = LAND + ["dc"]; X = S[feats].values
imp = {f: [] for f in feats}
for rep in range(3):
    for tr, te in group_folds(100 + rep):
        m = models()["Random forest"]; m.fit(X[tr], y[tr]); base_mae = mean_absolute_error(y[te], m.predict(X[te]))
        for j, f in enumerate(feats):
            for _ in range(5):
                Xp = X[te].copy(); Xp[:, j] = RNG.permutation(Xp[:, j])
                imp[f].append(mean_absolute_error(y[te], m.predict(Xp)) - base_mae)
PI = pd.DataFrame({"feature": feats, "label": [LABEL[f] for f in feats], "perm_importance_mae": [np.mean(imp[f]) for f in feats],
                   "sd": [np.std(imp[f]) for f in feats]}).sort_values("perm_importance_mae", ascending=False)
PI.to_csv(os.path.join(OUT, "ml_permutation_importance.csv"), index=False); print(PI.round(3))
GROUPS = {"Land conversion": ["imperv_pre", "d_imperv", "crop_pasture_pre", "grass_shrub_pre", "forest_pre", "wetland_pre", "developed_pre", "d_tree", "d_veg"],
          "Climate and location": ["ring_lst_pre", "cy", "cx"], "Site size, timing, sensor": ["log_area", "construction_year", "share_l7"], "Data center (yes/no)": ["dc"]}
gimp = {g: [] for g in GROUPS}
for rep in range(3):
    for tr, te in group_folds(200 + rep):
        m = models()["Random forest"]; m.fit(X[tr], y[tr]); base_mae = mean_absolute_error(y[te], m.predict(X[te]))
        for g, cols in GROUPS.items():
            js = [feats.index(c) for c in cols]
            for _ in range(5):
                Xp = X[te].copy(); perm = RNG.permutation(len(te)); Xp[:, js] = Xp[perm][:, js]
                gimp[g].append(mean_absolute_error(y[te], m.predict(Xp)) - base_mae)
GPI = pd.DataFrame({"group": list(GROUPS), "perm_importance_mae": [np.mean(gimp[g]) for g in GROUPS], "sd": [np.std(gimp[g]) for g in GROUPS]})
GPI.to_csv(os.path.join(OUT, "ml_group_importance.csv"), index=False); print(GPI.round(3))

rf = models()["Random forest"]; rf.fit(X, y)
M = int(os.environ.get("P3SHAPM", 60)); n, p = X.shape
phi = np.zeros((n, p))
for _ in range(M):
    order = RNG.permutation(p); bg = X[RNG.integers(0, n, n)]
    cur = bg.copy(); prev = rf.predict(cur)
    for j in order:
        cur[:, j] = X[:, j]; new = rf.predict(cur); phi[:, j] += new - prev; prev = new
phi /= M
SH = pd.DataFrame(phi, columns=feats); SH.insert(0, "site_id", S.site_id.values); SH.to_csv(os.path.join(OUT, "ml_shapley_values.csv"), index=False)
shap_imp = pd.DataFrame({"feature": feats, "label": [LABEL[f] for f in feats], "mean_abs_shapley": np.abs(phi).mean(0)}).sort_values("mean_abs_shapley", ascending=False)
shap_imp.to_csv(os.path.join(OUT, "ml_shapley_importance.csv"), index=False)
check = float(np.abs(phi.sum(1) + rf.predict(X).mean() - rf.predict(X)).mean())

# ---------------- C. double/debiased ML ----------------
def dml(xcols, learner, seeds=20):
    Xc = S[xcols].values; th, se = [], []
    for s in range(seeds):
        ry, rd = np.zeros(n), np.zeros(n)
        for tr, te in group_folds(500 + s):
            if learner == "rf":
                my = RandomForestRegressor(n_estimators=400, min_samples_leaf=5, max_features=0.5, n_jobs=-1, random_state=s)
                md = RandomForestClassifier(n_estimators=400, min_samples_leaf=5, max_features=0.5, n_jobs=-1, random_state=s)
            else:
                my = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=10, random_state=s)
                md = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=10, random_state=s)
            my.fit(Xc[tr], y[tr]); md.fit(Xc[tr], D[tr])
            ry[te] = y[te] - my.predict(Xc[te]); rd[te] = D[te] - np.clip(md.predict_proba(Xc[te])[:, 1], 0.02, 0.98)
        t = (rd * ry).sum() / (rd ** 2).sum(); psi = (ry - t * rd) * rd / (rd ** 2).mean()
        cl = pd.Series(psi).groupby(grp).sum().values  # cluster by region
        th.append(t); se.append(np.sqrt((cl ** 2).sum()) / n)
    th, se = np.array(th), np.array(se)
    t = np.median(th); s_ = np.median(np.sqrt(se ** 2 + (th - t) ** 2))  # median aggregation (Chernozhukov et al., 2018)
    return t, s_
DML = []
for xcols, lab in [(LAND, "land-cover adjusted (incl. change in imperviousness and tree cover)"), (PRE, "pre-construction covariates only")]:
    for learner in ["rf", "gb"]:
        t, s_ = dml(xcols, learner, seeds=int(os.environ.get("P3DMLSEEDS", 20)))
        DML.append({"controls": lab, "learner": {"rf": "Random forest", "gb": "Gradient boosting"}[learner], "theta": t, "se": s_,
                    "lo": t - 1.96 * s_, "hi": t + 1.96 * s_, "n": n, "n_dc": int(D.sum())})
DML = pd.DataFrame(DML); DML.to_csv(os.path.join(OUT, "ml_dml_effect.csv"), index=False); print(DML.round(3))

# best linear projection of the doubly robust (AIPW) score on moderators
Xc = S[LAND].values; mu0, mu1, e = np.zeros(n), np.zeros(n), np.zeros(n)
for tr, te in group_folds(900):
    for dv, arr in [(0, mu0), (1, mu1)]:
        idx = tr[D[tr] == dv]; m = RandomForestRegressor(n_estimators=400, min_samples_leaf=5, max_features=0.5, n_jobs=-1, random_state=1)
        m.fit(Xc[idx], y[idx]); arr[te] = m.predict(Xc[te])
    c = RandomForestClassifier(n_estimators=400, min_samples_leaf=5, max_features=0.5, n_jobs=-1, random_state=1); c.fit(Xc[tr], D[tr])
    e[te] = np.clip(c.predict_proba(Xc[te])[:, 1], 0.05, 0.95)
score = mu1 - mu0 + D * (y - mu1) / e - (1 - D) * (y - mu0) / (1 - e)
mods = pd.DataFrame({"const": 1.0, "log_area_z": (S.log_area - S.log_area.mean()) / S.log_area.std(),
                     "ring_lst_z": (S.ring_lst_pre - S.ring_lst_pre.mean()) / S.ring_lst_pre.std(),
                     "built_2017_2023": (S.construction_year >= 2017).astype(float), "northern_virginia": (S.region_id == "R060").astype(float),
                     "greenfield": (S.imperv_pre < 10).astype(float)})
Z = mods.values; b = np.linalg.lstsq(Z, score, rcond=None)[0]; res = score - Z @ b
bread = np.linalg.inv(Z.T @ Z); meat = sum(np.outer(Z[grp == g].T @ res[grp == g], Z[grp == g].T @ res[grp == g]) for g in np.unique(grp))
V = bread @ meat @ bread; seb = np.sqrt(np.diag(V))
BLP = pd.DataFrame({"term": mods.columns, "coef": b, "se": seb, "lo": b - 1.96 * seb, "hi": b + 1.96 * seb})
wald_terms = slice(1, None); bb = b[wald_terms]; VV = V[wald_terms, wald_terms]
from scipy import stats
W = float(bb @ np.linalg.pinv(VV) @ bb); wp = float(1 - stats.chi2.cdf(W, len(bb)))
BLP.to_csv(os.path.join(OUT, "ml_heterogeneity_blp.csv"), index=False); print(BLP.round(3), "joint p", round(wp, 3))
ate_aipw = float(score.mean()); ate_se = float(np.sqrt((pd.Series(score - score.mean()).groupby(grp).sum() ** 2).sum()) / n)

# ---------------- D. siting scenarios (land-only model; runoff by curve number) ----------------
gb_land = models()["Random forest"]; gb_land.fit(S[LAND].values, y)
dc = S[S.dc == 1].copy()
brown = S[S.developed_pre >= 0.5]  # template from observed brownfield sites (DCs and warehouses)
crop = S[S.crop_pasture_pre >= 0.7]
def scen(df, tmpl):
    d = df.copy()
    for c in ["imperv_pre", "crop_pasture_pre", "grass_shrub_pre", "forest_pre", "wetland_pre", "developed_pre", "dlst_pre"]:
        d[c] = tmpl[c].mean()
    d["d_imperv"] = d.imperv_post - d.imperv_pre
    d["d_tree"] = d.forest_post - d.forest_pre
    d["d_veg"] = (d.crop_pasture_post + d.grass_shrub_post + d.forest_post + d.wetland_post) - (d.crop_pasture_pre + d.grass_shrub_pre + d.forest_pre + d.wetland_pre)
    return d
pred = {"actual": gb_land.predict(dc[LAND].values), "brownfield": gb_land.predict(scen(dc, brown)[LAND].values),
        "cropland": gb_land.predict(scen(dc, crop)[LAND].values)}
SC = pd.DataFrame({"site_id": dc.site_id.values, "region_id": dc.region_id.values, "cx": dc.cx.values, "cy": dc.cy.values,
                   "area_m2": dc.area_m2.values, "observed_dlst_change": dc.dlst_change.values,
                   **{f"pred_dlst_change_{k}": v for k, v in pred.items()}})
SC["brownfield_benefit_C"] = SC.pred_dlst_change_actual - SC.pred_dlst_change_brownfield
# runoff (75 mm) with campus-zone land cover from runoff table and a brownfield campus template
RUN = os.environ.get("P3RUN", os.path.join(ROOT, "results", "tables", "runoff_wetland_by_site.csv"))
CN = {"water": (100,)*4, "wetland": (78,)*4, "developed": (77, 85, 90, 92), "forest": (30, 55, 70, 77), "grass_shrub": (37, 58.5, 72, 78.5), "crop": (67, 78, 85, 89)}
HI = {"A": 0, "B": 1, "C": 2, "D": 3, "A/D": 3, "B/D": 3, "C/D": 3}
def q(P, cn):
    s = 25400 / cn - 254; return (P - 0.2 * s) ** 2 / (P + 0.8 * s) if P > 0.2 * s else 0.0
if os.path.exists(RUN):
    R = pd.read_csv(RUN); R["h"] = R.hsg.map(HI).fillna(2).astype(int)
    tb = R[R.developed_pre >= 0.5]
    tmpl = {k: tb[k].mean() for k in ["forest_pre", "crop_pre", "grass_shrub_pre", "wetland_pre", "developed_pre"]}
    def cn_mix(fr, h):
        w = {"forest": fr["forest_pre"], "crop": fr["crop_pre"], "grass_shrub": fr["grass_shrub_pre"], "wetland": fr["wetland_pre"], "developed": fr["developed_pre"]}
        tot = sum(w.values()); return sum(v * CN[k][h] for k, v in w.items()) / tot if tot > 0 else np.nan
    R["cn_pre_brownfield"] = [cn_mix(tmpl, h) for h in R.h]
    R["dq_actual_mm"] = R.q_post_mm - R.q_pre_mm
    R["dq_brownfield_mm"] = [max(q(75, cp) - q(75, cb), 0) if np.isfinite(cb) else np.nan for cp, cb in zip(R.cn_post, R.cn_pre_brownfield)]
    R["dq_brownfield_mm"] = [q(75, cp) - q(75, cb) for cp, cb in zip(R.cn_post, R.cn_pre_brownfield)]
    R["dV_brownfield_m3"] = R.dq_brownfield_mm / 1000 * R.campus_ha * 1e4
    R[["site_id", "region_id", "hsg", "campus_ha", "dq_actual_mm", "dq_brownfield_mm", "dV_m3", "dV_brownfield_m3"]].to_csv(os.path.join(OUT, "ml_runoff_siting_scenarios.csv"), index=False)
    run_sum = {"median_dq_actual_mm": float(R.dq_actual_mm.median()), "median_dq_brownfield_mm": float(R.dq_brownfield_mm.median()),
               "total_dV_actual_Mm3": float(R.dV_m3.sum() / 1e6), "total_dV_brownfield_Mm3": float(R.dV_brownfield_m3.sum() / 1e6),
               "n_campus": int(len(R)), "brownfield_template_n": int(len(tb)), "brownfield_template_developed_share": float(tmpl["developed_pre"])}
else:
    run_sum = {}
SC.to_csv(os.path.join(OUT, "ml_siting_scenarios.csv"), index=False)
sc_sum = {k: float(np.mean(v)) for k, v in pred.items()}
sc_sum.update({"brownfield_benefit_mean": float(SC.brownfield_benefit_C.mean()), "brownfield_benefit_median": float(SC.brownfield_benefit_C.median()),
               "brownfield_template_n": int(len(brown)), "cropland_template_n": int(len(crop)), "n_dc": int(len(dc))})

summary = {"data": null, "performance": perf.to_dict("records"), "dc_flag_gain": gain.reset_index().to_dict("records"),
           "permutation_importance_top": PI.head(8).to_dict("records"), "dc_perm_importance": PI.set_index("feature").loc["dc"].to_dict(),
           "dc_perm_rank": int(list(PI.feature).index("dc") + 1), "group_importance": GPI.to_dict("records"), "shapley_importance": shap_imp.to_dict("records"),
           "shapley_dc_rank": int(list(shap_imp.feature).index("dc") + 1), "shapley_additivity_error": check,
           "dml": DML.to_dict("records"), "aipw_ate": ate_aipw, "aipw_se": ate_se, "blp": BLP.to_dict("records"), "blp_joint_p": wp,
           "scenarios_lst": sc_sum, "scenarios_runoff": run_sum, "reps": REPS, "shapley_permutations": M}
json.dump(summary, open(os.path.join(OUT, "ml_numbers.json"), "w"), indent=1, default=float)
print(json.dumps({k: summary[k] for k in ["aipw_ate", "aipw_se", "blp_joint_p", "scenarios_lst", "scenarios_runoff", "dc_perm_rank", "shapley_dc_rank"]}, indent=1, default=float))
