"""Step 11. Figures for the machine-learning analyses (Fig 7, Fig 8, Fig S3). Uses only matplotlib."""
from __future__ import annotations
import json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.environ.get("P3ROOT", os.path.dirname(HERE))
ML = os.path.join(ROOT, "results", "ml"); FIG = os.path.join(ROOT, "results", "figures"); os.makedirs(FIG, exist_ok=True)
STATES = os.environ.get("P3STATES", os.path.join(ROOT, "data", "raw", "us_states.json"))
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
GREY, INK, INK2 = "#b8b8b8", "#1f1f1f", "#5c5c5c"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titlesize": 9, "axes.titleweight": "bold", "legend.frameon": False, "lines.linewidth": 2})
def save(fig, name):
    for ext in ("png", "pdf"): fig.savefig(os.path.join(FIG, f"{name}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig); print("saved", name)
def albers(lon, lat, lat1=29.5, lat2=45.5, lat0=23.0, lon0=-96.0):
    lon, lat = np.radians(np.asarray(lon, float)), np.radians(np.asarray(lat, float))
    p1, p2, p0, l0 = map(np.radians, (lat1, lat2, lat0, lon0))
    n = (np.sin(p1) + np.sin(p2)) / 2; C = np.cos(p1) ** 2 + 2 * n * np.sin(p1)
    rho = np.sqrt(C - 2 * n * np.sin(lat)) / n; rho0 = np.sqrt(C - 2 * n * np.sin(p0)) / n; th = n * (lon - l0)
    return rho * np.sin(th) * 6371, (rho0 - rho * np.cos(th)) * 6371
def states(ax):
    g = json.load(open(STATES))
    for f in g["features"]:
        if f["properties"]["name"] in ("Alaska", "Hawaii", "Puerto Rico"): continue
        polys = f["geometry"]["coordinates"] if f["geometry"]["type"] == "MultiPolygon" else [f["geometry"]["coordinates"]]
        for poly in polys:
            r = np.array(poly[0]); x, y = albers(r[:, 0], r[:, 1]); ax.plot(x, y, color="#d0d0d0", lw=0.5, zorder=1)
    ax.set_aspect("equal"); ax.axis("off")

S = pd.read_csv(os.path.join(ML, "site_level.csv")); N = json.load(open(os.path.join(ML, "ml_numbers.json")))
perf = pd.read_csv(os.path.join(ML, "ml_performance.csv")); gpi = pd.read_csv(os.path.join(ML, "ml_group_importance.csv"))
sh = pd.read_csv(os.path.join(ML, "ml_shapley_values.csv")); shi = pd.read_csv(os.path.join(ML, "ml_shapley_importance.csv"))
dml = pd.read_csv(os.path.join(ML, "ml_dml_effect.csv")); sc = pd.read_csv(os.path.join(ML, "ml_siting_scenarios.csv"))
ES = {"est": -0.09, "lo": -0.88, "hi": 0.71}  # event study, main specification (Table 3)

# ---------------- Fig 7 ----------------
fig = plt.figure(figsize=(8.6, 6.8)); gs = fig.add_gridspec(2, 2, hspace=0.5, wspace=0.95)
ax = fig.add_subplot(gs[0, 0]); models = ["Ridge", "Random forest", "Gradient boosting"]; xx = np.arange(3)
for j, (tag, col, lab) in enumerate([("land", BLUE, "Land, climate, site"), ("land+dc", ORANGE, "+ data center flag")]):
    d = perf[perf.features == tag].set_index("model").loc[models]
    ax.bar(xx + (j - 0.5) * 0.36, d.r2, 0.34, yerr=d.r2_sd, color=col, label=lab, error_kw={"lw": 0.8, "ecolor": INK2})
ax.set_xticks(xx); ax.set_xticklabels(["Ridge", "Random\nforest", "Gradient\nboosting"]); ax.set_ylabel("Out-of-region R²"); ax.set_ylim(0, 0.85)
ax.legend(fontsize=7, loc="upper right", ncol=1); ax.set_title("a", loc="left", x=-0.25)
ax = fig.add_subplot(gs[0, 1]); g = gpi.sort_values("perm_importance_mae")
cols = {"Land conversion": GREEN, "Climate and location": YELLOW, "Site size, timing, sensor": GREY, "Data center (yes/no)": ORANGE}
ax.barh(g.group, g.perm_importance_mae, xerr=g.sd, color=[cols[k] for k in g.group], error_kw={"lw": 0.8, "ecolor": INK2})
ax.set_xlabel("Increase in held-out MAE when\npermuted (°C)"); ax.set_title("b", loc="left", x=-0.75)
ax = fig.add_subplot(gs[1, 0]); top = shi.head(8).iloc[::-1]
for i, f in enumerate(top.feature):
    v = S[f].values; c = (v - np.nanpercentile(v, 2)) / (np.nanpercentile(v, 98) - np.nanpercentile(v, 2) + 1e-9)
    yj = i + np.random.default_rng(i).uniform(-0.28, 0.28, len(v))
    ax.scatter(sh[f], yj, c=np.clip(c, 0, 1), cmap="coolwarm", s=4, lw=0, vmin=0, vmax=1)
ax.set_yticks(range(len(top))); ax.set_yticklabels(top.label, fontsize=7); ax.axvline(0, color=INK2, lw=0.6)
ax.set_xlabel("Shapley value (°C)"); ax.set_title("c", loc="left", x=-0.75)
sm = plt.cm.ScalarMappable(cmap="coolwarm"); cax = ax.inset_axes([0.65, -0.3, 0.35, 0.03]); cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[0, 1]); cb.ax.set_xticklabels(["low", "high"], fontsize=6.5); cb.set_label("Feature value", fontsize=6.5)
ax = fig.add_subplot(gs[1, 1])
rows = [("Event study (main)", ES["est"], ES["lo"], ES["hi"], BLUE)]
for r in dml.itertuples():
    lab = ("DML, land-cover adj., " if r.controls.startswith("land") else "DML, pre-construction, ") + ("RF" if r.learner == "Random forest" else "GB")
    rows.append((lab, r.theta, r.lo, r.hi, ORANGE if r.controls.startswith("land") else GREY))
rows.append(("AIPW, land-cover adj., RF", N["aipw_ate"], N["aipw_ate"] - 1.96 * N["aipw_se"], N["aipw_ate"] + 1.96 * N["aipw_se"], ORANGE))
for i, (lab, e, lo, hi, c) in enumerate(rows[::-1]):
    ax.plot([lo, hi], [i, i], color=c, lw=1.6); ax.plot(e, i, "o", color=c, ms=4.5)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=6.8); ax.axvline(0, color=INK2, lw=0.6, ls="--")
ax.set_xlabel("Data center minus warehouse, °C"); ax.set_title("d", loc="left", x=-1.05)
save(fig, "fig7_ml_attribution")

# ---------------- Fig 8 ----------------
fig = plt.figure(figsize=(7.4, 7.0)); gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.5], hspace=0.35, wspace=0.4)
ax = fig.add_subplot(gs[0, 0]); data = [sc.pred_dlst_change_cropland, sc.pred_dlst_change_actual, sc.pred_dlst_change_brownfield]
bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False, medianprops={"color": INK})
for patch, c in zip(bp["boxes"], [YELLOW, BLUE, AQUA]): patch.set_facecolor(c); patch.set_alpha(0.85)
ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["All\ncropland", "Actual\nland", "Brownfield"]); ax.axhline(0, color=INK2, lw=0.6)
ax.set_ylabel("Predicted change in site-minus-ring\nsummer LST (°C)"); ax.set_title("a", loc="left", x=-0.3)
ax = fig.add_subplot(gs[0, 1]); rr = os.path.join(ML, "ml_runoff_siting_scenarios.csv")
if os.path.exists(rr):
    R = pd.read_csv(rr); bp = ax.boxplot([R.dq_actual_mm, R.dq_brownfield_mm], widths=0.55, patch_artist=True, showfliers=False, medianprops={"color": INK})
    for patch, c in zip(bp["boxes"], [BLUE, AQUA]): patch.set_facecolor(c); patch.set_alpha(0.85)
    ax.set_xticks([1, 2]); ax.set_xticklabels(["Actual\nland", "Brownfield"]); ax.axhline(0, color=INK2, lw=0.6)
    ax.set_ylabel("Change in runoff, 75 mm storm (mm)"); ax.set_title("b", loc="left", x=-0.3)
ax = fig.add_subplot(gs[1, :]); states(ax); ax.set_anchor("C"); x, y = albers(sc.cx, sc.cy)
o = np.argsort(np.abs(sc.observed_dlst_change.values))
v = sc.pred_dlst_change_actual.values
im = ax.scatter(x[o], y[o], c=v[o], cmap="RdBu_r", norm=TwoSlopeNorm(0, vmin=-8, vmax=10), s=np.clip(np.sqrt(sc.area_m2.values[o]) / 9, 6, 70),
                edgecolor="white", lw=0.3, zorder=3)
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01); cb.set_label("Predicted post-construction\nchange in site-minus-ring LST (°C)", fontsize=7); cb.ax.tick_params(labelsize=7)
ax.set_title("c", loc="left")
save(fig, "fig8_ml_siting_scenarios")

# ---------------- Fig S3: observed vs predicted (out of region) by longitude ----------------
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1))
from sklearn.ensemble import RandomForestRegressor
LAND = [c for c in ["imperv_pre", "d_imperv", "crop_pasture_pre", "grass_shrub_pre", "forest_pre", "wetland_pre", "developed_pre", "d_tree", "d_veg",
                    "log_area", "construction_year", "cy", "cx", "ring_lst_pre", "share_l7"]]
grp = S.region_id.values; regs = np.random.default_rng(0).permutation(np.unique(grp)); fo = {g: i % 5 for i, g in enumerate(regs)}; f = np.array([fo[g] for g in grp])
pred = np.zeros(len(S))
for k in range(5):
    m = RandomForestRegressor(n_estimators=500, min_samples_leaf=5, max_features=0.5, n_jobs=-1, random_state=0).fit(S.loc[f != k, LAND], S.dlst_change[f != k])
    pred[f == k] = m.predict(S.loc[f == k, LAND])
for g_, c, lab in [(0, BLUE, "Warehouse"), (1, ORANGE, "Data center")]:
    mm = S.dc == g_; axs[0].scatter(pred[mm], S.dlst_change[mm], s=7, color=c, alpha=0.7, lw=0, label=lab)
lim = [-15, 20]; axs[0].plot(lim, lim, color=INK2, lw=0.7, ls="--"); axs[0].set_xlim(lim); axs[0].set_ylim(lim)
axs[0].set_xlabel("Predicted, held-out region (°C)"); axs[0].set_ylabel("Observed change (°C)"); axs[0].legend(fontsize=7); axs[0].set_title("a", loc="left")
axs[1].scatter(S.ring_lst_pre, S.dlst_change, s=7, c=np.where(S.cx < -100, YELLOW, GREEN), lw=0, alpha=0.8)
axs[1].axhline(0, color=INK2, lw=0.6); axs[1].set_xlabel("Background summer LST before construction (°C)"); axs[1].set_ylabel("Observed change (°C)")
axs[1].scatter([], [], c=YELLOW, s=10, label="West of 100° W"); axs[1].scatter([], [], c=GREEN, s=10, label="East of 100° W"); axs[1].legend(fontsize=7); axs[1].set_title("b", loc="left")
plt.tight_layout(); save(fig, "figS3_ml_prediction_check")
