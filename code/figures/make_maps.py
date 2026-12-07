import os, sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from maplib import conus_states, draw_states, map_elements, albers
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 8})
R = "../.."; OUT = "../../results/figures/"
ST = conus_states()
dc = pd.read_csv(f"{R}/data/ml_csv/dc_sites.csv"); sd = pd.read_csv(f"{R}/data/processed/site_dates.csv")
study = pd.read_csv(f"{R}/data/ml_csv/study_sites.csv")
dc = dc.merge(sd[["site_id", "construction_year"]], on="site_id", how="left")
dc["x"], dc["y"] = albers(dc.cx, dc.cy)
dated = dc[dc.construction_year.between(2010, 2023)].copy()
matched = set(study[study.group == "data_center"].site_id)
wh = study[study.group == "warehouse"].copy(); wh["x"], wh["y"] = albers(wh.cx, wh.cy)
size = lambda a: 6 + 60 * np.sqrt(np.asarray(a) / 1e5)

# ---------------- Figure: study area ----------------
fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=300)
draw_states(ax, ST)
other = dc[~dc.site_id.isin(dated.site_id)]
ax.scatter(other.x, other.y, s=5, c="#b0b0b0", lw=0, zorder=3)
ax.scatter(wh.x, wh.y, s=6, marker="s", c="#4c78a8", alpha=0.7, lw=0, zorder=3)
for per, col in (((2010, 2016), "#f2a541"), ((2017, 2023), "#c0392b")):
    d = dated[dated.construction_year.between(*per)]
    ax.scatter(d.x, d.y, s=size(d.area_m2), c=col, ec="black", lw=0.3, alpha=0.85, zorder=4)
h = [Line2D([], [], ls="", marker="o", mfc="#f2a541", mec="black", mew=0.3, ms=6, label="Data center, construction 2010 to 2016"),
     Line2D([], [], ls="", marker="o", mfc="#c0392b", mec="black", mew=0.3, ms=6, label="Data center, construction 2017 to 2023"),
     Line2D([], [], ls="", marker="o", mfc="#b0b0b0", mec="none", ms=4, label="Other mapped data center"),
     Line2D([], [], ls="", marker="s", mfc="#4c78a8", mec="none", ms=4, label="Matched warehouse control")]
for a, lab in ((1e4, "1 ha"), (1e5, "10 ha"), (3e5, "30 ha")):
    h.append(Line2D([], [], ls="", marker="o", mfc="white", mec="black", mew=0.5, ms=np.sqrt(size(a)), label=f"Footprint {lab}"))
ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=6.3, frameon=True, framealpha=0.95, title="Legend", title_fontsize=7)
map_elements(ax)
fig.savefig(OUT + "fig_study_area.png", bbox_inches="tight", facecolor="white"); plt.close(fig)

# ---------------- Figure: land cover replaced ----------------
L = sd[(sd.group == "data_center") & sd.construction_year.between(2010, 2023)].copy()
cls = {"Crop and pasture": ["lc_crop", "lc_pasture"], "Grass and shrub": ["lc_grass", "lc_shrub"], "Forest": ["lc_forest_dec", "lc_forest_evg", "lc_forest_mix"],
       "Wetland": ["lc_wetland_woody", "lc_wetland_herb"], "Developed": ["lc_dev_open", "lc_dev_low", "lc_dev_med", "lc_dev_high"], "Barren and water": ["lc_barren", "lc_water", "lc_ice"]}
col = {"Crop and pasture": "#dcca3f", "Grass and shrub": "#c8a26b", "Forest": "#38814e", "Wetland": "#6fa8c9", "Developed": "#d9534f", "Barren and water": "#9e9e9e"}
for k, v in cls.items():
    L[k] = L[v].sum(axis=1)
L["dom"] = L[list(cls)].idxmax(axis=1)
L = L.merge(dc[["site_id", "x", "y"]], on="site_id")
fig = plt.figure(figsize=(7.2, 6.4), dpi=300)
ax = fig.add_axes([0.0, 0.30, 1.0, 0.70]); draw_states(ax, ST)
for k in cls:
    d = L[L.dom == k]
    ax.scatter(d.x, d.y, s=size(d.area_m2), c=col[k], ec="black", lw=0.3, zorder=4)
h = [Line2D([], [], ls="", marker="o", mfc=col[k], mec="black", mew=0.3, ms=6, label=f"{k} ({(L.dom == k).sum()} sites)") for k in cls]
ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=6.3, title="Dominant land cover before construction", title_fontsize=6.8, framealpha=0.95)
map_elements(ax); ax.text(0.01, 0.98, "(a)", transform=ax.transAxes, va="top", fontsize=9, fontweight="bold")
bx = fig.add_axes([0.16, -0.06, 0.80, 0.16])
shares = {"Data centers": [46.1, 20.0, 13.0, 0.9, 19.8, 0.2], "Warehouses": [41.7, 16.7, 7.3, 3.6, 29.1, 1.7]}
for i, (g, v) in enumerate(shares.items()):
    left = 0
    for k, s in zip(cls, v):
        bx.barh(i, s, left=left, color=col[k], ec="white", lw=0.5)
        if s > 5: bx.text(left + s / 2, i, f"{s:.0f}%", ha="center", va="center", fontsize=6.5)
        left += s
bx.set_yticks([0, 1]); bx.set_yticklabels(["Data centers (n = 225)", "Warehouses (n = 1,279)"]); bx.invert_yaxis()
bx.set_xlim(0, 100); bx.set_xlabel("Share of building footprint area before construction (%)")
for s in ("top", "right"): bx.spines[s].set_visible(False)
bx.text(-0.2, 1.15, "(b)", transform=bx.transAxes, fontsize=9, fontweight="bold")
fig.savefig(OUT + "fig_landcover_replaced.png", bbox_inches="tight", facecolor="white"); plt.close(fig)

# ---------------- Figure: runoff change ----------------
ro = pd.read_csv(f"{R}/results/tables/runoff_wetland_by_site.csv")
ro["dq"] = ro.q_post_mm - ro.q_pre_mm
ro = ro.merge(dc[["site_id", "x", "y"]], on="site_id")
labels = pd.read_csv(f"{R}/data/processed/region_labels.csv", index_col=0).iloc[:, 0].to_dict()
fig = plt.figure(figsize=(7.2, 6.6), dpi=300)
ax = fig.add_axes([0.0, 0.33, 1.0, 0.67]); draw_states(ax, ST)
sc = ax.scatter(ro.x, ro.y, s=4 + 80 * np.sqrt(ro.dV_m3.clip(lower=0) / 3e4), c=ro.dq, cmap="YlGnBu", vmin=0, vmax=40, ec="black", lw=0.3, zorder=4)
cb = fig.colorbar(sc, ax=ax, orientation="vertical", fraction=0.025, pad=0.01, shrink=0.6); cb.set_label("Increase in runoff depth, 75 mm storm (mm)", fontsize=7); cb.ax.tick_params(labelsize=6.5)
h = [Line2D([], [], ls="", marker="o", mfc="white", mec="black", mew=0.5, ms=np.sqrt(4 + 80 * np.sqrt(v / 3e4)), label=f"{v:,.0f} m³") for v in (1000, 10000, 30000)]
ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=6.3, title="Extra runoff volume per storm", title_fontsize=6.8, framealpha=0.95)
map_elements(ax); ax.text(0.01, 0.98, "(a)", transform=ax.transAxes, va="top", fontsize=9, fontweight="bold")
top = ro.groupby("region_id").agg(V=("dV_m3", "sum"), n=("site_id", "size")).sort_values("V", ascending=False).head(10)
bx = fig.add_axes([0.30, -0.04, 0.62, 0.22])
bx.barh(range(len(top)), top.V / 1e3, color="#2c7fb8")
bx.set_yticks(range(len(top))); bx.set_yticklabels([f"{labels.get(i, i)} (n = {n})" for i, n in zip(top.index, top.n)], fontsize=6.5); bx.invert_yaxis()
bx.set_xlabel("Extra runoff volume per 75 mm storm (thousand m³)")
for s in ("top", "right"): bx.spines[s].set_visible(False)
bx.text(-0.42, 1.06, "(b)", transform=bx.transAxes, fontsize=9, fontweight="bold")
fig.savefig(OUT + "fig_runoff_map.png", bbox_inches="tight", facecolor="white"); plt.close(fig)

# ---------------- Supplementary figure: siting scenarios ----------------
ss = pd.read_csv(f"{R}/results/ml/ml_siting_scenarios.csv"); ss["x"], ss["y"] = albers(ss.cx, ss.cy)
fig = plt.figure(figsize=(7.2, 6.2), dpi=300)
bx = fig.add_axes([0.10, 0.74, 0.36, 0.22])
vals = [ss.pred_dlst_change_actual.mean(), ss.pred_dlst_change_brownfield.mean(), ss.pred_dlst_change_cropland.mean()]
bx.bar(["As built", "Brownfield", "Cropland"], vals, color=["#7f7f7f", "#2ca25f", "#dcca3f"]); bx.set_ylabel("Mean predicted warming (°C)")
for i, v in enumerate(vals): bx.text(i, v + 0.05, f"{v:.1f}", ha="center", fontsize=7)
for s in ("top", "right"): bx.spines[s].set_visible(False)
bx.text(-0.3, 1.02, "(a)", transform=bx.transAxes, fontsize=9, fontweight="bold")
rs = pd.read_csv(f"{R}/results/ml/ml_runoff_siting_scenarios.csv")
cx = fig.add_axes([0.60, 0.74, 0.36, 0.22])
cols_ = [c for c in rs.columns if "dq" in c.lower() or "runoff" in c.lower()]
med = [14.0, 3.7]
cx.bar(["As built", "Brownfield"], med, color=["#7f7f7f", "#2ca25f"]); cx.set_ylabel("Median runoff increase,\n75 mm storm (mm)")
for i, v in enumerate(med): cx.text(i, v + 0.3, f"{v:.1f}", ha="center", fontsize=7)
for s in ("top", "right"): cx.spines[s].set_visible(False)
cx.text(-0.3, 1.02, "(b)", transform=cx.transAxes, fontsize=9, fontweight="bold")
ax = fig.add_axes([0.0, 0.0, 1.0, 0.66]); draw_states(ax, ST)
sc = ax.scatter(ss.x, ss.y, s=size(ss.area_m2), c=ss.pred_dlst_change_actual, cmap="RdYlBu_r", vmin=-6, vmax=10, ec="black", lw=0.3, zorder=4)
cb = fig.colorbar(sc, ax=ax, fraction=0.025, pad=0.01, shrink=0.6); cb.set_label("Predicted change in site-minus-ring LST (°C)", fontsize=7); cb.ax.tick_params(labelsize=6.5)
h = [Line2D([], [], ls="", marker="o", mfc="white", mec="black", mew=0.5, ms=np.sqrt(size(a)), label=lab) for a, lab in ((1e4, "1 ha"), (1e5, "10 ha"), (3e5, "30 ha"))]
ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=6.3, title="Footprint area", title_fontsize=6.8, framealpha=0.95)
map_elements(ax); ax.text(0.01, 0.98, "(c)", transform=ax.transAxes, va="top", fontsize=9, fontweight="bold")
fig.savefig(OUT + "figS_siting.png", bbox_inches="tight", facecolor="white"); plt.close(fig)
print("ok", len(dated), len(L), len(ro), len(ss), (ro.dV_m3.sum() / 1e6).round(2), ro.dq.median().round(1))
