"""Step 7. Manuscript figures (PNG 300 dpi + PDF).

Fig 1  Map of data center sites (construction period) and matched warehouse controls.
Fig 2  Pre-construction land cover of footprints: data centers vs warehouses, two periods.
Fig 3  Land cover change map: dominant land cover replaced at each new data center, and a
       Northern Virginia close-up of NLCD 2005 vs 2024 with data center footprints.
Fig 4  Event study of site-minus-ring summer LST: all new buildings (b_k) and the data
       center excess over matched warehouses (d_k).
Fig 5  Change in curve number and design-storm runoff by hydrologic soil group.
Fig 6  Runoff change map: design-storm runoff increase at each campus, extra volume by region.
Fig S1 Robustness of the pooled post-construction data center effect.
Fig S2 Event study of footprint imperviousness and tree cover (matched pairs converted alike).
Colours: categorical palette validated for colour-vision deficiency (dataviz validator).
"""
from __future__ import annotations

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import get_logger, load_config, p

log = get_logger("figures")
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
GREY, INK, INK2 = "#b8b8b8", "#1f1f1f", "#5c5c5c"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 9, "axes.titleweight": "bold",
                     "legend.frameon": False, "lines.linewidth": 2})


def save(fig, name, cfg):
    out = p(cfg, "results") / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    log.info("saved %s", name)


def fig1(cfg):
    proc = p(cfg, "processed")
    dc = gpd.read_file(proc / "dc_sites.gpkg")
    dates = pd.read_csv(proc / "site_dates.csv").set_index("site_id")
    pairs = pd.read_csv(proc / "matched_pairs.csv")
    ctl = gpd.read_file(proc / "control_candidates.gpkg")
    ctl = ctl[ctl.site_id.isin(pairs.control_id)]
    states = gpd.read_file(p(cfg, "raw") / "us_states.json")
    states = states[~states.name.isin(["Alaska", "Hawaii", "Puerto Rico"])].to_crs(5070)
    dc["cy"] = dc.site_id.map(dates.construction_year)
    dc["cls"] = np.where(dc.site_id.isin(pairs.site_id), "matched",
                         np.where(dc.cy.between(2010, 2023), "built 2010-2023, unmatched", "built before 2010 / undated"))
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    states.boundary.plot(ax=ax, color="#d9d9d9", lw=0.5)
    c = dc.geometry.centroid
    size = np.clip(np.sqrt(dc.area_m2) / 12, 4, 60)
    for cls, col, z, lab in (("built before 2010 / undated", GREY, 1, "Data center, built outside 2010–2023 or undated"),
                             ("built 2010-2023, unmatched", "#84b9f3", 2, "Data center, built 2010–2023, no match"),
                             ("matched", BLUE, 3, "Data center, built 2010–2023, matched")):
        m = dc.cls == cls
        ax.scatter(c[m].x, c[m].y, s=size[m], color=col, edgecolor="white", linewidth=0.4, zorder=z, label=f"{lab} (n={m.sum()})")
    cc = ctl.geometry.centroid
    ax.scatter(cc.x, cc.y, s=6, marker="^", color=ORANGE, edgecolor="none", zorder=4, label=f"Matched warehouse control (n={len(ctl)})")
    ax.set_axis_off()
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=7, handletextpad=0.3, columnspacing=1.2)
    save(fig, "fig1_sites_map", cfg)


def fig2(cfg):
    t = pd.read_csv(p(cfg, "results") / "tables" / "landcover_replaced_by_period.csv")
    cls = [("crop_pasture", "Crop / pasture", YELLOW), ("grass_shrub", "Grass / shrub", AQUA),
           ("forest", "Forest", GREEN), ("wetland", "Wetland", MAGENTA), ("developed", "Developed", GREY),
           ("barren_water", "Barren / water", "#7a7a7a")]
    t["label"] = t.group.map({"data_center": "Data centers", "warehouse": "Warehouses"}) + "\n" + t.period + f" (n=" + t.n.astype(str) + ")"
    t = t.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    left = np.zeros(len(t))
    for key, lab, col in cls:
        ax.barh(t.label, t[key], left=left, color=col, edgecolor="white", linewidth=1.2, height=0.62, label=lab)
        for i, v in enumerate(t[key]):
            if v >= 0.07:
                ax.text(left[i] + v / 2, i, f"{v*100:.0f}%", ha="center", va="center", fontsize=7, color=INK)
        left += t[key].values
    ax.set_xlim(0, 1)
    ax.set_xticks([0, .25, .5, .75, 1]); ax.set_xticklabels(["0", "25", "50", "75", "100%"])
    ax.set_xlabel("Share of building footprint, mean of 3 years before construction (area-weighted)")
    ax.legend(ncol=6, loc="lower center", bbox_to_anchor=(0.45, 1.0), fontsize=7, handlelength=1, columnspacing=1)
    save(fig, "fig2_landcover_replaced", cfg)


def event_panel(ax, r, terms, ylabel, ref=-2):
    for term, col, lab in terms:
        g = r[r.term == term][["k", "coef", "lo", "hi"]]
        g = pd.concat([g, pd.DataFrame([{"k": ref, "coef": 0.0, "lo": 0.0, "hi": 0.0}])]).sort_values("k")
        ax.fill_between(g.k, g.lo, g.hi, color=col, alpha=0.18, lw=0)
        ax.plot(g.k, g.coef, color=col, marker="o", ms=4, mec="white", mew=0.8, label=lab)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.axvline(-0.5, color=INK2, lw=0.6, ls=(0, (3, 3)))
    ax.set_xticks(range(-4, 7)); ax.set_xticklabels(["≤−4"] + [str(k) for k in range(-3, 6)] + ["≥6"])
    ax.set_xlabel("Years since construction start")
    ax.set_ylabel(ylabel)


def fig3(cfg):
    r = pd.read_csv(p(cfg, "results") / "tables" / "event_study_dlst.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=False)
    event_panel(axes[0], r, [("all_new_buildings", ORANGE, "All new large buildings (warehouse path)")],
                "Change in site − ring LST (°C)")
    axes[0].set_title("a  Warming shared by all new buildings", loc="left")
    event_panel(axes[1], r, [("dc_minus_warehouse", BLUE, "Data center minus matched warehouse")], "Difference (°C)")
    axes[1].set_title("b  Additional change at data centers", loc="left")
    for ax in axes:
        ax.legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    save(fig, "fig4_event_study_lst", cfg)


def fig4(cfg):
    r = pd.read_csv(p(cfg, "results") / "tables" / "runoff_wetland_by_site.csv")
    r["dcn"], r["dq"] = r.cn_post - r.cn_pre, r.q_post_mm - r.q_pre_mm
    r["hsg4"] = r.hsg.fillna("C").replace({"A/D": "D", "B/D": "D", "C/D": "D"})
    order = [h for h in "ABCD" if (r.hsg4 == h).any()]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    for ax, col, lab in ((axes[0], "dcn", "Change in curve number"), (axes[1], "dq", "Change in runoff, 75 mm storm (mm)")):
        data = [r.loc[r.hsg4 == h, col].dropna() for h in order]
        bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False, medianprops=dict(color=INK, lw=1.5))
        for b in bp["boxes"]:
            b.set(facecolor="#cce3fd", edgecolor=BLUE, lw=1)
        for i, d in enumerate(data):
            x = np.random.default_rng(1).normal(i + 1, 0.06, len(d))
            ax.scatter(x, d, s=6, color=BLUE, alpha=0.5, lw=0, zorder=3)
        ax.set_xticks(range(1, len(order) + 1)); ax.set_xticklabels([f"{h}\n(n={len(d)})" for h, d in zip(order, data)])
        ax.set_xlabel("Hydrologic soil group"); ax.set_ylabel(lab)
        ax.axhline(0, color=INK2, lw=0.6)
    fig.tight_layout()
    save(fig, "fig5_runoff_change", cfg)


def figS1(cfg):
    s = pd.read_csv(p(cfg, "results") / "tables" / "did_summary.csv")
    s = s[(s.outcome == "dlst")].copy()
    names = {"unadjusted:dlst": "Unadjusted", "main: land-cover adjusted": "Main: land-cover adjusted",
             "completed sites, unadjusted": "Completed sites only (unadjusted)"}
    s["label"] = s.spec.map(lambda x: names.get(x, x.replace("subgroup: ", "Subgroup: ")[0].upper() + x.replace("subgroup: ", "Subgroup: ")[1:]))
    s = s.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(5.5, 0.35 * len(s) + 0.8))
    ax.errorbar(s.mean_post_dc_minus_wh, range(len(s)), xerr=[s.mean_post_dc_minus_wh - s.ci_lo, s.ci_hi - s.mean_post_dc_minus_wh],
                fmt="o", color=BLUE, ms=5, mec="white", capsize=0, lw=1.5)
    for i, row in s.iterrows():
        ax.text(s.ci_hi.max() + 0.05, i, f"{row.mean_post_dc_minus_wh:+.2f} [{row.ci_lo:+.2f}, {row.ci_hi:+.2f}]  n={int(row.n_dc)}",
                va="center", fontsize=7, color=INK2)
    ax.axvline(0, color=INK2, lw=0.6)
    ax.set_yticks(range(len(s))); ax.set_yticklabels(s.label)
    ax.set_xlabel("Mean post-construction difference, data center − warehouse (°C)\n(rows below the first three use the land-cover-adjusted model)")
    save(fig, "figS1_robustness", cfg)


def figS2(cfg):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, y, lab, scale in ((axes[0], "imperv_mean", "Change in imperviousness (pp)", 1),
                              (axes[1], "tree_frac", "Change in tree cover (pp)", 100)):
        r = pd.read_csv(p(cfg, "results") / "tables" / f"event_study_{y}.csv")
        r[["coef", "lo", "hi"]] *= scale
        event_panel(ax, r, [("all_new_buildings", ORANGE, "Warehouse path"), ("dc_minus_warehouse", BLUE, "Data center − warehouse")], lab)
        ax.legend(loc="best", fontsize=7)
    fig.tight_layout()
    save(fig, "figS2_landcover_event_study", cfg)


NLCD_COLORS = {11: "#466b9f", 12: "#d1def8", 21: "#dec5c5", 22: "#d99282", 23: "#eb0000", 24: "#ab0000",
               31: "#b3ac9f", 41: "#68ab5f", 42: "#1c5f2c", 43: "#b5c58f", 52: "#ccb879", 71: "#dfdfc2",
               81: "#dcd939", 82: "#ab6c28", 90: "#b8d9eb", 95: "#6c9fb8"}
NLCD_NAMES = {11: "Open water", 21: "Developed, open space", 22: "Developed, low", 23: "Developed, medium",
              24: "Developed, high", 31: "Barren", 41: "Deciduous forest", 42: "Evergreen forest",
              43: "Mixed forest", 52: "Shrub", 71: "Grassland", 81: "Pasture/hay", 82: "Cultivated crops",
              90: "Woody wetland", 95: "Herbaceous wetland"}
REPLACED = [("crop_pasture", "Crop / pasture", YELLOW), ("grass_shrub", "Grass / shrub", AQUA),
            ("forest", "Forest", GREEN), ("wetland", "Wetland", MAGENTA), ("developed", "Developed", GREY)]


def _conus_base(ax, cfg):
    states = gpd.read_file(p(cfg, "raw") / "us_states.json")
    states = states[~states.name.isin(["Alaska", "Hawaii", "Puerto Rico"])].to_crs(5070)
    states.plot(ax=ax, color="#f4f4f4", edgecolor="#cfcfcf", lw=0.4)
    ax.set_axis_off()


def _new_dc_sites(cfg):
    proc = p(cfg, "processed")
    dc = gpd.read_file(proc / "dc_sites.gpkg")
    d = pd.read_csv(proc / "site_dates.csv")
    d = d[(d.group == "data_center") & d.construction_year.between(2010, 2023)]
    groups = {"crop_pasture": "^lc_(crop|pasture)$", "grass_shrub": "^lc_(grass|shrub)$", "forest": "^lc_forest",
              "wetland": "^lc_wetland", "developed": "^lc_dev", "barren_water": "^lc_(barren|water|ice)$"}
    for k, v in groups.items():
        d[k] = d.filter(regex=v).sum(axis=1)
    d["dominant"] = d[[k for k, _, _ in REPLACED]].idxmax(axis=1)
    return dc.merge(d.drop(columns=["region_id", "area_m2", "group"]), on="site_id", how="inner")


def fig5(cfg):
    """Land cover change: national map of what new data centers replaced + Northern Virginia close-up."""
    import rasterio
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch, Rectangle
    s = _new_dc_sites(cfg)
    c = s.geometry.centroid
    fig = plt.figure(figsize=(7.2, 6.6))
    ax = fig.add_axes([0.0, 0.50, 1.0, 0.50])
    _conus_base(ax, cfg)
    size = np.clip(s.area_m2 / 1e4 * 2.2, 6, 120)
    order = np.argsort(-s.area_m2.values)  # draw big symbols first
    for key, lab, col in REPLACED:
        m = (s.dominant == key).values
        idx = [i for i in order if m[i]]
        ax.scatter(c.iloc[idx].x, c.iloc[idx].y, s=size.iloc[idx], color=col, edgecolor="white", linewidth=0.6,
                   zorder=3, label=f"{lab} (n={m.sum()})")
    leg1 = ax.legend(title="Dominant land cover replaced", loc="lower left", bbox_to_anchor=(0.0, 0.02), fontsize=6.5, title_fontsize=7,
                     handletextpad=0.3, borderaxespad=0.2, markerscale=0.9)
    for h in leg1.legend_handles:
        h.set_sizes([30])
    ax.add_artist(leg1)
    for ha in (5, 20, 50):
        ax.scatter([], [], s=ha * 2.2, color="none", edgecolor=INK2, lw=0.8, label=f"{ha} ha")
    hs, ls = ax.get_legend_handles_labels()
    ax.legend(hs[-3:], ls[-3:], title="Footprint", loc="lower right", bbox_to_anchor=(1.0, 0.02), fontsize=6.5, title_fontsize=7,
              labelspacing=1.1, borderpad=0.8, frameon=False)
    ax.set_title("a  Land replaced by data centers that began construction 2010–2023", loc="left", x=0.02)

    # Northern Virginia close-up
    nova = s[s.region_id == "R060"]
    cx, cy = np.median(nova.geometry.centroid.x), np.median(nova.geometry.centroid.y)
    W, H = 26_000, 20_000
    xmin, xmax, ymin, ymax = cx - W / 2, cx + W / 2, cy - H / 2, cy + H / 2
    ax.add_patch(Rectangle((xmin, ymin), W, H, fill=False, edgecolor=INK, lw=1.0, zorder=5))
    allsites = gpd.read_file(p(cfg, "processed") / "dc_sites.gpkg")
    codes = sorted(NLCD_COLORS)
    cmap = ListedColormap([NLCD_COLORS[k] for k in codes])
    norm = BoundaryNorm([k - 0.5 for k in codes] + [codes[-1] + 0.5], cmap.N)
    nlcd_dir = p(cfg, "nlcd_dir") / "LndCov"
    for i, yr in enumerate((2005, 2024)):
        axz = fig.add_axes([0.01 + i * 0.5, 0.115, 0.48, 0.33])
        with rasterio.open(nlcd_dir / f"R060_{yr}.tif") as src:
            win = rasterio.windows.from_bounds(xmin, ymin, xmax, ymax, transform=src.transform)
            arr = src.read(1, window=win).astype(float)
            arr[~np.isin(arr, codes)] = np.nan
            ext = rasterio.windows.bounds(win, src.transform)
        axz.imshow(arr, cmap=cmap, norm=norm, extent=(ext[0], ext[2], ext[1], ext[3]), interpolation="nearest")
        clip = allsites.cx[xmin:xmax, ymin:ymax]
        built = clip[clip.site_id.isin(nova.site_id)]
        built.boundary.plot(ax=axz, color="black", lw=0.7)
        axz.set_xlim(xmin, xmax); axz.set_ylim(ymin, ymax)
        axz.set_xticks([]); axz.set_yticks([]); axz.set_xlabel(""); axz.set_ylabel("")
        for sp in axz.spines.values():
            sp.set_visible(True); sp.set_color(INK2); sp.set_linewidth(0.6)
        axz.set_title(f"{'bc'[i]}  Northern Virginia, NLCD {yr}", loc="left", fontsize=8)
        axz.plot([xmin + 1500, xmin + 6500], [ymin + 1200] * 2, color=INK, lw=2)
        axz.text(xmin + 4000, ymin + 1700, "5 km", ha="center", fontsize=7, color=INK)
    present = [k for k in codes if k in NLCD_NAMES]
    handles = [Patch(facecolor=NLCD_COLORS[k], edgecolor="none", label=NLCD_NAMES[k]) for k in present]
    handles.append(Patch(facecolor="none", edgecolor="black", label="Data center built 2010–2023"))
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=6.5, bbox_to_anchor=(0.5, -0.005),
               handlelength=1.2, columnspacing=1.0)
    save(fig, "fig3_landcover_change_map", cfg)


def fig6(cfg):
    """Runoff change: national map of design-storm runoff increase + extra runoff volume by region."""
    from matplotlib.colors import Normalize, LinearSegmentedColormap
    r = pd.read_csv(p(cfg, "results") / "tables" / "runoff_wetland_by_site.csv")
    r["dq"] = r.q_post_mm - r.q_pre_mm
    dc = gpd.read_file(p(cfg, "processed") / "dc_sites.gpkg")
    g = dc.merge(r[["site_id", "dq", "dV_m3", "campus_ha"]], on="site_id")
    c = g.geometry.centroid
    seq = LinearSegmentedColormap.from_list("seq_blue", ["#dbeafc", "#84b9f3", "#257de0", "#0b4a91", "#052a57"])
    norm = Normalize(vmin=0, vmax=30)
    fig = plt.figure(figsize=(7.2, 5.6))
    ax = fig.add_axes([0.0, 0.36, 1.0, 0.64])
    _conus_base(ax, cfg)
    size = np.clip(g.dV_m3 / 60, 5, 160)
    order = np.argsort(-g.dV_m3.values)
    sc = ax.scatter(c.iloc[order].x, c.iloc[order].y, s=size.iloc[order], c=g.dq.iloc[order].clip(0, 30), cmap=seq,
                    norm=norm, edgecolor="white", linewidth=0.6, zorder=3)
    cax = fig.add_axes([0.70, 0.43, 0.25, 0.018])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal", extend="max")
    cb.set_label("Increase in runoff, 75 mm storm (mm)", fontsize=7); cb.ax.tick_params(labelsize=7)
    cb.outline.set_visible(False)
    for v in (1000, 5000, 10000):
        ax.scatter([], [], s=v / 60, color="none", edgecolor=INK2, lw=0.8, label=f"{v:,} m³")
    ax.legend(title="Extra runoff volume per storm", loc="lower left", fontsize=7, title_fontsize=7.5,
              labelspacing=1.2, borderpad=0.8, frameon=False)
    ax.set_title("a  Change in potential storm runoff at data center campuses begun 2010–2023", loc="left", x=0.02)

    labels = pd.read_csv(p(cfg, "processed") / "region_labels.csv", index_col=0).metro
    rv = r.groupby("region_id").agg(dV=("dV_m3", "sum"), n=("site_id", "size")).sort_values("dV", ascending=False).head(10)
    rv["label"] = [labels.get(i, i) for i in rv.index]
    axb = fig.add_axes([0.30, 0.04, 0.55, 0.27])
    yy = np.arange(len(rv))[::-1]
    axb.barh(yy, rv.dV / 1000, color=BLUE, height=0.62)
    for y_, v, n in zip(yy, rv.dV / 1000, rv.n):
        axb.text(v + 3, y_, f"{v:,.0f}k  (n={n})", va="center", fontsize=7, color=INK2)
    axb.set_yticks(yy); axb.set_yticklabels(rv.label, fontsize=7)
    axb.set_xlabel("Extra runoff from one 75 mm storm (thousand m³)")
    axb.set_xlim(0, rv.dV.max() / 1000 * 1.3)
    axb.set_title("b  Regions with the largest increase", loc="left", x=-0.5)
    save(fig, "fig6_runoff_change_map", cfg)


def main():
    cfg = load_config()
    for f in (fig1, fig2, fig3, fig4, fig5, fig6, figS1, figS2):
        try:
            f(cfg)
        except FileNotFoundError as e:
            log.warning("skip %s: %s", f.__name__, e)


if __name__ == "__main__":
    main()
