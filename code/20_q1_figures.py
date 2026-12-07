"""Step 20. Figures for the revision: night-time MODIS event study (Fig 6), surface properties
(Fig 7), inference checks (Fig S4) and Atlas 14 runoff (Fig S5). Each figure is drawn only if
its inputs exist."""
from __future__ import annotations
import json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = os.environ.get("P3ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = os.path.join(ROOT, "results"); FIG = os.path.join(R, "figures"); os.makedirs(FIG, exist_ok=True)
BLUE, ORANGE, AQUA, YELLOW, GREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#008a17"
GREY, INK, INK2 = "#b8b8b8", "#1f1f1f", "#5c5c5c"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titlesize": 9, "axes.titleweight": "bold", "legend.frameon": False, "lines.linewidth": 1.8})
def save(fig, name):
    for ext in ("png", "pdf"): fig.savefig(os.path.join(FIG, f"{name}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig); print("saved", name)


def fig_night():
    f = os.path.join(R, "night", "night_event_study.csv")
    if not os.path.exists(f): return
    es = pd.read_csv(f); P = pd.read_csv(os.path.join(R, "night", "night_pooled.csv"))
    es = es[es.spec == "all_lc"]; P = P[P.spec == "all_lc"]
    bands = [("aqua_night", "a  Aqua night, about 01:30"), ("terra_night", "b  Terra night, about 22:30"),
             ("terra_day", "c  Terra day, about 10:30"), ("aqua_day", "d  Aqua day, about 13:30")]
    fig, axs = plt.subplots(2, 2, figsize=(7.4, 5.6), sharex=True); axs = axs.ravel()
    for ax, (b, t) in zip(axs, bands):
        for g, c, lab, off in (("WH", BLUE, "Warehouses", -0.12), ("DC", ORANGE, "Data centers", 0.12)):
            d = es[(es.band == b) & (es.group == g)].sort_values("k")
            k = np.r_[d.k.values, -2]; co = np.r_[d.coef.values, 0]; se = np.r_[d.se.values, 0]; o = np.argsort(k)
            ax.errorbar(k[o] + off, co[o], yerr=1.96 * se[o], color=c, marker="o", ms=3.5, capsize=0, lw=1.4, label=lab)
        ax.axhline(0, color=INK2, lw=0.6); ax.axvline(-0.5, color=GREY, lw=0.6, ls=":")
        r = P[(P.band == b) & (P.window == "k2_6") & (P.group == "DC-WH")].iloc[0]
        ax.text(0.02, 0.95, (f"Data center minus warehouse, k = 2–6:\n{r.est:+.2f} °C (95% CI {r.lo:.2f} to {r.hi:.2f})").replace("-", "−").replace("2−6", "2–6"), transform=ax.transAxes, va="top", fontsize=7, color=INK)
        ax.set_title(t, loc="left")
    for ax in axs[2:]: ax.set_xlabel("Years since construction began (k)")
    for ax in axs[::2]: ax.set_ylabel("Change in pixel LST per unit\nfootprint share (°C)")
    axs[0].legend(loc="lower right", fontsize=7)
    plt.tight_layout(); save(fig, "fig_night_modis")


def fig_mechanism():
    f = os.path.join(R, "mechanism", "surface_properties_by_site.csv")
    if not os.path.exists(f): return
    S = pd.read_csv(f); N = json.load(open(os.path.join(R, "mechanism", "mechanism_numbers.json")))
    fig, axs = plt.subplots(1, 3, figsize=(7.6, 2.7))
    ax = axs[0]
    bp = ax.boxplot([S[S.dc == 0].albedo_site, S[S.dc == 1].albedo_site], widths=0.55, patch_artist=True, showfliers=False, medianprops={"color": INK})
    for p_, c in zip(bp["boxes"], [BLUE, ORANGE]): p_.set_facecolor(c); p_.set_alpha(0.85)
    ax.set_xticks([1, 2]); ax.set_xticklabels(["Warehouses", "Data\ncenters"]); ax.set_ylabel("Footprint albedo"); ax.set_title("a", loc="left")
    for ax, v, lab, t in ((axs[1], "d_albedo", "Site minus ring albedo", "b"), (axs[2], "d_ndvi", "Site minus ring NDVI", "c")):
        for g, c, l in ((0, BLUE, "Warehouses"), (1, ORANGE, "Data centers")):
            m = S.dc == g; ax.scatter(S[v][m], S.d_lst[m], s=7, color=c, alpha=0.65, lw=0, label=l)
        b = np.polyfit(S[v], S.d_lst, 1); xx = np.linspace(S[v].quantile(0.01), S[v].quantile(0.99), 10); ax.plot(xx, np.polyval(b, xx), color=INK, lw=1)
        ax.axhline(0, color=INK2, lw=0.5); ax.set_xlabel(lab); ax.set_title(t, loc="left")
    axs[1].set_ylabel("Site minus ring LST (°C)"); axs[2].legend(fontsize=7, loc="upper right")
    plt.tight_layout(); save(fig, "fig_surface_properties")


def fig_inference():
    f = os.path.join(R, "inference", "inference_numbers.json")
    if not os.path.exists(f): return
    N = json.load(open(f)); perm = pd.read_csv(os.path.join(R, "inference", "randomization_draws.csv")).perm_est
    lo = pd.read_csv(os.path.join(R, "inference", "leave_one_region_out.csv"))
    lab = pd.read_csv(os.path.join(ROOT, "data", "processed", "region_labels.csv"), index_col=0).metro if os.path.exists(os.path.join(ROOT, "data", "processed", "region_labels.csv")) else None
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axs[0]; ax.hist(perm, bins=35, color=GREY, edgecolor="white")
    ax.axvline(N["replication"]["est"], color=ORANGE, lw=2, label=f"Observed {N['replication']['est']:.2f} °C")
    ax.set_xlabel("Data center excess under random relabelling (°C)"); ax.set_ylabel("Permutations")
    ax.legend(fontsize=7, loc="upper right"); ax.set_title(f"a  Randomization p = {N['randomization']['p_two_sided']:.2f}", loc="left")
    ax = axs[1]; lo = lo.sort_values("est"); y = np.arange(len(lo))
    ax.errorbar(lo.est, y, xerr=1.96 * lo.se, fmt="o", color=BLUE, ms=3, lw=0.8)
    ax.axvline(N["replication"]["est"], color=ORANGE, lw=1); ax.axvline(0, color=INK2, lw=0.6, ls="--")
    names = [lab.get(r, r) if lab is not None else r for r in lo.left_out]
    dup = pd.Series(names).duplicated(keep=False).values
    names = [f"{n} ({r})" if dd else n for n, r, dd in zip(names, lo.left_out, dup)]
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=5.5); ax.set_xlabel("Estimate without the region (°C)")
    ax.set_title("b  Leave one region out", loc="left")
    plt.tight_layout(); save(fig, "figS4_inference_checks")


def fig_atlas():
    f = os.path.join(R, "tables", "runoff_atlas14_by_site.csv")
    if not os.path.exists(f): return
    d = pd.read_csv(f); A = d[d.atlas14]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9))
    ax = axs[0]; bp = ax.boxplot([A.p2_24h_mm, A.p10_24h_mm, A.p100_24h_mm], widths=0.55, patch_artist=True, showfliers=False, medianprops={"color": INK})
    for p_, c in zip(bp["boxes"], [AQUA, BLUE, "#0b4a8f"]): p_.set_facecolor(c); p_.set_alpha(0.85)
    ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["2-yr", "10-yr", "100-yr"]); ax.set_ylabel("24-h design storm depth (mm)"); ax.set_title("a", loc="left")
    ax = axs[1]; bp = ax.boxplot([A.dq_p2_mm, A.dq_p10_mm, A.dq_p100_mm], widths=0.55, patch_artist=True, showfliers=False, medianprops={"color": INK})
    for p_, c in zip(bp["boxes"], [AQUA, BLUE, "#0b4a8f"]): p_.set_facecolor(c); p_.set_alpha(0.85)
    ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["2-yr", "10-yr", "100-yr"]); ax.set_ylabel("Increase in runoff depth (mm)"); ax.set_title("b", loc="left")
    plt.tight_layout(); save(fig, "figS5_runoff_atlas14")


if __name__ == "__main__":
    fig_night(); fig_mechanism(); fig_inference(); fig_atlas()
