"""Before/after summer Landsat LST and NDVI rasters for example data center and warehouse sites.
Outputs GeoTIFF composites, a summary CSV and a 300 dpi map figure in the same folder."""
import os, sys, json, math, warnings
warnings.filterwarnings("ignore")
try:
    import rasterio
    pdir = os.path.join(os.path.dirname(rasterio.__file__), "proj_data")
    if os.path.isdir(pdir):
        os.environ["PROJ_DATA"] = pdir; os.environ["PROJ_LIB"] = pdir
except Exception:
    pass
os.environ.setdefault("GDAL_HTTP_TIMEOUT", "60"); os.environ.setdefault("GDAL_HTTP_CONNECTTIMEOUT", "20")
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling, transform_bounds
from rasterio.transform import from_origin
from rasterio.windows import from_bounds
import pystac_client, planetary_computer
import geopandas as gpd
from rasterio.features import rasterize
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.dirname(os.path.abspath(__file__))
LOG = open(os.path.join(OUT, "log.txt"), "a", buffering=1)
def log(*a):
    s = " ".join(str(x) for x in a); print(s); LOG.write(s + "\n")

SITES = [
    dict(id="DC0297", label="Data center, Atlanta GA", lon=-83.696225, lat=33.599390, cy=2020, region="East"),
    dict(id="WH04681", label="Matched warehouse, Atlanta GA", lon=-84.6441, lat=33.548, cy=2019, region="East"),
    dict(id="DC0083", label="Data center, Eagle Mountain UT", lon=-112.016100, lat=40.268300, cy=2019, region="West"),
    dict(id="WH01338", label="Matched warehouse, Salt Lake UT", lon=-112.0447, lat=40.759, cy=2017, region="West"),
]
HALF = 2500.0; RES = 30.0; DST = "EPSG:5070"
GPKG = os.path.join(OUT, "..", "..", "data", "processed", "study_sites.gpkg")
FP = gpd.read_file(GPKG).to_crs(DST)
idcol = "site_id" if "site_id" in FP.columns else FP.columns[0]
for s_ in SITES:
    g = FP[FP[idcol] == s_["id"]]
    if len(g):
        geom = g.geometry.union_all() if hasattr(g.geometry, "union_all") else g.geometry.unary_union
        s_["geom"] = geom
        c = geom.centroid; s_["xy"] = (c.x, c.y)
    else:
        log("footprint not found", s_["id"])
cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=planetary_computer.sign_inplace)

def to5070(lon, lat):
    from rasterio.warp import transform
    x, y = transform("EPSG:4326", DST, [lon], [lat]); return x[0], y[0]

def grid(site):
    x, y = site.get("xy") or to5070(site["lon"], site["lat"])
    n = int(2 * HALF / RES)
    return from_origin(x - HALF, y + HALF, RES, RES), n, (x, y)

def read_band(href, tr, n):
    with rasterio.open(href) as src:
        b = transform_bounds(DST, src.crs, tr.c, tr.f - n * RES, tr.c + n * RES, tr.f, densify_pts=21)
        w = from_bounds(*b, transform=src.transform).round_offsets().round_lengths()
        arr = src.read(1, window=w, boundless=True, fill_value=0)
        wt = src.window_transform(w)
        out = np.zeros((n, n), dtype="float32")
        reproject(arr.astype("float32"), out, src_transform=wt, src_crs=src.crs, dst_transform=tr, dst_crs=DST,
                  resampling=Resampling.nearest, src_nodata=0, dst_nodata=0)
    return out

def composite(site, years):
    tr, n, _ = grid(site)
    bbox = [site["lon"] - 0.05, site["lat"] - 0.05, site["lon"] + 0.05, site["lat"] + 0.05]
    lst_stack, ndvi_stack, used = [], [], []
    for yr in years:
        items = cat.search(collections=["landsat-c2-l2"], bbox=bbox, datetime=f"{yr}-06-01/{yr}-08-31",
                           query={"eo:cloud_cover": {"lt": 40}, "platform": {"in": ["landsat-8", "landsat-9"]}}).item_collection()
        for it in items:
            try:
                qa = read_band(it.assets["qa_pixel"].href, tr, n).astype("uint16")
                st = read_band(it.assets["lwir11"].href, tr, n)
                red = read_band(it.assets["red"].href, tr, n); nir = read_band(it.assets["nir08"].href, tr, n)
            except Exception as e:
                log("  skip", it.id, e); continue
            bad = (qa == 0) | ((qa & 0b111110) > 0) | (st == 0)
            if bad.mean() > 0.4:
                continue
            lst = np.where(bad, np.nan, st * 0.00341802 + 149.0 - 273.15)
            r = red * 0.0000275 - 0.2; ni = nir * 0.0000275 - 0.2
            ndvi = np.where(bad, np.nan, (ni - r) / np.maximum(ni + r, 1e-6))
            lst_stack.append(lst); ndvi_stack.append(ndvi); used.append(it.id)
    log(f"  {site['id']} {years[0]}-{years[-1]}: {len(used)} clear scenes")
    if not used:
        return None, None, 0, tr
    return np.nanmedian(lst_stack, axis=0), np.nanmedian(ndvi_stack, axis=0), len(used), tr

def save_tif(path, arr, tr):
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1, dtype="float32",
                       crs=DST, transform=tr, nodata=np.nan, compress="deflate") as d:
        d.write(arr.astype("float32"), 1)

res = {}
for s in SITES:
    pre_years = list(range(max(2013, s["cy"] - 4), s["cy"] - 1))
    post_years = list(range(s["cy"] + 2, min(2025, s["cy"] + 5) + 1))
    log("site", s["id"], "pre", pre_years, "post", post_years)
    fpre = os.path.join(OUT, f"{s['id']}_lst_pre.tif")
    if os.path.exists(fpre) and os.path.exists(os.path.join(OUT, f"{s['id']}_ndvi_post.tif")):
        def rd(nm):
            with rasterio.open(os.path.join(OUT, f"{s['id']}_{nm}.tif")) as d: return d.read(1), d.transform
        lp, tr = rd("lst_pre"); la, _ = rd("lst_post"); np_, _ = rd("ndvi_pre"); na, _ = rd("ndvi_post")
        prev = {}
        try:
            import csv as _c
            for row in _c.DictReader(open(os.path.join(OUT, "lst_raster_summary.csv"))): prev[row["site"]] = row
        except Exception: pass
        n1 = int(prev.get(s["id"], {}).get("scenes_before", 0)); n2 = int(prev.get(s["id"], {}).get("scenes_after", 0))
        res[s["id"]] = dict(site=s, lp=lp, la=la, dl=la - lp, dn=na - np_, n1=n1, n2=n2, tr=tr); continue
    lp, np_, n1, tr = composite(s, pre_years)
    la, na, n2, _ = composite(s, post_years)
    if lp is None or la is None:
        log("  missing composite", s["id"]); continue
    for nm, a in (("lst_pre", lp), ("lst_post", la), ("ndvi_pre", np_), ("ndvi_post", na), ("dlst", la - lp), ("dndvi", na - np_)):
        save_tif(os.path.join(OUT, f"{s['id']}_{nm}.tif"), a, tr)
    res[s["id"]] = dict(site=s, lp=lp, la=la, dl=la - lp, dn=na - np_, n1=n1, n2=n2, tr=tr)

# ---------------- figure ----------------
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 8})
order = [s["id"] for s in SITES if s["id"] in res]
fig, axes = plt.subplots(len(order), 4, figsize=(7.2, 1.62 * len(order) + 0.5), dpi=300)
axes = np.atleast_2d(axes)
ext = [-HALF / 1000, HALF / 1000, -HALF / 1000, HALF / 1000]
rows = []
for i, sid in enumerate(order):
    r = res[sid]; s = r["site"]
    n = r["lp"].shape[0]; geom = s.get("geom")
    if geom is not None:
        site_mask = rasterize([(geom, 1)], out_shape=(n, n), transform=r["tr"], all_touched=False).astype(bool)
        ringg = geom.buffer(2000).difference(geom.buffer(1000))
        ring = rasterize([(ringg, 1)], out_shape=(n, n), transform=r["tr"]).astype(bool)
    else:
        yy, xx = np.mgrid[0:n, 0:n]; dist = np.hypot((xx + 0.5) * RES - HALF, HALF - (yy + 0.5) * RES)
        site_mask = dist < 300; ring = (dist > 1000) & (dist < 2000)
    vmin = np.nanpercentile(np.r_[r["lp"].ravel(), r["la"].ravel()], 2); vmax = np.nanpercentile(np.r_[r["lp"].ravel(), r["la"].ravel()], 98)
    panels = [(r["lp"], "inferno", vmin, vmax, "LST before (°C)"), (r["la"], "inferno", vmin, vmax, "LST after (°C)"),
              (r["dl"], "RdBu_r", -12, 12, "Change in LST (°C)"), (r["dn"], "BrBG", -0.6, 0.6, "Change in NDVI")]
    for j, (a, cm, lo, hi, ttl) in enumerate(panels):
        ax = axes[i, j]
        im = ax.imshow(a, cmap=cm, vmin=lo, vmax=hi, extent=ext, interpolation="nearest")
        cx0, cy0 = s.get("xy") or to5070(s["lon"], s["lat"])
        def draw(g, **kw):
            gs = getattr(g, "geoms", [g])
            for p in gs:
                for ringc in [p.exterior] + list(p.interiors):
                    xs, ys = ringc.xy
                    ax.plot((np.array(xs) - cx0) / 1000, (np.array(ys) - cy0) / 1000, **kw)
        if geom is not None:
            col = "cyan" if j < 2 else "black"
            draw(geom, color=col, lw=0.7)
            draw(geom.buffer(1000), color=col, lw=0.5, ls="--")
            draw(geom.buffer(2000), color=col, lw=0.5, ls="--")
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_linewidth(0.8)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02); cb.ax.tick_params(labelsize=6)
        if i == 0: ax.set_title(ttl, fontsize=8)
        ax.text(0.03, 0.97, f"({chr(97 + i * 4 + j)})", transform=ax.transAxes, va="top", fontsize=7, fontweight="bold", color="white" if j < 2 else "black")
        if j == 0:
            ax.set_ylabel(f"{s['label']}\nbuilt {s['cy']}", fontsize=7)
        # scale bar 1 km and north arrow
        ax.plot([-2.3, -1.3], [-2.25, -2.25], color="black" if j >= 2 else "white", lw=1.6)
        ax.text(-1.8, -2.1, "1 km", ha="center", va="bottom", fontsize=5.5, color="black" if j >= 2 else "white")
        ax.annotate("", xy=(2.2, 2.0), xytext=(2.2, 1.35), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="black" if j >= 2 else "white"))
        ax.text(2.2, 2.02, "N", ha="center", va="bottom", fontsize=5.5, color="black" if j >= 2 else "white")
    fp = np.nanmedian(r["dl"][site_mask]); rg = np.nanmedian(r["dl"][ring])
    rows.append(dict(site=sid, label=s["label"], construction_year=s["cy"], scenes_before=r["n1"], scenes_after=r["n2"],
                     footprint_dlst=round(float(fp), 2), ring_dlst=round(float(rg), 2), footprint_minus_ring=round(float(fp - rg), 2),
                     footprint_dndvi=round(float(np.nanmedian(r["dn"][site_mask])), 3), footprint_pixels=int(site_mask.sum())))
fig.text(0.5, 0.004, "Projection: NAD83 / Conus Albers (EPSG:5070). Data: Landsat 8 and 9 Collection 2 Level-2 (30 m), June to August medians.\n"
         "Solid outline: building footprint (OpenStreetMap); dashed lines: 1 and 2 km from the footprint (ring used as reference).", ha="center", fontsize=6)
fig.tight_layout(rect=[0, 0.035, 1, 1], h_pad=0.4, w_pad=0.3)
fig.savefig(os.path.join(OUT, "fig_lst_rasters.png"), dpi=300, facecolor="white")
import csv
with open(os.path.join(OUT, "lst_raster_summary.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
log("DONE", json.dumps(rows))
