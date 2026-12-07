"""Step 12. Night-time and daytime MODIS land surface temperature (1 km) around all data centers
and warehouse/industrial candidates.

Why: Landsat observes at about 10:30, when solar heating dominates. Waste heat should be most
visible at night. MODIS Aqua (about 01:30 and 13:30) and Terra (about 22:30 and 10:30) give
four overpass times. The 1 km pixel is coarse, so the design uses the footprint fraction of each
new building in each pixel as a dose (see 15_night_analysis.py).

Data : MOD11A2 / MYD11A2 Collection 6.1 8-day LST composites (Microsoft Planetary Computer,
       collection modis-11A2-061, no account needed). Composites starting 2 Jun to 21 Aug
       (day of year 153-233), 2005-2025. QC: mandatory QA good, or other quality with LST
       error <= 2 K.
Steps: (1) footprint fraction of every site (dc_sites + control_candidates) in every MODIS
       pixel (sinusoidal grid, equal area); (2) panel pixels = pixels within 2 pixels of any
       footprint; (3) summer mean LST per pixel, year and overpass.
Output: data/modis/modis_footprint_fractions.csv, data/modis/modis_pixel_panel.csv.gz
Usage : python 12_modis_lst.py      (resumable; checkpoints one MODIS tile at a time)
"""
from __future__ import annotations
import os, re, sys, time, traceback, warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
P = os.path.join(ROOT, "data", "processed"); OUT = os.path.join(ROOT, "data", "modis"); os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(OUT, "modis_log.txt"), "a")
def say(*a):
    m = time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(str(x) for x in a); print(m, flush=True); LOG.write(m + "\n"); LOG.flush()
os.environ.update(GDAL_HTTP_MULTIRANGE="YES", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
                  VSI_CACHE="TRUE", GDAL_HTTP_MAX_RETRY="6", GDAL_HTTP_RETRY_DELAY="3", GDAL_CACHEMAX="256",
                  GDAL_HTTP_TIMEOUT="60", GDAL_HTTP_CONNECTTIMEOUT="20")
import geopandas as gpd
from shapely.geometry import box
import rasterio
from rasterio.windows import Window
import pystac_client, planetary_computer as pc
from pyproj import Transformer

SINU = "+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +R=6371007.181 +units=m +no_defs"
PIX = 926.625433055833; X0 = -20015109.355798; Y0 = 10007554.677899; TILE = 1200
Y_START, Y_END = int(os.environ.get("MODIS_Y0", 2005)), int(os.environ.get("MODIS_Y1", 2025))
DOY0, DOY1 = 153, 233
BANDS = ["aqua_night", "aqua_day", "terra_night", "terra_day"]
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"; COLL = "modis-11A2-061"


def footprint_fractions():
    f = os.path.join(OUT, "modis_footprint_fractions.csv")
    if os.path.exists(f):
        return pd.read_csv(f)
    dc = gpd.read_file(os.path.join(P, "dc_sites.gpkg")); wh = gpd.read_file(os.path.join(P, "control_candidates.gpkg"))
    s = pd.concat([dc, wh], ignore_index=True)[["site_id", "group", "region_id", "area_m2", "geometry"]]
    s = gpd.GeoDataFrame(s, geometry="geometry", crs=dc.crs).to_crs(SINU)
    rows = []
    for sid, rid, g in zip(s.site_id, s.region_id, s.geometry):
        minx, miny, maxx, maxy = g.bounds
        c0, c1 = int((minx - X0) // PIX), int((maxx - X0) // PIX); r0, r1 = int((Y0 - maxy) // PIX), int((Y0 - miny) // PIX)
        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                a = g.intersection(box(X0 + c * PIX, Y0 - (r + 1) * PIX, X0 + (c + 1) * PIX, Y0 - r * PIX)).area
                if a > 0:
                    rows.append((sid, rid, r, c, a / PIX ** 2))
    fr = pd.DataFrame(rows, columns=["site_id", "region_id", "grow", "gcol", "frac"])
    fr.to_csv(f, index=False); say("footprint fractions:", len(fr), "site-pixels,", fr.site_id.nunique(), "sites")
    return fr


def panel_pixels(fr):
    base = fr.drop_duplicates(["grow", "gcol"])[["grow", "gcol", "region_id"]]
    parts = []
    for dr in range(-2, 3):
        for dc_ in range(-2, 3):
            b = base.copy(); b["grow"] += dr; b["gcol"] += dc_; parts.append(b)
    px = pd.concat(parts).drop_duplicates(["grow", "gcol"]).reset_index(drop=True)
    px["h"] = px.gcol // TILE; px["v"] = px.grow // TILE; px["lr"] = px.grow % TILE; px["lc"] = px.gcol % TILE
    return px


def qc_ok(q):
    m = q & 3; err = (q >> 6) & 3
    return (m == 0) | ((m == 1) & (err <= 1))


def find_key(item, pat):
    for k in item.assets:
        if k.lower() == pat.lower():
            return k
    for k in item.assets:
        if pat.lower() in k.lower():
            return k
    raise KeyError(f"{pat} not in {list(item.assets)}")


def read_item(item, windows, npx):
    """Return (platform, year, night array, day array) for the panel pixels of one tile."""
    plat = "aqua" if item.id.upper().startswith("MYD") else "terra"
    year = int(re.search(r"\.A(\d{4})(\d{3})\.", item.id).group(1))
    out = {}
    for which in ("Night", "Day"):
        vals = np.full(npx, np.nan)
        hl = pc.sign(item.assets[find_key(item, f"LST_{which}_1km")].href); hq = pc.sign(item.assets[find_key(item, f"QC_{which}")].href)
        with rasterio.open(hl) as sl, rasterio.open(hq) as sq:
            for (r0, c0, h, w, idx, rr, cc) in windows:
                l = sl.read(1, window=Window(c0, r0, w, h)); q = sq.read(1, window=Window(c0, r0, w, h))
                lv, qv = l[rr - r0, cc - c0].astype(float), q[rr - r0, cc - c0]
                ok = (lv > 0) & qc_ok(qv)
                v = np.where(ok, lv * 0.02 - 273.15, np.nan); vals[idx] = v
        out[which] = vals
    return plat, year, out["Night"], out["Day"]


def main():
    fr = footprint_fractions(); px = panel_pixels(fr)
    say("panel pixels:", len(px), "tiles:", px.groupby(["h", "v"]).ngroups)
    tr = Transformer.from_crs(SINU, "EPSG:4326", always_xy=True)
    cat = pystac_client.Client.open(STAC)
    years = list(range(Y_START, Y_END + 1)); ny = len(years)
    for (h, v), tp in px.groupby(["h", "v"]):
        ck = os.path.join(OUT, f"tile_h{h:02d}v{v:02d}.npz")
        if os.path.exists(ck):
            continue
        tp = tp.reset_index(drop=True); npx = len(tp)
        windows = []
        for rid, g in tp.groupby("region_id"):
            # split a region into compact windows (gaps > 60 px start a new window)
            g = g.sort_values("lr")
            for _, gg in g.groupby((g.lr.diff() > 60).cumsum()):
                r0, r1, c0, c1 = gg.lr.min(), gg.lr.max(), gg.lc.min(), gg.lc.max()
                windows.append((int(r0), int(c0), int(r1 - r0 + 1), int(c1 - c0 + 1), gg.index.values, gg.lr.values, gg.lc.values))
        cx = X0 + (h * TILE + 600) * PIX; cy = Y0 - (v * TILE + 600) * PIX; lon, lat = tr.transform(cx, cy)
        items = []
        for y in years:
            for attempt in range(5):
                try:
                    its = list(cat.search(collections=[COLL], bbox=[lon - 0.01, lat - 0.01, lon + 0.01, lat + 0.01], datetime=f"{y}-05-25/{y}-09-05").items())
                    break
                except Exception as e:
                    say("search retry", h, v, y, e); time.sleep(5); its = []
            for it in its:
                m = re.search(r"\.A(\d{4})(\d{3})\.h(\d\d)v(\d\d)\.", it.id)
                if m and int(m.group(3)) == h and int(m.group(4)) == v and DOY0 <= int(m.group(2)) <= DOY1 and int(m.group(1)) == y:
                    items.append(it)
        if items and h == px.h.iloc[0] and v == px.v.iloc[0]:
            say("asset keys:", list(items[0].assets))
        say(f"tile h{h:02d}v{v:02d}: {npx} pixels, {len(windows)} windows, {len(items)} items")
        S = np.zeros((npx, ny, 4)); N = np.zeros((npx, ny, 4)); fails = 0
        with ThreadPoolExecutor(max_workers=int(os.environ.get("MODIS_THREADS", 12))) as ex:
            futs = {ex.submit(read_item, it, windows, npx): it for it in items}
            for f in as_completed(futs):
                try:
                    plat, year, night, day = f.result()
                except Exception as e:
                    fails += 1
                    if fails <= 5: say("item failed", futs[f].id, repr(e)[:200])
                    continue
                yi = years.index(year); b0 = 0 if plat == "aqua" else 2
                for b, arr in ((b0, night), (b0 + 1, day)):
                    ok = np.isfinite(arr); S[ok, yi, b] += arr[ok]; N[ok, yi, b] += 1
        np.savez_compressed(ck, S=S, N=N, grow=tp.grow.values, gcol=tp.gcol.values, region=tp.region_id.values.astype(str), years=np.array(years))
        say(f"  saved, failed items {fails}, valid aqua-night share {np.mean(N[:, :, 0] > 0):.2f}")
    rows = []
    for (h, v), _ in px.groupby(["h", "v"]):
        z = np.load(os.path.join(OUT, f"tile_h{h:02d}v{v:02d}.npz"), allow_pickle=True)
        S, N = z["S"], z["N"]; M = np.where(N > 0, S / np.maximum(N, 1), np.nan)
        for yi, y in enumerate(z["years"]):
            d = pd.DataFrame({"grow": z["grow"], "gcol": z["gcol"], "region_id": z["region"], "year": int(y)})
            for b, nm in enumerate(BANDS):
                d[nm] = np.round(M[:, yi, b], 3); d["n_" + nm] = N[:, yi, b].astype(int)
            rows.append(d)
    pan = pd.concat(rows, ignore_index=True)
    pan.to_csv(os.path.join(OUT, "modis_pixel_panel.csv.gz"), index=False, compression="gzip")
    say("DONE panel rows", len(pan))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        say("FATAL", traceback.format_exc())
