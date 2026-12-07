"""Step 13. Site-specific design storms from NOAA Atlas 14 (Precipitation Frequency Data Server).

For every data center campus in results/tables/runoff_wetland_by_site.csv, the 24-hour
precipitation depth (partial-duration series, mm) for 2-, 10- and 100-year average recurrence
intervals is requested from the NOAA HDSC PFDS at the campus centroid. Locations without
Atlas 14 coverage are flagged (status != ok).
Output: data/processed/atlas14_design_storms.csv
"""
from __future__ import annotations
import json, os, re, time, traceback, urllib.request
import pandas as pd, geopandas as gpd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
P = os.path.join(ROOT, "data", "processed"); OUTF = os.path.join(P, "atlas14_design_storms.csv")
URL = "https://hdsc.nws.noaa.gov/cgi-bin/hdsc/new/cgi_readH5.py?lat={lat:.5f}&lon={lon:.5f}&type=pf&data=depth&units=metric&series=pds"
DUR_24H, ARI = 9, {"p2_24h_mm": 1, "p10_24h_mm": 3, "p100_24h_mm": 6}  # rows: 5,10,15,30,60 min, 2,3,6,12,24 h ...; cols: 1,2,5,10,25,50,100,200,500,1000 yr


def parse(txt):
    m = re.search(r"quantiles\s*=\s*(\[\[.*?\]\])\s*;", txt, re.S)
    if not m:
        return None
    q = json.loads(m.group(1).replace("'", '"'))
    return {k: float(q[DUR_24H][j]) for k, j in ARI.items()}


def main():
    run = pd.read_csv(os.path.join(ROOT, "results", "tables", "runoff_wetland_by_site.csv"))
    dc = gpd.read_file(os.path.join(P, "dc_sites.gpkg"))
    dc = dc[dc.site_id.isin(run.site_id)]
    c = dc.geometry.centroid.to_crs(4326)
    done = pd.read_csv(OUTF) if os.path.exists(OUTF) else pd.DataFrame(columns=["site_id"])
    rows = done.to_dict("records")
    for sid, lon, lat in zip(dc.site_id, c.x, c.y):
        if sid in set(done.site_id):
            continue
        rec = {"site_id": sid, "lon": lon, "lat": lat, "status": "error"}
        for attempt in range(3):
            try:
                req = urllib.request.Request(URL.format(lat=lat, lon=lon), headers={"User-Agent": "research-script"})
                txt = urllib.request.urlopen(req, timeout=60).read().decode("utf-8", "ignore")
                v = parse(txt)
                if v:
                    rec.update(v); rec["status"] = "ok"
                else:
                    rec["status"] = "no_atlas14: " + txt[:80].replace("\n", " ")
                break
            except Exception as e:
                rec["status"] = "error: " + repr(e)[:80]; time.sleep(5)
        rows.append(rec); print(rec, flush=True); time.sleep(0.5)
        pd.DataFrame(rows).to_csv(OUTF, index=False)
    pd.DataFrame(rows).to_csv(OUTF, index=False)
    print("DONE", len(rows), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print(traceback.format_exc(), flush=True)
