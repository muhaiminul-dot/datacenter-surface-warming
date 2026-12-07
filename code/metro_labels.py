"""Label study regions with the nearest large metro area (for tables only)."""
import geopandas as gpd, numpy as np, pandas as pd
METROS = {"Northern Virginia (Ashburn)": (39.04, -77.49), "Dallas-Fort Worth": (32.78, -96.80), "Phoenix": (33.45, -112.07),
 "Chicago": (41.88, -87.63), "Atlanta": (33.75, -84.39), "Columbus OH": (39.96, -83.00), "Des Moines": (41.59, -93.62),
 "Omaha-Council Bluffs": (41.26, -95.93), "Salt Lake City": (40.76, -111.89), "Portland OR / Hillsboro": (45.52, -122.68),
 "The Dalles OR": (45.60, -121.18), "Quincy WA": (47.23, -119.85), "San Jose / Bay Area": (37.34, -121.89),
 "Los Angeles": (34.05, -118.24), "Las Vegas / Reno": (36.17, -115.14), "Reno": (39.53, -119.81), "Denver": (39.74, -104.99),
 "San Antonio": (29.42, -98.49), "Austin": (30.27, -97.74), "Houston": (29.76, -95.37), "New York / New Jersey": (40.71, -74.01),
 "Boston": (42.36, -71.06), "Philadelphia": (39.95, -75.17), "Richmond VA": (37.54, -77.44), "Charlotte": (35.23, -80.84),
 "Raleigh-Durham": (35.78, -78.64), "Nashville": (36.16, -86.78), "Memphis": (35.15, -90.05), "Kansas City": (39.10, -94.58),
 "Minneapolis": (44.98, -93.27), "Seattle": (47.61, -122.33), "Miami": (25.76, -80.19), "Jacksonville": (30.33, -81.66),
 "Orlando-Tampa": (28.54, -81.38), "Salt Lake / Eagle Mountain": (40.31, -112.01), "Sacramento": (38.58, -121.49),
 "Pittsburgh": (40.44, -79.99), "Cleveland": (41.50, -81.69), "Detroit": (42.33, -83.05), "St. Louis": (38.63, -90.20),
 "Oklahoma City": (35.47, -97.52), "Lincoln NE": (40.81, -96.70), "Cheyenne": (41.14, -104.82), "Huntsville AL": (34.73, -86.59),
 "Lenoir NC": (35.91, -81.54), "Moncks Corner SC": (33.20, -80.01), "Mayes County OK": (36.30, -95.23),
 "Altoona IA": (41.64, -93.46), "Albuquerque": (35.08, -106.65),
 "Indianapolis": (39.77, -86.16), "Prineville OR": (44.30, -120.83), "Hermiston-Umatilla OR": (45.84, -119.29),
 "Los Lunas NM": (34.81, -106.73), "Boydton VA (Mecklenburg Co.)": (36.67, -78.39), "Columbus-New Albany OH": (40.06, -82.88), "Omaha (Sarpy County) NE": (41.15, -96.04), "Milwaukee": (43.04, -87.91), "Buffalo": (42.89, -78.88), "Baltimore": (39.29, -76.61)}
def label(proc):
    s = gpd.read_file(proc / "dc_sites.gpkg"); s["c"] = s.geometry.centroid.to_crs(4326)
    lab = {}
    for rid, g in s.groupby("region_id"):
        y, x = g.c.y.mean(), g.c.x.mean()
        best = min(METROS, key=lambda k: (METROS[k][0]-y)**2 + ((METROS[k][1]-x)*np.cos(np.radians(y)))**2)
        lab[rid] = best
    return pd.Series(lab, name="metro")
if __name__ == "__main__":
    from common import load_config, p
    cfg = load_config(); proc = p(cfg, "processed")
    m = label(proc); m.to_csv(proc / "region_labels.csv")
    t = pd.read_csv(p(cfg, "results") / "tables" / "top_regions.csv").merge(m, left_on="region_id", right_index=True)
    t.to_csv(p(cfg, "results") / "tables" / "top_regions.csv", index=False); print(t.round(2).to_string(index=False))
