import numpy as np, pandas as pd, glob, os, sys
src = sys.argv[1]; out = sys.argv[2]
BANDS = ["aqua_night", "aqua_day", "terra_night", "terra_day"]; rows = []
for f in sorted(glob.glob(os.path.join(src, "tile_*.npz"))):
    z = np.load(f, allow_pickle=True); S, N = z["S"], z["N"]; M = np.where(N > 0, S / np.maximum(N, 1), np.nan)
    for yi, y in enumerate(z["years"]):
        d = pd.DataFrame({"grow": z["grow"], "gcol": z["gcol"], "region_id": z["region"], "year": int(y)})
        for b, nm in enumerate(BANDS):
            d[nm] = np.round(M[:, yi, b], 3); d["n_" + nm] = N[:, yi, b].astype(int)
        rows.append(d)
pan = pd.concat(rows, ignore_index=True); pan.to_csv(os.path.join(out, "modis_pixel_panel.csv.gz"), index=False, compression="gzip"); print(pan.shape, pan.region_id.nunique())
print(pan[BANDS].describe().round(2))
