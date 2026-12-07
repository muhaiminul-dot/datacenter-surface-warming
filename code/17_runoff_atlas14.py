"""Step 17. Runoff change with site-specific NOAA Atlas 14 design storms (2-, 10-, 100-year, 24 h).

Uses the pre- and post-construction campus curve numbers of step 06 and the Atlas 14 depths of
step 13. Campuses outside Atlas 14 coverage (Oregon and Washington) are reported separately with
the 50 mm western design storm of step 06.
Output: results/tables/runoff_atlas14_by_site.csv, results/tables/runoff_atlas14_summary.csv
"""
from __future__ import annotations
import json, os
import numpy as np, pandas as pd
ROOT = os.environ.get("P3ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
T = os.path.join(ROOT, "results", "tables")


def q(P, cn):
    if not (np.isfinite(P) and np.isfinite(cn)):
        return np.nan
    s = 25400.0 / cn - 254.0
    return (P - 0.2 * s) ** 2 / (P + 0.8 * s) if P > 0.2 * s else 0.0


def main():
    r = pd.read_csv(os.path.join(T, "runoff_wetland_by_site.csv"))
    a = pd.read_csv(os.environ.get("P3ATLAS", os.path.join(ROOT, "data", "processed", "atlas14_design_storms.csv")))
    d = r.merge(a[["site_id", "status", "p2_24h_mm", "p10_24h_mm", "p100_24h_mm"]], on="site_id", how="left")
    d["atlas14"] = d.status.eq("ok")
    for rp in ("p2", "p10", "p100"):
        P = d[f"{rp}_24h_mm"]
        d[f"dq_{rp}_mm"] = [q(p, cpost) - q(p, cpre) if ok else np.nan for p, cpre, cpost, ok in zip(P, d.cn_pre, d.cn_post, d.atlas14)]
        d[f"dV_{rp}_m3"] = d[f"dq_{rp}_mm"] / 1000 * d.campus_ha * 1e4
    d["dq_50mm"] = [q(50, b) - q(50, a_) for a_, b in zip(d.cn_pre, d.cn_post)]
    d["dV_50mm_m3"] = d.dq_50mm / 1000 * d.campus_ha * 1e4
    d.to_csv(os.path.join(T, "runoff_atlas14_by_site.csv"), index=False)
    A = d[d.atlas14]; N = d[~d.atlas14]
    rows = []
    for rp in ("p2", "p10", "p100"):
        rows.append({"storm": rp, "n_campus": len(A), "median_depth_mm": A[f"{rp}_24h_mm"].median(), "depth_iqr": f"{A[f'{rp}_24h_mm'].quantile(.25):.0f}-{A[f'{rp}_24h_mm'].quantile(.75):.0f}",
                     "median_dq_mm": A[f"dq_{rp}_mm"].median(), "dq_iqr": f"{A[f'dq_{rp}_mm'].quantile(.25):.1f}-{A[f'dq_{rp}_mm'].quantile(.75):.1f}",
                     "total_dV_Mm3": A[f"dV_{rp}_m3"].sum() / 1e6})
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(T, "runoff_atlas14_summary.csv"), index=False)
    extra = {"n_no_atlas14": int(len(N)), "regions_no_atlas14": sorted(N.region_id.unique().tolist()),
             "no_atlas14_dV_50mm_Mm3": float(N.dV_50mm_m3.sum() / 1e6), "no_atlas14_median_dq_50mm": float(N.dq_50mm.median()),
             "atlas14_p2_vs_75mm_corr_note": "", "share_campus_p2_below_75": float((A.p2_24h_mm < 75).mean()),
             "nova_dV_p2_Mm3": float(A[A.region_id == "R060"].dV_p2_m3.sum() / 1e6)}
    json.dump({"summary": S.to_dict("records"), **extra}, open(os.path.join(T, "runoff_atlas14_numbers.json"), "w"), indent=1, default=float)
    print(S); print(extra)


if __name__ == "__main__":
    main()
