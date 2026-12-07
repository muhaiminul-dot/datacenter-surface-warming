"""Step 19. Converting the upper confidence limits on the data center LST excess into an upper
bound on the extra heat flux leaving the footprint surface.

A small extra surface heat flux H (W m-2) raises the surface temperature by about
    dT = H / (h_c + h_r),   h_r = 4 eps sigma T^3,
where h_c is the convective heat-transfer coefficient. Daytime roofs (late morning, light to moderate
wind) are given h_c = 10-20 W m-2 K-1; night-time surfaces in the stable boundary layer h_c = 3-8.
The bound is compared with facility power density of U.S. hyperscale data centers (median
1.56 kW per m2 of building area, IQR 1.11-2.14; Guidi et al., 2026).
Output: results/inference/energy_bound.json
"""
from __future__ import annotations
import json, os
ROOT = os.environ.get("P3ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SIG, EPS = 5.67e-8, 0.92


def bound(dT, T_c, hc_lo, hc_hi):
    hr = 4 * EPS * SIG * (T_c + 273.15) ** 3
    return {"dT_upper": dT, "h_r": hr, "H_lo": dT * (hc_lo + hr), "H_hi": dT * (hc_hi + hr)}


def main():
    inf = json.load(open(os.path.join(ROOT, "results", "inference", "inference_numbers.json")))
    day_hi = inf["region_cluster"]["hi"]
    out = {"day": bound(day_hi, 45.0, 10, 20)}
    nf = os.path.join(ROOT, "results", "night", "night_numbers.json")
    if os.path.exists(nf):
        P = json.load(open(nf))["pooled"]
        for band, Tc in (("aqua_night", 22.0), ("terra_night", 25.0)):
            r = [x for x in P if x.get("spec", "all_lc") == "all_lc" and x["band"] == band and x["window"] == "k2_6" and x["group"] == "DC-WH"]
            if r:
                out[band] = bound(r[0]["hi"], Tc, 3, 8); out[band]["est"] = r[0]["est"]
    PD = {"median": 1560.0, "q25": 1110.0, "q75": 2140.0}
    for k, v in out.items():
        v["share_of_median_power_density_lo"] = v["H_lo"] / PD["median"]; v["share_of_median_power_density_hi"] = v["H_hi"] / PD["median"]
    out["power_density_W_m2"] = PD
    json.dump(out, open(os.path.join(ROOT, "results", "inference", "energy_bound.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
