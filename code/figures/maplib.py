import struct, numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MPoly, FancyArrow

def read_dbf(path):
    with open(path, "rb") as f:
        _, _, _, _, n, hlen, rlen = struct.unpack("<BBBBIHH20x", f.read(32))
        fields = []
        while True:
            b = f.read(32)
            if b[0] == 0x0D: break
            fields.append((b[:11].split(b"\x00")[0].decode(), b[11:12].decode(), b[16]))
        f.seek(hlen); out = []
        for _ in range(n):
            r = f.read(rlen); pos = 1; rec = {}
            for name, t, ln in fields:
                rec[name] = r[pos:pos + ln].decode("latin1").strip(); pos += ln
            out.append(rec)
    return out

def read_shp(path):
    shapes = []
    with open(path, "rb") as f:
        f.seek(100)
        while True:
            h = f.read(8)
            if len(h) < 8: break
            _, clen = struct.unpack(">ii", h); c = f.read(clen * 2)
            st = struct.unpack("<i", c[:4])[0]
            if st == 0: shapes.append([]); continue
            nparts, npts = struct.unpack("<ii", c[36:44])
            parts = list(struct.unpack(f"<{nparts}i", c[44:44 + 4 * nparts])) + [npts]
            pts = np.frombuffer(c[44 + 4 * nparts:44 + 4 * nparts + 16 * npts], dtype="<f8").reshape(-1, 2)
            shapes.append([pts[parts[i]:parts[i + 1]] for i in range(nparts)])
    return shapes

# Albers equal-area conic, NAD83 / CONUS Albers (EPSG:5070)
A = 6378137.0; F = 1 / 298.257222101; E2 = 2 * F - F * F; E = np.sqrt(E2)
def _q(phi):
    s = np.sin(phi); return (1 - E2) * (s / (1 - E2 * s * s) - (1 / (2 * E)) * np.log((1 - E * s) / (1 + E * s)))
def _m(phi):
    s = np.sin(phi); return np.cos(phi) / np.sqrt(1 - E2 * s * s)
P1, P2, P0, L0 = np.radians([29.5, 45.5, 23.0, -96.0])
M1, M2, Q1, Q2, Q0 = _m(P1), _m(P2), _q(P1), _q(P2), _q(P0)
N_ = (M1 ** 2 - M2 ** 2) / (Q2 - Q1); C_ = M1 ** 2 + N_ * Q1; R0 = A * np.sqrt(C_ - N_ * Q0) / N_
def albers(lon, lat):
    lon = np.radians(np.asarray(lon, float)); lat = np.radians(np.asarray(lat, float))
    rho = A * np.sqrt(C_ - N_ * _q(lat)) / N_; th = N_ * (lon - L0)
    return rho * np.sin(th), R0 - rho * np.cos(th)

EXCL = {"AK", "HI", "PR", "GU", "VI", "AS", "MP"}
def conus_states(base="../../data/raw/states/cb_2024_us_state_500k"):
    recs = read_dbf(base + ".dbf"); shp = read_shp(base + ".shp"); out = []
    for r, s in zip(recs, shp):
        if r.get("STUSPS") in EXCL: continue
        out.append((r.get("STUSPS"), [np.column_stack(albers(p[:, 0], p[:, 1])) for p in s if len(p) > 20]))
    return out

def draw_states(ax, states, fc="#f2f2f2", ec="#9a9a9a", lw=0.35):
    for _, parts in states:
        for p in parts:
            ax.add_patch(MPoly(p, closed=True, fc=fc, ec=ec, lw=lw, zorder=1))
    ax.set_xlim(-2.40e6, 2.30e6); ax.set_ylim(0.25e6, 3.22e6); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_linewidth(1.0); s.set_color("black")   # neat line

def map_elements(ax, scale_km=500, loc_scale=(0.04, 0.06), loc_arrow=(0.95, 0.80), note=True, fs=7):
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim(); W = x1 - x0; H = y1 - y0
    sx, sy = x0 + loc_scale[0] * W, y0 + loc_scale[1] * H; L = scale_km * 1000; h = 0.012 * H
    for k in range(4):
        ax.add_patch(plt.Rectangle((sx + k * L / 4, sy), L / 4, h, fc="black" if k % 2 == 0 else "white", ec="black", lw=0.6, zorder=6))
    for k, lab in ((0, "0"), (4, f"{scale_km} km")):
        ax.text(sx + k * L / 4, sy + 1.8 * h, lab, ha="center", va="bottom", fontsize=fs, zorder=6)
    ax_, ay_ = x0 + loc_arrow[0] * W, y0 + loc_arrow[1] * H
    ax.annotate("", xy=(ax_, ay_ + 0.09 * H), xytext=(ax_, ay_), arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.7", lw=1.4, color="black"), zorder=6)
    ax.text(ax_, ay_ + 0.10 * H, "N", ha="center", va="bottom", fontsize=fs + 2, fontweight="bold", zorder=6)
    if note:
        ax.text(x1 - 0.01 * W, y0 + 0.015 * H, "Projection: NAD83 / Conus Albers (EPSG:5070)\nBoundaries: US Census Bureau, 2024",
                ha="right", va="bottom", fontsize=fs - 1, color="#333333", zorder=6)
