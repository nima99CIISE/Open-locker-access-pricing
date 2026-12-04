"""Population-weighted calibration layer from GHS-POP.

Takes the JRC GHS-POP 2025 100 m grid (World Mollweide, ESRI:54009, values are
residents per cell) and produces three quantities:

  P_H   population inside the convex hull of the locker set
  q_H   Q_Poland * P_H / P_Poland, the routed volume of that same footprint
  a population-weighted sample of recipient locations, from which F(d) and the
  per-machine catchments p_j are rebuilt

The hull is transformed into Mollweide rather than the grid into lon/lat, so
population counts are never resampled: cells are equal-area in the native grid
and mass is preserved.

Accepts either form of the input, and treats both identically once the cell
centres are in hand:

    python popweight.py GHS_POP_..._R3_C20.tif     the full tile, windowed here
    python popweight.py warsaw_pop.tif             already cropped
    python popweight.py warsaw_pop.csv.gz          from crop_ghspop.py
"""
import os
ROOT = os.environ.get("LOCKER_ROOT", os.path.dirname(os.path.abspath(__file__)))
import json, sys, os
import numpy as np
from scipy.spatial import ConvexHull
from shapely.geometry import Polygon
from shapely.ops import transform as shp_transform
import shapely
import pyproj

SRC = os.path.join(ROOT, "warsaw_lockers.geojson")
OUT = os.path.join(ROOT, "popgrid.npz")
N_SAMPLE = 400_000

# GUS, preliminary estimate for 31 December 2025, "Sytuacja spoleczno-
# gospodarcza kraju: Ludnosc", published 30 January 2026. Year-matched to the
# 2025 parcel volume below, which is the UKE market total for the same year.
P_POLAND = 37_332_000
Q_POLAND_PER_DAY = 1397.7e6/365

MOLL = "ESRI:54009"
LAT0 = 52.23
KLAT, KLON = 111.32, 111.32*np.cos(np.radians(LAT0))


def locker_points():
    """Locker coordinates in lon/lat and in the paper's local km frame."""
    feats = json.load(open(SRC))["features"]
    rows = [(f["geometry"]["coordinates"][1], f["geometry"]["coordinates"][0])
            for f in feats if (f.get("geometry") or {}).get("type") == "Point"]
    lat = np.array([r[0] for r in rows])
    lon = np.array([r[1] for r in rows])
    P = np.column_stack([(lon - lon.mean())*KLON, (lat - lat.mean())*KLAT])
    return lon, lat, P, lon.mean(), lat.mean()


def cells_from_csv(path):
    """x, y, pop, cell size. Cell size is read off the coordinate lattice."""
    a = np.loadtxt(path, delimiter=",", skiprows=1)
    x, y, w = a[:, 0], a[:, 1], a[:, 2]
    ux = np.unique(np.diff(np.unique(x)))
    res = float(ux.min())
    return x, y, w, res


def cells_from_tif(path, xlim, ylim):
    """x, y, pop, cell size, windowed to a bounding box without inverting the
    affine transform: some affine and rasterio version pairs raise on that."""
    import rasterio
    with rasterio.open(path) as src:
        t = src.transform
        a, b, x0 = t.a, t.b, t.c
        d, e, y0 = t.d, t.e, t.f
        if b != 0.0 or d != 0.0:
            sys.exit("rotated grid; this script assumes north-up")
        if src.crs is not None and src.crs.to_string() != MOLL:
            print(f"  note: CRS is {src.crs.to_string()}, expected {MOLL}")
        c_lo = max(int(np.floor((xlim[0] - x0)/a)), 0)
        c_hi = min(int(np.ceil((xlim[1] - x0)/a)), src.width)
        r_lo = max(int(np.floor((ylim[1] - y0)/e)), 0)
        r_hi = min(int(np.ceil((ylim[0] - y0)/e)), src.height)
        if c_hi <= c_lo or r_hi <= r_lo:
            sys.exit("the hull does not intersect this grid; wrong tile?")
        win = rasterio.windows.Window(c_lo, r_lo, c_hi - c_lo, r_hi - r_lo)
        band = src.read(1, window=win).astype(np.float64)
        band[band < 0] = 0.0
        nx0, ny0 = x0 + c_lo*a, y0 + r_lo*e
    r, c = np.nonzero(band)
    return nx0 + (c + 0.5)*a, ny0 + (r + 0.5)*e, band[r, c], abs(a)


def main(path):
    lon, lat, P, lon0, lat0 = locker_points()
    pts = np.column_stack([lon, lat])
    hull_ll = Polygon(pts[ConvexHull(pts).vertices])

    fwd = pyproj.Transformer.from_crs("EPSG:4326", MOLL, always_xy=True)
    back = pyproj.Transformer.from_crs(MOLL, "EPSG:4326", always_xy=True)
    hull = shp_transform(fwd.transform, hull_ll)
    bx = hull.bounds                                   # minx miny maxx maxy

    if path.endswith(".csv") or path.endswith(".csv.gz"):
        x, y, w, res = cells_from_csv(path)
    else:
        x, y, w, res = cells_from_tif(path, (bx[0], bx[2]), (bx[1], bx[3]))
    print(f"cells read                        : {len(w):,} at {res:.0f} m")

    inside = shapely.contains_xy(hull, x, y)
    x, y, w = x[inside], y[inside], w[inside]
    P_H = float(w.sum())
    q_H = Q_POLAND_PER_DAY*P_H/P_POLAND

    print(f"cells inside the hull             : {len(w):,}")
    print(f"P_H  population inside the hull   : {P_H:,.0f}")
    print(f"share of Poland                   : {P_H/P_POLAND:.4%}")
    print(f"q_H  routed volume, parcels/day   : {q_H:,.0f}")
    print(f"the paper's current value         : "
          f"{Q_POLAND_PER_DAY*0.0496:,.0f}")
    print(f"ratio, new over current           : "
          f"{q_H/(Q_POLAND_PER_DAY*0.0496):.3f}")

    # population-weighted recipient sample, uniform within the chosen cell
    rng = np.random.default_rng(11)
    idx = rng.choice(len(w), size=N_SAMPLE, p=w/w.sum())
    sx = x[idx] + rng.uniform(-0.5, 0.5, N_SAMPLE)*res
    sy = y[idx] + rng.uniform(-0.5, 0.5, N_SAMPLE)*res
    slon, slat = back.transform(sx, sy)
    S = np.column_stack([(slon - lon0)*KLON, (slat - lat0)*KLAT])

    clon, clat = back.transform(x, y)
    np.savez_compressed(OUT, P_H=P_H, q_H=q_H, sample=S,
                        cell_lon=clon, cell_lat=clat, cell_pop=w, res=res)
    print(f"\nsaved {OUT}: {N_SAMPLE:,} population-weighted recipient points")
    print("next: rerun catchment.py against this sample to rebuild F and p_j")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1])
