"""Compares the OpenStreetMap census of InPost lockers with the operator's own list of points and reruns the
model with the operator's list. usage: check_census.py inpost_points.csv   (writes check_census.json)"""
import csv, json, os, sys, collections
import numpy as np
from scipy.spatial import cKDTree, Delaunay
import hyb as H
from run_rev import market, summary, line

feats = [f for f in json.load(open(os.path.join(H.ROOT, "warsaw_lockers.geojson")))["features"]
         if (f.get("geometry") or {}).get("type") == "Point"]
lon = np.array([f["geometry"]["coordinates"][0] for f in feats]); lat = np.array([f["geometry"]["coordinates"][1] for f in feats])
lon0, lat0 = lon.mean(), lat.mean()
xy = lambda lo, la: np.column_stack([(np.asarray(lo) - lon0)*H.KLON, (np.asarray(la) - lat0)*H.KLAT])
assert np.allclose(xy(lon, lat), H.LOCK)
isin = np.array([H.canon((f.get("properties") or {}).get("operator") or (f.get("properties") or {}).get("brand")) == "InPost" for f in feats])
osm_xy = H.LOCK[isin]; osm_ref = [str((f.get("properties") or {}).get("ref") or "").strip().upper() for f, k in zip(feats, isin) if k]

rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
P = xy([float(r["lon"]) for r in rows], [float(r["lat"]) for r in rows])
inside = Delaunay(H.LOCK).find_simplex(P) >= 0
mach = np.array([r["type"] == "parcel_locker" for r in rows]); oper = np.array([r["status"] == "Operating" for r in rows])
res = {"download": "2026-11-13", "province_points": len(rows), "in_region": int(inside.sum()),
       "in_region_by_type": dict(collections.Counter(r["type"] for r, k in zip(rows, inside) if k)),
       "in_region_machines_by_status": dict(collections.Counter(r["status"] for r, k in zip(rows, inside & mach) if k)),
       "census_inpost": int(isin.sum()), "census_with_code": int(sum(1 for c in osm_ref if c))}
keep = inside & mach & oper
api_xy = P[keep]; api_name = [r["name"].upper() for r, k in zip(rows, keep) if k]
allname = {r["name"].upper(): (r, i) for i, r in enumerate(rows)}
idx = {n: i for i, n in enumerate(api_name)}
m_api = np.full(len(api_xy), -1); m_osm = np.full(len(osm_xy), -1)
for j, c in enumerate(osm_ref):                      # 1. by locker code
    if c and c in idx and m_api[idx[c]] < 0: m_api[idx[c]] = j; m_osm[j] = idx[c]
res["matched_by_code"] = int((m_osm >= 0).sum())
dcode = np.linalg.norm(osm_xy[m_osm >= 0] - api_xy[m_osm[m_osm >= 0]], axis=1)*1000
res["code_match_distance_m"] = dict(median=float(np.median(dcode)), p90=float(np.quantile(dcode, 0.9)), max=float(dcode.max()))
free = np.where(m_api < 0)[0]                        # 2. by position, within 50 m, one to one
if len(free):
    tr = cKDTree(api_xy[free]); cand = []
    for j in np.where(m_osm < 0)[0]:
        d, k = tr.query(osm_xy[j], k=min(5, len(free)))
        cand += [(dd, j, free[kk]) for dd, kk in zip(np.atleast_1d(d), np.atleast_1d(k)) if dd <= 0.05]
    for dd, j, a in sorted(cand):
        if m_osm[j] < 0 and m_api[a] < 0: m_osm[j] = a; m_api[a] = j
res["matched_by_position"] = int((m_osm >= 0).sum()) - res["matched_by_code"]
res["operator_list_operating_machines"] = int(len(api_xy))
un_osm = np.where(m_osm < 0)[0]; un_api = np.where(m_api < 0)[0]
res["census_only"] = int(len(un_osm)); res["operator_only"] = int(len(un_api))
# census-only lockers: what does the operator's list say about their codes?
st = collections.Counter()
for j in un_osm:
    c = osm_ref[j]
    if not c: st["no code in census"] += 1
    elif c in allname:
        r, i = allname[c]
        st["listed, " + ("outside region" if not inside[i] else "not a locker machine" if not mach[i] else r["status"].lower() if not oper[i] else "operating (code taken by another match)")] += 1
    else: st["code not in operator list"] += 1
res["census_only_detail"] = dict(st)
d_un = cKDTree(osm_xy).query(api_xy[un_api])[0]*1000 if len(un_api) else np.array([])
res["operator_only_distance_to_census_m"] = dict(median=float(np.median(d_un)), share_within_100m=float((d_un <= 100).mean()), share_beyond_300m=float((d_un > 300).mean()))
walk = lambda pts: float(cKDTree(pts).query(H.SAMPLE)[0].mean()*1000)
res["mean_walk_m"] = dict(census=walk(osm_xy), operator_list=walk(api_xy))
print(json.dumps(res, indent=1))

own = dict(H.OWNPTS); own["InPost"] = api_xy; res["model"] = {}
old = H.OWNPTS["InPost"]; H.OWNPTS["InPost"] = api_xy; tau = H.fit_tau(); H.OWNPTS["InPost"] = old
res["tau_refit"] = tau; print("tau refitted on the operator's list:", round(tau, 4))
for rho in (1.0, 0.0):
    for tag, kw in (("census", {}), ("operator list", dict(own=own)), ("operator list, tau refitted", dict(own=own, tau=tau))):
        s = summary(market(rho, **kw)); res["model"][f"{tag}|{rho:g}"] = s; line(f"{tag[:22]} rho={rho:g}", s)
json.dump(res, open(os.path.join(H.ROOT, "check_census.json"), "w"), indent=0)
