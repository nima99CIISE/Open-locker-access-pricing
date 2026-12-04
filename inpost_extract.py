"""Reads the saved pages of the InPost points list and writes one clean CSV. usage: inpost_extract.py out.csv page1.json ..."""
import json, sys, csv, collections
rows = {}; meta = []
for fn in sys.argv[2:]:
    d = json.load(open(fn, encoding="utf-8"))
    meta.append((d.get("page"), d.get("count"), d.get("total_pages"), len(d.get("items", []))))
    for it in d.get("items", []):
        loc = it.get("location") or {}; ad = it.get("address_details") or {}
        name = str(it.get("name", ""))[:40]
        try: lon, lat = float(loc.get("longitude")), float(loc.get("latitude"))
        except (TypeError, ValueError): continue
        rows[name] = (name, lon, lat, "|".join(sorted(str(x) for x in (it.get("type") or []))), str(it.get("status", ""))[:20],
                      str(it.get("location_type", ""))[:20], str(ad.get("city", ""))[:40], str(it.get("apm_doubled") or "")[:60])
w = csv.writer(open(sys.argv[1], "w", newline="", encoding="utf-8"))
w.writerow(["name", "lon", "lat", "type", "status", "location_type", "city", "apm_doubled"]); w.writerows(rows.values())
print("pages (page, count, total_pages, items):", sorted(meta))
print("unique points:", len(rows))
print("types:", collections.Counter(r[3] for r in rows.values()).most_common(8))
print("status:", collections.Counter(r[4] for r in rows.values()).most_common(6))
