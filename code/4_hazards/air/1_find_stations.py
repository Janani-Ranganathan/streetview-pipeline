"""Air layer, step 1: find air quality stations near the study area (OpenAQ).
Run from the repo root:  python code/4_hazards/air/1_find_stations.py
Needs the OPENAQ_API_KEY environment variable (never put the key in this file).
"""
import json
import math
import os
import urllib.error
import urllib.request

import geopandas as gpd

HEAT_FOLDER = r"D:\THESIS\10. Web tool\5. Data\1. heat data"
BOX_DEG = 0.25  # search box, about 28 km each way from the centre

key = os.environ.get("OPENAQ_API_KEY")
if not key:
    raise SystemExit("Set OPENAQ_API_KEY first")

# 1. centre of the study area, taken from the street segments
seg = gpd.read_file(HEAT_FOLDER + r"\streets_nanganallur.gpkg", layer="segments").to_crs("EPSG:4326")
x0, y0, x1, y1 = seg.total_bounds
lon, lat = (x0 + x1) / 2, (y0 + y1) / 2
print(f"study area centre: lat {lat:.4f}, lon {lon:.4f}")

# 2. ask OpenAQ for every location inside a box around the centre
bbox = f"{lon - BOX_DEG},{lat - BOX_DEG},{lon + BOX_DEG},{lat + BOX_DEG}"
url = f"https://api.openaq.org/v3/locations?bbox={bbox}&limit=100"
req = urllib.request.Request(url, headers={"X-API-Key": key})
try:
    with urllib.request.urlopen(req) as r:
        data = json.load(r)
except urllib.error.HTTPError as e:
    raise SystemExit(f"OpenAQ said {e.code}: {e.reason}")


def distance_km(lat2, lon2):
    p = math.pi / 180
    a = (math.sin((lat2 - lat) * p / 2) ** 2
         + math.cos(lat * p) * math.cos(lat2 * p) * math.sin((lon2 - lon) * p / 2) ** 2)
    return 12742 * math.asin(math.sqrt(a))


# 3. one line per station: how far, what it measures, what dates it covers
rows = []
for loc in data.get("results", []):
    c = loc.get("coordinates") or {}
    params = sorted({s["parameter"]["name"] for s in loc.get("sensors", [])})
    first = (loc.get("datetimeFirst") or {}).get("utc", "?")[:10]
    last = (loc.get("datetimeLast") or {}).get("utc", "?")[:10]
    rows.append((distance_km(c["latitude"], c["longitude"]), loc["id"],
                 loc.get("name"), ",".join(params), first, last))

print(f"{len(rows)} stations found\n")
for d, i, name, params, first, last in sorted(rows):
    print(f"{d:5.1f} km  id {i}  {name}  [{params}]  {first} to {last}")
