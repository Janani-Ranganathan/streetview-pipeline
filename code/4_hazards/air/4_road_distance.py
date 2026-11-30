"""Air layer, step 4: distance from each route segment to the nearest main road.
Run from the repo root:  python code/4_hazards/air/4_road_distance.py video5
Run step 3 first. Adds the column dist_major_road_m to route_air.csv.
"""
import sys

import geopandas as gpd
import pandas as pd

sys.path.insert(0, "code")
import paths

HEAT_FOLDER = r"D:\THESIS\10. Web tool\5. Data\1. heat data"
MAJOR = {"motorway", "trunk", "primary", "secondary"}  # what counts as a main road

label = sys.argv[1]
out = paths.where(label, "outputs") / "route_air.csv"
table = pd.read_csv(out)

# all street segments of the study area, in metres (UTM zone 44N, same as the flood layer)
seg = gpd.read_file(HEAT_FOLDER + r"\streets_nanganallur.gpkg", layer="segments").to_crs("EPSG:32644")
kind = seg.highway.str.replace("_link", "", regex=False)
major = seg[kind.isin(MAJOR)]
print(f"{len(major)} main-road segments out of {len(seg)}")
if major.empty:
    raise SystemExit("No main roads in the segment file")

# distance from the middle of each route segment to the nearest main road
mid = seg[seg.segment_id.isin(table.segment_id)].set_index("segment_id").geometry.centroid
dist = {sid: round(major.distance(pt).min()) for sid, pt in mid.items()}
table["dist_major_road_m"] = table.segment_id.map(dist)

table.to_csv(out, index=False)
print(table[["order", "segment_id", "highway", "traffic_class", "dist_major_road_m"]]
      .to_string(index=False))
print("saved to", out)
