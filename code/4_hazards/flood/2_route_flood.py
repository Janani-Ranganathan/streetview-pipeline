"""Flood layer, step 2: flood of the route of one video.
Run from the repo root:  python code/4_hazards/flood/2_route_flood.py video5
Reads data/.../route_segments.csv and the three flood KML files.
Writes outputs/.../route_flood.csv.
"""
import sys

import geopandas as gpd
import pandas as pd

sys.path.insert(0, "code")
import paths

HEAT_FOLDER = r"D:\THESIS\10. Web tool\5. Data\1. heat data"
FLOOD_FOLDER = r"D:\THESIS\10. Web tool\5. Data\2. flood data"
METRIC = "EPSG:32644"  # a metre-based map system for Chennai
NEAR_M = 100           # distance for the depth points and 2015 points
RANK = {"Very Low": 1, "Low": 2, "Moderate": 3, "High": 4, "Very High": 5}
NAME = {v: k for k, v in RANK.items()}
NAME[0] = "none"

label = sys.argv[1]
route = pd.read_csv(paths.where(label, "data") / "route_segments.csv")
seg = gpd.read_file(HEAT_FOLDER + r"\streets_nanganallur.gpkg", layer="segments")
seg = seg[seg.segment_id.isin(route.segment_id)].to_crs(METRIC)
seg = seg[["segment_id", "name", "length_m", "geometry"]]

# 1. Hazard zone: the highest class that touches each segment
zones = gpd.read_file(FLOOD_FOLDER + r"\flood_hazard_zones.kml").to_crs(METRIC)
zones["rank"] = zones["CATEGORY"].map(RANK)
hit = gpd.sjoin(seg, zones[["rank", "geometry"]], predicate="intersects", how="left")
flood = hit.groupby("segment_id").agg(
    flood_rank=("rank", "max"), zones_touched=("rank", "count")).reset_index()
flood["flood_rank"] = flood["flood_rank"].fillna(0).astype(int)
flood["flood_class"] = flood["flood_rank"].map(NAME)

# 2. Check layers: depth points and 2015 points within NEAR_M of each segment
near = seg.copy()
near["geometry"] = seg.buffer(NEAR_M)

depth = gpd.read_file(FLOOD_FOLDER + r"\flood_depth_points.kml").to_crs(METRIC)
d = gpd.sjoin(near, depth[["DEPTH", "geometry"]], predicate="intersects", how="left")
d = d.groupby("segment_id").agg(
    depth_points=("DEPTH", "count"), depth_max_in=("DEPTH", "max")).reset_index()

p15 = gpd.read_file(FLOOD_FOLDER + r"\flood_points_2015.kml").to_crs(METRIC)
p = gpd.sjoin(near, p15[["OBJECTID", "geometry"]], predicate="intersects", how="left")
p = p.groupby("segment_id").agg(points_2015=("OBJECTID", "count")).reset_index()

# 3. Join everything to the route, like the heat script does
info = pd.DataFrame(seg.drop(columns="geometry"))
table = route.merge(info, on="segment_id", how="left")
for part in (flood, d, p):
    table = table.merge(part, on="segment_id", how="left")
table = table.sort_values("order")
out = paths.where(label, "outputs") / "route_flood.csv"
table.to_csv(out, index=False)

print("segments:", len(table), "| no zone at all:", int((table.flood_rank == 0).sum()))
print(table.flood_class.value_counts().to_string())
print(table[["order", "segment_id", "name", "flood_class", "zones_touched",
             "depth_points", "depth_max_in", "points_2015"]].to_string(index=False))
print("saved to", out)