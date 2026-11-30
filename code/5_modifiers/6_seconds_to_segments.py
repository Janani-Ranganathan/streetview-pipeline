"""Modifier layers, step 6: put every second of the video on a route segment, with the same rule as the vehicle count.
Run from the repo root with the .venv-heat python (it has geopandas):
  python code/5_modifiers/6_seconds_to_segments.py video5
Needs air steps 3 and 6 first. Writes seconds_to_segments.csv.
"""
import sys

import geopandas as gpd
import numpy as np
import pandas as pd

sys.path.insert(0, "code")
import paths

SEGMENTS = r"D:\THESIS\10. Web tool\5. Data\1. heat data\streets_nanganallur.gpkg"

label = sys.argv[1]
data = paths.where(label, "data")
out = paths.where(label, "outputs")

anchors = pd.read_csv(data / "anchors.csv").sort_values("time_s")
route = pd.read_csv(data / "route_segments.csv").sort_values("order")

# distance where each route segment ends (same as the people and vehicle counts)
segs = gpd.read_file(SEGMENTS, layer="segments")
segs["length_m"] = segs.to_crs(32644).length
route = route.merge(segs[["segment_id", "length_m"]], on="segment_id")
route["end_m"] = route["length_m"].cumsum()

# video second -> distance along the route -> segment
t = np.arange(np.ceil(anchors.time_s.min()), np.floor(anchors.time_s.max()) + 1)
dist = np.interp(t, anchors.time_s, anchors.distance_m)
idx = np.searchsorted(route.end_m.values, dist, side="left").clip(0, len(route) - 1)
res = pd.DataFrame({"t": t, "dist_m": dist.round(1), "segment_id": route.segment_id.values[idx]})
res.to_csv(out / "seconds_to_segments.csv", index=False)
print(res.groupby("segment_id", sort=False).t.agg(["min", "max", "count"]).to_string())