"""Air layer, step 7: video time window of each route segment, for a visual check.
Run from the repo root:  python code/4_hazards/air/7_segment_windows.py video5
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
segs = gpd.read_file(SEGMENTS, layer="segments")
segs["length_m"] = segs.to_crs(32644).length
route = route.merge(segs[["segment_id", "length_m"]], on="segment_id")
route["end_m"] = route["length_m"].cumsum()
route["start_m"] = route["end_m"] - route["length_m"]

# time when the camera reaches a given distance along the route
d0, d1 = anchors.distance_m.min(), anchors.distance_m.max()


def time_at(d):
    return np.interp(np.clip(d, d0, d1), anchors.distance_m, anchors.time_s)


def mmss(s):
    return f"{int(s // 60)}:{s % 60:04.1f}"


route["from"] = [mmss(time_at(d)) for d in route.start_m]
route["to"] = [mmss(time_at(d)) for d in route.end_m]
air = pd.read_csv(out / "route_air.csv")[["segment_id", "veh_countable", "veh_per_100m"]]
table = route.merge(air, on="segment_id")
print(table[["order", "segment_id", "from", "to", "veh_countable", "veh_per_100m"]]
      .to_string(index=False))
