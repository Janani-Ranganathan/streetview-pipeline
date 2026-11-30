"""Air layer, step 6: place tracked vehicles on route segments and count them per 100 m.
Run from the repo root:  python code/4_hazards/air/6_vehicles_by_segment.py video5
Same rule as the people count (encounters_by_segment.py). Needs steps 3 and 5 first.
Writes vehicle_encounters.csv, vehicles_by_segment.csv and adds the counts to route_air.csv.
"""
import sys

import geopandas as gpd
import numpy as np
import pandas as pd

sys.path.insert(0, "code")
import paths

SEGMENTS = r"D:\THESIS\10. Web tool\5. Data\1. heat data\streets_nanganallur.gpkg"
MIN_PICTURES = 5     # a vehicle must be seen in at least this many pictures
MIN_HEIGHT_PX = 100  # and be at least this tall in its biggest picture (same bar as people)

label = sys.argv[1]
data = paths.where(label, "data")
out = paths.where(label, "outputs")

anchors = pd.read_csv(data / "anchors.csv").sort_values("time_s")
route = pd.read_csv(data / "route_segments.csv").sort_values("order")
veh = pd.read_csv(data / "vehicles.csv")

# 1. distance where each route segment starts and ends (same as the people count)
segs = gpd.read_file(SEGMENTS, layer="segments")
segs["length_m"] = segs.to_crs(32644).length
route = route.merge(segs[["segment_id", "length_m"]], on="segment_id")
route["end_m"] = route["length_m"].cumsum()
route["start_m"] = route["end_m"] - route["length_m"]
route["covered_m"] = (np.minimum(route.end_m, anchors.distance_m.max())
                      - np.maximum(route.start_m, anchors.distance_m.min())).clip(lower=0)

# 2. one row per vehicle track
veh = veh[veh.track_id != -1].copy()
veh["height"] = veh.y2 - veh.y1
tracks = veh.groupby("track_id").agg(
    vehicle=("vehicle", lambda s: s.mode().iat[0]),  # a track can change type; keep the most common
    first_s=("seconds", "min"),
    last_s=("seconds", "max"),
    pictures=("frame", "count"),
    max_height_px=("height", "max"),
).reset_index()
tracks["countable"] = (tracks.pictures >= MIN_PICTURES) & (tracks.max_height_px >= MIN_HEIGHT_PX)

# 3. middle time -> distance along route -> segment
tracks["mid_s"] = (tracks.first_s + tracks.last_s) / 2
tracks["dist_m"] = np.interp(tracks.mid_s, anchors.time_s, anchors.distance_m)
idx = np.searchsorted(route.end_m.values, tracks.dist_m.values, side="left").clip(0, len(route) - 1)
tracks["segment_id"] = route.segment_id.values[idx]
tracks.to_csv(out / "vehicle_encounters.csv", index=False)

# 4. counts per segment
ok = tracks[tracks.countable]
summary = pd.DataFrame(index=route.segment_id)
summary["all_vehicles"] = tracks.groupby("segment_id").track_id.count()
summary["veh_countable"] = ok.groupby("segment_id").track_id.count()
for kind in ["car", "motorcycle", "bus", "truck"]:
    summary["veh_" + kind] = ok[ok.vehicle == kind].groupby("segment_id").track_id.count()
summary = summary.fillna(0).astype(int)
summary["covered_m"] = route.set_index("segment_id").covered_m.round(0)
summary["veh_per_100m"] = (100 * summary.veh_countable / summary.covered_m.where(summary.covered_m > 0)).round(1)
summary.to_csv(out / "vehicles_by_segment.csv")
print(summary.to_string())
print("tracks:", len(tracks), " countable:", len(ok))

# 5. add the counts to the air table (safe to run again)
air_path = out / "route_air.csv"
air = pd.read_csv(air_path)
new_cols = [c for c in summary.columns if c != "covered_m"]
air = air.drop(columns=[c for c in new_cols if c in air.columns])
air = air.merge(summary[new_cols].reset_index(), on="segment_id", how="left")
air.to_csv(air_path, index=False)
print("added", new_cols, "to", air_path)
