"""Air layer, step 3: background air and traffic class along the route of one video.
Run from the repo root:  python code/4_hazards/air/3_route_air.py video5
Needs station_day_<date>.csv from step 2. Writes outputs/.../route_air.csv.
"""
import os
import sys

import geopandas as gpd
import pandas as pd

sys.path.insert(0, "code")
import paths

HEAT_FOLDER = r"D:\THESIS\10. Web tool\5. Data\1. heat data"
AIR_FOLDER = r"D:\THESIS\10. Web tool\5. Data\4. air data"
FLAT_HOURS = 6  # a station that repeats one value this many hours in a row is treated as stuck
# Ordinal traffic class from the OSM road type. This is a ranking, not a measured emission.
CLASS = {"motorway": 5, "trunk": 5, "primary": 4, "secondary": 3, "tertiary": 2}

label = sys.argv[1]
video = pd.read_csv("data/videos.csv").set_index("label").loc[label]
day = video["date"]
hour = str(video["start_time"]).split(":")[0].zfill(2) + ":00"
print(f"{label}: date {day}, hour used {hour}")

# 1. station values, with stuck series removed
st = pd.read_csv(os.path.join(AIR_FOLDER, f"station_day_{day}.csv")).sort_values("hour_local")


def is_flat(s):
    run = (s.diff() != 0).cumsum()  # one group per stretch of equal values
    return run.groupby(run).size().max() >= FLAT_HOURS


ok = st.groupby(["parameter", "station"]).value.apply(lambda s: not is_flat(s.dropna()))
for (p, name), good in ok.items():
    if not good:
        print("dropped stuck series:", p, name)
st = st.merge(ok.rename("ok").reset_index(), on=["parameter", "station"])
now = st[st.ok & (st.hour_local == hour)]
bg = now.groupby("parameter").value.agg(["mean", "min", "max", "count"]).reindex(["pm25", "no2"])
print(bg.round(1).to_string(), "\n")

# 2. road class of each segment
seg = gpd.read_file(HEAT_FOLDER + r"\streets_nanganallur.gpkg", layer="segments")
seg = pd.DataFrame(seg.drop(columns="geometry"))[["segment_id", "highway"]]
seg["traffic_class"] = (seg.highway.str.replace("_link", "", regex=False)
                        .map(CLASS).fillna(1).astype(int))

# 3. one row per route segment, same pattern as the flood layer
route = pd.read_csv(paths.where(label, "data") / "route_segments.csv")
table = route.merge(seg, on="segment_id")
table["pm25_bg_ugm3"] = round(bg.loc["pm25", "mean"], 1)
table["pm25_stations"] = int(bg.loc["pm25", "count"]) if pd.notna(bg.loc["pm25", "count"]) else 0
table["no2_bg_ppb"] = round(bg.loc["no2", "mean"], 1)
table["no2_stations"] = int(bg.loc["no2", "count"]) if pd.notna(bg.loc["no2", "count"]) else 0
table["hour_used"] = hour
table = table.sort_values("order")

out = paths.where(label, "outputs") / "route_air.csv"
table.to_csv(out, index=False)
print(table[["order", "segment_id", "highway", "traffic_class", "pm25_bg_ugm3", "no2_bg_ppb"]]
      .to_string(index=False))
print("saved to", out)
