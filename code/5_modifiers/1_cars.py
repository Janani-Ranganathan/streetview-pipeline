"""Modifier layer, Cars: bikes and 4-wheelers per 100 m of each route segment.
Run from the repo root:  python code/5_modifiers/1_cars.py video5
Needs the air steps 6 and 18 first (vehicle_encounters.csv, vehicles_by_segment.csv, rider_geo.csv).
Writes route_cars.csv.
bikes_no_rider: bikes where no rider was seen. An upper bound for parked, since the rule misses many riders.
parked_bikes_hand: countable bikes minus the hand-counted occupied bikes (pilot only, needs hand_counts.csv).
"""
import csv
import os
import sys

import pandas as pd

NO_RIDER_BELOW = 0.3   # rider_geo under this means no rider seen (same cut-off as air step 18)
MIN_LENGTH_M = 30      # shorter segments get no rate

label = sys.argv[1]
vrow = next(r for r in csv.DictReader(open("data/videos.csv", encoding="utf-8-sig")) if r["label"] == label)
sub = os.path.join(vrow["city"], vrow["day_type"], vrow["time_band"], label)
out_dir = os.path.join("outputs", sub)
data_dir = os.path.join("data", sub)

enc = pd.read_csv(os.path.join(out_dir, "vehicle_encounters.csv"))
geo = pd.read_csv(os.path.join(out_dir, "rider_geo.csv"))[["track_id", "rider_geo"]]
seg = pd.read_csv(os.path.join(out_dir, "vehicles_by_segment.csv"))[["segment_id", "covered_m"]]
order = pd.read_csv(os.path.join(out_dir, "route_air.csv"))[["order", "segment_id"]]

# keep only vehicles seen well enough, and add the rider check for bikes
enc = enc[enc["countable"] == True].merge(geo, on="track_id", how="left")

bikes_all = enc[enc["vehicle"] == "motorcycle"]
bikes_no_rider = bikes_all[bikes_all["rider_geo"] < NO_RIDER_BELOW]
fourw = enc[enc["vehicle"].isin(["car", "truck", "bus"])]

res = seg.merge(order, on="segment_id").sort_values("order")
res["bikes_all"] = res["segment_id"].map(bikes_all.groupby("segment_id").size()).fillna(0).astype(int)
res["bikes_no_rider"] = res["segment_id"].map(bikes_no_rider.groupby("segment_id").size()).fillna(0).astype(int)
res["fourw"] = res["segment_id"].map(fourw.groupby("segment_id").size()).fillna(0).astype(int)

# pilot only: take away the occupied bikes you counted by hand
hand_file = os.path.join(data_dir, "hand_counts.csv")
if os.path.exists(hand_file):
    hand = pd.read_csv(hand_file).set_index("segment_id")["bikes_hand"]
    res["parked_bikes_hand"] = (res["bikes_all"] - res["segment_id"].map(hand)).clip(lower=0)
else:
    res["parked_bikes_hand"] = float("nan")

res["too_short"] = res["covered_m"] < MIN_LENGTH_M
for col in ["bikes_no_rider", "parked_bikes_hand", "fourw"]:
    res[col + "_per_100m"] = (res[col] / res["covered_m"] * 100).round(1).where(~res["too_short"])

res.to_csv(os.path.join(out_dir, "route_cars.csv"), index=False)
print(res[["order", "segment_id", "covered_m", "bikes_all", "bikes_no_rider_per_100m", "parked_bikes_hand_per_100m", "fourw_per_100m", "too_short"]].to_string(index=False))