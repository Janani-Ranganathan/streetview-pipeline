import sys, csv, os
import numpy as np
import pandas as pd

label = sys.argv[1]
vrow = next(r for r in csv.DictReader(open("data/videos.csv", encoding="utf-8-sig")) if r["label"] == label)
sub = os.path.join(vrow["city"], vrow["day_type"], vrow["time_band"], label)
data_dir = os.path.join("data", sub)
out_dir = os.path.join("outputs", sub)

HAND = """segment_id,window,bikes_hand,cars_hand,cars_unseen
nang_0986,0:08-0:20,3,0,0
nang_0037,0:20-0:26,1,0,0
nang_0036,0:27-0:38,0,0,0
nang_0941,0:39-0:54,5,0,4
nang_2104,1:07-1:18,3,0,0
nang_0359,1:18-1:34,1,0,0
nang_0340,1:48-1:52,0,0,0
nang_0106,1:57-2:05,5,0,0
nang_0105,2:08-2:14,3,0,0
"""
open(os.path.join(data_dir, "hand_counts.csv"), "w", encoding="utf-8").write(HAND)
hand = pd.read_csv(os.path.join(data_dir, "hand_counts.csv"))

ra = pd.read_csv(os.path.join(out_dir, "route_air.csv"))[["order", "segment_id", "pm25_bg_ugm3", "no2_bg_ppb"]]
seg = pd.read_csv(os.path.join(out_dir, "vehicles_by_segment.csv"))[["segment_id", "covered_m"]]
enc = pd.read_csv(os.path.join(out_dir, "vehicle_encounters.csv"))
rg = pd.read_csv(os.path.join(out_dir, "rider_geo.csv"))[["track_id", "rider_geo"]]

d = enc.merge(rg, on="track_id", how="inner")
d = d[(d["countable"] == True) & (d["vehicle"] == "motorcycle") & (d["rider_geo"] >= 0.3)]

res = ra.merge(seg, on="segment_id").merge(hand[["segment_id", "bikes_hand", "cars_unseen"]], on="segment_id", how="left")
res["rule_bikes"] = res["segment_id"].map(d.groupby("segment_id").size()).fillna(0).astype(int)
res["hand_per_100m"] = (res["bikes_hand"] / res["covered_m"] * 100).round(1)

def band(r):
    if r["covered_m"] < 30 or pd.isna(r["bikes_hand"]):
        return "not rated"
    if r["hand_per_100m"] >= 6:
        return "high"
    if r["hand_per_100m"] >= 2:
        return "mid"
    return "low"

res["traffic_band"] = res.apply(band, axis=1)
res = res.sort_values("order")
res.to_csv(os.path.join(out_dir, "air_pilot.csv"), index=False)
print(res[["order", "segment_id", "covered_m", "bikes_hand", "cars_unseen", "rule_bikes", "hand_per_100m", "traffic_band"]].to_string(index=False))
print()
print("hand total:", int(res["bikes_hand"].sum()), " rule total:", int(res["rule_bikes"].sum()))
print("background (same on every segment): PM2.5", res["pm25_bg_ugm3"].iloc[0], " NO2", res["no2_bg_ppb"].iloc[0])
print("saved air_pilot.csv and hand_counts.csv")
