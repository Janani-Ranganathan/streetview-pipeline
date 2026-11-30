import sys, csv, os
import pandas as pd

label = sys.argv[1]
vrow = next(r for r in csv.DictReader(open("data/videos.csv", encoding="utf-8-sig")) if r["label"] == label)
out_dir = os.path.join("outputs", vrow["city"], vrow["day_type"], vrow["time_band"], label)

enc = pd.read_csv(os.path.join(out_dir, "vehicle_encounters.csv"))
rc = pd.read_csv(os.path.join(out_dir, "rider_clue.csv"))[["track_id", "rider_strict", "rider_loose"]]
seg = pd.read_csv(os.path.join(out_dir, "vehicles_by_segment.csv"))[["segment_id", "covered_m"]]
order = pd.read_csv(os.path.join(out_dir, "route_air.csv"))[["order", "segment_id"]]

d = enc.merge(rc, on="track_id", how="left")
d = d[d["countable"] == True]
moto = d[d["vehicle"] == "motorcycle"]

res = seg.merge(order, on="segment_id").sort_values("order")
res["occ_loose"] = res["segment_id"].map(moto[moto["rider_loose"] >= 0.3].groupby("segment_id").size()).fillna(0).astype(int)
res["occ_strict"] = res["segment_id"].map(moto[moto["rider_strict"] >= 0.3].groupby("segment_id").size()).fillna(0).astype(int)
res["other_unclassified"] = res["segment_id"].map(d[d["vehicle"] != "motorcycle"].groupby("segment_id").size()).fillna(0).astype(int)
res["occ_loose_per_100m"] = (res["occ_loose"] / res["covered_m"] * 100).round(1)
res["occ_strict_per_100m"] = (res["occ_strict"] / res["covered_m"] * 100).round(1)
res["too_short"] = res["covered_m"] < 30

res.to_csv(os.path.join(out_dir, "air_traffic_by_segment.csv"), index=False)
print(res[["order", "segment_id", "covered_m", "occ_strict", "occ_loose", "other_unclassified",
           "occ_strict_per_100m", "occ_loose_per_100m", "too_short"]].to_string(index=False))
print("saved to", os.path.join(out_dir, "air_traffic_by_segment.csv"))
