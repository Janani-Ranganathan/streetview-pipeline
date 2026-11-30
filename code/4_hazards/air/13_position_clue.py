import sys, csv, os
import pandas as pd

label = sys.argv[1]
vrow = next(r for r in csv.DictReader(open("data/videos.csv", encoding="utf-8-sig")) if r["label"] == label)
sub = os.path.join(vrow["city"], vrow["day_type"], vrow["time_band"], label)
data_dir = os.path.join("data", sub)
out_dir = os.path.join("outputs", sub)
W = 478

veh = pd.read_csv(os.path.join(data_dir, "vehicles.csv"))
veh["cx"] = (veh["x1"] + veh["x2"]) / 2 / W
rows = []
for tid, g in veh.groupby("track_id"):
    g = g.sort_values("frame")
    if len(g) < 6:
        continue
    k = max(1, len(g) // 4)
    rows.append({
        "track_id": tid,
        "vehicle": g["vehicle"].mode().iloc[0],
        "frames": len(g),
        "cx_mean": round(g["cx"].mean(), 2),
        "centre_share": round(((g["cx"] > 0.3) & (g["cx"] < 0.7)).mean(), 2),
        "cx_drift": round(g["cx"].iloc[-k:].mean() - g["cx"].iloc[:k].mean(), 2),
        "abs_drift": round(abs(g["cx"].iloc[-k:].mean() - g["cx"].iloc[:k].mean()), 2),
    })

res = pd.DataFrame(rows)
rc = pd.read_csv(os.path.join(out_dir, "rider_clue.csv"))[["track_id", "rider_loose"]]
res = res.merge(rc, on="track_id", how="left")
res.to_csv(os.path.join(out_dir, "position_clue.csv"), index=False)

moving = [477, 747, 1112, 327, 700, 457, 979, 1117, 865, 347, 1191, 578, 887]
parked = [480, 61, 286, 28, 663, 153, 226, 689, 811, 193, 687, 1012, 211, 121]
print("my guess MOVING:")
print(res[res["track_id"].isin(moving)].to_string(index=False))
print()
print("my guess PARKED:")
print(res[res["track_id"].isin(parked)].to_string(index=False))
print()
print("all tracks, centre_share summary by vehicle:")
print(res.groupby("vehicle")["centre_share"].describe().round(2).to_string())
print("saved")
