import sys, csv, os
import numpy as np
import pandas as pd

label = sys.argv[1]
vrow = next(r for r in csv.DictReader(open("data/videos.csv", encoding="utf-8-sig")) if r["label"] == label)
sub = os.path.join(vrow["city"], vrow["day_type"], vrow["time_band"], label)
data_dir = os.path.join("data", sub)
out_dir = os.path.join("outputs", sub)

H_M = {"car": 1.5, "motorcycle": 1.2, "bus": 3.0, "truck": 3.0}
CAM = 5.3

veh = pd.read_csv(os.path.join(data_dir, "vehicles.csv"))
rows = []
for tid, g in veh.groupby("track_id"):
    g = g.sort_values("seconds")
    if len(g) < 8 or g["seconds"].iloc[-1] - g["seconds"].iloc[0] < 0.7:
        continue
    t = g["seconds"].to_numpy()
    cx = ((g["x1"] + g["x2"]) / 2).to_numpy()
    h = (g["y2"] - g["y1"]).to_numpy()
    slope = np.polyfit(t, cx, 1)[0]
    kind = g["vehicle"].mode().iloc[0]
    v_est = abs(slope) * H_M[kind] / np.median(h)
    rows.append({
        "track_id": tid,
        "vehicle": kind,
        "frames": len(g),
        "px_per_s": round(slope, 1),
        "v_est_mps": round(v_est, 1),
        "v_ratio": round(v_est / CAM, 2),
    })

res = pd.DataFrame(rows)
rc = pd.read_csv(os.path.join(out_dir, "rider_clue.csv"))[["track_id", "rider_loose"]]
res = res.merge(rc, on="track_id", how="left")
res.to_csv(os.path.join(out_dir, "lateral_speed_clue.csv"), index=False)

moving = [477, 747, 1112, 327, 700, 457, 979, 1117, 865, 347, 1191, 578, 887]
parked = [480, 61, 286, 28, 663, 153, 226, 689, 811, 193, 687, 1012, 211, 121]
print("tracks measured:", len(res))
print()
print("my guess MOVING:")
print(res[res["track_id"].isin(moving)].to_string(index=False))
print()
print("my guess PARKED:")
print(res[res["track_id"].isin(parked)].to_string(index=False))
print()
print("v_ratio by vehicle (1.0 = same speed as you):")
print(res.groupby("vehicle")["v_ratio"].describe().round(2).to_string())
print("saved")
