import sys, csv, os
import numpy as np
import pandas as pd

label = sys.argv[1]
vrow = next(r for r in csv.DictReader(open("data/videos.csv", encoding="utf-8-sig")) if r["label"] == label)
sub = os.path.join(vrow["city"], vrow["day_type"], vrow["time_band"], label)
data_dir = os.path.join("data", sub)
out_dir = os.path.join("outputs", sub)

veh = pd.read_csv(os.path.join(data_dir, "vehicles.csv"))
det = pd.read_csv(os.path.join(data_dir, "detections.csv"))
print("class counts in detections.csv:")
print(det["class"].value_counts().to_string())

pers = det[det["class"] == 0]
if len(pers) == 0:
    sys.exit("no person boxes (class 0) in detections.csv")
by_frame = {f: g[["x1", "y1", "x2", "y2"]].to_numpy(float) for f, g in pers.groupby("frame")}

rows = []
for tid, g in veh.groupby("track_id"):
    strict = 0
    loose = 0
    for r in g.itertuples():
        p = by_frame.get(r.frame)
        if p is None:
            continue
        vh = r.y2 - r.y1
        ix = np.clip(np.minimum(p[:, 2], r.x2) - np.maximum(p[:, 0], r.x1), 0, None)
        iy = np.clip(np.minimum(p[:, 3], r.y2) - np.maximum(p[:, 1], r.y1), 0, None)
        cover = ix * iy / ((p[:, 2] - p[:, 0]) * (p[:, 3] - p[:, 1]))
        cx = (p[:, 0] + p[:, 2]) / 2
        inside = (cx > r.x1) & (cx < r.x2)
        high = p[:, 1] < r.y1 + 0.35 * vh
        strict += bool(np.any((cover >= 0.5) & inside & high))
        loose += bool(np.any(cover >= 0.3))
    n = len(g)
    rows.append({
        "track_id": tid,
        "vehicle": g["vehicle"].mode().iloc[0],
        "frames": n,
        "rider_strict": round(strict / n, 2),
        "rider_loose": round(loose / n, 2),
    })

res = pd.DataFrame(rows)
res.to_csv(os.path.join(out_dir, "rider_clue.csv"), index=False)

res5 = res[res["frames"] >= 5]
bins = pd.cut(res5["rider_strict"], [-0.01, 0.05, 0.3, 0.6, 1.0])
print()
print("tracks with 5+ frames, by share of frames with a rider (strict rule):")
print(pd.crosstab(res5["vehicle"], bins).to_string())

moving = [477, 747, 1112, 327, 700, 457, 979, 1117, 865, 347, 1191, 578, 887]
parked = [480, 61, 286, 28, 663, 153, 226, 689, 811, 193, 687, 1012, 211, 121]
print()
print("my guess MOVING (rider on):")
print(res[res["track_id"].isin(moving)].to_string(index=False))
print()
print("my guess PARKED:")
print(res[res["track_id"].isin(parked)].to_string(index=False))
print("saved to", os.path.join(out_dir, "rider_clue.csv"))
