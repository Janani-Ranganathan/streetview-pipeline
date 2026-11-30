import sys, csv, os
import numpy as np
import pandas as pd
import cv2

label = sys.argv[1]
vrow = next(r for r in csv.DictReader(open("data/videos.csv", encoding="utf-8-sig")) if r["label"] == label)
sub = os.path.join(vrow["city"], vrow["day_type"], vrow["time_band"], label)
data_dir = os.path.join("data", sub)
out_dir = os.path.join("outputs", sub)

veh = pd.read_csv(os.path.join(data_dir, "vehicles.csv"))
cap = cv2.VideoCapture(vrow["video_path"])
if not cap.isOpened():
    sys.exit("cannot open video")

GAP = 3
N = 8
BAND = 0.12

def gray(f):
    return cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)

rows = []
for tid, g in veh.groupby("track_id"):
    g = g.sort_values("frame")
    if len(g) < 6:
        continue
    idx = np.unique(np.linspace(0, len(g) - 1, N).astype(int))
    vals = []
    for i in idx:
        r = g.iloc[i]
        cap.set(cv2.CAP_PROP_POS_MSEC, r.seconds * 1000)
        ok, f1 = cap.read()
        if not ok:
            continue
        for _ in range(GAP - 1):
            cap.read()
        ok, f2 = cap.read()
        if not ok:
            continue
        H, W = f1.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in (r.x1, r.y1, r.x2, r.y2)]
        vh = y2 - y1
        vw = x2 - x1
        if y2 > H - 6 or vh < 40:
            continue
        top = int(y2 - BAND * vh)
        bx1 = int(x1 + 0.2 * vw)
        bx2 = int(x2 - 0.2 * vw)
        if bx2 - bx1 < 6 or y2 - top < 4:
            continue
        flow = cv2.calcOpticalFlowFarneback(gray(f1), gray(f2), None, 0.5, 3, 21, 3, 5, 1.1, 0)
        dy_box = float(np.median(flow[top:y2, bx1:bx2, 1]))
        refs = []
        sw = int(0.5 * vw)
        for a, b in ((x1 - sw, x1), (x2, x2 + sw)):
            a = max(a, 0)
            b = min(b, W)
            if b - a >= 8:
                refs.append(float(np.median(flow[top:y2, a:b, 1])))
        if not refs:
            continue
        vals.append((dy_box, float(np.mean(refs))))
    vals = [v for v in vals if abs(v[1]) > 0.8]
    if len(vals) < 3:
        continue
    arr = np.array(vals)
    rows.append({
        "track_id": tid,
        "vehicle": g["vehicle"].mode().iloc[0],
        "n_ok": len(vals),
        "flow_rel": round(float(np.median(arr[:, 0] / arr[:, 1])), 2),
        "flow_diff": round(float(np.median(arr[:, 0] - arr[:, 1])), 2),
    })

res = pd.DataFrame(rows)
rc = pd.read_csv(os.path.join(out_dir, "rider_clue.csv"))[["track_id", "rider_strict", "rider_loose"]]
res = res.merge(rc, on="track_id", how="left")
res.to_csv(os.path.join(out_dir, "flow_clue.csv"), index=False)

print("tracks with a flow number:", len(res), "of", veh["track_id"].nunique())
print()
print("flow_rel by vehicle (1.0 means same as the road):")
print(res.groupby("vehicle")["flow_rel"].describe().round(2).to_string())

moving = [477, 747, 1112, 327, 700, 457, 979, 1117, 865, 347, 1191, 578, 887]
parked = [480, 61, 286, 28, 663, 153, 226, 689, 811, 193, 687, 1012, 211, 121]
print()
print("my guess MOVING:")
print(res[res["track_id"].isin(moving)].to_string(index=False))
print()
print("my guess PARKED:")
print(res[res["track_id"].isin(parked)].to_string(index=False))
print("saved to", os.path.join(out_dir, "flow_clue.csv"))
