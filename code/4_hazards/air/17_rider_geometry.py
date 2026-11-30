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
pers = det[det["class"] == 0]
by_frame = {f: g[["x1", "y1", "x2", "y2"]].to_numpy(float) for f, g in pers.groupby("frame")}
rc = pd.read_csv(os.path.join(out_dir, "rider_clue.csv"))[["track_id", "rider_strict"]]

labels = {327: "occupied", 335: "occupied", 700: "occupied", 747: "occupied", 1121: "occupied",
          1173: "occupied", 1181: "occupied", 9: "parked", 61: "parked", 146: "parked",
          279: "parked", 1180: "parked", 1191: "parked", 375: "unclear"}

rows = []
for tid, lab in labels.items():
    g = veh[veh["track_id"] == tid]
    feats = []
    for r in g.itertuples():
        p = by_frame.get(r.frame)
        if p is None:
            continue
        vh = r.y2 - r.y1
        vw = r.x2 - r.x1
        ix = np.clip(np.minimum(p[:, 2], r.x2) - np.maximum(p[:, 0], r.x1), 0, None)
        iy = np.clip(np.minimum(p[:, 3], r.y2) - np.maximum(p[:, 1], r.y1), 0, None)
        cover = ix * iy / ((p[:, 2] - p[:, 0]) * (p[:, 3] - p[:, 1]))
        cx = (p[:, 0] + p[:, 2]) / 2
        ok = (cover >= 0.5) & (cx > r.x1) & (cx < r.x2) & (p[:, 1] < r.y1 + 0.35 * vh)
        if not ok.any():
            continue
        i = int(np.argmax(np.where(ok, cover, -1)))
        pb = p[i]
        feats.append(((r.y2 - pb[3]) / vh, cover[i], (pb[3] - pb[1]) / vh, ((pb[0] + pb[2]) / 2 - (r.x1 + r.x2) / 2) / vw))
    if feats:
        m = np.median(np.array(feats), axis=0).round(2)
    else:
        m = [np.nan] * 4
    rows.append({"track_id": tid, "label": lab, "frames_matched": len(feats),
                 "feet_gap": m[0], "cover": m[1], "person_h_ratio": m[2], "x_offset": m[3]})

res = pd.DataFrame(rows).merge(rc, on="track_id", how="left")
print(res.sort_values(["label", "feet_gap"]).to_string(index=False))
