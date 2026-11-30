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
enc = pd.read_csv(os.path.join(out_dir, "vehicle_encounters.csv"))
seg = pd.read_csv(os.path.join(out_dir, "vehicles_by_segment.csv"))[["segment_id", "covered_m"]]
order = pd.read_csv(os.path.join(out_dir, "route_air.csv"))[["order", "segment_id"]]

rows = []
for tid, g in veh.groupby("track_id"):
    if g["vehicle"].mode().iloc[0] != "motorcycle":
        continue
    ok_frames = 0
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
        xo = (cx - (r.x1 + r.x2) / 2) / vw
        feet = (r.y2 - p[:, 3]) / vh
        hr = (p[:, 3] - p[:, 1]) / vh
        ok = (cover >= 0.5) & (cx > r.x1) & (cx < r.x2) & (p[:, 1] < r.y1 + 0.35 * vh) \
            & (np.abs(xo) <= 0.25) & (feet >= 0.1) & (hr <= 1.3)
        ok_frames += bool(ok.any())
    rows.append({"track_id": tid, "frames": len(g), "rider_geo": round(ok_frames / len(g), 2)})

rg = pd.DataFrame(rows)
rg.to_csv(os.path.join(out_dir, "rider_geo.csv"), index=False)

check = {327: "occupied", 335: "occupied", 700: "occupied", 747: "occupied", 1121: "occupied", 1173: "occupied",
         1181: "occupied", 9: "parked", 61: "parked", 146: "parked", 279: "parked", 1180: "parked", 1191: "parked"}
c = rg[rg["track_id"].isin(check)].copy()
c["you_said"] = c["track_id"].map(check)
c["flagged"] = c["rider_geo"] >= 0.3
print("your 13 labels against the new rule:")
print(c.sort_values("you_said").to_string(index=False))

d = enc.merge(rg[["track_id", "rider_geo"]], on="track_id", how="left")
d = d[(d["countable"] == True) & (d["vehicle"] == "motorcycle")]
flag = d[d["rider_geo"] >= 0.3]
res = seg.merge(order, on="segment_id").sort_values("order")
res["occupied_2w"] = res["segment_id"].map(flag.groupby("segment_id").size()).fillna(0).astype(int)
win = d.groupby("segment_id").agg(t0=("first_s", "min"), t1=("last_s", "max"))
res = res.merge(win, left_on="segment_id", right_index=True, how="left")
res["window"] = res.apply(lambda r: "%d:%02d-%d:%02d" % (r.t0 // 60, r.t0 % 60, r.t1 // 60, r.t1 % 60), axis=1)
res["too_short"] = res["covered_m"] < 30
print()
print(res[["order", "segment_id", "window", "covered_m", "occupied_2w", "too_short"]].to_string(index=False))
print()
print("flagged bikes:", flag["track_id"].tolist())
