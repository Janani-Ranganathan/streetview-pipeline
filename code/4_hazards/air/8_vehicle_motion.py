"""Air layer, step 8: measure how fast each tracked vehicle closes in on the camera.
Run from the repo root:  python code/4_hazards/air/8_vehicle_motion.py video5
Idea: a vehicle that grows quickly in the picture comes toward the camera quickly.
A parked vehicle closes in at the camera's own speed. One moving the same way closes in
slower, an oncoming one faster. The camera speed comes from the anchors.
Writes vehicle_motion.csv. No parked/moving label yet: we first look at the numbers.
"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "code")
import paths

F_PX = 1000  # focal length in pixels, a guess. It scales every ratio the same way.
HEIGHT_M = {"car": 1.5, "motorcycle": 1.6, "bus": 3.0, "truck": 3.0}  # typical height, rider included
MIN_FRAMES = 6   # pictures where the whole vehicle is in view
MIN_SPAN_S = 0.7  # and they must cover at least this many seconds
EDGE = 5         # a box touching the picture edge is cut off, so skip it
MIN_SPEED = 0.5  # m/s; if the camera is slower than this we give no result

label = sys.argv[1]
data = paths.where(label, "data")
out = paths.where(label, "outputs")
anchors = pd.read_csv(data / "anchors.csv").sort_values("time_s")
veh = pd.read_csv(data / "vehicles.csv")
veh = veh[veh.track_id != -1].copy()
W, H = veh.x2.max(), veh.y2.max()  # picture size, estimated from the biggest boxes
print(f"picture size about {W} x {H}")


def camera_speed(t, half=3.0):
    """Metres per second along the route, over about 6 seconds around time t."""
    t0, t1 = anchors.time_s.min(), anchors.time_s.max()
    a, b = max(t - half, t0), min(t + half, t1)
    if b <= a:
        return np.nan
    d0, d1 = np.interp([a, b], anchors.time_s, anchors.distance_m)
    return (d1 - d0) / (b - a)


rows = []
for tid, g in veh.groupby("track_id"):
    kind = g.vehicle.mode().iat[0]
    g = g.sort_values("seconds")
    g =     g = g[(g.y1 > EDGE) & (g.y2 < H - EDGE)]
    if len(g) < MIN_FRAMES or g.seconds.max() - g.seconds.min() < MIN_SPAN_S:
        continue
    tm = g.seconds.mean()
    t = g.seconds.values - tm
    h = (g.y2 - g.y1).values.astype(float)
    # how fast ln(height) grows with time; drop odd pictures, then fit again
    keep = np.ones(len(t), bool)
    for _ in range(2):
        slope, icpt = np.polyfit(t[keep], np.log(h[keep]), 1)
        res = np.log(h) - (slope * t + icpt)
        mad = max(np.median(np.abs(res[keep])), 1e-4)
        new = np.abs(res) < 4 * 1.4826 * mad
        if new.sum() >= MIN_FRAMES:
            keep = new
    slope, icpt = np.polyfit(t[keep], np.log(h[keep]), 1)
    h_mid = float(np.exp(icpt))
    vz = camera_speed(tm)
    ratio = (F_PX * HEIGHT_M[kind] * slope / (h_mid * vz)) if vz > MIN_SPEED else np.nan
    rows.append({"track_id": tid, "vehicle": kind, "mid_s": round(tm, 2),
                 "frames_used": int(keep.sum()), "growth_per_s": round(slope, 3),
                 "height_px": round(h_mid), "camera_m_per_s": round(vz, 2),
                 "ratio_raw": round(ratio, 2)})

df = pd.DataFrame(rows)
df.to_csv(out / "vehicle_motion.csv", index=False)
print(len(df), "vehicle tracks measured out of", veh.track_id.nunique())
print("camera speed along the route (m/s):", df.camera_m_per_s.describe().round(1).to_dict())
print(df.groupby("vehicle").ratio_raw.describe().round(2).to_string(), "\n")

# text picture: how many vehicles at each ratio (values outside -2..5 are pushed to the ends)
bins = np.arange(-2.0, 5.01, 0.5)
counts, _ = np.histogram(df.ratio_raw.dropna().clip(-2, 5), bins)
for lo, c in zip(bins[:-1], counts):
    print(f"{lo:5.1f} to {lo + 0.5:4.1f} | {'#' * c}")
print("saved to", out / "vehicle_motion.csv")
