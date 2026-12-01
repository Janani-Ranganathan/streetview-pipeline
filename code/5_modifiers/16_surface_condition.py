"""Modifier layers, step 16: Maintenance, first version = surface classes from the segmentation model.
Run from the repo root with the MAIN environment (it has torch):
  python code/5_modifiers/16_surface_condition.py video5
Looks at the lower half of each picture. For each second: share of ground pixels that are pothole, water,
and manhole or catch basin. Then averaged per route segment.
Writes frames_surface_condition.csv, route_surface_condition.csv and the six highest-scoring pictures.
"""
import csv
import os
import sys

import cv2
import numpy as np
import pandas as pd
import torch
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

M2F = "facebook/mask2former-swin-large-mapillary-vistas-semantic"
MIN_GROUND_PX = 2000   # a picture needs at least this many ground pixels in the lower half
SEEN_SHARE = 0.005     # a second 'has' a class when it covers at least 0.5% of the ground
MIN_SECONDS = 5        # fewer seconds in a segment than this: no value
KEEP_PICTURES = 6

ROAD = ["road", "service lane", "bike lane", "parking", "crosswalk - plain", "lane marking - crosswalk",
        "lane marking - general", "manhole", "catch basin", "pothole"]
SIDEWALK = ["sidewalk", "pedestrian area"]
CURB = ["curb", "curb cut"]
OTHER_GROUND = ["terrain", "sand"]

label = sys.argv[1]
vrow = next(r for r in csv.DictReader(open("data/videos.csv", encoding="utf-8-sig")) if r["label"] == label)
sub = os.path.join(vrow["city"], vrow["day_type"], vrow["time_band"], label)
out_dir = os.path.join("outputs", sub)
check_dir = os.path.join(out_dir, "surface_check")
os.makedirs(check_dir, exist_ok=True)

seconds = pd.read_csv(os.path.join(out_dir, "seconds_to_segments.csv"))
cap = cv2.VideoCapture(vrow["video_path"])
processor = AutoImageProcessor.from_pretrained(M2F)
model = Mask2FormerForUniversalSegmentation.from_pretrained(M2F).eval()
names = {int(k): v.lower() for k, v in model.config.id2label.items()}


def ids_of(words):
    return [k for k, v in names.items() if v in words]


pothole_ids = ids_of(["pothole"])
water_ids = ids_of(["water"])
manhole_ids = ids_of(["manhole", "catch basin"])
ground_ids = ids_of(ROAD + SIDEWALK + CURB + OTHER_GROUND) + water_ids
print("pothole", [names[k] for k in pothole_ids], "| water", [names[k] for k in water_ids],
      "| manhole", [names[k] for k in manhole_ids])
COLOURS = [(pothole_ids, (255, 0, 0)), (water_ids, (0, 255, 255)), (manhole_ids, (255, 255, 0))]

rows, best = [], []   # best: the highest-scoring pictures
for i, r in enumerate(seconds.itertuples()):
    cap.set(cv2.CAP_PROP_POS_MSEC, r.t * 1000)
    ok, frame = cap.read()
    if not ok:
        continue
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    inputs = processor(images=rgb, return_tensors="pt")
    with torch.no_grad():
        out = model(**inputs)
    lab = processor.post_process_semantic_segmentation(out, target_sizes=[(h, w)])[0].numpy()
    low = lab[h // 2:]
    ground_px = int(np.isin(low, ground_ids).sum())
    row = {"t": r.t, "segment_id": r.segment_id, "ground_px": ground_px}
    if ground_px >= MIN_GROUND_PX:
        row["pothole_share"] = float(np.isin(low, pothole_ids).sum()) / ground_px
        row["water_share"] = float(np.isin(low, water_ids).sum()) / ground_px
        row["manhole_share"] = float(np.isin(low, manhole_ids).sum()) / ground_px
        score = row["pothole_share"] + row["water_share"]
        if len(best) < KEEP_PICTURES or score > min(b[0] for b in best):
            over = rgb.copy()
            for ids, colour in COLOURS:
                m = np.zeros(lab.shape, bool)
                m[h // 2:] = np.isin(low, ids)
                over[m] = colour
            pair = cv2.resize(np.hstack([rgb, cv2.addWeighted(rgb, 0.55, over, 0.45, 0)]), None, fx=0.5, fy=0.5)
            best.append((score, int(r.t), pair))
            best = sorted(best, key=lambda b: -b[0])[:KEEP_PICTURES]
    rows.append(row)
    if i % 10 == 0:
        print("second", r.t, "of", int(seconds.t.max()), flush=True)

for score, t, pair in best:
    cv2.imwrite(os.path.join(check_dir, "score%.3f_t%03d.jpg" % (score, t)), cv2.cvtColor(pair, cv2.COLOR_RGB2BGR))

frames = pd.DataFrame(rows)
frames.to_csv(os.path.join(out_dir, "frames_surface_condition.csv"), index=False)
valid = frames.dropna(subset=["pothole_share"])
print(f"\nseconds with a usable ground area: {len(valid)} of {len(frames)}")
for c in ["pothole_share", "water_share", "manhole_share"]:
    print(f"{c}: seen (>= {SEEN_SHARE:.1%}) in {(valid[c] >= SEEN_SHARE).sum()} seconds, max {valid[c].max():.3f}")

for c in ["pothole", "water", "manhole"]:
    valid = valid.assign(**{"seen_" + c: valid[c + "_share"] >= SEEN_SHARE})
agg = valid.groupby("segment_id", sort=False).agg(
    seconds=("t", "count"),
    pothole_share=("pothole_share", "mean"), water_share=("water_share", "mean"), manhole_share=("manhole_share", "mean"),
    seconds_pothole=("seen_pothole", "mean"), seconds_water=("seen_water", "mean"), seconds_manhole=("seen_manhole", "mean"),
).reset_index()
value_cols = [c for c in agg.columns if c not in ("segment_id", "seconds")]
agg.loc[agg["seconds"] < MIN_SECONDS, value_cols] = np.nan
agg[value_cols] = agg[value_cols].round(4)

order = pd.read_csv(os.path.join(out_dir, "route_footpath_trees.csv"))[["order", "segment_id", "covered_m", "too_short"]]
res = order.merge(agg, on="segment_id", how="left").sort_values("order")
res.to_csv(os.path.join(out_dir, "route_surface_condition.csv"), index=False)
print()
print(res.to_string(index=False))