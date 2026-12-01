"""Modifier layers, step 14: vehicles standing along the building line (the shop-front strip), per second
and per route segment. Works when a vehicle row hides the footpath completely.
Run from the repo root with the MAIN environment (it has torch):
  python code/5_modifiers/14_frontage_vehicles.py video5
Rule: a vehicle patch counts when it is within FRONT_REACH patches of a building patch and lies in the outer
SIDE_SHARE of the picture on the left or right. Needs frames_footpath_trees.csv (step 7) for the footpath flag.
Writes frames_frontage_vehicles.csv, route_frontage_vehicles.csv and check pictures every 10 seconds.
"""
import csv
import os
import sys

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import distance_transform_edt
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

M2F = "facebook/mask2former-swin-large-mapillary-vistas-semantic"
LONG_SIDE = 644
PATCH = 14
BUILDING_SHARE = 0.5   # a patch is building when at least this share of it is building
VEHICLE_SHARE = 0.3    # a patch is vehicle when at least this share of it is vehicle
FRONT_REACH = 3        # patches: how close to a building patch a vehicle must be
SIDE_SHARE = 0.35      # only the left and right 35% of the picture width
MIN_TOUCH = 3          # a second counts as 'frontage vehicles' with at least this many patches
MIN_SECONDS = 5        # fewer seconds in a segment than this: no value
CHECK_EVERY_S = 10

VEHICLES = ["bicycle", "bus", "car", "caravan", "motorcycle", "other vehicle", "trailer", "truck"]

label = sys.argv[1]
vrow = next(r for r in csv.DictReader(open("data/videos.csv", encoding="utf-8-sig")) if r["label"] == label)
sub = os.path.join(vrow["city"], vrow["day_type"], vrow["time_band"], label)
out_dir = os.path.join("outputs", sub)
check_dir = os.path.join(out_dir, "frontage_check")
os.makedirs(check_dir, exist_ok=True)

seconds = pd.read_csv(os.path.join(out_dir, "seconds_to_segments.csv"))
fp_flag = pd.read_csv(os.path.join(out_dir, "frames_footpath_trees.csv"))[["t", "footpath_present"]]

cap = cv2.VideoCapture(vrow["video_path"])
m2f_processor = AutoImageProcessor.from_pretrained(M2F)
m2f = Mask2FormerForUniversalSegmentation.from_pretrained(M2F).eval()
names = {int(k): v.lower() for k, v in m2f.config.id2label.items()}
vehicle_ids = [k for k, v in names.items() if v in VEHICLES]
building_ids = [k for k, v in names.items() if v == "building"]


def shares(mask, gh, gw):
    return cv2.resize(mask.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)


def analyse(rgb):
    h, w = rgb.shape[:2]
    s = LONG_SIDE / max(h, w)
    gh, gw = max(1, round(h * s / PATCH)), max(1, round(w * s / PATCH))
    inputs = m2f_processor(images=rgb, return_tensors="pt")
    with torch.no_grad():
        out = m2f(**inputs)
    lab = m2f_processor.post_process_semantic_segmentation(out, target_sizes=[(h, w)])[0].numpy()
    building = shares(np.isin(lab, building_ids), gh, gw) >= BUILDING_SHARE
    vehicle = shares(np.isin(lab, vehicle_ids), gh, gw) >= VEHICLE_SHARE
    if building.any():
        close = distance_transform_edt(~building) <= FRONT_REACH
    else:
        close = np.zeros_like(building)
    cols = np.arange(gw)
    side = (cols < SIDE_SHARE * gw) | (cols >= (1 - SIDE_SHARE) * gw)
    front = vehicle & close & side[None, :]
    return front, vehicle


rows = []
for i, r in enumerate(seconds.itertuples()):
    cap.set(cv2.CAP_PROP_POS_MSEC, r.t * 1000)
    ok, frame = cap.read()
    if not ok:
        continue
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    front, vehicle = analyse(rgb)
    rows.append({"t": r.t, "segment_id": r.segment_id, "front_patches": int(front.sum()),
                 "vehicle_patches_all": int(vehicle.sum())})
    if int(r.t) % CHECK_EVERY_S == 0:
        h, w = rgb.shape[:2]
        up = lambda m: cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        over = rgb.copy()
        over[up(vehicle)] = (0, 120, 255)   # blue: any vehicle the model sees
        over[up(front)] = (255, 140, 0)     # orange: vehicle along the building line
        pair = cv2.resize(np.hstack([rgb, cv2.addWeighted(rgb, 0.55, over, 0.45, 0)]), None, fx=0.5, fy=0.5)
        cv2.imwrite(os.path.join(check_dir, "t%03d.jpg" % r.t), cv2.cvtColor(pair, cv2.COLOR_RGB2BGR))
    if i % 10 == 0:
        print("second", r.t, "of", int(seconds.t.max()), flush=True)

frames = pd.DataFrame(rows).merge(fp_flag, on="t", how="left")
frames.to_csv(os.path.join(out_dir, "frames_frontage_vehicles.csv"), index=False)

frames["frontage"] = frames["front_patches"] >= MIN_TOUCH
frames["fully_blocked"] = frames["frontage"] & ~frames["footpath_present"].fillna(False).astype(bool)
agg = frames.groupby("segment_id", sort=False).agg(
    seconds=("t", "count"),
    frontage_seconds=("frontage", "sum"),
    fully_blocked_seconds=("fully_blocked", "sum"),
).reset_index()
agg["frontage_share"] = agg["frontage_seconds"] / agg["seconds"]
agg["fully_blocked_share"] = agg["fully_blocked_seconds"] / agg["seconds"]
few = agg["seconds"] < MIN_SECONDS
agg.loc[few, ["frontage_share", "fully_blocked_share"]] = np.nan
agg[["frontage_share", "fully_blocked_share"]] = agg[["frontage_share", "fully_blocked_share"]].round(3)

order = pd.read_csv(os.path.join(out_dir, "route_footpath_trees.csv"))[["order", "segment_id", "covered_m", "too_short"]]
res = order.merge(agg, on="segment_id", how="left").sort_values("order")
res.to_csv(os.path.join(out_dir, "route_frontage_vehicles.csv"), index=False)
print(res.to_string(index=False))