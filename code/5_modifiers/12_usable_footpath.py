"""Modifier layers, step 12: usable footpath share, per second and per route segment.
Run from the repo root with the MAIN environment (it has torch):
  python code/5_modifiers/12_usable_footpath.py video5
For each second: footpath patches (same learned model as step 7) and vehicle patches within REACH patches of the
footpath. usable_share = footpath / (footpath + touching vehicle). Any vehicle counts, parked or moving.
Writes frames_usable_footpath.csv, route_usable_footpath.csv and check pictures every 10 seconds.
"""
import csv
import os
import re
import sys

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import binary_dilation, distance_transform_edt
from scipy.ndimage import label as connected
from transformers import AutoImageProcessor, AutoModel, Mask2FormerForUniversalSegmentation

M2F = "facebook/mask2former-swin-large-mapillary-vistas-semantic"
DINO = "facebook/dinov2-small"
LONG_SIDE = 644      # same settings as steps 5 and 7
PATCH = 14
GROUND_SHARE = 0.3
MIN_PATCHES = 8
REACH = 3                  # patches: how far from the footpath a vehicle still counts as touching it
MIN_FOOTPATH_SECONDS = 3   # fewer footpath seconds than this: no share for the segment
CHECK_EVERY_S = 10

ROAD = ["road", "service lane", "bike lane", "parking", "crosswalk - plain", "lane marking - crosswalk",
        "lane marking - general", "manhole", "catch basin", "pothole"]
SIDEWALK = ["sidewalk", "pedestrian area"]
CURB = ["curb", "curb cut"]
OTHER_GROUND = ["terrain", "sand"]
BUILDING = ["building"]
VEGETATION = ["vegetation"]
SKY = ["sky"]
BLOCKER_WORDS = {"person", "rider", "bicyclist", "motorcyclist", "car", "truck", "bus", "motorcycle", "bicycle",
                 "vehicle", "trailer", "caravan", "pole", "light", "sign", "boat", "wheeled", "rails"}
VEHICLE_WORDS = {"car", "truck", "bus", "motorcycle", "bicycle", "vehicle", "trailer", "caravan"}
NOT_VEHICLE = {"ego vehicle", "car mount"}   # the camera's own vehicle and its mount

label = sys.argv[1]
vrow = next(r for r in csv.DictReader(open("data/videos.csv", encoding="utf-8-sig")) if r["label"] == label)
sub = os.path.join(vrow["city"], vrow["day_type"], vrow["time_band"], label)
out_dir = os.path.join("outputs", sub)
check_dir = os.path.join(out_dir, "usable_check")
os.makedirs(check_dir, exist_ok=True)

seconds = pd.read_csv(os.path.join(out_dir, "seconds_to_segments.csv"))
ckpt = torch.load(os.path.join(out_dir, "footpath_learn", "footpath_model.pt"))
W, B = ckpt["w"].numpy(), float(ckpt["b"].numpy()[0])
MU, SD = ckpt["mu"].numpy(), ckpt["sd"].numpy()

cap = cv2.VideoCapture(vrow["video_path"])
m2f_processor = AutoImageProcessor.from_pretrained(M2F)
m2f = Mask2FormerForUniversalSegmentation.from_pretrained(M2F).eval()
dino = AutoModel.from_pretrained(DINO).eval()
names = {int(k): v.lower() for k, v in m2f.config.id2label.items()}


def ids_of(words):
    return [k for k, v in names.items() if v in words]


groups = {   # must stay exactly as in step 7: the learned model expects these 8 groups
    "road": ids_of(ROAD), "sidewalk": ids_of(SIDEWALK), "curb": ids_of(CURB), "other_ground": ids_of(OTHER_GROUND),
    "building": ids_of(BUILDING), "vegetation": ids_of(VEGETATION), "sky": ids_of(SKY),
    "blocker": [k for k, v in names.items() if BLOCKER_WORDS & set(re.findall(r"[a-z]+", v))],
}
vehicle_ids = [k for k, v in names.items()
               if VEHICLE_WORDS & set(re.findall(r"[a-z]+", v)) and v not in NOT_VEHICLE]
print("vehicle classes:", sorted(names[k] for k in vehicle_ids))
ground_ids = groups["road"] + groups["sidewalk"] + groups["curb"] + groups["other_ground"]
mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def shares(mask, gh, gw):
    return cv2.resize(mask.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)


def distance(near_mask):
    if not near_mask.any():
        return np.ones(near_mask.shape, np.float32)
    return (distance_transform_edt(~near_mask) / 10.0).astype(np.float32)


def analyse(rgb):
    h, w = rgb.shape[:2]
    s = LONG_SIDE / max(h, w)
    gh, gw = max(1, round(h * s / PATCH)), max(1, round(w * s / PATCH))
    inputs = m2f_processor(images=rgb, return_tensors="pt")
    with torch.no_grad():
        out = m2f(**inputs)
    lab = m2f_processor.post_process_semantic_segmentation(out, target_sizes=[(h, w)])[0].numpy()

    small = cv2.resize(rgb, (gw * PATCH, gh * PATCH), interpolation=cv2.INTER_AREA)
    tensor = (torch.from_numpy(small).permute(2, 0, 1).float() / 255 - mean) / std
    with torch.no_grad():
        hidden = dino(pixel_values=tensor[None]).last_hidden_state[0]
    dino_feat = hidden[-gh * gw:].numpy()

    grids = {g: shares(np.isin(lab, ids), gh, gw) for g, ids in groups.items()}
    ground = shares(np.isin(lab, ground_ids), gh, gw)
    yy, xx = np.meshgrid(np.linspace(0, 1, gh), np.linspace(0, 1, gw), indexing="ij")
    extra = np.stack(list(grids.values()) + [distance(grids["building"] > 0.5), distance(ground >= GROUND_SHARE), yy, xx], axis=-1)
    feats = np.concatenate([dino_feat, extra.reshape(gh * gw, -1)], axis=1).astype(np.float32)

    score = ((feats - MU) / SD) @ W + B
    cand = (ground >= GROUND_SHARE)
    pred = cand & (score.reshape(gh, gw) > 0)
    comp, n = connected(pred, structure=np.ones((3, 3)))
    sizes = np.bincount(comp.ravel(), minlength=n + 1)
    kept = pred & (sizes[comp] >= MIN_PATCHES)

    vehicle = shares(np.isin(lab, vehicle_ids), gh, gw) >= GROUND_SHARE
    near = binary_dilation(kept, structure=np.ones((3, 3)), iterations=REACH)
    touch = vehicle & near & ~kept
    return kept, touch, vehicle


rows = []
for i, r in enumerate(seconds.itertuples()):
    cap.set(cv2.CAP_PROP_POS_MSEC, r.t * 1000)
    ok, frame = cap.read()
    if not ok:
        continue
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    kept, touch, vehicle = analyse(rgb)
    fp, vt = int(kept.sum()), int(touch.sum())
    rows.append({"t": r.t, "segment_id": r.segment_id, "footpath_patches": fp, "vehicle_touch_patches": vt,
                 "vehicle_patches_all": int(vehicle.sum()),
                 "usable_share": round(fp / (fp + vt), 3) if fp > 0 else np.nan})
    if int(r.t) % CHECK_EVERY_S == 0:
        h, w = rgb.shape[:2]
        up = lambda m: cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        over = rgb.copy()
        over[up(vehicle)] = (0, 120, 255)   # blue: any vehicle the model sees
        over[up(touch)] = (255, 140, 0)     # orange: vehicle within REACH of the footpath
        over[up(kept)] = (255, 0, 255)      # pink: footpath
        pair = cv2.resize(np.hstack([rgb, cv2.addWeighted(rgb, 0.55, over, 0.45, 0)]), None, fx=0.5, fy=0.5)
        cv2.imwrite(os.path.join(check_dir, "t%03d.jpg" % r.t), cv2.cvtColor(pair, cv2.COLOR_RGB2BGR))
    if i % 10 == 0:
        print("second", r.t, "of", int(seconds.t.max()), flush=True)

frames = pd.DataFrame(rows)
frames.to_csv(os.path.join(out_dir, "frames_usable_footpath.csv"), index=False)

frames["has_fp"] = frames["footpath_patches"] > 0
frames["blocked"] = frames["has_fp"] & (frames["vehicle_touch_patches"] > 0)
agg = frames.groupby("segment_id", sort=False).agg(
    footpath_seconds=("has_fp", "sum"),
    blocked_seconds=("blocked", "sum"),
    usable_share=("usable_share", "mean"),
).reset_index()
agg["blocked_share"] = (agg["blocked_seconds"] / agg["footpath_seconds"]).where(agg["footpath_seconds"] > 0)
few = agg["footpath_seconds"] < MIN_FOOTPATH_SECONDS
agg.loc[few, ["usable_share", "blocked_share"]] = np.nan
agg[["usable_share", "blocked_share"]] = agg[["usable_share", "blocked_share"]].round(3)

order = pd.read_csv(os.path.join(out_dir, "route_footpath_trees.csv"))[["order", "segment_id", "covered_m", "too_short"]]
res = order.merge(agg, on="segment_id", how="left").sort_values("order")
res.to_csv(os.path.join(out_dir, "route_usable_footpath.csv"), index=False)
print(res.to_string(index=False))