"""Modifier layers, step 13: obstacles near the footpath, per second and per route segment.
Run from the repo root with the MAIN environment (it has torch):
  python code/5_modifiers/13_footpath_obstacles.py video5
Four groups, each counted separately: vehicles (mostly parked when they touch the footpath), poles and signs,
street furniture, animals and slow carts. A group is 'near' the footpath when its patches are within REACH
patches of a footpath patch. People are not counted.
Writes frames_footpath_obstacles.csv, route_footpath_obstacles.csv and check pictures every 10 seconds.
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
LONG_SIDE = 644      # same settings as steps 5, 7 and 12
PATCH = 14
GROUND_SHARE = 0.3
MIN_PATCHES = 8
REACH = 3                  # patches: how far from the footpath an obstacle still counts as near
MIN_TOUCH = 3              # a group is near in a second when at least this many patches are near
MIN_FOOTPATH_SECONDS = 3   # fewer footpath seconds than this: no value for the segment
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

# obstacle groups: label names, and the share of a patch the group must cover to count (thin things: lower cutoff)
OBSTACLES = {
    "vehicles": (["bicycle", "bus", "car", "caravan", "motorcycle", "other vehicle", "trailer", "truck"], 0.3),
    "poles_signs": (["pole", "utility pole", "street light", "traffic light", "traffic sign (back)",
                     "traffic sign (front)", "traffic sign frame", "cctv camera"], 0.1),
    "furniture": (["trash can", "bench", "bike rack", "fire hydrant", "junction box", "mailbox", "phone booth"], 0.3),
    "animals_carts": (["ground animal", "wheeled slow"], 0.3),
}
COLOURS = {"vehicles": (255, 140, 0), "poles_signs": (255, 255, 0),
           "furniture": (0, 255, 255), "animals_carts": (255, 0, 0)}

label = sys.argv[1]
vrow = next(r for r in csv.DictReader(open("data/videos.csv", encoding="utf-8-sig")) if r["label"] == label)
sub = os.path.join(vrow["city"], vrow["day_type"], vrow["time_band"], label)
out_dir = os.path.join("outputs", sub)
check_dir = os.path.join(out_dir, "obstacles_check")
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
obstacle_ids = {g: (ids_of(words), thr) for g, (words, thr) in OBSTACLES.items()}
for g, (ids, thr) in obstacle_ids.items():
    print(g, "classes:", sorted(names[k] for k in ids), "cutoff", thr)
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

    near = binary_dilation(kept, structure=np.ones((3, 3)), iterations=REACH)
    touch = {}
    for g, (ids, thr) in obstacle_ids.items():
        touch[g] = (shares(np.isin(lab, ids), gh, gw) >= thr) & near & ~kept
    return kept, touch


rows = []
for i, r in enumerate(seconds.itertuples()):
    cap.set(cv2.CAP_PROP_POS_MSEC, r.t * 1000)
    ok, frame = cap.read()
    if not ok:
        continue
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    kept, touch = analyse(rgb)
    fp = int(kept.sum())
    any_touch = np.zeros_like(kept)
    for m in touch.values():
        any_touch |= m
    row = {"t": r.t, "segment_id": r.segment_id, "footpath_patches": fp,
           "usable_share_all": round(fp / (fp + int(any_touch.sum())), 3) if fp > 0 else np.nan}
    for g, m in touch.items():
        row["touch_" + g] = int(m.sum())
    rows.append(row)
    if int(r.t) % CHECK_EVERY_S == 0:
        h, w = rgb.shape[:2]
        up = lambda m: cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        over = rgb.copy()
        for g, m in touch.items():
            over[up(m)] = COLOURS[g]
        over[up(kept)] = (255, 0, 255)      # pink: footpath
        pair = cv2.resize(np.hstack([rgb, cv2.addWeighted(rgb, 0.55, over, 0.45, 0)]), None, fx=0.5, fy=0.5)
        cv2.imwrite(os.path.join(check_dir, "t%03d.jpg" % r.t), cv2.cvtColor(pair, cv2.COLOR_RGB2BGR))
    if i % 10 == 0:
        print("second", r.t, "of", int(seconds.t.max()), flush=True)

frames = pd.DataFrame(rows)
frames.to_csv(os.path.join(out_dir, "frames_footpath_obstacles.csv"), index=False)

frames["has_fp"] = frames["footpath_patches"] > 0
spec = {"footpath_seconds": ("has_fp", "sum"), "usable_share_all": ("usable_share_all", "mean")}
for g in OBSTACLES:
    frames["near_" + g] = frames["has_fp"] & (frames["touch_" + g] >= MIN_TOUCH)
    spec["n_" + g] = ("near_" + g, "sum")
agg = frames.groupby("segment_id", sort=False).agg(**spec).reset_index()
value_cols = ["usable_share_all"]
for g in OBSTACLES:
    agg["near_" + g] = (agg["n_" + g] / agg["footpath_seconds"]).where(agg["footpath_seconds"] > 0)
    value_cols.append("near_" + g)
    agg = agg.drop(columns="n_" + g)
agg.loc[agg["footpath_seconds"] < MIN_FOOTPATH_SECONDS, value_cols] = np.nan
agg[value_cols] = agg[value_cols].round(3)

order = pd.read_csv(os.path.join(out_dir, "route_footpath_trees.csv"))[["order", "segment_id", "covered_m", "too_short"]]
res = order.merge(agg, on="segment_id", how="left").sort_values("order")
res.to_csv(os.path.join(out_dir, "route_footpath_obstacles.csv"), index=False)
print(res.to_string(index=False))