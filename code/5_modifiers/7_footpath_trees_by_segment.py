"""Modifier layers, step 7: Footpath and Trees for every second of the video, added up per route segment.
Run from the repo root with the main environment's python (it has torch):
  python code/5_modifiers/7_footpath_trees_by_segment.py video5
Needs step 5 (the learned footpath model) and step 6 (seconds_to_segments.csv) first.
For each second: the Mapillary street labels, the footpath from your learned model, and the share of the picture
that is vegetation (green view). Pink areas smaller than MIN_PATCHES connected squares are ignored.
Writes frames_footpath_trees.csv, route_footpath_trees.csv and check pictures every 10 seconds.
"""
import csv
import os
import re
import sys

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import distance_transform_edt
from scipy.ndimage import label as connected
from transformers import AutoImageProcessor, AutoModel, Mask2FormerForUniversalSegmentation

M2F = "facebook/mask2former-swin-large-mapillary-vistas-semantic"
DINO = "facebook/dinov2-small"
LONG_SIDE = 644      # same settings as step 5, so the features match the learned model
PATCH = 14
GROUND_SHARE = 0.3
MIN_PATCHES = 8      # a footpath must be at least this many connected squares
MIN_GROUND = 20      # a frame needs at least this many ground squares to give a footpath share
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

label = sys.argv[1]
vrow = next(r for r in csv.DictReader(open("data/videos.csv", encoding="utf-8-sig")) if r["label"] == label)
sub = os.path.join(vrow["city"], vrow["day_type"], vrow["time_band"], label)
out_dir = os.path.join("outputs", sub)
check_dir = os.path.join(out_dir, "footpath_trees_check")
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


groups = {
    "road": ids_of(ROAD), "sidewalk": ids_of(SIDEWALK), "curb": ids_of(CURB), "other_ground": ids_of(OTHER_GROUND),
    "building": ids_of(BUILDING), "vegetation": ids_of(VEGETATION), "sky": ids_of(SKY),
    "blocker": [k for k, v in names.items() if BLOCKER_WORDS & set(re.findall(r"[a-z]+", v))],
}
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
    """Return the footpath grid, the ground grid, the green view and the label map for one frame."""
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
    green = float(np.isin(lab, groups["vegetation"]).mean())
    return kept, cand, green, lab


rows = []
for i, r in enumerate(seconds.itertuples()):
    cap.set(cv2.CAP_PROP_POS_MSEC, r.t * 1000)
    ok, frame = cap.read()
    if not ok:
        continue
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    kept, cand, green, lab = analyse(rgb)
    fp, ground_n = int(kept.sum()), int(cand.sum())
    rows.append({"t": r.t, "segment_id": r.segment_id, "ground_patches": ground_n, "footpath_patches": fp,
                 "footpath_present": fp > 0,
                 "footpath_share": round(fp / ground_n, 3) if ground_n >= MIN_GROUND else np.nan,
                 "green_view": round(green, 3)})
    if int(r.t) % CHECK_EVERY_S == 0:
        h, w = rgb.shape[:2]
        big = cv2.resize(kept.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        veg = np.isin(lab, groups["vegetation"])
        over = rgb.copy()
        over[veg] = (107, 142, 35)
        over[big] = (255, 0, 255)
        pair = cv2.resize(np.hstack([rgb, cv2.addWeighted(rgb, 0.55, over, 0.45, 0)]), None, fx=0.5, fy=0.5)
        cv2.imwrite(os.path.join(check_dir, "t%03d.jpg" % r.t), cv2.cvtColor(pair, cv2.COLOR_RGB2BGR))
    if i % 10 == 0:
        print("second", r.t, "of", int(seconds.t.max()), flush=True)

frames = pd.DataFrame(rows)
frames.to_csv(os.path.join(out_dir, "frames_footpath_trees.csv"), index=False)

agg = frames.groupby("segment_id", sort=False).agg(
    seconds=("t", "count"),
    footpath_present=("footpath_present", "mean"),
    footpath_share=("footpath_share", "mean"),
    green_view=("green_view", "mean"),
).round(3).reset_index()
order = pd.read_csv(os.path.join(out_dir, "route_air.csv"))[["order", "segment_id"]]
cov = pd.read_csv(os.path.join(out_dir, "vehicles_by_segment.csv"))[["segment_id", "covered_m"]]
res = order.merge(agg, on="segment_id", how="left").merge(cov, on="segment_id", how="left").sort_values("order")
res["too_short"] = res["covered_m"] < 30
res.to_csv(os.path.join(out_dir, "route_footpath_trees.csv"), index=False)
print(res.to_string(index=False))