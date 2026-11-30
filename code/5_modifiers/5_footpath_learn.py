"""Modifier layers, step 5: teach a small program what an Indian footpath looks like, from the shapes you clicked.
Run from the repo root with the main environment's python:
  python code/5_modifiers/5_footpath_learn.py video5
What it does:
  1. For every labelled frame, get the Mapillary street labels and DINOv2 picture features for each small patch.
  2. Keep ground patches only (road, kerb, footpath). The program only decides footpath or road.
  3. Learn from your shapes on most frames. Pixels that Mapillary sees as vehicle, person, pole, tree, building
     or sky are taken out of your shapes first.
  4. Test on frames kept back (every 4th one) and compare with the Mapillary sidewalk class alone.
Saves test pictures and the learned model in outputs/.../footpath_learn.
"""
import csv
import json
import os
import pickle
import re
import sys

import cv2
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from transformers import AutoImageProcessor, AutoModel, Mask2FormerForUniversalSegmentation

M2F = "facebook/mask2former-swin-large-mapillary-vistas-semantic"
DINO = "facebook/dinov2-small"
LONG_SIDE = 644      # the frame is resized so its long side is about this many pixels
PATCH = 14           # DINOv2 looks at squares of 14 x 14 pixels
TEST_EVERY = 4       # every 4th labelled frame is kept back for the test
GROUND_SHARE = 0.3   # a patch counts as ground when this much of it is road, kerb or footpath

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
out_dir = os.path.join("outputs", sub, "footpath_learn")
os.makedirs(out_dir, exist_ok=True)
labels = json.load(open(os.path.join("data", sub, "footpath_labels.json")))
times = sorted(labels, key=float)
cache = os.path.join(out_dir, "features.pkl")

cap = cv2.VideoCapture(vrow["video_path"])


def read_frame(t):
    cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000)
    ok, frame = cap.read()
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if ok else None


def shares(mask, gh, gw):
    """Share of each patch that is covered by the mask, as a gh x gw grid."""
    return cv2.resize(mask.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)


def distance(near_mask):
    """Distance in patches (divided by 10) from each patch to the nearest patch in near_mask."""
    if not near_mask.any():
        return np.ones(near_mask.shape, np.float32)
    return (distance_transform_edt(~near_mask) / 10.0).astype(np.float32)


def build_features():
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
    print({g: [names[i] for i in ids] for g, ids in groups.items()})
    ground_ids = groups["road"] + groups["sidewalk"] + groups["curb"] + groups["other_ground"]
    not_footpath_ids = groups["blocker"] + groups["building"] + groups["vegetation"] + groups["sky"]
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    data = []
    for t in times:
        rgb = read_frame(t)
        if rgb is None:
            continue
        h, w = rgb.shape[:2]
        s = LONG_SIDE / max(h, w)
        gh, gw = max(1, round(h * s / PATCH)), max(1, round(w * s / PATCH))

        # Mapillary street labels for every pixel
        inputs = m2f_processor(images=rgb, return_tensors="pt")
        with torch.no_grad():
            out = m2f(**inputs)
        lab = m2f_processor.post_process_semantic_segmentation(out, target_sizes=[(h, w)])[0].numpy()

        # DINOv2 features for every patch
        small = cv2.resize(rgb, (gw * PATCH, gh * PATCH), interpolation=cv2.INTER_AREA)
        tensor = (torch.from_numpy(small).permute(2, 0, 1).float() / 255 - mean) / std
        with torch.no_grad():
            hidden = dino(pixel_values=tensor[None]).last_hidden_state[0]
        dino_feat = hidden[-gh * gw:].numpy()

        # Mapillary class shares, distances and position for every patch
        grids = {g: shares(np.isin(lab, ids), gh, gw) for g, ids in groups.items()}
        ground = shares(np.isin(lab, ground_ids), gh, gw)
        yy, xx = np.meshgrid(np.linspace(0, 1, gh), np.linspace(0, 1, gw), indexing="ij")
        extra = np.stack(list(grids.values()) + [distance(grids["building"] > 0.5), distance(ground >= GROUND_SHARE), yy, xx], axis=-1)
        feats = np.concatenate([dino_feat, extra.reshape(gh * gw, -1)], axis=1).astype(np.float32)

        # your shapes, cleaned with the Mapillary labels
        poly = np.zeros((h, w), np.uint8)
        for p in labels[t]["polys"]:
            cv2.fillPoly(poly, [np.array(p, np.int32)], 1)
        clean = poly.astype(bool) & ~np.isin(lab, not_footpath_ids)
        pos_share = shares(clean, gh, gw).reshape(-1)
        poly_share = shares(poly.astype(bool), gh, gw).reshape(-1)
        pos = pos_share >= 0.5
        neg = poly_share < 0.05
        cand = (ground.reshape(-1) >= GROUND_SHARE) | pos
        keep = cand & (pos | neg)
        data.append({"t": t, "feats": feats, "y": pos.astype(np.float32), "keep": keep, "cand": cand,
                     "base": (grids["sidewalk"].reshape(-1) > 0.5), "gh": gh, "gw": gw})
        print(t, "patches", gh * gw, "ground", int(cand.sum()), "footpath", int((pos & keep).sum()))
    return data


if os.path.exists(cache):
    data = pickle.load(open(cache, "rb"))
    print("features loaded from", cache)
else:
    data = build_features()
    pickle.dump(data, open(cache, "wb"))


def stack(frames):
    X = np.concatenate([d["feats"][d["keep"]] for d in frames])
    y = np.concatenate([d["y"][d["keep"]] for d in frames])
    return X, y


def fit(X, y):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    w = torch.zeros(Xt.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    pos_w = torch.sqrt((1 - yt.mean()) / yt.mean().clamp(min=1e-3))
    opt = torch.optim.Adam([w, b], lr=0.02, weight_decay=1e-2)
    for _ in range(400):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Xt @ w + b, yt, pos_weight=pos_w)
        loss.backward()
        opt.step()
    return {"w": w.detach(), "b": b.detach(), "mu": mu, "sd": sd}


def logits(model, feats):
    Xt = torch.tensor((feats - model["mu"]) / model["sd"], dtype=torch.float32)
    return (Xt @ model["w"] + model["b"]).numpy()


def scores(pred, truth):
    tp, fp, fn = int((pred & truth).sum()), int((pred & ~truth).sum()), int((~pred & truth).sum())
    return {"precision": round(tp / max(tp + fp, 1), 2), "recall": round(tp / max(tp + fn, 1), 2),
            "iou": round(tp / max(tp + fp + fn, 1), 2)}


train = [d for i, d in enumerate(data) if i % TEST_EVERY != 0]
test = [d for i, d in enumerate(data) if i % TEST_EVERY == 0]
Xtr, ytr = stack(train)
print("train frames", len(train), "patches", len(ytr), "footpath patches", int(ytr.sum()))
model = fit(Xtr, ytr)

truth, learned, baseline = [], [], []
for d in test:
    k = d["keep"]
    truth.append(d["y"][k] > 0.5)
    learned.append(logits(model, d["feats"][k]) > 0)
    baseline.append(d["base"][k])
truth, learned, baseline = np.concatenate(truth), np.concatenate(learned), np.concatenate(baseline)
print("test frames", len(test), "ground patches", len(truth), "footpath patches", int(truth.sum()))
print("learned from your shapes:", scores(learned, truth))
print("Mapillary sidewalk alone:", scores(baseline, truth))

# pictures of the test frames: pink is what the program calls footpath, yellow outline is your shape
for d in test:
    rgb = read_frame(d["t"])
    h, w = rgb.shape[:2]
    pred = d["cand"] & (logits(model, d["feats"]) > 0)
    big = cv2.resize(pred.reshape(d["gh"], d["gw"]).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    over = rgb.copy()
    over[big] = (255, 0, 255)
    shown = cv2.addWeighted(rgb, 0.55, over, 0.45, 0)
    for p in labels[d["t"]]["polys"]:
        cv2.polylines(shown, [np.array(p, np.int32)], True, (255, 255, 0), max(2, w // 300))
    pair = cv2.resize(np.hstack([rgb, shown]), None, fx=0.5, fy=0.5)
    cv2.imwrite(os.path.join(out_dir, "test_t%05.1f.jpg" % float(d["t"])), cv2.cvtColor(pair, cv2.COLOR_RGB2BGR))

# the final model learns from all labelled frames
Xall, yall = stack(data)
final = fit(Xall, yall)
torch.save({k: (v if isinstance(v, torch.Tensor) else torch.tensor(v)) for k, v in final.items()}, os.path.join(out_dir, "footpath_model.pt"))
print("final model saved from", len(data), "frames; test pictures in", out_dir)