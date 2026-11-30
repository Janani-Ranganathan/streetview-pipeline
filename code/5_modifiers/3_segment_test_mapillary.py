"""Modifier layers, step 3: the same 6-frame test as step 2, with a Mapillary Vistas model.
Run from the repo root with the main environment's python (it has torch):
  python code/5_modifiers/3_segment_test_mapillary.py video5
The first run downloads about 870 MB. Each frame takes a while on CPU.
Saves pictures in outputs/.../segment_test_mapillary and prints the share of each group.
"""
import csv
import os
import sys
import time

import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

MODEL = "facebook/mask2former-swin-large-mapillary-vistas-semantic"
TIMES_S = [10, 30, 50, 70, 100, 125]   # seconds into the video
# Groups are found by class name, so we do not guess class numbers.
GROUPS = {
    "footpath": ["sidewalk", "pedestrian area"],
    "curb": ["curb"],
    "road": ["road", "service lane"],
    "vegetation": ["vegetation"],
}
COLOURS = {"footpath": (244, 35, 232), "curb": (255, 165, 0), "road": (128, 64, 128), "vegetation": (107, 142, 35)}

label = sys.argv[1]
vrow = next(r for r in csv.DictReader(open("data/videos.csv", encoding="utf-8-sig")) if r["label"] == label)
sub = os.path.join(vrow["city"], vrow["day_type"], vrow["time_band"], label)
out_dir = os.path.join("outputs", sub, "segment_test_mapillary")
os.makedirs(out_dir, exist_ok=True)

processor = AutoImageProcessor.from_pretrained(MODEL)
model = Mask2FormerForUniversalSegmentation.from_pretrained(MODEL).eval()
names = {int(k): v.lower() for k, v in model.config.id2label.items()}
ids = {g: [k for k, v in names.items() if v in words] for g, words in GROUPS.items()}
print("classes used:", {g: [names[i] for i in v] for g, v in ids.items()})
if any(len(v) == 0 for v in ids.values()):
    print("a group found no class, all names are:", sorted(names.values()))

cap = cv2.VideoCapture(vrow["video_path"])
for t in TIMES_S:
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()
    if not ok:
        print(t, "no frame")
        continue
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    start = time.time()
    inputs = processor(images=rgb, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    lab = processor.post_process_semantic_segmentation(outputs, target_sizes=[rgb.shape[:2]])[0].numpy()
    over = rgb.copy()
    shares = {}
    for g, cls in ids.items():
        m = np.isin(lab, cls)
        over[m] = COLOURS[g]
        shares[g] = round(float(m.mean()), 3)
    pair = np.hstack([rgb, cv2.addWeighted(rgb, 0.5, over, 0.5, 0)])
    pair = cv2.resize(pair, None, fx=0.5, fy=0.5)
    cv2.imwrite(os.path.join(out_dir, "t%03d.jpg" % t), cv2.cvtColor(pair, cv2.COLOR_RGB2BGR))
    print(t, shares, "seconds:", round(time.time() - start))