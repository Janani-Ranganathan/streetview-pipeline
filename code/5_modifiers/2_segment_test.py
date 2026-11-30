"""Modifier layers, step 2: test a segmentation model on a few frames before running a whole video.
Run from the repo root with the MAIN environment (it has torch and transformers):
  .\.venv\Scripts\python.exe code/5_modifiers/2_segment_test.py video5
Saves each frame next to its labelled copy in outputs/.../segment_test and prints
the share of road, sidewalk, vegetation and car pixels in every frame.
"""
import csv
import os
import sys

import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

MODEL = "nvidia/segformer-b0-finetuned-cityscapes-1024-1024"
TIMES_S = [10, 30, 50, 70, 100, 125]   # seconds into the video
# Cityscapes class numbers: 0 road, 1 sidewalk, 8 vegetation, 13 car. Colours are RGB.
COLOURS = {0: (128, 64, 128), 1: (244, 35, 232), 8: (107, 142, 35), 13: (0, 0, 142)}
NAMES = {0: "road", 1: "sidewalk", 8: "vegetation", 13: "car"}

label = sys.argv[1]
vrow = next(r for r in csv.DictReader(open("data/videos.csv", encoding="utf-8-sig")) if r["label"] == label)
sub = os.path.join(vrow["city"], vrow["day_type"], vrow["time_band"], label)
out_dir = os.path.join("outputs", sub, "segment_test")
os.makedirs(out_dir, exist_ok=True)

processor = AutoImageProcessor.from_pretrained(MODEL)
model = SegformerForSemanticSegmentation.from_pretrained(MODEL).eval()

cap = cv2.VideoCapture(vrow["video_path"])
for t in TIMES_S:
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()
    if not ok:
        print(t, "no frame")
        continue
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    inputs = processor(images=rgb, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
    up = torch.nn.functional.interpolate(logits, size=rgb.shape[:2], mode="bilinear", align_corners=False)
    lab = up.argmax(dim=1)[0].numpy()
    over = rgb.copy()
    for k, colour in COLOURS.items():
        over[lab == k] = colour
    pair = np.hstack([rgb, cv2.addWeighted(rgb, 0.5, over, 0.5, 0)])
    pair = cv2.resize(pair, None, fx=0.5, fy=0.5)
    cv2.imwrite(os.path.join(out_dir, "t%03d.jpg" % t), cv2.cvtColor(pair, cv2.COLOR_RGB2BGR))
    print(t, {NAMES[k]: round(float((lab == k).mean()), 3) for k in NAMES})