"""Modifier layers, step 4: click the footpaths on video frames, to show the program what an Indian footpath looks like.
Run from the repo root with the main environment's python:
  python code/5_modifiers/4_label_footpaths.py video5
A window shows one frame at a time.
  left click         add a corner of a footpath shape
  Enter or right click   close the shape (needs 3 corners)
  u                  undo the last corner, or the last shape
  n                  save and go to the next frame
  b                  save and go back one frame
  q                  save and quit (run it again to continue)
A frame with no footpath is a useful answer too: press n without clicking.
Saves data/.../footpath_labels.json
"""
import csv
import json
import os
import sys

import cv2
import numpy as np

STEP_S = 4       # seconds between the frames you are shown
SHOW_H = 900     # window height in pixels

label = sys.argv[1]
vrow = next(r for r in csv.DictReader(open("data/videos.csv", encoding="utf-8-sig")) if r["label"] == label)
sub = os.path.join(vrow["city"], vrow["day_type"], vrow["time_band"], label)
out_file = os.path.join("data", sub, "footpath_labels.json")

cap = cv2.VideoCapture(vrow["video_path"])
duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
times = [round(float(t), 1) for t in np.arange(2, duration - 1, STEP_S)]
labels = json.load(open(out_file)) if os.path.exists(out_file) else {}

state = {"pts": [], "polys": [], "scale": 1.0}


def save():
    with open(out_file, "w") as f:
        json.dump(labels, f)


def close_shape():
    if len(state["pts"]) >= 3:
        state["polys"].append(state["pts"])
    state["pts"] = []


def on_mouse(event, x, y, flags, param):
    s = state["scale"]
    if event == cv2.EVENT_LBUTTONDOWN:
        state["pts"].append([int(x / s), int(y / s)])
    elif event == cv2.EVENT_RBUTTONDOWN:
        close_shape()


cv2.namedWindow("footpaths")
cv2.setMouseCallback("footpaths", on_mouse)

i = next((k for k, t in enumerate(times) if str(t) not in labels), len(times))
while 0 <= i < len(times):
    t = times[i]
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()
    if not ok:
        i += 1
        continue
    state["scale"] = SHOW_H / frame.shape[0]
    state["polys"] = list(labels.get(str(t), {}).get("polys", []))
    state["pts"] = []
    action = None
    while action is None:
        s = state["scale"]
        show = cv2.resize(frame, None, fx=s, fy=s)
        over = show.copy()
        for p in state["polys"]:
            cv2.fillPoly(over, [(np.array(p) * s).astype(np.int32)], (255, 0, 255))
        show = cv2.addWeighted(show, 0.6, over, 0.4, 0)
        for x, y in state["pts"]:
            cv2.circle(show, (int(x * s), int(y * s)), 4, (0, 255, 255), -1)
        if len(state["pts"]) > 1:
            cv2.polylines(show, [(np.array(state["pts"]) * s).astype(np.int32)], False, (0, 255, 255), 2)
        text = "%d of %d  t=%.1fs  shapes=%d   n next  b back  u undo  Enter close  q quit" % (i + 1, len(times), t, len(state["polys"]))
        cv2.putText(show, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(show, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.imshow("footpaths", show)
        key = cv2.waitKey(30) & 0xFF
        if key == 13:
            close_shape()
        elif key == ord("u"):
            if state["pts"]:
                state["pts"].pop()
            elif state["polys"]:
                state["polys"].pop()
        elif key in (ord("n"), ord("b"), ord("q")):
            close_shape()
            action = chr(key)
    if action != "q" or state["polys"]:
        labels[str(t)] = {"polys": state["polys"]}
    save()
    i = i + 1 if action == "n" else (max(i - 1, 0) if action == "b" else -1)

cv2.destroyAllWindows()
print("saved", len(labels), "frames to", out_file)