"""Air layer, step 5: track motor vehicles in one video (cars, motorcycles, buses, trucks).
Run from the repo root:  python code/4_hazards/air/5_track_vehicles.py video5
Writes vehicles.csv next to detections.csv. The people table stays untouched.
"""
import sys

import cv2
import pandas as pd
from ultralytics import YOLO

sys.path.insert(0, "code")
from paths import where, video_file

# 1. Inputs: the same short label as the people run
label = sys.argv[1]
video = video_file(label)
D = where(label, "data")

# 2. Pictures per second of the video
cap = cv2.VideoCapture(video)
fps = cap.get(cv2.CAP_PROP_FPS)
cap.release()

# 3. Same model, same tracker and same bar (0.3) as the people run
NAMES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
model = YOLO("yolo11s.pt")
results = model.track(
    source=video,
    classes=list(NAMES),
    conf=0.3,
    persist=True,
    tracker="botsort.yaml",
    stream=True,
    verbose=False,
    save=False,
)

# 4. Go through the video picture by picture and save every box
rows = []
for i, r in enumerate(results):
    n = len(r.boxes)
    if n == 0:
        continue
    ids = r.boxes.id.tolist() if r.boxes.id is not None else [-1] * n
    for box, c, conf, vid in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(),
                                 r.boxes.conf.tolist(), ids):
        rows.append({
            "frame": i,
            "seconds": round(i / fps, 3),
            "track_id": int(vid),
            "class": int(c),
            "vehicle": NAMES[int(c)],
            "conf": round(conf, 3),
            "x1": round(box[0]), "y1": round(box[1]),
            "x2": round(box[2]), "y2": round(box[3]),
        })

# 5. Save the table and show how many different vehicles were followed
table = pd.DataFrame(rows)
table.to_csv(D / "vehicles.csv", index=False)
print(len(table), "boxes saved")
print(table[table.track_id != -1].groupby("vehicle").track_id.nunique().to_string(),
      "\n(different tracked vehicles per type)")
