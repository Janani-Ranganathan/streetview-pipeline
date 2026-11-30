import sys, csv, os
import cv2
import numpy as np

label = sys.argv[1]
rows = csv.DictReader(open("data/videos.csv", encoding="utf-8-sig"))
vrow = next(r for r in rows if r["label"] == label)
sub = os.path.join(vrow["city"], vrow["day_type"], vrow["time_band"], label)
out_dir = os.path.join("outputs", sub)
data_dir = os.path.join("data", sub)

motion = list(csv.DictReader(open(os.path.join(out_dir, "vehicle_motion.csv"))))
motion.sort(key=lambda r: float(r["ratio_raw"]))

boxes = {}
for r in csv.DictReader(open(os.path.join(data_dir, "vehicles.csv"))):
    boxes.setdefault(r["track_id"], []).append(
        (float(r["seconds"]), float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])))

cap = cv2.VideoCapture(vrow["video_path"])
if not cap.isOpened():
    sys.exit("cannot open video: " + vrow["video_path"])

TW, TH, TXT = 180, 260, 34
COLS, ROWS = 6, 3
PER = COLS * ROWS

tiles = []
for r in motion:
    tid = r["track_id"]
    mid = float(r["mid_s"])
    b = min(boxes[tid], key=lambda t: abs(t[0] - mid))
    cap.set(cv2.CAP_PROP_POS_MSEC, b[0] * 1000)
    ok, frame = cap.read()
    tile = np.full((TH, TW, 3), 255, np.uint8)
    if ok:
        H, W = frame.shape[:2]
        x1, y1, x2, y2 = b[1:]
        pw, ph = (x2 - x1) * 0.25, (y2 - y1) * 0.25
        cx1, cy1 = int(max(0, x1 - pw)), int(max(0, y1 - ph))
        cx2, cy2 = int(min(W, x2 + pw)), int(min(H, y2 + ph))
        crop = frame[cy1:cy2, cx1:cx2]
        s = min(TW / crop.shape[1], (TH - TXT) / crop.shape[0])
        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))))
        tile[TXT:TXT + crop.shape[0], 0:crop.shape[1]] = crop
    text = "#%s  %.2f  %s" % (tid, float(r["ratio_raw"]), r["vehicle"][:4])
    cv2.putText(tile, text, (4, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.rectangle(tile, (0, 0), (TW - 1, TH - 1), (150, 150, 150), 1)
    tiles.append(tile)

rev = os.path.join(out_dir, "review")
os.makedirs(rev, exist_ok=True)
n = 0
for i in range(0, len(tiles), PER):
    chunk = tiles[i:i + PER]
    while len(chunk) < PER:
        chunk.append(np.full((TH, TW, 3), 255, np.uint8))
    sheet = np.vstack([np.hstack(chunk[k:k + COLS]) for k in range(0, PER, COLS)])
    n += 1
    cv2.imwrite(os.path.join(rev, "sheet_%02d.jpg" % n), sheet)
print("made", n, "sheets in", rev)
