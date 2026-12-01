"""Save a few video frames so the tree shade cutoff can be judged by eye."""
import sys
import cv2

video_path = sys.argv[1]
out_dir = "outputs/chennai/weekend/midday/video5/shade_check"
# (second, green_view) picked from low to high green view
picks = [(91, 0.110), (101, 0.131), (131, 0.170), (92, 0.202),
         (127, 0.262), (99, 0.327), (32, 0.427)]

import os
os.makedirs(out_dir, exist_ok=True)
cap = cv2.VideoCapture(video_path)
for t, gv in picks:
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()
    if ok:
        name = f"{out_dir}/t{t:03d}_gv{gv:.3f}.jpg"
        cv2.imwrite(name, frame)
        print("saved", name)
    else:
        print("could not read second", t)
cap.release()