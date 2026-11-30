import sys, csv, os
import pandas as pd

label = sys.argv[1]
vrow = next(r for r in csv.DictReader(open("data/videos.csv", encoding="utf-8-sig")) if r["label"] == label)
sub = os.path.join(vrow["city"], vrow["day_type"], vrow["time_band"], label)
enc = pd.read_csv(os.path.join("outputs", sub, "vehicle_encounters.csv"))

ids = [477, 747, 1112, 327, 700, 457, 979, 1117, 865, 347, 1191, 578, 887]
def mmss(s):
    return "%d:%02d" % (int(s) // 60, int(s) % 60)

d = enc[enc["track_id"].isin(ids)][["track_id", "vehicle", "first_s", "last_s", "segment_id"]].copy()
d["from"] = d["first_s"].apply(mmss)
d["to"] = d["last_s"].apply(mmss)
print(d.sort_values("first_s")[["track_id", "vehicle", "from", "to", "segment_id"]].to_string(index=False))
