import sys, csv, os
import pandas as pd

label = sys.argv[1]
vrow = next(r for r in csv.DictReader(open("data/videos.csv", encoding="utf-8-sig")) if r["label"] == label)
sub = os.path.join(vrow["city"], vrow["day_type"], vrow["time_band"], label)
out_dir = os.path.join("outputs", sub)

enc = pd.read_csv(os.path.join(out_dir, "vehicle_encounters.csv"))
rc = pd.read_csv(os.path.join(out_dir, "rider_clue.csv"))[["track_id", "rider_strict"]]
d = enc.merge(rc, on="track_id", how="left")
d = d[(d["countable"] == True) & (d["vehicle"] == "motorcycle") & (d["rider_strict"] >= 0.3)]

def mmss(s):
    return "%d:%02d" % (int(s) // 60, int(s) % 60)

d["from"] = d["first_s"].apply(mmss)
d["to"] = d["last_s"].apply(mmss)
checked = {327: "moving", 700: "moving", 747: "stopped", 1191: "parked"}
d["you_said"] = d["track_id"].map(checked).fillna("")
print(d.sort_values("first_s")[["track_id", "from", "to", "segment_id", "rider_strict", "you_said"]].to_string(index=False))
