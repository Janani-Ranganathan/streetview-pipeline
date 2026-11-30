"""Air layer, step 2: hourly PM2.5 and NO2 from nearby stations for one day.
Run from the repo root:  python code/4_hazards/air/2_station_day.py 2026-11-22
Needs the OPENAQ_API_KEY environment variable.
"""
import datetime as dt
import json
import os
import sys
import time
import urllib.error
import urllib.request

import pandas as pd

AIR_FOLDER = r"D:\THESIS\10. Web tool\5. Data\4. air data"
STATIONS = {5655: "Velachery CPCB", 12046: "Perungudi TNPCB", 11581: "Arumbakkam TNPCB"}
IST = dt.timedelta(hours=5, minutes=30)

key = os.environ.get("OPENAQ_API_KEY")
if not key:
    raise SystemExit("Set OPENAQ_API_KEY first")

day = sys.argv[1]  # local date in India, like 2026-11-22
start = dt.datetime.fromisoformat(day) - IST  # local midnight, written in UTC
end = start + dt.timedelta(days=1)
fmt = lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ")


def get(path):
    req = urllib.request.Request("https://api.openaq.org" + path, headers={"X-API-Key": key})
    try:
        with urllib.request.urlopen(req) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"OpenAQ said {e.code} for {path}")


rows = []
for loc_id, label in STATIONS.items():
    loc = get(f"/v3/locations/{loc_id}")["results"][0]
    for s in loc["sensors"]:
        name = s["parameter"]["name"]
        if name not in ("pm25", "no2"):
            continue
        q = f"/v3/sensors/{s['id']}/hours?datetime_from={fmt(start)}&datetime_to={fmt(end)}&limit=100"
        for item in get(q).get("results", []):
            rows.append({"station": label, "parameter": name,
                         "units": item["parameter"]["units"],
                         "hour_local": item["period"]["datetimeFrom"]["local"][11:16],
                         "value": item["value"]})
        time.sleep(1)  # stay under the free rate limit

if not rows:
    raise SystemExit("No hourly values came back for that day")

df = pd.DataFrame(rows)
os.makedirs(AIR_FOLDER, exist_ok=True)
out = os.path.join(AIR_FOLDER, f"station_day_{day}.csv")
df.to_csv(out, index=False)
print(df.groupby(["parameter", "station"]).units.first().to_string(), "\n")
print(df.pivot_table(index="hour_local", columns=["parameter", "station"], values="value").round(1).to_string())
print("\nsaved to", out)
