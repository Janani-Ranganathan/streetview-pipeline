"""Heat layer, step 11: hourly shadow maps for the midday hours.
Reuses the surface files and cache of step 5, so it skips the slow preparation.
Run from the repo root:
  python code/4_hazards/heat/11_solweig_shadow.py video5 test   (one hour, with timing)
  python code/4_hazards/heat/11_solweig_shadow.py video5        (all midday hours)
"""
import sys
import time
from datetime import datetime

import pandas as pd
import solweig

sys.path.insert(0, "code")
import paths

LAT, LON, UTC_OFFSET = 12.98, 80.19, 5.5
MIDDAY_STAMPS = [11, 12, 13, 14, 15]   # each stamp is the END of an hour: 10 am to 3 pm

label = sys.argv[1]
test = len(sys.argv) > 2 and sys.argv[2] == "test"
hours = [12] if test else MIDDAY_STAMPS

heat_run = paths.where(label, "outputs") / "heat_run"      # from step 5
out = paths.where(label, "outputs") / "shadow_run"          # new folder, heat maps stay untouched
out.mkdir(exist_ok=True)

surface = solweig.SurfaceData.prepare(
    dsm=str(heat_run / "dsm.tif"),
    cdsm=str(heat_run / "cdsm.tif"),
    working_dir=str(heat_run / "cache"),
)

table = pd.read_csv(paths.where(label, "outputs") / "weather.csv")
weather_list = []
for _, r in table.iterrows():
    t = datetime.fromisoformat(r["time"])
    if t.hour in hours:
        weather_list.append(solweig.Weather(
            datetime=t,
            ta=float(r["temperature_2m"]),
            rh=float(r["relative_humidity_2m"]),
            global_rad=float(r["shortwave_radiation"]),
            ws=float(r["wind_speed_10m"]),
        ))
print(f"{len(weather_list)} weather hours: {hours}")

location = solweig.Location(latitude=LAT, longitude=LON, utc_offset=UTC_OFFSET)

start = time.time()
solweig.calculate(
    surface=surface,
    weather=weather_list,
    location=location,
    output_dir=str(out / "output"),
    outputs=["shadow"],
    conifer=True,
)
minutes = (time.time() - start) / 60
print(f"done in {minutes:.1f} min for {len(weather_list)} hour(s). Files in {out / 'output'}")