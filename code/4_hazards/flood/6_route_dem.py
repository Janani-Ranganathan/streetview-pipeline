"""Flood layer, step 6: HAND and dips along the route of one video.
Run from the repo root:  python code/4_hazards/flood/6_route_dem.py video5
Writes outputs/.../route_dem.csv.
"""
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio

sys.path.insert(0, "code")
import paths

HEAT_FOLDER = r"D:\THESIS\10. Web tool\5. Data\1. heat data"
DEM_FOLDER = r"D:\THESIS\10. Web tool\5. Data\3. dem"
STEP_M = 10  # one sample point every 10 m along each segment

label = sys.argv[1]
route = pd.read_csv(paths.where(label, "data") / "route_segments.csv")
seg = gpd.read_file(HEAT_FOLDER + r"\streets_nanganallur.gpkg", layer="segments")
seg = seg[seg.segment_id.isin(route.segment_id)]


def sample(raster_path, xs, ys):
    with rasterio.open(raster_path) as src:
        vals = np.array([v[0] for v in src.sample(zip(xs, ys))], dtype="float64")
    vals[vals == -9999] = np.nan
    return vals


rows = []
for _, r in seg.to_crs("EPSG:32644").iterrows():
    n = max(int(r.geometry.length // STEP_M), 1) + 1
    line = gpd.GeoSeries(
        [r.geometry.interpolate(i / (n - 1), normalized=True) for i in range(n)],
        crs="EPSG:32644").to_crs("EPSG:4326")
    hand = sample(DEM_FOLDER + r"\hand.tif", line.x.values, line.y.values)
    dip = sample(DEM_FOLDER + r"\dip_depth.tif", line.x.values, line.y.values)
    rows.append({"segment_id": r.segment_id, "hand_median_m": np.nanmedian(hand),
                 "hand_min_m": np.nanmin(hand), "dip_max_m": np.nanmax(dip)})

dem = pd.DataFrame(rows)
flood = pd.read_csv(paths.where(label, "outputs") / "route_flood.csv")[["segment_id", "flood_class"]]
table = route.merge(dem, on="segment_id").merge(flood, on="segment_id").sort_values("order")
out = paths.where(label, "outputs") / "route_dem.csv"
table.to_csv(out, index=False)
print(table[["order", "segment_id", "flood_class", "hand_median_m",
             "hand_min_m", "dip_max_m"]].round(1).to_string(index=False))
print("saved to", out)