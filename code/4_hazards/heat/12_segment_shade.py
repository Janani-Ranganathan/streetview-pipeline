"""Heat layer, step 12: shade per street segment (midday, 10 am to 3 pm).
Run from the repo root:  python code/4_hazards/heat/12_segment_shade.py video5
Same street pixels and 5 m buffer as step 7, so shade and UTCI are comparable.
"""
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.transform import Affine

sys.path.insert(0, "code")
import paths

FOLDER = r"D:\THESIS\10. Web tool\5. Data\1. heat data"
BUFFER_M = 5

label = sys.argv[1]
run = paths.where(label, "outputs") / "shadow_run" / "output"


def read(path):
    with rasterio.open(path) as src:
        a = src.read(1).astype("float64")
        a[a <= -9000] = np.nan
        return a, src.transform, src.crs


shade, transform, crs = read(run / "summary" / "shade_hours.tif")
sun, _, _ = read(run / "summary" / "sun_hours.tif")
noon, _, _ = read(run / "shadow" / "shadow_20261122_1200.tif")

# check of the meaning of the maps: shade + sun should be about 5 hours
for name, a in [("shade_hours", shade), ("sun_hours", sun), ("shadow at 12:00", noon)]:
    print(f"{name:16s} min {np.nanmin(a):.2f} max {np.nanmax(a):.2f} mean {np.nanmean(a):.3f}")
print(f"mean shade + mean sun = {np.nanmean(shade) + np.nanmean(sun):.2f} hours (expect about 5)")

layers = {"shade_hours": shade, "sun_hours": sun}
rows_n, cols_n = shade.shape

with rasterio.open(FOLDER + r"\nanganallur_buildings_2023.tif") as src:
    street = src.read(3) < 0.5
assert street.shape == shade.shape, "building map and shade map have different sizes"

segs = gpd.read_file(FOLDER + r"\streets_nanganallur.gpkg", layer="segments")
assert segs.crs == crs, "segments and maps are in different map systems"
inverse = ~transform
out = []
for seg in segs.itertuples():
    zone = seg.geometry.buffer(BUFFER_M, cap_style="flat")
    minx, miny, maxx, maxy = zone.bounds
    c0, r0 = inverse * (minx, maxy)
    c1, r1 = inverse * (maxx, miny)
    r0, r1 = max(int(np.floor(r0)), 0), min(int(np.ceil(r1)), rows_n)
    c0, c1 = max(int(np.floor(c0)), 0), min(int(np.ceil(c1)), cols_n)
    row = {"segment_id": seg.segment_id}
    if r1 <= r0 or c1 <= c0:
        out.append(row)
        continue
    window_transform = transform * Affine.translation(c0, r0)
    mask = rasterize([(zone, 1)], out_shape=(r1 - r0, c1 - c0),
                     transform=window_transform, fill=0).astype(bool)
    mask &= street[r0:r1, c0:c1]
    row["street_pixels"] = int(mask.sum())
    for key, layer in layers.items():
        values = layer[r0:r1, c0:c1][mask]
        values = values[np.isfinite(values)]
        row[key] = round(float(values.mean()), 2) if len(values) else np.nan
    out.append(row)

table = pd.DataFrame(out)
total = table["shade_hours"] + table["sun_hours"]
table["shade_share"] = (table["shade_hours"] / total).where(total > 0).round(3)
table.to_csv(paths.where(label, "outputs") / "shade_by_segment.csv", index=False)

route = pd.read_csv(paths.where(label, "data") / "route_segments.csv")
seg_len = segs[["segment_id", "length_m"]]
route = route.merge(seg_len, on="segment_id", how="left").merge(table, on="segment_id", how="left")
route = route.sort_values("order")
route.to_csv(paths.where(label, "outputs") / "route_shade.csv", index=False)
print(route[["order", "segment_id", "length_m", "street_pixels", "shade_hours",
             "sun_hours", "shade_share"]].round(2).to_string(index=False))