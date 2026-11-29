"""Flood layer, step 4: join the two DEM tiles and cut out the Chennai area.
Run from the repo root:  python code/4_hazards/flood/4_prepare_dem.py
"""
import rasterio
from rasterio.merge import merge

FOLDER = r"D:\THESIS\10. Web tool\5. Data\3. dem"
TILES = ["copdem30_N12_E080.tif", "copdem30_N13_E080.tif"]
BOUNDS = (80.08, 12.85, 80.32, 13.12)  # west, south, east, north

files = [rasterio.open(FOLDER + "\\" + t) for t in TILES]
data, transform = merge(files, bounds=BOUNDS)
profile = files[0].profile
for key in ("blockxsize", "blockysize"):
    profile.pop(key, None)
profile.update(tiled=False, compress="deflate", transform=transform,
               height=data.shape[1], width=data.shape[2])
for f in files:
    f.close()

out = FOLDER + r"\dem_chennai.tif"
with rasterio.open(out, "w", **profile) as dst:
    dst.write(data)
print("saved", out, "| size:", data.shape[2], "x", data.shape[1])
print("elevation min / max (m):", float(data.min()), float(data.max()))