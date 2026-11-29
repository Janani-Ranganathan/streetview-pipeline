"""Flood layer, step 5: HAND and dip depth from the Chennai DEM.
Run from the repo root:  python code/4_hazards/flood/5_hand_and_dips.py
Writes hand.tif and dip_depth.tif next to the DEM.
"""
import numpy as np
# pysheds 0.5 uses an old numpy name that numpy 2.5 removed
if not hasattr(np, "in1d"):
    np.in1d = np.isin
import rasterio
from pysheds.grid import Grid

FOLDER = r"D:\THESIS\10. Web tool\5. Data\3. dem"
DEM = FOLDER + r"\dem_chennai.tif"
STREAM_CELLS = 1000  # a cell counts as a stream when this many cells drain into it

grid = Grid.from_raster(DEM)
dem = grid.read_raster(DEM)
dem[dem < 0] = 0  # no pits below sea level
dem = dem + 10  # lift everything, so no cell is exactly 0 m (pysheds reads 0 as empty)

# 1. Fill the holes in the DEM. The depth of each hole is the dip depth.
pit_filled = grid.fill_pits(dem)
flooded = grid.fill_depressions(pit_filled)
dips = flooded - dem

# 2. Flow direction, then how many cells drain into each cell
inflated = grid.resolve_flats(flooded)
fdir = grid.flowdir(inflated)
acc = grid.accumulation(fdir)
streams = acc > STREAM_CELLS

# 3. HAND: height of each cell above the nearest stream cell it drains to
hand = grid.compute_hand(fdir, dem, streams)


def save(arr, name):
    a = np.array(arr, dtype="float32")
    a[~np.isfinite(a)] = -9999
    with rasterio.open(DEM) as src:
        profile = src.profile
    profile.update(dtype="float32", nodata=-9999, count=1)
    with rasterio.open(FOLDER + "\\" + name, "w", **profile) as dst:
        dst.write(a, 1)


save(hand, "hand.tif")
save(dips, "dip_depth.tif")
save(streams, "streams.tif")

h = np.array(hand, dtype="float32")
h = h[np.isfinite(h)]
d = np.array(dips, dtype="float32")
print("cells at 0 m (treated as empty):", int((np.array(dem) == 0).sum()))
print("cells changed by pit fill:", int((np.array(pit_filled) != np.array(dem)).sum()))
print("cells changed by depression fill:", int((np.array(flooded) != np.array(pit_filled)).sum()))
print("stream cells:", int(np.array(streams).sum()))
print("HAND (m): mean", round(float(h.mean()), 1), "| max", round(float(h.max()), 1))
print("cells in a dip:", int((d > 0).sum()), "| deepest dip (m):", round(float(d.max()), 1))
print("saved hand.tif and dip_depth.tif in", FOLDER)
for t in (0.1, 0.5, 1, 2, 5):
    print(f"cells in a dip deeper than {t} m:", int((d > t).sum()))