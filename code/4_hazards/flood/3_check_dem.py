"""Flood layer, step 3: check the DEM tiles.
Run from the repo root:  python code/4_hazards/flood/3_check_dem.py
"""
import rasterio

FOLDER = r"D:\THESIS\10. Web tool\5. Data\3. dem"
TILES = ["copdem30_N12_E080.tif", "copdem30_N13_E080.tif"]
LON, LAT = 80.19, 12.98  # near Nanganallur

for name in TILES:
    with rasterio.open(FOLDER + "\\" + name) as src:
        a = src.read(1, masked=True)
        b = src.bounds
        print("=====", name)
        print("size:", src.width, "x", src.height, "| crs:", src.crs, "| pixel:", src.res)
        print("bounds:", [round(v, 3) for v in b])
        print("elevation min / max (m):", round(float(a.min()), 1), round(float(a.max()), 1))
        if b.left <= LON <= b.right and b.bottom <= LAT <= b.top:
            z = list(src.sample([(LON, LAT)]))[0][0]
            print("elevation near Nanganallur (m):", round(float(z), 1))