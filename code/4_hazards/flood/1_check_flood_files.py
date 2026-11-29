"""Flood layer, step 1: check the three flood files.
Run from the repo root:  python code/4_hazards/flood/1_check_flood_files.py
"""
import geopandas as gpd
import pyogrio

FOLDER = r"D:\THESIS\10. Web tool\5. Data\2. flood data"
FILES = ["flood_hazard_zones.kml", "flood_depth_points.kml", "flood_points_2015.kml"]

for name in FILES:
    path = FOLDER + "\\" + name
    print("=====", name)
    print("layers:", pyogrio.list_layers(path).tolist())
    gdf = gpd.read_file(path)
    print("rows:", len(gdf), "| crs:", gdf.crs, "| geometry:", gdf.geom_type.unique())
    print("columns:", list(gdf.columns))
    print("bounds:", gdf.total_bounds.round(4))
    if "CATEGORY" in gdf.columns:
        print(gdf["CATEGORY"].value_counts(dropna=False))
    if "DEPTH" in gdf.columns:
        print(gdf["DEPTH"].describe().round(1))