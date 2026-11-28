import sys
import geopandas as gpd
import pandas as pd

sys.path.insert(0, "code")
import paths

SEGMENTS = r"D:\THESIS\10. Web tool\5. Data\1. heat data\streets_nanganallur.gpkg"

label = sys.argv[1]
out = paths.where(label, "outputs")

segs = gpd.read_file(SEGMENTS, layer="segments")[["segment_id", "geometry"]]
table = pd.read_csv(out / "street_table.csv")
route = segs.merge(table, on="segment_id")
route.to_file(out / "street_table.gpkg", layer="route", driver="GPKG")
print(len(route), "segments written, CRS:", route.crs)