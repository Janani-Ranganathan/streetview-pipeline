import sys
import geopandas as gpd
import pandas as pd
from shapely.geometry import LineString, Point
from shapely.ops import substring

sys.path.insert(0, "code")
import paths

SEGMENTS = r"D:\THESIS\10. Web tool\5. Data\1. heat data\streets_nanganallur.gpkg"

label = sys.argv[1]
data = paths.where(label, "data")
out = paths.where(label, "outputs")

route = pd.read_csv(data / "route_segments.csv").sort_values("order")
segs = gpd.read_file(SEGMENTS, layer="segments").set_index("segment_id")
lines = [segs.loc[s].geometry for s in route.segment_id]


def dist(a, b):
    return Point(a).distance(Point(b))


# turn every segment so that it runs in the direction of travel
coords = []
for i, g in enumerate(lines):
    c = list(g.coords)
    if i == 0:
        nxt = lines[1]
        near = min(dist(c[0], nxt.coords[0]), dist(c[0], nxt.coords[-1]))
        near_end = min(dist(c[-1], nxt.coords[0]), dist(c[-1], nxt.coords[-1]))
        if near < near_end:
            c.reverse()
    else:
        if dist(c[0], coords[-1]) > dist(c[-1], coords[-1]):
            c.reverse()
    coords.extend(c)
path = LineString(coords)

# cut each segment to the part the video covers
table = pd.read_csv(out / "street_table.csv").set_index("segment_id")
rows = []
start = 0.0
for s in route.segment_id:
    full = segs.loc[s].geometry.length
    covered = float(table.loc[s, "covered_m"])
    rows.append({"segment_id": s, "geometry": substring(path, start, start + covered)})
    start += full

lines_gdf = gpd.GeoDataFrame(rows, crs=segs.crs)
result = lines_gdf.merge(table.reset_index(), on="segment_id")
result.to_file(out / "street_table.gpkg", layer="route", driver="GPKG")
print(len(result), "segments written, CRS:", result.crs)
print(result[["segment_id", "length_m", "covered_m"]].tail(3).to_string(index=False))