import sys
import geopandas as gpd
import pandas as pd
from shapely.geometry import LineString, Point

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
        print(route.segment_id.iloc[i], "jump from previous end:",
              round(dist(c[0], coords[-1]), 1), "m")
    coords.extend(c)
path = LineString(coords)
print("route length:", round(path.length, 1), "m")

people = pd.read_csv(out / "encounters.csv")


def kind(r):
    if not r.countable:
        return "not countable"
    return r.gender_guess if isinstance(r.gender_guess, str) else "uncertain"


people["kind"] = people.apply(kind, axis=1)
geom = [path.interpolate(min(d, path.length)) for d in people.dist_m]
pts = gpd.GeoDataFrame(people, geometry=geom, crs=segs.crs)
pts.to_file(out / "encounter_points.gpkg", layer="people", driver="GPKG")
print(len(pts), "people written")
print(pts.kind.value_counts())