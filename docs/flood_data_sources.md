# Flood data sources

## Used for the video5 pilot
- Source: Greater Chennai Corporation, via OpenCity, dataset "Chennai Flooding Data" (public domain, KML).
- `flood_hazard_zones.kml`: 7,453 polygons with a class in CATEGORY (Very Low, Low, Moderate, High, Very High). This is the main flood measure.
- `flood_depth_points.kml`: 192 points with depth in inches. Used as a check only.
- `flood_points_2015.kml`: 753 points of water stagnation in 2015. Used as a check only.
- Files are kept outside Git: `D:\THESIS\10. Web tool\5. Data\2. flood data\`

## How a route segment is scored
Script: `code/4_hazards/flood/2_route_flood.py`
- The zones overlap, so each segment gets the highest class of any zone that touches it.
- `flood_rank`: 0 = none, 1 = Very Low, 2 = Low, 3 = Moderate, 4 = High, 5 = Very High.
- "none" means the segment touches no zone. The map has no zone there. Streets with "none" can still flood in heavy rain.
- Depth points and 2015 points are counted within 100 m of each segment.

## video5 result
- 13 segments: 3 none, 1 Very Low, 5 Low, 4 Moderate.
- No depth point lies within 100 m of any segment, and 2 segments have a 2015 point nearby. The check layers are too sparse for a segment-level check.

## Known limits
- The year and method of the GCC zones are not stated in the files. To find out.
- The zones exist for Chennai only.

## Next
- A repeatable method for other cities: HAND from a DEM plus a dip column, checked against these zones in Chennai.