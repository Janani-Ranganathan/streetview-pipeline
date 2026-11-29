# Flood layer

## Main method: repeatable, from a DEM (works in any city)
- DEM: Copernicus GLO-30 (30 m), tiles N12 and N13 E080, joined and cut to the Chennai window (80.08 to 80.32 E, 12.85 to 13.12 N). Kept outside Git in `D:\THESIS\10. Web tool\5. Data\3. dem\`. It is a surface model, so buildings, trees and bridges are included.
- Tool: pysheds 0.5. The script needs a 3-line numpy patch (numpy 2.5 removed `in1d`). The DEM is lifted by 10 m, because pysheds reads 0 m as empty.
- HAND: the height of a cell above the nearest stream cell it drains to. A stream cell is a cell that 1,000 cells drain into (about 0.9 km2). This is a first guess, to be tested with 500 and 2,000.
- Dip depth: the filled DEM minus the original DEM, the depth of water a hole can hold. Dips under about 1 m may be noise or model artifacts. No cut-off is chosen yet.
- Scoring: each street segment gets hand_median_m, hand_min_m and dip_max_m, from points every 10 m along the street line.
- Scripts in `code/4_hazards/flood/`: `3_check_dem.py`, `4_prepare_dem.py`, `5_hand_and_dips.py`, `6_route_dem.py`.
- The rasters cover the whole window, so any street inside it can be scored.

## Check: Chennai GCC flood zones (not the main layer)
- Source: Greater Chennai Corporation via OpenCity, dataset "Chennai Flooding Data" (public domain, KML). Kept outside Git in `D:\THESIS\10. Web tool\5. Data\2. flood data\`.
- `flood_hazard_zones.kml`: 7,453 polygons, class in CATEGORY (Very Low, Low, Moderate, High, Very High).
- `flood_depth_points.kml`: 192 points with depth in inches. `flood_points_2015.kml`: 753 points of water stagnation in 2015.
- Script: `2_route_flood.py`. The zones overlap, so each segment gets the highest class of any zone that touches it. flood_rank: 0 = none, 1 = Very Low to 5 = Very High.
- "none" means the segment touches no zone. The map has no zone there. Such streets can still flood in heavy rain.
- The zones exist for Chennai only.

## video5 result (13 segments)
- GCC classes: 3 none, 1 Very Low, 5 Low, 4 Moderate.
- DEM method: HAND median runs from 0.5 m (the Moderate segments) to 8.8 m (the "none" segments). The first look agrees with the GCC classes. One exception: `nang_0037` (Low, HAND 8.3 m) sits at a zone edge.
- This is 13 segments on one road, so it is a first look and not proof.

## Known limits
- Cells are 30 m wide, wider than a street.
- The stream rule is a guess.
- The year and method of the GCC zones are not stated in the files.

## Next
- Test the stream rule (500 and 2,000 cells).
- Compare HAND and dips against the GCC zones over the whole city.
- Choose a dip cut-off and fixed class breaks, so cities share one scale.