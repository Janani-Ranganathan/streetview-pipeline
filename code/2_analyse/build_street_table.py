import sys
import pandas as pd

sys.path.insert(0, "code")
import paths

label = sys.argv[1]
out = paths.where(label, "outputs")

heat = pd.read_csv(out / "route_heat.csv")
canopy = pd.read_csv(out / "route_canopy.csv")
people = pd.read_csv(out / "encounters_by_segment.csv")
# flood: only the flood columns, so nothing is repeated
flood = pd.read_csv(out / "route_flood.csv")[
    ["segment_id", "flood_class", "flood_rank", "zones_touched",
     "depth_points", "depth_max_in", "points_2015"]]
# repeatable flood measure from the DEM: HAND and dip depth
dem = pd.read_csv(out / "route_dem.csv")[
    ["segment_id", "hand_median_m", "hand_min_m", "dip_max_m"]]

table = heat.merge(canopy, on="segment_id").merge(people, on="segment_id")
table = table.merge(flood, on="segment_id")  # GCC flood columns, kept as a check
table = table.merge(dem, on="segment_id")    # repeatable flood columns
table["women_per_100m"] = (100 * table.women / table.covered_m).round(1)
table.insert(0, "video", label)
table = table.sort_values("order")
table.to_csv(out / "street_table.csv", index=False)

print(table[["order", "segment_id", "covered_m", "countable", "women",
             "countable_per_100m", "women_per_100m", "canopy_pct",
             "midday_mean", "midday_p95", "flood_class",
             "hand_median_m", "dip_max_m"]].to_string(index=False))