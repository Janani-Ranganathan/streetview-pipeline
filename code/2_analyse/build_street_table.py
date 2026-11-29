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

table = heat.merge(canopy, on="segment_id").merge(people, on="segment_id")
table = table.merge(flood, on="segment_id")  # flood joins here
table["women_per_100m"] = (100 * table.women / table.covered_m).round(1)
table.insert(0, "video", label)
table = table.sort_values("order")
table.to_csv(out / "street_table.csv", index=False)

print(table[["order", "segment_id", "covered_m", "countable", "women",
             "countable_per_100m", "women_per_100m", "canopy_pct",
             "midday_mean", "midday_p95", "flood_class", "flood_rank"]].to_string(index=False))