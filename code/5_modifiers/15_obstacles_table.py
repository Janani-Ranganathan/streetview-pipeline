"""Modifier layers, step 15: one Obstacles table per route segment.
Run from the repo root:  python code/5_modifiers/15_obstacles_table.py video5
Joins the footpath measures, the obstacles near the footpath (step 13) and the parked bike counts (Cars layer).
"""
import sys
import pandas as pd

video = sys.argv[1] if len(sys.argv) > 1 else "video5"
out = f"outputs/chennai/weekend/midday/{video}"

fp = pd.read_csv(f"{out}/route_footpath_trees.csv")[
    ["order", "segment_id", "covered_m", "too_short", "footpath_present", "footpath_share"]]
obs = pd.read_csv(f"{out}/route_footpath_obstacles.csv")[
    ["segment_id", "footpath_seconds", "usable_share_all", "near_vehicles", "near_poles_signs",
     "near_furniture", "near_animals_carts"]]
cars = pd.read_csv(f"{out}/route_cars.csv")[
    ["segment_id", "bikes_no_rider_per_100m", "parked_bikes_hand_per_100m", "fourw_per_100m"]]

t = fp.merge(obs, on="segment_id", how="left").merge(cars, on="segment_id", how="left").sort_values("order")
t.to_csv(f"{out}/route_obstacles_table.csv", index=False)
print(t.round(2).to_string(index=False))
print("saved", f"{out}/route_obstacles_table.csv")