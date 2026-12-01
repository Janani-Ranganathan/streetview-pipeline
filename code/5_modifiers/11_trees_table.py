"""Modifier layers, step 11: one Trees table per route segment.
Run from the repo root:  python code/5_modifiers/11_trees_table.py video5
"""
import sys
import pandas as pd

video = sys.argv[1] if len(sys.argv) > 1 else "video5"
out = f"outputs/chennai/weekend/midday/{video}"

gv = pd.read_csv(f"{out}/route_footpath_trees.csv")[
    ["order", "segment_id", "covered_m", "too_short", "green_view"]]
can = pd.read_csv(f"{out}/route_canopy.csv")
tsh = pd.read_csv(f"{out}/route_tree_shade.csv")[
    ["segment_id", "footpath_seconds", "tree_shade_share"]]
shade = pd.read_csv(f"{out}/route_shade.csv")[
    ["segment_id", "shade_hours", "shade_share"]].rename(columns={
        "shade_hours": "modelled_shade_hours", "shade_share": "modelled_shade_share"})

t = (gv.merge(can, on="segment_id", how="left")
       .merge(tsh, on="segment_id", how="left")
       .merge(shade, on="segment_id", how="left")
       .sort_values("order"))
# tree shade on the footpath is only reported where at least 3 footpath seconds were seen
t.loc[t["footpath_seconds"] < 3, "tree_shade_share"] = float("nan")

t.to_csv(f"{out}/route_trees.csv", index=False)
print(t.round(2).to_string(index=False))
print("saved", f"{out}/route_trees.csv")