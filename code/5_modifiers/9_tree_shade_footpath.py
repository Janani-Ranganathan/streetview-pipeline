"""Tree shade on the footpath, version A: seconds where a footpath is visible
AND there is a tree in the same frame (green view at or above a cutoff)."""
import sys
import pandas as pd

video = sys.argv[1] if len(sys.argv) > 1 else "video5"
out = f"outputs/chennai/weekend/midday/{video}"

GREEN_CUTOFF = 0.15   # a first guess, see the sensitivity table below

fr = pd.read_csv(f"{out}/frames_footpath_trees.csv")
seg = pd.read_csv(f"{out}/route_footpath_trees.csv")[["segment_id", "too_short"]]

# how much the answer depends on the cutoff
print("cutoff  footpath seconds  shaded seconds")
fp = fr[fr["footpath_present"]]
for c in [0.10, 0.15, 0.20, 0.30]:
    print(f"{c:<7} {len(fp):<17} {(fp['green_view'] >= c).sum()}")

fr["shaded_footpath"] = fr["footpath_present"] & (fr["green_view"] >= GREEN_CUTOFF)

res = fr.groupby("segment_id", sort=False).agg(
    seconds=("t", "count"),
    footpath_seconds=("footpath_present", "sum"),
    shaded_footpath_seconds=("shaded_footpath", "sum"),
).reset_index()
# share of footpath seconds that also have a tree; empty if no footpath was seen
res["tree_shade_share"] = (res["shaded_footpath_seconds"] / res["footpath_seconds"]).where(res["footpath_seconds"] > 0)
res = res.merge(seg, on="segment_id")

print()
print(res.to_string(index=False))
res.to_csv(f"{out}/route_tree_shade.csv", index=False)