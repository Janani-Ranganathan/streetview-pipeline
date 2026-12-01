"""Compare satellite canopy (from above) with green view (from the street)."""
import sys
import pandas as pd

video = sys.argv[1] if len(sys.argv) > 1 else "video5"
out = f"outputs/chennai/weekend/midday/{video}"

can = pd.read_csv(f"{out}/route_canopy.csv")
gv = pd.read_csv(f"{out}/route_footpath_trees.csv")
df = gv[["segment_id", "green_view", "covered_m", "too_short"]].merge(can, on="segment_id")

# rank 1 = most trees. Ranks make the two scales comparable.
ok = df[~df["too_short"]].copy()
ok["rank_canopy"] = ok["canopy_pct"].rank(ascending=False)
ok["rank_green"] = ok["green_view"].rank(ascending=False)
ok["rank_gap"] = (ok["rank_canopy"] - ok["rank_green"]).abs()

# Spearman = Pearson correlation of the ranks
rho = ok["rank_canopy"].corr(ok["rank_green"])
print(f"segments used: {len(ok)} (short segments left out)")
print(f"rank correlation (Spearman): {rho:.2f}")
print(ok.sort_values("rank_gap", ascending=False)[
    ["segment_id", "canopy_pct", "green_view", "rank_canopy", "rank_green", "rank_gap"]
].to_string(index=False))

df.to_csv(f"{out}/trees_compare.csv", index=False)