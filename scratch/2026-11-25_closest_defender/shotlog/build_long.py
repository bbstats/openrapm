"""Build and save the long table (one row per shot and defender on the floor) with every candidate feature.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/shotlog/build_long.py
writes out/long.parquet
"""
import time

from common import OUT, joined, long_table, tracking_season_features, bio

t = time.time()
j = joined()
L = long_table(j)
T = tracking_season_features(L)
L = L.join(T)
L.to_parquet(OUT / "long.parquet", index=False)
b = bio()
print(f"long rows {len(L)}, shots {L.shot.nunique()}, {time.time() - t:.0f}s")
print(f"positions taken from height (never started): {b.pos_from_height.mean():.3f} of bio rows")
print(L.describe().T.round(3).to_string())
