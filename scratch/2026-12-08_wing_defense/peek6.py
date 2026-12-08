import pandas as pd, glob, os
for f in ["data/event_counts/2026.parquet", "data/event_counts/2026_fouls.parquet", "data/event_counts/2026_creation.parquet"]:
    e = pd.read_parquet(f); print(f, e.shape, list(e.columns)); print(e.head(2).T)
print(os.listdir("data/raw/box")[:5], len(os.listdir("data/raw/box")))
print(os.listdir("data/box")[:5])
b = pd.read_parquet(sorted(glob.glob("data/box/*2026*"))[0]); print(b.shape, list(b.columns)); print(b.head(2).T)
h = sorted(glob.glob("data/raw/dashboards/hustle/games/2026/*.parquet")); print(len(h)); hh = pd.read_parquet(h[0]); print(list(hh.columns))
print(os.listdir("data/raw/pbp")[:5], len(os.listdir("data/raw/pbp")))
print(os.listdir("data/raw/bio")[:5])
