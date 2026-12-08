import pandas as pd, glob, os
from openrapm.data.config import load_config
from openrapm.data.box_scores import season_box
from openrapm.data.ingest import played_phases
cfg = load_config()
b = season_box([2026], played_phases(2026, cfg), cfg)
print(b.shape, list(b.columns)); print(b.head(2).T)
d = "data/raw/pbp/2026"; fs = sorted(os.listdir(d)); print(len(fs), fs[:3])
p = pd.read_parquet(os.path.join(d, fs[0])); print(p.shape, list(p.columns)); print(p.iloc[20:26].T)
h = sorted(glob.glob("data/raw/dashboards/hustle/games/2026/*.parquet")); print(len(h)); hh = pd.read_parquet(h[0]); print(list(hh.columns))
print(os.listdir("data/raw/bio")[:5])
