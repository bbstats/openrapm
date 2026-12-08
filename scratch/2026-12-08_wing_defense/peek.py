import pandas as pd, glob, os
s = pd.read_parquet("outputs/synergy/rd143/stints_2024.parquet")
print(s.shape); print(list(s.columns)); print(s.head(3).T)
print(s.groupby(["repeat","fold"]).size())
print("playoff share of w:", (s.w*s.playoffs).sum()/s.w.sum())
p = pd.read_parquet("outputs/synergy/rd143/players_2024.parquet")
print(p.shape, list(p.columns))
fs = sorted(glob.glob("outputs/within/rd143_within/*2024*"))
print(len(fs)); print([os.path.basename(f) for f in fs][:40])
