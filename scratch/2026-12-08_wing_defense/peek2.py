import pandas as pd, json, numpy as np
f = pd.read_parquet("outputs/within/rd143_within/folds_2024.parquet")
print(f.shape, list(f.columns)); print(f.head())
j = json.load(open("outputs/within/rd143_within/fold_2024_r0_f0.json"))
print({k: (v if not isinstance(v,(list,dict)) or len(str(v))<300 else str(v)[:300]) for k,v in j.items()})
t = np.load("outputs/within/rd143_within/test_2024_r0_f0.npz", allow_pickle=True)
print({k: t[k].shape for k in t.files})
p = pd.read_parquet("outputs/within/rd143_within/players_2024_r0_f0.parquet")
print(p.shape); print(list(p.columns))
