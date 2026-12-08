import pandas as pd, numpy as np
a = pd.read_parquet("outputs/wing_defense/stints/stints_2026.parquet")
b = pd.read_parquet("outputs/synergy/rd143/stints_2026.parquet")
print(len(a), len(b))
for c in ("y", "w", "rating_sum_off", "rating_sum_def", "playing_time_def", "margin", "d1", "o5"):
    print(c, float(np.abs(a[c].to_numpy(float) - b[c].to_numpy(float)).max()))
print(a[["period", "frac_rem", "start_clock", "margin_h", "playoffs"]].describe().round(3))
miss = a.y - a.rating_sum_off - a.rating_sum_def
print("mean squared miss weighted", np.average(miss**2, weights=a.w))
print("games part share of defense sum variance:", np.var(a.rating_sum_def - a.prior_sum_def) / np.var(a.rating_sum_def))
print("corr prior sum vs rating sum (def)", np.corrcoef(a.prior_sum_def, a.rating_sum_def)[0, 1])
