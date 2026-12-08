import numpy as np, pandas as pd
pd.set_option("display.width", 250)
t = pd.read_csv("outputs/wing_defense/review/p04_seasons_1997_2026.csv")
m = pd.read_csv("outputs/wing_defense/review/p02_seasons.csv")
def line(v, label):
    v = pd.Series(v).dropna(); n = len(v); se = v.std(ddof=1) / np.sqrt(n)
    eras = {f"{lo}-{hi}": v[(v.index >= lo) & (v.index <= hi)].mean() for lo, hi in ((1997, 2006), (2007, 2016), (2017, 2026))}
    return dict(what=label, mean=v.mean(), se=se, t=v.mean() / se, median=v.median(), above0=int((v > 0).sum()), n=n) | eras
print(t[t.key == "share"].groupby("what").value.agg(["mean", "min", "max"]).round(4).to_string())
rows = []
for what in ("contrast", "steals_per100", "blocks_per100", "height_in"):
    for key in ("own", "plain"):
        raw = m[(m.key == key) & (m.what == what)].set_index("season").value
        exp = t[(t.key == f"threes at expected, {key}") & (t.what == what)].set_index("season").value
        rows += [line(raw, f"{what}, {key}: points as scored"), line(exp, f"{what}, {key}: opponents' threes at expected"),
                 line(raw - exp, f"{what}, {key}: the part in three-point makes")]
    for key in ("late season, any teams", "late season, two playoff teams"):
        rows.append(line(t[(t.key == key) & (t.what == what)].set_index("season").value, f"{what}: placebo, {key}"))
print(pd.DataFrame(rows).round(3).to_string(index=False))
