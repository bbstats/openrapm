"""Review probe 2, the summary of p02_seasons.csv."""
import numpy as np
import pandas as pd

pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 400)
t = pd.read_csv("outputs/wing_defense/review/p02_seasons.csv")
TEAM = {37: "ATL", 38: "BOS", 39: "CLE", 40: "NOP", 41: "CHI", 42: "DAL", 43: "DEN", 44: "GSW", 45: "HOU", 46: "LAC",
        47: "LAL", 48: "MIA", 49: "MIL", 50: "MIN", 51: "BKN", 52: "NYK", 53: "ORL", 54: "IND", 55: "PHI", 56: "PHX",
        57: "POR", 58: "SAC", 59: "SAS", 60: "OKC", 61: "TOR", 62: "UTA", 63: "MEM", 64: "WAS", 65: "DET", 66: "CHA"}


def line(v, label):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    n = len(v)
    se = v.std(ddof=1) / np.sqrt(n)
    return dict(what=label, mean=v.mean(), se=se, t=v.mean() / se, median=np.median(v), above0=int((v > 0).sum()), n=n)


def era(v: pd.Series) -> dict:
    return {f"{lo}-{hi}": v[(v.index >= lo) & (v.index <= hi)].mean() for lo, hi in ((1997, 2006), (2007, 2016), (2017, 2026))}


print("== shares, mean over seasons")
print(t[t.key == "share"].groupby("what").value.agg(["mean", "min", "max"]).round(3).to_string())

print("\n== C2: the contrast (steals - blocks - height difference in the playoffs, defense) under each attack")
rows = []
keys = ["own", "plain", "later_round:no", "later_round:yes", "def_home:no", "def_home:yes", "game3plus:no", "game3plus:yes",
        "starter_five:no", "starter_five:yes", "pair levels", "time interaction", "clipped", "rotation placebo",
        "own beside rotation placebo"]
for key in keys:
    v = t[(t.key == key) & (t.what == "contrast")].set_index("season").value
    rows.append(line(v, key) | era(v))
print(pd.DataFrame(rows).round(3).to_string(index=False))
print("\nthe three parts under each attack (mean, se):")
rows = []
for key in keys:
    row = {"what": key}
    for trait in ("steals_per100", "blocks_per100", "height_in"):
        v = t[(t.key == key) & (t.what == trait)].value
        row[trait] = f"{v.mean():+.3f} ({v.std(ddof=1) / np.sqrt(len(v)):.3f})"
    rows.append(row)
print(pd.DataFrame(rows).to_string(index=False))
# the split differences, paired by season
print("\npaired differences between the two parts of each split (yes minus no):")
rows = []
for name in ("later_round", "def_home", "game3plus", "starter_five"):
    a = t[(t.key == f"{name}:yes") & (t.what == "contrast")].set_index("season").value
    b = t[(t.key == f"{name}:no") & (t.what == "contrast")].set_index("season").value
    rows.append(line(a - b, name))
print(pd.DataFrame(rows).round(3).to_string(index=False))

print("\n== C2: one franchise's defense taken out of the playoff differences in every season")
own = t[(t.key == "own") & (t.what == "contrast")].set_index("season").value
wo = t[t.key.str.startswith("without:") & (t.what == "contrast")].copy()
wo["team"] = wo.key.str.split(":").str[1].astype(np.int64)
rows = []
for team, group in wo.groupby("team"):
    v = own.copy()
    v.update(group.set_index("season").value)
    rows.append(line(v, TEAM.get(team % 100, str(team))) | {"playoff seasons": len(group)})
out = pd.DataFrame(rows).sort_values("mean")
print(out.round(3).to_string(index=False))
print(f"range of the 30-season mean with one franchise out: {out['mean'].min():.3f} .. {out['mean'].max():.3f}; of t: "
      f"{out['t'].min():.2f} .. {out['t'].max():.2f}")

print("\n== C5: the late-and-close difference on defense, split by whether the defending team trails")
rows = []
for trait in ("steals_per100", "blocks_per100", "height_in"):
    rows.append(line(t[(t.key == f"late::{trait}")].value, f"{trait}: late, as the study"))
    for what in ("defense not trailing", "defense trailing"):
        v = t[(t.key == f"late split::{trait}") & (t.what == what)].set_index("season").value
        rows.append(line(v, f"{trait}: {what}") | era(v))
print(pd.DataFrame(rows).round(3).to_string(index=False))

print("\n== C1: the all-stint lean on defense inside groups (positive: better than rated)")
rows = []
for trait in ("steals_per100", "blocks_per100"):
    rows.append(line(t[(t.key == f"line::{trait}")].value, f"{trait}: everyone, as the study"))
    for key, names in (("by height", ("short", "mid", "tall")), ("by minutes", ("high", "low")),
                       ("top tenth", ("line", "top tenth, each player"))):
        for name in names:
            v = t[(t.key == f"{key}::{trait}") & (t.what == name)].set_index("season").value
            rows.append(line(v, f"{trait}: {key}, {name}") | era(v))
print(pd.DataFrame(rows).round(3).to_string(index=False))
v = t[(t.key == "line::height_in")].set_index("season").value
print("\nheight, all stints, by halves:", pd.DataFrame([line(v[v.index <= 2011], "1997-2011"), line(v[v.index >= 2012], "2012-2026")]).round(3).to_string(index=False))
