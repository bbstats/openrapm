"""Review probe 6 summary, and C3's group shifts with their season-to-season standard errors."""
import numpy as np
import pandas as pd

pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 400)
OUT = "outputs/wing_defense/"
t = pd.read_csv(OUT + "review/p06_seasons.csv")
t[["target", "run", "model"]] = t.key.str.split("|", expand=True)
THREE = ("steals_per100", "blocks_per100", "height_in")


def line(v, label):
    v = pd.Series(v).dropna()
    n = len(v)
    se = v.std(ddof=1) / np.sqrt(n)
    eras = {f"{lo}-{hi}": v[(v.index >= lo) & (v.index <= hi)].mean() for lo, hi in ((1997, 2006), (2007, 2016), (2017, 2026))}
    return dict(what=label, mean=v.mean(), se=se, t=v.mean() / se, median=v.median(), above0=int((v > 0).sum()), n=n) | eras


def get(target, run, model, what):
    return t[(t.target == target) & (t.run == run) & (t.model == model) & (t.what == what)].set_index("season").value


print("== C2: the playoff differences on defense, by how the held-back points are priced")
rows = []
for run in ("width free", "own width"):
    for model in ("playoff own", "playoff plain"):
        for what in ("contrast", *THREE):
            scored = get("as scored", run, model, what)
            for target in ("as scored", "shipped target", "threes at expected"):
                rows.append(line(get(target, run, model, what), f"{run} | {model} | {what} | {target}"))
            rows.append(line(scored - get("threes at expected", run, model, what), f"{run} | {model} | {what} | as scored minus threes at expected"))
        a = get("as scored", run, model, "contrast")
        ratio = (a - get("shipped target", run, model, "contrast")).mean() / (a - get("threes at expected", run, model, "contrast")).mean()
        print(f"{run} | {model}: (as scored - shipped target) / (as scored - threes at expected) = {ratio:.2f} (0.75 if all of it is three-point makes)")
print(pd.DataFrame(rows).round(3).to_string(index=False))

print("\n== C1 and C5 by how the held-back points are priced (defense; positive: better than rated)")
rows = []
for run in ("width free", "own width"):
    for trait in THREE:
        for what in ("line", "late", "late, defense not trailing", "late, defense trailing", "top tenth beside the line"):
            for target in ("as scored", "shipped target", "threes at expected"):
                v = get(target, run, trait, what)
                if len(v):
                    rows.append(line(v, f"{run} | {trait} | {what} | {target}"))
print(pd.DataFrame(rows).round(3).to_string(index=False))

# ---------------------------------------------------------------- C3: the 2025-26 group shifts with standard errors
z = pd.read_parquet(OUT + "z_2026.parquet")
reg = pd.read_parquet(OUT + "regulars.parquet")
reg = reg[reg.season == 2026][["player_id", "group"]]
z = z.merge(reg, on="player_id", how="inner")
zs = z[["z_steals_per100", "z_blocks_per100", "z_height_in"]].to_numpy(float)
print(f"\n== C3: 2025-26 regulars {len(z)}; the shift of a group = its mean z times the season's three playoff differences")
perimeter = z.group.isin(["guards the small", "guards the middle"]).to_numpy()
order = z[perimeter].sort_values("top_share", ascending=False)
top10 = z.player_id.isin(order.head(10).player_id).to_numpy()
print("the ten heaviest perimeter assignments:", ", ".join(order.head(10).player_name))
groups = {"guards the big": (z.group == "guards the big").to_numpy(), "guards the middle": (z.group == "guards the middle").to_numpy(),
          "guards the small": (z.group == "guards the small").to_numpy(), "all perimeter regulars": perimeter,
          "ten heaviest perimeter assignments": top10}
rows = []
for target in ("as scored", "threes at expected"):
    b = np.column_stack([get(target, "width free", "playoff own", trait) for trait in THREE])     # seasons x 3
    seasons = get(target, "width free", "playoff own", THREE[0]).index
    for name, mask in groups.items():
        for weighting, mean_z in (("plain mean", zs[mask].mean(axis=0)),):
            rows.append(line(pd.Series(b @ mean_z, index=seasons), f"{target} | {name}") | {"mean z steals": mean_z[0], "blocks": mean_z[1], "height": mean_z[2]})
    gap = zs[top10].mean(axis=0) - zs[perimeter].mean(axis=0)
    rows.append(line(pd.Series(b @ gap, index=seasons), f"{target} | ten heaviest minus all perimeter"))
print(pd.DataFrame(rows).round(3).to_string(index=False))
