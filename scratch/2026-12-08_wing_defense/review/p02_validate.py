import pandas as pd, numpy as np
mine = pd.read_csv("outputs/wing_defense/review/p02_seasons.csv")
c = pd.read_csv("outputs/wing_defense/playoff_checks_seasons.csv")
c = c[(c.rows == "all rows") & (c.end == "defense") & (c.what == "playoff difference") & (c.together == "three")]
for key, model in (("own", "playoffs own-team, time"), ("plain", "playoffs")):
    a = mine[mine.key == key].pivot(index="season", columns="what", values="value")
    b = c[c.model == model].pivot(index="season", columns="trait", values="value").reindex(a.index)
    print(key, "max abs difference from the study's table:", float(np.abs(a[b.columns].to_numpy() - b.to_numpy()).max()))
box = pd.read_csv("outputs/wing_defense/settings_box_lean_seasons.csv")
box = box[(box.run == "width free") & (box.end == "defense") & (box.stage == "shipped")]
for t in ("steals_per100", "blocks_per100", "height_in"):
    a = mine[(mine.key == f"line::{t}")].set_index("season").value
    b = box[(box.model == "everyone") & (box.trait == t) & (box.what == "lean")].set_index("season").value.reindex(a.index)
    l = mine[(mine.key == f"late::{t}")].set_index("season").value
    lb = box[(box.model == "late") & (box.trait == t) & (box.what == "difference in the setting")].set_index("season").value.reindex(l.index)
    print(t, "line diff", float(np.abs(a - b).max()), "late diff", float(np.abs(l - lb).max()))
print(mine[mine.key == "share"].pivot(index="season", columns="what", values="value").round(3).to_string())
