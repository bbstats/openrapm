import pandas as pd
p = pd.read_parquet("outputs/within/rd143_within/players_2026_r0_f0.parquet")
o = p[p.side == "O"].set_index("player_id")
for pid, name in ((1628983, "SGA"), (1629652, "Dort"), (203999, "Jokic")):
    if pid in o.index:
        r = o.loc[pid]
        print(name, round(r.self_creation_per100, 2), round(r.potential_assists_estimated_per100, 2), round(r.poss_off), r.height_in, round(r.assists_per100_uncentred, 2))
print(o.potential_assists_estimated_per100.describe())
