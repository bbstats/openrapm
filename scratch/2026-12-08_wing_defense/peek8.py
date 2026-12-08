import pandas as pd, numpy as np
from openrapm.data.config import load_config
from openrapm.data.designs import DesignCache
cfg = load_config()
d = DesignCache(cfg, keep=1).season(2024, "pts")
rows = d.rows.reset_index()
games = d.games.set_index("game_idx").game_id.astype(str)
rows["game_id"] = rows.game_idx.map(games)
s = pd.concat([pd.read_parquet(f"data/stints/2024_{ph}.parquet", columns=["game_id","period","poss_h","poss_a","margin_h","frac_rem","start_clock","is_gt","pts_h","pts_a"]) for ph in ("RS","PO")], ignore_index=True)
s["game_id"] = s.game_id.astype(str)
s["stint"] = np.arange(len(s))
m = rows.merge(s, on=["stint"], how="left", suffixes=("", "_s"))
print("unmatched", m.period.isna().sum(), "of", len(m), "; same game:", (m.game_id == m.game_id_s).mean())
ok = np.where(m.is_home_off, m.poss_h, m.poss_a)
print("poss equal share:", np.mean(np.isclose(ok, m.poss)))
print("is_gt equal:", (m.is_gt == m.is_gt_s).mean())
print(len(s), rows.stint.nunique(), rows.stint.max())
