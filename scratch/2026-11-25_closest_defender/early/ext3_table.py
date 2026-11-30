"""Read-only: 2026-27 as published, with the two-point pair, and with the pair plus the offense's missed-games gap; and the
gap in plain numbers for the players who have missed the most and for two deep reserves.

Pieces, before team totals are held, in points per 100: the pair's from the inputs the build read, the gap's from
rate_2027.py's extras_2027_gap.parquet, each times the held prior scale.  "After" for the gap is the pair + gap
rating less the pair's, the same season rated both ways, the ridge and the shrink as shipped.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/early/ext3_table.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from openrapm.commands.build import season_lineup_rows
from openrapm.data.config import load_config, resolve
from openrapm.data.panel import in_progress_panel
from openrapm.data.seasons import share_played
from openrapm.swap_test import OFF

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 100)
pd.set_option("display.max_columns", 30)
cfg = load_config()
OUT = resolve(cfg, "outputs")
D = OUT / "direct" / "early"
g = max(0.0, 1.0 - share_played(2027, cfg) / 0.75)
found = json.loads((D / "weights_gap_2027.json").read_text())
published = pd.read_parquet(OUT / "season_ratings_product.parquet")
published = published[published.season == 2027].set_index("player_id")
pair = pd.read_parquet(D / "rated_2027_pair.parquet").set_index("player_id")
gapset = pd.read_parquet(D / "rated_2027_gap.parquet").set_index("player_id")
inputs = pd.read_parquet(D / "inputs_2027.parquet")
offence = inputs[inputs.side == "O"].set_index("player_id")
extras = pd.read_parquet(D / "extras_2027_gap.parquet").set_index("player_id")
scale = float(published.prior_scale_off.iloc[0])

t = published[["player_name", "poss_off", "rating_off", "rating_def", "rating_total"]].copy()
t["pair total"] = pair.rating_total.reindex(t.index)
t["pair moved"] = t["pair total"] - t.rating_total
t["gap set total"] = gapset.rating_total.reindex(t.index)
t["gap set moved"] = t["gap set total"] - t.rating_total
for name in ("twos_made_per100", "twos_missed_per100"):
    t[name.split("_per")[0].replace("twos_", "") + " twos"] = (g * found["additions"]["O"][name] * scale
                                                                 * offence[name]).reindex(t.index)
t["gap piece"] = (extras.piece * scale).reindex(t.index)
t["gap after"] = t["gap set total"] - t["pair total"]
pieces = ["made twos", "missed twos", "gap piece"]
print(f"fade {g:.4f}, prior scale on offense {scale:.4f}\n")
print("Top 20 as published")
print(t.sort_values("rating_total", ascending=False).head(20)[
    ["player_name", "poss_off", "rating_off", "rating_def", "rating_total", "pair total", "pair moved",
     "gap set total", "gap set moved"]].round(3).to_string(index=False))
reg = t[t.poss_off >= 250]
big = reg[reg["gap set moved"].abs() > 0.3]
cols = ["player_name", "poss_off", "gap set moved", "pair moved", *pieces, "gap after"]
print(f"\nRegulars, 250+, moved more than 0.3: {len(big)} of {len(reg)} (the pair: "
      f"{int((reg['pair moved'].abs() > 0.3).sum())})")
print("lowered\n" + big.sort_values("gap set moved").head(10)[cols].round(3).to_string(index=False))
print("raised\n" + big.sort_values("gap set moved", ascending=False).head(10)[cols].round(3).to_string(index=False))
few = t[t.poss_off < 150]
rows = []
for arm in ("pair", "gap set"):
    m = few[f"{arm} moved"]
    rows.append({"set": arm, "count": len(few), "median": m.median(), "90th percentile absolute": m.abs().quantile(0.9),
                 "largest absolute": m.abs().max(), "raised": int((m > 0.1).sum()), "lowered": int((m < -0.1).sum())})
print("\nPlayers under 150 offensive possessions")
print(pd.DataFrame(rows).round(3).to_string(index=False))
print(few.assign(a=few["gap set moved"].abs()).sort_values("a", ascending=False).head(5)[cols].round(3)
      .to_string(index=False))

# ---------------------------------------------------------------- the gap in plain numbers
stints = season_lineup_rows(cfg, 2027)
long = pd.DataFrame({"player_id": stints[OFF].to_numpy(dtype=np.int64).ravel(),
                     "team": np.repeat(stints.team_off.to_numpy(dtype=np.int64), 5),
                     "game_id": np.repeat(stints.game_id.astype(str).to_numpy(), 5),
                     "poss": np.repeat(stints.poss.to_numpy(float), 5)})
team_game = stints.assign(game_id=stints.game_id.astype(str)).groupby(["team_off", "game_id"]).poss.sum()
main = long.groupby(["player_id", "team"]).poss.sum().reset_index().sort_values("poss").drop_duplicates(
    "player_id", keep="last").set_index("player_id").team
rows = []
for pid, team in main.items():
    mine = long[(long.player_id == pid) & (long.team == team)]
    games = mine.game_id.unique()
    team_all = team_game.loc[team]
    own = mine.poss.sum()
    rows.append(dict(player_id=pid, games=len(games), team_games=len(team_all),
                     share_in_his_games=own / team_all.reindex(games).sum(), share_of_all=own / team_all.sum()))
plain = pd.DataFrame(rows).set_index("player_id")
plain["gap"] = plain.share_in_his_games - plain.share_of_all
plain = plain.join(t[["player_name", "poss_off", "gap piece", "gap after"]], how="inner")
panel = in_progress_panel(cfg)
panel = panel[(panel.side == "O") & (panel.possessions > 0)].drop_duplicates("player_id").set_index("player_id")
both = plain.join(panel.team_possession_share, how="inner")
regular = both[both.poss_off >= 250]
print(f"\nthe panel's share of team possessions against his share of all of his team's possessions here, 250+: "
      f"correlation {regular.team_possession_share.corr(regular.share_of_all):.3f}, median ratio "
      f"{(regular.team_possession_share / regular.share_of_all).median():.3f}")
cols = ["player_name", "games", "team_games", "share_in_his_games", "share_of_all", "gap", "gap piece", "gap after"]
print("\nThe gap in plain numbers: the most games missed")
print(plain.sort_values("gap piece", ascending=False).head(6)[cols].round(3).to_string(index=False))
reserves = plain[(plain.games <= 0.35 * plain.team_games) & (plain.games >= 3)
                 & (plain.share_in_his_games < 0.25)].sort_values("poss_off", ascending=False)
print("two deep reserves in few games")
print(reserves.head(2)[cols].round(3).to_string(index=False))
t.to_csv(D / "ext3_table_2027.csv")
