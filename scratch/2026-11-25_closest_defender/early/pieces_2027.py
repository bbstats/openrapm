"""Read-only: what each early column does to 2026-27's players (the lead's follow-up of 2026-11-30).

Each piece is one early column's part of a player's Box Adj before each team's total is held: g(s) x the column's
weight (weights_2027.json) x the input as the line reads it (the in-progress panel's rate, standardized with the line's
`type_scale` and centered on the season's possessions, as `second_prior.season_second_priors` reads it), times the
held prior scale, so it is in points per 100.  Beside them the whole move after the team totals are held, the ridge and
the shrink (rate_2027.py's two tables).

    1. the top 20 and the ten largest movers each way, 250+ offensive possessions: the four pieces and the move
    2. the fouls piece: the ten it raises and lowers most, their fouls, body and role; fouls' correlations
    3. players under 150 offensive possessions against those over 250; Nurkic's pieces and padded inputs

    .venv/Scripts/python scratch/2026-11-25_closest_defender/early/pieces_2027.py
"""
import json
import sys

import numpy as np
import pandas as pd

from openrapm import second_prior
from openrapm.data.config import load_config, resolve
from openrapm.data.panel import in_progress_panel
from openrapm.data.seasons import share_played

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 200)
cfg = load_config()
OUT = resolve(cfg, "outputs")
D = OUT / "direct" / "early"
SEASON, REGULAR, FEW = 2027, 250, 150
g = max(0.0, 1.0 - share_played(SEASON, cfg) / 0.75)
found = json.loads((D / "weights_2027.json").read_text())
scale = json.loads((OUT / "second_prior" / "rd143_line" / "run.json").read_text())["type_scale"]
panel = in_progress_panel(cfg)
offence = panel[(panel.season == SEASON) & (panel.side == "O") & (panel.possessions > 0)]
offence = offence.drop_duplicates("player_id").set_index("player_id")
types = second_prior.standardised_types(offence.reset_index(), scale)
weight = offence.possessions.reindex(types.index).fillna(0.0)
types = types - np.average(types.to_numpy(float), axis=0, weights=weight.to_numpy(float))
table = pd.read_csv(D / "table_2027.csv").set_index("player_id")
shipped = pd.read_parquet(D / "rated_2027_shipped.parquet").set_index("player_id")
prior_scale = float(shipped.prior_scale_off.iloc[0])
NAMES = {"twos_made_per100": "made twos", "twos_missed_per100": "missed twos", "fouls_per100": "fouls",
         "turnovers_per100": "turnovers"}
for (side, name), w in zip(found["inputs"], found["early_weights"]):
    table[NAMES[name]] = (g * w * prior_scale * types[name]).reindex(table.index)
pieces = list(NAMES.values())
table["sum before teams held"] = table[pieces].sum(axis=1)
print(f"fade {g:.4f} at {share_played(SEASON, cfg):.4f} of the season; held prior scale on offense {prior_scale:.4f}")
for name in ("fouls_per100_uncentred", "height_in", "weight_lb", "games_started_share", "team_possession_share",
             "blocks_per100_uncentred", "off_rebounds_per100_uncentred", "turnovers_per100_uncentred"):
    table[name] = offence[name].reindex(table.index)
table.to_csv(D / "pieces_2027.csv")

regular = table[table.poss_off >= REGULAR]
show = ["player_name", "poss_off", *pieces, "sum before teams held", "moved_off", "moved_total"]
top = table.sort_values("rating_total", ascending=False).head(20)
low = regular.sort_values("moved_total").head(10)
high = regular.sort_values("moved_total", ascending=False).head(10)
print("\n1. Pieces before team totals are held, and the move after; points per 100")
print("top 20 as shipped\n" + top[show].round(3).to_string(index=False))
print("lowered most, 250+\n" + low[show].round(3).to_string(index=False))
print("raised most, 250+\n" + high[show].round(3).to_string(index=False))
print("mean absolute piece, 250+: " + ", ".join(f"{p} {regular[p].abs().mean():.3f}" for p in pieces))
print("correlation of each piece with the move on offense, 250+: "
      + ", ".join(f"{p} {regular[p].corr(regular.moved_off):+.2f}" for p in pieces))

cols = ["player_name", "poss_off", "fouls", "fouls_per100_uncentred", "height_in", "weight_lb", "games_started_share",
        "team_possession_share", "moved_total"]
print("\n2. The fouls piece, 250+: raised most")
print(regular.sort_values("fouls", ascending=False).head(10)[cols].round(3).to_string(index=False))
print("lowered most")
print(regular.sort_values("fouls").head(10)[cols].round(3).to_string(index=False))
print("correlation of fouls per 100 with, 250+: " + ", ".join(
    f"{n} {regular.fouls_per100_uncentred.corr(regular[n]):+.2f}" for n in
    ("height_in", "weight_lb", "blocks_per100_uncentred", "off_rebounds_per100_uncentred", "games_started_share",
     "team_possession_share", "poss_off")))
print("correlation of the fouls piece with the made-twos piece, 250+: "
      f"{regular.fouls.corr(regular['made twos']):+.2f}; with the missed-twos piece {regular.fouls.corr(regular['missed twos']):+.2f}")

few = table[table.poss_off < FEW]
rows = []
for label, part in ((f"under {FEW}", few), (f"{REGULAR} and over", regular)):
    rows.append({"players": label, "count": len(part),
                 "median absolute move": part.moved_total.abs().median(),
                 "90th percentile absolute move": part.moved_total.abs().quantile(0.9),
                 "largest absolute move": part.moved_total.abs().max(),
                 "median absolute sum before held": part["sum before teams held"].abs().median(),
                 "moved more than 0.1": int((part.moved_total.abs() > 0.1).sum())})
print("\n3. Few possessions against regulars")
print(pd.DataFrame(rows).round(3).to_string(index=False))
nurkic = table[table.player_name.str.contains("Nurki", na=False)]
cols = ["player_name", "poss_off", *pieces, "sum before teams held", "moved_off", "moved_total",
        "twos_made_per100", "twos_missed_per100", "fouls_per100_uncentred", "turnovers_per100_uncentred"]
print(nurkic[cols].round(3).T.to_string())
pid = int(nurkic.index[0])
print("his standardized, centered inputs as the line reads them: " + ", ".join(
    f"{n} {types.loc[pid, n]:+.2f}" for n in NAMES))
print("league possession-weighted means, uncentred: " + ", ".join(
    f"{n} {np.average(offence[n + '_uncentred'].fillna(0), weights=offence.possessions):.2f}" for n in NAMES))
print(f"raw counts: {offence.loc[pid, ['possessions', 'shot_twos_made', 'shot_twos_attempted']].to_dict()}")
