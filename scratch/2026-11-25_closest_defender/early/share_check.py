"""Read-only: two numbers behind follow_read.py.  (1) The early column on share of team possessions, beside made twos,
missed twos and turnovers: its weight against the line's own, and the 2026-27 players it moves most before team totals
are held.  (2) The made twos alone, judged on odd seasons only: the change by era at a tenth and a quarter, beside the
shuffled copy, which is why the steps chosen on odd seasons pick nothing.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/early/share_check.py
"""
import io
import json
import sys
from contextlib import redirect_stdout

import numpy as np
import pandas as pd

sys.argv = [sys.argv[0]]
SPEC = sys.modules.get("follow_read")
import importlib.util  # noqa: E402
from pathlib import Path  # noqa: E402

# follow_read.py's functions without rerunning its reads: load the module's text up to its first read
source = (Path(__file__).parent / "follow_read.py").read_text(encoding="utf-8").split("\nevery = []")[0]
space: dict = {"__name__": "follow_read_functions"}
exec(compile(source, "follow_read.py", "exec"), space)

from openrapm import second_prior  # noqa: E402
from openrapm.data.config import load_config, resolve  # noqa: E402
from openrapm.data.panel import in_progress_panel  # noqa: E402
from openrapm.data.seasons import share_played  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 250)
f = space
SET = ["O:twos_made_per100", "O:twos_missed_per100", "O:turnovers_per100", "O:team_possession_share"]
k = SET.index("O:team_possession_share")
by_season = np.array([f["fit_weights"](SET, y)[k] for y in f["SEASONS"]])
line = np.array([f["LINE_W"][y][f["BASE"].index("O:team_possession_share")] for y in f["SEASONS"]])
print(f"share of team possessions, offense: line weight 2026 {line[-1]:+.3f}, early weight 2026 {by_season[-1]:+.3f}, "
      f"early over 30 seasons {by_season.min():+.3f} to {by_season.max():+.3f}, below 0 in {(by_season < 0).sum()}")
for s in (0.10, 0.25, 0.50):
    print(f"  counts at {s:.2f}: {np.median((line + f['fade'](s) * by_season) / line):.2f} of the line's own, median of 30")
every = [f["random"][y].scaled(second_prior.season_weight(y, 2027, 8.0)) for y in f["SEASONS"]]
from openrapm import rating_line  # noqa: E402
w_line = rating_line._solve(sum(every[1:], every[0]), f["looks_at"], 1e-4)
parts = [f["augmented"](f["date"][s][y][0], f["fade"](f["date"][s][y][1]), SET)
         .scaled(second_prior.season_weight(y, 2027, 8.0)) for s in f["FIT"] for y in f["SEASONS"] if abs(y - 2027) > 1]
w27 = f["solve_early"](sum(parts[1:], parts[0]), w_line)
print("2027 early weights: " + ", ".join(f"{n[2:]} {w:+.3f}" for n, w in zip(SET, w27)))

cfg = load_config()
OUT = resolve(cfg, "outputs")
g = max(0.0, 1.0 - share_played(2027, cfg) / 0.75)
scale = json.loads((OUT / "second_prior" / "rd143_line" / "run.json").read_text())["type_scale"]
panel = in_progress_panel(cfg)
offence = panel[(panel.season == 2027) & (panel.side == "O") & (panel.possessions > 0)].drop_duplicates("player_id")
offence = offence.set_index("player_id")
types = second_prior.standardised_types(offence.reset_index(), scale)
types = types - np.average(types.to_numpy(float), axis=0, weights=offence.possessions.reindex(types.index).to_numpy())
table = pd.read_csv(OUT / "direct" / "early" / "pieces_2027.csv").set_index("player_id")
table["share piece"] = g * w27[k] * 0.7732 * types.team_possession_share.reindex(table.index)
regular = table[table.poss_off >= 250]
cols = ["player_name", "poss_off", "team_possession_share", "games_started_share", "fouls_per100_uncentred",
        "share piece", "fouls"]
print("raised most by the share piece, 250+\n" + regular.sort_values("share piece", ascending=False).head(8)[cols]
      .round(3).to_string(index=False))
print("lowered most\n" + regular.sort_values("share piece").head(8)[cols].round(3).to_string(index=False))
print(f"correlation of the share piece with the fouls piece, 250+: {regular['share piece'].corr(regular.fouls):+.2f}")

odd = [y for y in f["SEASONS"] if y % 2]
real = f["changes"](["O:twos_made_per100"], ("0.10", "0.25"), odd)
null = f["changes"](["O:shuffled_twos_made_per100"], ("0.10", "0.25"), odd)
print("\nmade twos alone, odd seasons only")
print(pd.DataFrame([dict(share=s, **f["summary"](real[s], odd), shuffled=null[s].mean()) for s in real])
      .round(4).to_string(index=False))
