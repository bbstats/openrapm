"""What "turnovers forced at the event" stands beside, among the perimeter regulars of 2018-2026: its correlation
with the box score's steals and their two kinds, the hustle counts, fouls, blocks, height, harder cover, the other
at-the-event traits and the published defense rating with its parts; then how much of its spread steals, deflections
and charges drawn account for together.  A description from whole-season files, for reading the held-back result of
42_results_lean.py; nothing here is scored on held-back games.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/48_turnover_reads.py

Writes outputs/wing_defense/turnover_reads.csv.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wd  # noqa: E402


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


m41 = _load("matchup_results", "41_matchup_results.py")
TURNOVERS, SHOTS, POINTS = m41.EVENT[2], m41.EVENT[1], m41.EVENT[0]
TIMED = m41.BY_TIME[2]
BESIDE = ("steals_per100", "bad_pass_steals_per100", "lost_ball_steals_per100", "deflections_vs_league_avg",
          "charges_drawn_vs_league_avg", "loose_balls_recovered_vs_league_avg", "contested_twos_vs_league_avg",
          "contested_threes_vs_league_avg", "fouls_per100", "blocks_per100", "def_rebounds_per100", "height_in",
          "games_started_share", "harder", SHOTS, POINTS, TIMED, "rating_def", "prior_def", "box_adj_def", "u_def")
EXPLAIN = {"steals": ["steals_per100"],
           "steals, deflections and charges drawn": ["steals_per100", "deflections_vs_league_avg",
                                                     "charges_drawn_vs_league_avg"],
           "those and fouls, blocks, height": ["steals_per100", "deflections_vs_league_avg",
                                               "charges_drawn_vs_league_avg", "fouls_per100", "blocks_per100",
                                               "height_in"],
           "those and shots charged at the event": ["steals_per100", "deflections_vs_league_avg",
                                                    "charges_drawn_vs_league_avg", "fouls_per100", "blocks_per100",
                                                    "height_in", SHOTS]}


def within_season(frame: pd.DataFrame, column: str) -> pd.Series:
    """The column less its season's possession-weighted mean."""
    mean = frame.groupby("season").apply(lambda g: np.average(g[column], weights=g.poss_def), include_groups=False)
    return frame[column] - frame.season.map(mean)


def main() -> int:
    pd.set_option("display.width", 200)
    regulars = pd.read_parquet(wd.OUT / "regulars.parquet")
    parts = []
    for season in range(2018, 2027):
        traits = pd.read_parquet(m41.WHOLE / f"{season}.parquet").set_index("player_id")[list(m41.TRAITS)]
        faced = pd.read_parquet(wd.OUT / "faced" / f"{season}.parquet").groupby("player_id").faced.mean()
        mine = regulars[regulars.season == season].merge(traits, left_on="player_id", right_index=True, how="left")
        mine["harder"] = mine.creation_guarded - mine.player_id.map(faced)
        parts.append(mine)
    table = pd.concat(parts, ignore_index=True)
    rows = []
    for label, part in (("perimeter regulars", table[table.group != "guards the big"]),
                        ("regulars who guard the big", table[table.group == "guards the big"]),
                        ("all regulars", table)):
        part = part.dropna(subset=[TURNOVERS, *BESIDE]).copy()
        centered = {c: within_season(part, c) for c in (TURNOVERS, *BESIDE)}
        for other in BESIDE:
            rows.append(dict(among=label, kind="correlation", beside=other.replace("matchup_", ""), players=len(part),
                             value=wd.weighted_corr(centered[TURNOVERS], centered[other], part.poss_def)))
        y = centered[TURNOVERS].to_numpy(float)
        root = np.sqrt(part.poss_def.to_numpy(float))
        for name, columns in EXPLAIN.items():
            x = np.column_stack([centered[c].to_numpy(float) for c in columns])
            fitted = x @ np.linalg.lstsq(x * root[:, None], y * root, rcond=None)[0]
            share = 1.0 - np.sum(part.poss_def * (y - fitted) ** 2) / np.sum(part.poss_def * y ** 2)
            rows.append(dict(among=label, kind="share of spread accounted for", beside=name, players=len(part),
                             value=share))
    out = pd.DataFrame(rows)
    out.to_csv(wd.OUT / "turnover_reads.csv", index=False)
    wide = out.pivot_table(index=["kind", "beside"], columns="among", values="value", sort=False)
    print(f"{TURNOVERS}, whole seasons 2018-2026, every column less its season's mean, weighted by defensive "
          f"possessions; players: {out.groupby('among').players.first().to_dict()}")
    print(wide.round(2).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
