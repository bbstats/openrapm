"""The 2025-26 names for the matchup-results read: the perimeter regulars who stand highest and lowest in one of the
traits of 41_matchup_results.py over the whole season, as rows for the results sheet.  Each row is what the files say
about the player: the trait at the event and by time, how much harder his cover is than the rest of his five, his
steals and blocks, his published defense rating and its place among the perimeter regulars.  A description, not a
new rating.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/45_names_results.py <trait> <file to write> [rows]

<trait> is a column of outputs/wing_defense/results_season/2026.parquet.  Writes a JSON list of rows and prints the
two lists.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wd  # noqa: E402

from openrapm.commands.console import use_utf8  # noqa: E402


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


m19 = _load("playoff_stoppers", "19_playoff_stoppers.py")
m41 = _load("matchup_results", "41_matchup_results.py")
SEASON = 2026
STATS = (("points", 0), ("shots", 1), ("turnovers", 2))


def standing(values: pd.Series, weight: pd.Series) -> pd.Series:
    """In standard deviations of the listed players, weighted by their defensive possessions."""
    keep = values.notna()
    mean = np.average(values[keep], weights=weight[keep])
    return (values - mean) / np.sqrt(np.average((values[keep] - mean) ** 2, weights=weight[keep]))


def main() -> int:
    use_utf8()
    pd.set_option("display.width", 280)
    trait, target = sys.argv[1], sys.argv[2]
    count = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    regulars = pd.read_parquet(wd.OUT / "regulars.parquet")
    regulars = regulars[(regulars.season == SEASON) & (regulars.group != "guards the big")].copy()
    traits = pd.read_parquet(m41.WHOLE / f"{SEASON}.parquet").set_index("player_id")
    faced = pd.read_parquet(wd.OUT / "faced" / f"{SEASON}.parquet").groupby("player_id").faced.mean()
    table = regulars.merge(traits[list(m41.TRAITS)], left_on="player_id", right_index=True, how="left")
    table["harder"] = table.creation_guarded - table.player_id.map(faced)
    table["place"] = table.rating_def.rank(ascending=False)
    table["standing"] = standing(table[trait], table.poss_def)
    table = table.dropna(subset=[trait])
    header = ["Player", "Team", "Guards",
              *[f"{name.capitalize()} taken away at the event" if name != "turnovers"
                else "Turnovers forced at the event" for name, _ in STATS],
              *[f"{name.capitalize()} taken away by time" if name != "turnovers" else "Turnovers forced by time"
                for name, _ in STATS],
              "Harder cover than the rest of his five", "Steals per 100", "Blocks per 100",
              "Published defense rating", "Place among the perimeter regulars by that rating",
              "Standard deviations above the perimeter regulars in the sorted column"]

    def rows_of(part) -> list:
        out = []
        for _, r in part.iterrows():
            out.append([r.player_name, m19.TEAMS.get(int(r.team_id), ""), r.group.replace("guards the ", "the "),
                        *[round(float(r[m41.EVENT[j]]), 2) for _, j in STATS],
                        *[round(float(r[m41.BY_TIME[j]]), 2) for _, j in STATS],
                        round(float(r.harder), 2), round(float(r.steals_per100), 2), round(float(r.blocks_per100), 2),
                        round(float(r.rating_def), 2), int(r.place), round(float(r.standing), 2)])
        return out

    high = table.sort_values(trait, ascending=False).head(count)
    low = table.sort_values(trait, ascending=True).head(count)
    rows = [[f"Highest {count} of {len(table)} perimeter regulars of 2025-26"], header, *rows_of(high), [],
            [f"Lowest {count}"], header, *rows_of(low)]
    with open(target, "w", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False)
    print(f"{trait}: {len(table)} perimeter regulars of {SEASON}; correlation with the published defense rating "
          f"{wd.weighted_corr(table[trait], table.rating_def, table.poss_def):+.2f}, with harder cover "
          f"{wd.weighted_corr(table[trait], table.harder, table.poss_def):+.2f}")
    for name, part in (("highest", high), ("lowest", low)):
        print(f"\n{name}: mean defense rating {part.rating_def.mean():+.2f}, mean place {part.place.mean():.0f}")
        print(pd.DataFrame(rows_of(part), columns=["player", "team", "guards", "pts ev", "shots ev", "tov ev",
                                                   "pts time", "shots time", "tov time", "harder", "stl", "blk",
                                                   "rating", "place", "z"]).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
