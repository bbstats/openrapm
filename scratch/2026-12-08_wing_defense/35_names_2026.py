"""The 2025-26 names: the perimeter regulars with the hardest and the easiest covers against the rest of their five
(the self-creation of the attackers he guards less that of the average attacker on the floor against him), as rows for
the results sheet.  Each row is what the files say about the player: the self-creation of the attackers he guards, the same for
the average attacker on the floor against him, the difference, his steals and blocks, his published defense rating
and its place among the perimeter regulars.  A description, not a new rating: what the held-back games say is a
number of his fifth (36, the second review), written above the table and not per player.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/35_names_2026.py <file to write>

Writes a JSON list of rows; prints the bold rows' numbers (0-based, inside the file) and the two lists.
"""
import importlib.util
import json
import sys
from pathlib import Path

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
m31 = _load("standing", "31_test_case_standing.py")
CREATION = "attackers_guarded_self_creation_per100"
SHARE = "top_self_creator_guarded_share"
SEASON = 2026
ROWS = 15
HEADER = ["Player", "Team", "Guards", CREATION, "The same for the average attacker on the floor against him",
          "Harder cover than the rest of his five: the first less the second", SHARE, "Steals per 100",
          "Blocks per 100", "Published defense rating", "Place among the perimeter regulars by that rating",
          f"Standard deviations above the league's players in {CREATION}",
          "Standard deviations above the league's players in harder cover"]


def main() -> int:
    use_utf8()
    pd.set_option("display.width", 250)
    regulars = pd.read_parquet(wd.OUT / "regulars.parquet")
    regulars = regulars[(regulars.season == SEASON) & (regulars.group != "guards the big")].copy()
    faced = pd.read_parquet(wd.OUT / "faced" / f"{SEASON}.parquet").groupby("player_id").faced.mean()
    standing = m31.season_standing(SEASON)
    table = regulars.merge(standing[[CREATION, "assignment"]].add_prefix("z_"), left_on="player_id",
                           right_index=True, how="left")
    table["faced"] = table.player_id.map(faced)
    table["harder"] = table.creation_guarded - table.faced
    table["place"] = table.rating_def.rank(ascending=False)
    table = table.dropna(subset=[f"z_{CREATION}", "creation_guarded"])

    def rows_of(part) -> list:
        out = []
        for r in part.itertuples(index=False):
            out.append([r.player_name, m19.TEAMS.get(int(r.team_id), ""), r.group.replace("guards the ", "the "),
                        round(float(r.creation_guarded), 2), round(float(r.faced), 2), round(float(r.harder), 2),
                        round(float(r.top_share), 3), round(float(r.steals_per100), 2),
                        round(float(r.blocks_per100), 2), round(float(r.rating_def), 2), int(r.place),
                        round(float(getattr(r, f"z_{CREATION}")), 2), round(float(r.z_assignment), 2)])
        return out

    heavy = table.sort_values("z_assignment", ascending=False).head(ROWS)
    light = table.sort_values("z_assignment", ascending=True).head(ROWS)
    rows, bold = [], []
    bold.append(len(rows))
    rows.append([f"The {ROWS} perimeter regulars of 2025-26 with the hardest covers against the rest of their five, "
                 f"of {len(table)}"])
    bold.append(len(rows))
    rows.append(HEADER)
    rows += rows_of(heavy)
    rows.append([])
    bold.append(len(rows))
    rows.append([f"The {ROWS} perimeter regulars of 2025-26 with the easiest covers against the rest of their "
                 "five"])
    bold.append(len(rows))
    rows.append(HEADER)
    rows += rows_of(light)
    with open(sys.argv[1], "w", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False)
    print(f"{len(rows)} rows, bold {bold}; {len(table)} perimeter regulars of {SEASON}")
    for name, part in (("heaviest", heavy), ("lightest", light)):
        print(f"\n{name}: mean defense rating {part.rating_def.mean():+.2f}, mean place {part.place.mean():.0f}")
        print(pd.DataFrame(rows_of(part), columns=["player", "team", "guards", "guarded", "faced", "harder", "share",
                                                   "stl", "blk", "rating", "place", "z guarded", "z harder"]
                           ).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
