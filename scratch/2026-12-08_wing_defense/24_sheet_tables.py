"""The owner's test cases as rows for the results sheet: one row per listed player, plain column names, rounded.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/24_sheet_tables.py <file to write>

Reads outputs/wing_defense/playoff_stoppers.csv (19) and each season's own held-back numbers
(outputs/wing_defense/playoff_stoppers_read/own_<season>.parquet); writes a JSON list of rows, the header first.
"""
import json
import sys

import pandas as pd

import wd

ROUNDS = {2: "second round", 3: "conference finals", 4: "Finals"}
HEADER = ["Season", "Team", "Player", "Guards", "Team's last round", "The top creators he guarded in the playoffs, matchup possessions on each",
          "Share of his team's matchup time on them, %", "attackers_guarded_self_creation_per100, regular season",
          "top_self_creator_guarded_share, regular season", "Steals per 100", "Blocks per 100", "Defensive rating",
          "Box-score part", "Box Adj", "Games' part", "Plain plus-minus, no box score",
          "Rating is better than this share of regulars, %", "Plain plus-minus is better than this share of regulars, %",
          "Held-back games: points per 100 better than his rating", "Standard error of that"]


def main() -> int:
    table = pd.read_csv(wd.OUT / "playoff_stoppers.csv")
    if "held_back_points_better_than_rated" not in table.columns:          # 19 writes them into the csv since noon
        own = pd.concat([pd.read_parquet(path)
                         for path in sorted((wd.OUT / "playoff_stoppers_read").glob("own_*.parquet"))],
                        ignore_index=True)
        table = table.merge(own, on=["season", "player_id"], how="left")
    table = table.sort_values(["season", "last_round", "team"], ascending=[False, False, True])
    rows = [HEADER]
    for r in table.itertuples():
        def number(value, digits=2):
            return "" if pd.isna(value) else round(float(value), digits)
        rows.append([
            f"{r.season - 1}-{str(r.season)[2:]}", r.team, r.player_name, r.group.replace("guards ", ""),
            ROUNDS.get(int(r.last_round), str(r.last_round)), r.creators_guarded,
            number(100 * r.share_of_team_time_on_them, 0), number(r.creation_guarded), number(r.top_share),
            number(r.steals_per100), number(r.blocks_per100), number(r.rating_def), number(r.box_score_part_def),
            number(r.box_adj_def), number(r.u_def), number(r.plain_def),
            number(100 * r.better_than_share_of_regulars, 0), number(100 * r.plain_better_than_share_of_regulars, 0),
            number(r.held_back_points_better_than_rated, 1), number(r.held_back_standard_error, 1)])
    with open(sys.argv[1], "w", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False)
    print(f"{len(rows) - 1} players, {table.season.nunique()} seasons")
    parts = table.assign(wing=table.group != "guards the big")
    for name, rows_ in (("all listed", parts), ("wings", parts[parts.wing]), ("guard the big", parts[~parts.wing])):
        print(f"{name}: {len(rows_)} players, rating {rows_.rating_def.mean():+.2f}, box-score part "
              f"{rows_.box_score_part_def.mean():+.2f}, Box Adj {rows_.box_adj_def.mean():+.2f}, games' part "
              f"{rows_.u_def.mean():+.2f}, plain plus-minus {rows_.plain_def.mean():+.2f}, better than "
              f"{100 * rows_.better_than_share_of_regulars.mean():.0f}% by rating and "
              f"{100 * rows_.plain_better_than_share_of_regulars.mean():.0f}% by plain plus-minus, own held-back "
              f"{rows_.held_back_points_better_than_rated.mean():+.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
