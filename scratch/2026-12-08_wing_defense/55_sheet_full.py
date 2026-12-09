"""The rows of the results sheet's tab "Full build, Dec 9" after experiment 149's full build, for the owner, in plain
words: the published tables' build with Box Adj's two matchup inputs, repaired for players who barely played, beside
the published tables.  The short answer, what the build is, every season's top-rated player and WOSA leader in both,
the leaders that change, the 2025-26 top 20, the season in progress, the largest moves on defense, how far players
move by group, and what an adoption would change.

Reads outputs/csv/moves149_product.csv (leaders149.py: every player-season in both tables) and the two test tables,
wing149 and rd143, for the size beside the test build's.  The sentences that state a result are at the top, written
after the numbers were read.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/55_sheet_full.py [--payload DIR] [--draft]

Writes full_tab.json beside this script; `--payload DIR` also writes what the Sheets connector is given
(52_sheet_rebuild.py, `finish`).
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.stdout.reconfigure(encoding="utf-8")
KEYS = ["season", "player_id"]
REGULAR, SMALL, BIG, LISTED = 1000, 100, 0.5, 250
TAB = "Full build, Dec 9"
TITLE = "The full build with the two wing-defense inputs, every season from 1996-97 to 2026-27, December 9, 2026"
ANSWER = []            # written once the full build's tables were read
TERMS = [
    "Published: the ratings on the site this morning, December 9. New build: the same build with two more defense "
    "inputs in Box Adj, harder cover and turnovers forced on his own man, both padded for players who barely played. "
    "Nothing here is adopted or published.",
    "The two inputs come from the league's matchup box scores, which start in 2017-18. A season before that has "
    "neither input and is rated without them.",
    "This build is not a new test of accuracy. The within-season WOWY test and the year-over-year test were run on the "
    "test tables: the tab Repair, Dec 9 has them. This tab shows what the site would show.",
    "Top-rated player: the highest total rating of the season, in points per 100 possessions. WOSA: wins over the "
    "average of the 150 most-started players, locked at the end of the regular season.",
]
TOP_NOTE = []          # every season's top-rated player
WOSA_NOTE = []         # every season's WOSA leader
EARLY_NOTE = []        # the seasons before 2017-18
NAMES_NOTE = []        # the 2025-26 top 20
SO_FAR_NOTE = []       # 2026-27 so far
MOVES_NOTE = []        # the largest moves on defense
SPREAD_NOTE = []       # how far players move by group, and the size beside the test build's
ADOPT_NOTE = []        # what an adoption would change


def shared():
    spec = importlib.util.spec_from_file_location("sheet_rebuild", HERE / "52_sheet_rebuild.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def leader_rows(moves: pd.DataFrame, what: str) -> tuple:
    """([season, published leader, his number, new leader, his number, "changed" or ""], the seasons that change)."""
    body, changed = [], []
    for season, group in moves.groupby("season"):
        today = group.loc[group[f"{what}_today"].idxmax()]
        new = group.loc[group[f"{what}_new"].idxmax()]
        differs = today.player_id != new.player_id
        if differs:
            changed.append(int(season))
        body.append([f"{int(season) - 1}-{str(int(season))[-2:]}", today.player_name,
                     round(float(today[f"{what}_today"]), 2), new.player_name, round(float(new[f"{what}_new"]), 2),
                     "changed" if differs else ""])
    return body, changed


def spread(label: str, part: pd.DataFrame, value: str = "rating_def") -> list:
    move = (part[f"{value}_new"] - part[f"{value}_today"]).abs()
    return [label, len(part), round(float(move.median()), 3), round(float(move.quantile(0.9)), 3),
            round(float(move.max()), 3), int((move >= BIG).sum())]


def main() -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--sheet-id", type=int, default=149150)
    parser.add_argument("--payload", default="", help="a directory for the connector's values and requests")
    parser.add_argument("--draft", action="store_true", help="lay the tables out before the sentences are written")
    args = parser.parse_args()
    sheet = shared()
    written = (ANSWER, TOP_NOTE, WOSA_NOTE, EARLY_NOTE, NAMES_NOTE, SO_FAR_NOTE, MOVES_NOTE, SPREAD_NOTE, ADOPT_NOTE)
    assert args.draft or all(written), "write the sentences that state the result first"

    moves = pd.read_csv("outputs/csv/moves149_product.csv")
    moves["move_def"] = moves.rating_def_new - moves.rating_def_today
    moves["move_total"] = moves.rating_total_new - moves.rating_total_today
    label = sheet.season_label

    rows, bold, wide, heads, formats = [], [], [], [], []

    def title(text):
        bold.append(len(rows))
        wide.append(len(rows))
        rows.append([text])

    def line(text):
        wide.append(len(rows))
        rows.append([text])

    def lines(texts):
        for text in texts:
            line(text)

    def head(cells):
        heads.append(len(rows))
        rows.append(list(cells))

    def blank():
        rows.append([""])

    def table(body, pattern):
        formats.append((len(rows), len(rows) + len(body), pattern))
        rows.extend([list(r) for r in body])

    title(TITLE)
    blank()
    title("The short answer")
    lines(ANSWER)
    blank()
    title("What is compared")
    lines(TERMS)
    blank()

    title("Every season's top-rated player")
    lines(TOP_NOTE)
    head(["Season", "Published", "His rating", "New build", "His rating", "Leader"])
    body, top_changed = leader_rows(moves, "rating_total")
    table(body, "0.00")
    blank()
    title("Every season's WOSA leader")
    lines(WOSA_NOTE)
    head(["Season", "Published", "His WOSA", "New build", "His WOSA", "Leader"])
    body, wosa_changed = leader_rows(moves, "wosa")
    table(body, "0.00")
    blank()

    for what, changed, words in (("rating_total", top_changed, "rating"), ("wosa", wosa_changed, "WOSA")):
        if not changed:
            continue
        title(f"The seasons where the {'top-rated player' if what == 'rating_total' else 'WOSA leader'} changes")
        head(["Season", "Player", f"Published {words}", f"New {words}", "Defense published", "Defense new"])
        body = []
        for season in changed:
            group = moves[moves.season == season]
            pair = {int(group.loc[group[f"{what}_today"].idxmax()].player_id): 0,
                    int(group.loc[group[f"{what}_new"].idxmax()].player_id): 1}
            for player in pair:
                r = group[group.player_id == player].iloc[0]
                body.append([label(season), r.player_name, round(float(r[f"{what}_today"]), 2),
                             round(float(r[f"{what}_new"]), 2), round(float(r.rating_def_today), 2),
                             round(float(r.rating_def_new), 2)])
        table(body, "0.00")
        blank()

    title("The seasons before 2017-18, which have neither input")
    lines(EARLY_NOTE)
    head(["Seasons", "Player-seasons", "Median move, total", "Largest move, total", "Largest move, WOSA"])
    body = []
    for words, first, last in (("1996-97 to 2012-13", 1997, 2013), ("2013-14 to 2016-17", 2014, 2017)):
        part = moves[moves.season.between(first, last)]
        body.append([words, len(part), round(float(part.move_total.abs().median()), 3),
                     round(float(part.move_total.abs().max()), 3),
                     round(float((part.wosa_new - part.wosa_today).abs().max()), 3)])
    table(body, "0.000")
    blank()

    for season, least, note, words in ((2026, 0, NAMES_NOTE, "The 2025-26 top 20, either table"),
                                       (2027, LISTED, SO_FAR_NOTE,
                                        f"2026-27 so far: the top 20 of either table, {LISTED} or more offensive "
                                        f"possessions")):
        group = moves[(moves.season == season) & (moves.poss_off >= least)]
        title(words)
        lines(note)
        head(["Player", "Offense published", "Offense new", "Defense published", "Defense new", "Total published",
              "Total new"])
        table([[r.player_name, round(r.rating_off_today, 2), round(r.rating_off_new, 2), round(r.rating_def_today, 2),
                round(r.rating_def_new, 2), round(r.rating_total_today, 2), round(r.rating_total_new, 2)]
               for r in sheet.top_twenty(group).itertuples()], "0.00")
        blank()
        head([f"WOSA, {label(season)}, first ten of the new build", "WOSA published", "WOSA new", "Total published",
              "Total new"])
        table([[r.player_name, round(r.wosa_today, 2), round(r.wosa_new, 2), round(r.rating_total_today, 2),
                round(r.rating_total_new, 2)]
               for r in group.sort_values("wosa_new", ascending=False).head(10).itertuples()], "0.00")
        blank()

    title("The largest moves on defense")
    lines(MOVES_NOTE)
    for season, least in ((2026, REGULAR), (2027, LISTED)):
        group = moves[(moves.season == season) & (moves.poss_off >= least)]
        for words, ascending in (("up", False), ("down", True)):
            head([f"{label(season)}, {least:,} or more offensive possessions, {words}", "Defense published",
                  "Defense new", "Total published", "Total new", "Offensive possessions"])
            table([[r.player_name, round(r.rating_def_today, 2), round(r.rating_def_new, 2),
                    round(r.rating_total_today, 2), round(r.rating_total_new, 2), int(r.poss_off)]
                   for r in group.sort_values("move_def", ascending=ascending).head(8).itertuples()], "0.00")
            blank()

    title("How far the defense rating moves, by group of players")
    lines(SPREAD_NOTE)
    head(["Players", "Player-seasons", "Median move", "Ninetieth percentile", "Largest", "Moving 0.5 or more"])
    late = moves[moves.season.between(2018, 2026)]
    table([spread("Regulars, 1,000 or more offensive possessions, 2017-18 to 2025-26", late[late.poss_off >= REGULAR]),
           spread("100 to 999 defensive possessions, 2017-18 to 2025-26",
                  late[(late.poss_def >= SMALL) & (late.poss_def < REGULAR)]),
           spread("Under 100 defensive possessions, 2017-18 to 2025-26", late[late.poss_def < SMALL]),
           spread(f"2026-27 so far, {LISTED} or more offensive possessions",
                  moves[(moves.season == 2027) & (moves.poss_off >= LISTED)]),
           spread(f"2026-27 so far, under {LISTED} offensive possessions",
                  moves[(moves.season == 2027) & (moves.poss_off < LISTED)])], "0.000")
    blank()
    # the size beside the test build's
    test = pd.read_parquet("outputs/season_ratings_wing149.parquet")[KEYS + ["rating_def"]].merge(
        pd.read_parquet("outputs/season_ratings_rd143.parquet")[KEYS + ["rating_def"]], on=KEYS,
        suffixes=("_test", "_test_today"))
    joined = late[late.poss_off >= REGULAR].merge(test, on=KEYS)
    joined["test_move"] = joined.rating_def_test - joined.rating_def_test_today
    head(["Regulars, 2017-18 to 2025-26, move on defense", "Player-seasons", "Standard deviation", "Median size",
          "Largest", "Correlation with the test tables' move"])
    table([["This build against the published tables", len(joined), round(float(joined.move_def.std()), 3),
            round(float(joined.move_def.abs().median()), 3), round(float(joined.move_def.abs().max()), 3),
            round(float(np.corrcoef(joined.move_def, joined.test_move)[0, 1]), 3)],
           ["The test tables, repaired against today's", len(joined), round(float(joined.test_move.std()), 3),
            round(float(joined.test_move.abs().median()), 3), round(float(joined.test_move.abs().max()), 3), ""]],
          "0.000")
    blank()

    title("What an adoption would change")
    lines(ADOPT_NOTE)

    sheet.finish(rows, bold, wide, heads, formats, args.sheet_id, args.payload, tab=TAB, saved="full_tab.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
