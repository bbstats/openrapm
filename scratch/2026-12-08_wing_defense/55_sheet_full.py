"""The rows of the results sheet's tab "Full build, Dec 9" after experiment 149's full build, for the owner, in plain
words: the published tables' build with Box Adj's two matchup inputs, repaired for players who barely played, beside
the published tables.  The short answer, what the build is, every season's top-rated player and WOSA leader in both,
the leaders that change, the 2025-26 top 20, the season in progress, the largest moves on defense, how far players
move by group, and what the adoption changed.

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
ANSWER = [
    'Nothing at the top changes. In all 31 seasons the top-rated player is the same player in the new build as before it, and so is the WOSA leader.',
    'The seasons before 2017-18 keep their numbers on the site. In this build nothing moves through 2012-13, and from 2013-14 to 2016-17 no rating moves more than 0.013 points per 100; those small moves were not published.',
    "From 2017-18 on a regular's defense rating moves by a median of 0.10 points per 100 and by 0.59 at most. Offense moves 0.05 at most. The moves match the test tables: the two sets correlate 0.97.",
    'Nobody who barely played moves much. Of the 518 player-seasons under 100 defensive possessions from 2017-18 to 2026-27, none moves 0.5 or more on defense, and the largest move is 0.33.',
    "Who moves: defenders who take the other team's main scorer rise, and big men and scorers with easy covers fall. Toumani Camara's 2025-26 defense goes from 0.60 to 1.17. Donovan Clingan's goes from 3.55 to 3.12.",
    'Early in a season the change helps too. With each season from 2017-18 to 2025-26 rated from its first 10%, 25% and 50% of games and scored on the rest, the within-season WOWY error is 0.250, 0.152 and 0.200 lower than with the method before it, better in 9, 8 and 8 of the 9 seasons.',
    'You adopted this on December 9 and it was published that afternoon: the site shows this build for 2017-18 to 2025-26, and each morning rates 2026-27 the same way. The evidence that the change is more accurate is the test on the tab Repair, Dec 9: the within-season WOWY error is 0.106 lower over 2017-18 to 2025-26, better in 9 of 9 seasons, and nothing is gained year over year.',
]
TERMS = [
    "Published: the ratings the site showed on the morning of December 9, before the change. New build: the same build with two more defense "
    "inputs in Box Adj, harder cover and turnovers forced on his own man, both padded for players who barely played. "
    "The site has shown the new build from 2017-18 on since that afternoon.",
    "The two inputs come from the league's matchup box scores, which start in 2017-18. A season before that has "
    "neither input and is rated without them.",
    "This build is not a new test of accuracy. The within-season WOWY test and the year-over-year test were run on the "
    "test tables: the tab Repair, Dec 9 has them. This tab shows what changed on the site.",
    "Top-rated player: the highest total rating of the season, in points per 100 possessions. WOSA: wins over the "
    "average of the 150 most-started players, locked at the end of the regular season.",
]
TOP_NOTE = [
    "The same player leads both tables in all 31 seasons. The largest move of a leader's rating is Wembanyama's in 2025-26, 9.70 to 9.42.",
]
WOSA_NOTE = [
    "The same player leads both tables in all 31 seasons. The largest move of a leader's WOSA is Jokić's in 2025-26, 14.21 to 13.82.",
]
EARLY_NOTE = [
    'Every player of these seasons. The two inputs do not exist before 2017-18, so these seasons are rated without them. From 2013-14 to 2016-17 the shrink reads nearby seasons that do have them, which moves a rating by 0.013 at most.',
    'You adopted on December 9: these seasons keep the rows the site had.',
]
NAMES_NOTE = [
    'The first nine are the same players in the same order, and nobody on the list moves 0.5. One player changes at the bottom: Ajay Mitchell, 3.70 to 3.68, comes in for Jalen Duren, 3.83 to 3.65.',
]
SO_FAR_NOTE = [
    "Through the games of December 8, 339 of the season's 1,230. The first eight are the same players. Alex Caruso, 2.77 to 3.36, and Franz Wagner, 3.17 to 3.44, come in for Day'Ron Sharpe, 3.60 to 3.33, and Deni Avdija, 3.42 to 3.27. Caruso's is the one move of 0.5 or more on this list.",
]
MOVES_NOTE = [
    "The largest rises are defenders who take the other team's main scorer. The largest falls are big men and scorers with easy covers.",
    'In 2026-27 the moves are as large as in a finished season though a quarter of it is played. Early in a season a rating leans more on its box-score side, so a change there moves it further: among players with 750 or more offensive possessions so far the median move on defense is 0.13, against 0.10 for a regular of a finished season.',
]
SPREAD_NOTE = [
    "The size of the move on defense from the published rating, by group of players. The second table sets this build's moves beside the test tables' moves for the same 3,321 regulars.",
]
EARLY_SEASON_NOTE = [
    'The site rates 2026-27 every morning from the games played so far, so the change was also tested the way the site rates a season in progress. Each season is rated from its games up to the day that share of its regular season had been played, once by the method the site used until December 9 and once with the two inputs. Each rating is then scored on the rest of that season by the within-season WOWY test. A lower error is better.',
    'The error is lower with the two inputs at every share: 0.250 lower at 10%, 0.152 at 25% and 0.200 at 50%. For whole seasons it is 0.106 lower. Two of the 27 readings are worse: 2024-25 at 25%, by 0.081, and 2019-20 at 50%, by 0.043.',
    'For scale: building the earlier method a second time with nothing changed moves this error by 0.006 at 10% and by 0.023 at 25%. The early-season fix published on December 2 lowered it by 0.410 at 10% and 0.309 at 25%.',
    'Nine seasons with one reading each is a thin test. It shows no harm early in a season. It does not show that the gain is larger early than late.',
]
ADOPT_NOTE = [
    "The site's ratings and WOSA from 2017-18 on are the new build's. The seasons before 2017-18 keep the rows they had.",
    "The morning job rates 2026-27 with the two inputs every day. It downloads the league's matchup box scores each morning. A game the league has not processed by then is left out of the two inputs until the next morning.",
    "In a player's Detail view the change shows in the Box score column, not in Box Adj: the code counts both inputs as the player's own numbers. Example: Camara's 2025-26 Box Adj on defense is -0.05 in the published table and -0.06 here, while his defense rating goes from 0.60 to 1.17.",
    "The Power table's weights were fitted on earlier ratings and have not been fitted again on the new ones. A refit is your call.",
    'Left as it is: a little of the turnovers-forced under-rating remains after the change, 0.12 points per 100 for each standard deviation, down from 0.19 before it. The tab Repair, Dec 9 has it.',
    'Not addressed by this change: the study found big men rated about 0.5 too low on defense on games the rating never saw. Regulars 6-9 and over move down by 0.03 on average over 2017-18 to 2025-26, which is nothing, and down by 0.12 in 2025-26, where 56% of them fall 0.1 or more.',
]
CUTS = (10, 25, 50)


def shared():
    spec = importlib.util.spec_from_file_location("sheet_rebuild", HERE / "52_sheet_rebuild.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def leader_rows(moves: pd.DataFrame, what: str) -> tuple:
    """([season, published leader, his number, new leader, his number, "changed" or "same"], the seasons that
    change)."""
    body, changed = [], []
    for season, group in moves.groupby("season"):
        today = group.loc[group[f"{what}_today"].idxmax()]
        new = group.loc[group[f"{what}_new"].idxmax()]
        differs = today.player_id != new.player_id
        if differs:
            changed.append(int(season))
        body.append([f"{int(season) - 1}-{str(int(season))[-2:]}", today.player_name,
                     round(float(today[f"{what}_today"]), 2), new.player_name, round(float(new[f"{what}_new"]), 2),
                     "changed" if differs else "same"])
    return body, changed


def early_rows() -> list:
    """[share, today's error, the two inputs' error, change, standard error, seasons better] for each share of a
    season, from check 151 on the season-so-far folds of 2018-2026 (early149.sh)."""
    body = []
    for cut in CUTS:
        frame = pd.read_csv(f"outputs/csv/wowy_wing149_cut{cut}_seasons.csv").drop_duplicates(
            ["system", "season", "stage", "slice"])
        errors = frame[(frame.stage == "step4") & (frame.slice == "all")].pivot(
            index="season", columns="system", values="error")
        assert len(errors) == 9, len(errors)
        diff = errors["new"] - errors["today"]
        body.append([f"First {cut}% of the season", round(float(errors["today"].mean()), 3),
                     round(float(errors["new"].mean()), 3), round(float(diff.mean()), 3),
                     round(float(diff.std(ddof=1) / np.sqrt(len(diff))), 3), int((diff < 0).sum())])
    return body


def early_by_season() -> list:
    """[season, the change at each share, the change for the whole season] for 2018-2026: the two inputs' error less
    the published method's, the shipped stage on every stint (check 151; the whole season is the test build's)."""
    columns = []
    for name, new, today in [(f"wing149_cut{cut}", "new", "today") for cut in CUTS] + [("wing149", "wing149",
                                                                                         "rd143")]:
        frame = pd.read_csv(f"outputs/csv/wowy_{name}_seasons.csv").drop_duplicates(
            ["system", "season", "stage", "slice"])
        errors = frame[(frame.stage == "step4") & (frame.slice == "all") & frame.season.between(2018, 2026)].pivot(
            index="season", columns="system", values="error")
        assert len(errors) == 9, (name, len(errors))
        columns.append(errors[new] - errors[today])
    table = pd.concat(columns, axis=1)
    return [[f"{int(season) - 1}-{str(int(season))[-2:]}", *[round(float(v), 3) for v in row]]
            for season, row in zip(table.index, table.to_numpy())]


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
    written = (ANSWER, TOP_NOTE, WOSA_NOTE, EARLY_NOTE, NAMES_NOTE, SO_FAR_NOTE, MOVES_NOTE, SPREAD_NOTE,
               EARLY_SEASON_NOTE, ADOPT_NOTE)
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

    title("Early in a season: each season from 2017-18 to 2025-26 rated from its first part, scored on the rest")
    lines(EARLY_SEASON_NOTE)
    head(["Games the rating saw", "Error, published method", "Error, with the two inputs", "Change",
          "Standard error", "Seasons better, of 9"])
    table(early_rows(), "0.000")
    blank()
    head(["Change by season", "First 10%", "First 25%", "First 50%", "Whole season"])
    table(early_by_season(), "0.000")
    blank()

    title("What the adoption changed")
    lines(ADOPT_NOTE)

    sheet.finish(rows, bold, wide, heads, formats, args.sheet_id, args.payload, tab=TAB, saved="full_tab.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
