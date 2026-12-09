"""The rows of the results sheet's tab "Two inputs tested" after experiment 147's rebuild (`wing147b`, `product147b`),
for the owner, in plain words: the short answer, the two inputs, the tests, the by-season result, whether the study's
under-rating is gone, which input carries what, the 2025-26 top 20, the largest moves on defense, the mean move by
height, the seasons before 2018 in the first build and in the repaired one, and the full build against the published
tables (every season's top-rated player and WOSA leader from 2017-18 on, the 2026-27 top 20).  It replaces
51_sheet_experiment.py's rows, which were the first build's.

Reads outputs/csv/wowy_wing147b_eras.csv and wowy_wing147b_seasons.csv (check 151), outputs/yoy_<tag>.parquet for
wing147b, matched147b, noise_rd143, cover147b and turnovers147b (check 63; the last two are teamshift147.py's made-up
tables), outputs/wing_defense/lean147_seasons.csv (lean147.py on the first build's folds, which samefolds147b.py shows
are the rebuild's for 2018-2026), outputs/wing_defense/results_screen.csv (43_results_screen.py),
outputs/csv/moves147b.csv and defense_moves147b_2026.csv (leaders147.py --new wing147b --out 147b),
outputs/csv/moves147.csv (the first build's) and the season panel's heights.  With the full build it reads the names
from the full tables instead: outputs/csv/moves147b_product.csv (leaders147b.py) and
outputs/csv/defense_moves147b_full_2026.csv (leaders147.py --new product147b --today product --out 147b_full).
The sentences that state a result are at the top, written after the numbers were read.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/52_sheet_rebuild.py [--no-product] [--payload DIR]

Writes experiment_tab.json beside this script: the rows and the formatting requests.  `--no-product` leaves the full
build's sections out and reads the names from the test tables, for a look before that build is done.  `--payload DIR`
also writes what the Sheets connector is given, in order: requests_before.json (unmerge and clear the old layout's
formats), values_<first row>.json (the rows, a label that Sheets would read as a number or a date given a leading
apostrophe), requests_after_<n>.json (bold, merged sentences, number formats, widths, heights).
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.stdout.reconfigure(encoding="utf-8")
TAB = "Two inputs tested"
GRID_ROWS, WIDTH = 200, 8        # the tab's grid as get_spreadsheet read it, 2026-12-08
PER_LINE = 150                   # characters of a sentence merged across the tab's eight columns
CHUNK = 50                       # rows in one call of the connector
LIKE_A_NUMBER = re.compile(r"^\d[\d\-/.]*$")
NAME = "wing147b"
TITLE = "The two wing-defense inputs in a real build, December 8, 2026"
ANSWER = [
    "1. The repaired build passes the within-season WOWY test. Over 2018-2026 the error falls 0.108, which is 4.4 "
    "standard errors, and 8 of the 9 seasons are better. The quick screen had read 0.085.",
    "2. Seasons before 2018 are back to today's ratings. Through 2011-12 they are identical. In 2012-13 to 2016-17 the "
    "largest move is 0.009, because the shrink reads the 8 nearest seasons. The first build had moved 123 regulars by "
    "0.1 or more. The published numbers for seasons before 2018 would stay exactly as they are.",
    "3. The year-over-year test does not improve. Only 16 of its 56 readings use ratings from 2018 on, so only those "
    "can move. On them the team-game error is 0.038 worse and the stint error 0.028 better. Neither is clearly "
    "beyond chance: a rebuild with nothing changed moves the same 16 readings by 0.025 and 0.041. It passes the line "
    "set beforehand, which was not worse by 2 standard errors over all 56: it reads 1.5, and 1.9 with both tables at "
    "the same width.",
    "4. The under-rating the study found is gone for harder cover: 0.16 before, 0.02 after. For turnovers forced it is "
    "halved: 0.19 before, 0.09 after.",
    "5. Harder cover carries most of the gain: 0.065 of the pair's 0.085 in the quick screen. A rough split of each "
    "player's move puts the worse team-game reading with turnovers forced: 0.044 worse for its part, 0.001 for "
    "harder cover's. Only a build with harder cover alone would settle it. That takes about 3 hours.",
]
PRODUCT_ANSWER = []      # sentence 6, written once the full build's tables were read
TERMS = [
    "Harder cover: how much more his own man creates his own shot than the average attacker on the floor against "
    "him, per 100 possessions. In the code: attackers_guarded_self_creation_over_faced_per100.",
    "Turnovers forced on his own man: the turnovers of the players he guarded while he guarded them, less what those "
    "players' turnover rates against everyone else predict, per 100 matchup possessions. In the code: "
    "matchup_turnovers_forced_per100.",
    "Both come from the league's per-game matchup box scores, which start in 2017-18. Both feed Box Adj on the "
    "defense end only. A season before 2017-18 has neither, so its Box Adj is fitted without them and is today's.",
    "Within-season WOWY test: ratings fitted on three quarters of a season's games are scored on the quarter held "
    "back. Year-over-year test: one season's ratings predict the seasons before and after. Below 0 is better in "
    "every table.",
]
TESTS_NOTE = [
    "Change is the new build's error less today's. Nothing-changed rebuild is the same reading for a rebuild of "
    "today's ratings with nothing changed, which shows how large a reading can be by chance.",
    "Widths matched: each side of the new ratings is rescaled to today's spread before scoring, so a wider or "
    "narrower table is not what is being scored. The 40 readings that use ratings from before 2018 cannot move, so "
    "the rows over all 56 give no count of readings better.",
    "In the two rows before 2017 the count is of seasons whose error differs at all. Through 2011-12 the ratings are "
    "identical, so there is nothing to count, and no standard error is given.",
]
LEAN_NOTE = [
    "Under-rated by: what the held-back games say a defender one standard deviation higher in the trait is worth "
    "beyond his rating, in points per 100. A season's Box Adj weights are fitted on other seasons, so its own "
    "held-back games did not set them.",
    "The defense target is what the defense rating is fitted to: points allowed with opponent threes priced at the "
    "shooter's expected rate.",
]
WHICH_NOTE = [
    "Quick screen is each input's own reading on the within-season WOWY test before any build. Only the pair was "
    "built.",
    "The year-over-year columns for one input alone come from a made-up table: today's ratings plus the part of each "
    "player's move on defense that follows that input. They are rough. A real build of harder cover alone would be "
    "exact.",
]
# the names from the test tables (--no-product), built the way every experiment is compared
NAMES_NOTE = [
    "The same 20 players are the top 20 in both tables and the first seven keep their order. No top-20 player moves "
    "0.5. These are the test tables, built the way every experiment is compared.",
]
MOVES_NOTE = [
    "Regulars of 1,000 or more defensive possessions in 2025-26. The largest rises are guards and wings who take the "
    "other team's main scorer. Twelve of the fifteen largest falls are big men, whose own man creates least.",
]
HEIGHT_NOTE = [
    "Mean move on defense among regulars, weighted by possessions. Over the nine seasons the move is inside each "
    "height group, from the easy covers to the hard ones. 2025-26 is the season where big men give up most.",
]
# the same three from the full tables, each written once the full build's numbers were read
NAMES_NOTE_FULL = []
MOVES_NOTE_FULL = []
HEIGHT_NOTE_FULL = []
EARLY_NOTE = [
    "Regulars of 1,000 or more defensive possessions, 1996-97 to 2016-17, in the test tables. Neither input exists "
    "in these seasons, so a move there has no data behind it.",
    "The cause in the first build: a season's Box Adj weights are fitted on the other seasons, nearer ones counting "
    "more. For 2014-15 those are mostly seasons from 2018 on, where the old weights shift to make room for the two "
    "inputs, and 2014-15 got the shifted weights without the inputs.",
    "The repair you chose: a season that lacks an input is fitted without it. Its Box Adj is then today's to 13 "
    "decimal places. What is left in 2012-13 to 2016-17 comes from the shrink, which sets how much of Box Adj to "
    "keep from the 8 nearest seasons, and four of those are from 2018 on.",
]
LEADERS_NOTE = []        # written once the full build's tables were read
SO_FAR_NOTE = []         # written once the full build's tables were read
MEASURES = {"tg": "team-game", "mse": "stint"}
FIRST_WITH_INPUTS = 2018
SAME_ERROR = 1e-9                # two builds' within-season errors closer than this are one number


def yoy(tag: str, name: str | None = None) -> pd.DataFrame:
    """One row a reading: the candidate's error less the incumbent's, with the predicting season."""
    name = name or tag
    frame = pd.read_parquet(f"outputs/yoy_{tag}.parquet")
    frame = frame[(frame.split == "all") & (frame.group == "all")].copy()
    frame["train"] = frame.train.astype(int)
    frame[["name", "direction"]] = frame.system.str.split(":", expand=True)
    keys = ["held_out", "train", "direction"]
    return (frame[frame.name == name].set_index(keys)[list(MEASURES)]
            - frame[frame.name == "incumbent"].set_index(keys)[list(MEASURES)]).reset_index()


def reading(diff: pd.DataFrame, column: str, late: bool) -> tuple:
    """(mean change, in standard errors, readings better, readings).  The 16 readings of 2018 on: the standard
    error over scored seasons, since two readings of one scored season share its games.  All 56: check 63's own
    paired z over the readings, the one the registered line is stated on."""
    part = diff[diff.train >= FIRST_WITH_INPUTS] if late else diff
    if late:
        seasons = part.groupby("held_out")[column].mean()
        in_se = seasons.mean() / (seasons.std(ddof=1) / np.sqrt(len(seasons)))
    else:
        in_se = part[column].mean() / (part[column].std(ddof=1) / np.sqrt(len(part)))
    return float(part[column].mean()), float(in_se), int((part[column] < 0).sum()), len(part)


def season_label(season: int) -> str:
    return f"{season - 1}-{str(season)[-2:]}"


def runs(indices) -> list:
    """Row numbers as [first, one past last] pairs of consecutive rows."""
    out = []
    for k in sorted(set(indices)):
        if out and out[-1][1] == k:
            out[-1][1] = k + 1
        else:
            out.append([k, k + 1])
    return out


def top_twenty(group: pd.DataFrame) -> pd.DataFrame:
    """Every player in either table's top 20 by rating, in the new table's order."""
    group = group.copy()
    group["rank_today"] = group.rating_total_today.rank(ascending=False)
    group["rank_new"] = group.rating_total_new.rank(ascending=False)
    return group[(group.rank_today <= 20) | (group.rank_new <= 20)].sort_values("rank_new")


def main() -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--sheet-id", type=int, default=147147)
    parser.add_argument("--no-product", action="store_true")
    parser.add_argument("--payload", default="", help="a directory for the connector's values and requests")
    args = parser.parse_args()
    full = not args.no_product
    eras = pd.read_csv(f"outputs/csv/wowy_{NAME}_eras.csv")
    eras = eras[(eras.stage == "step4") & (eras.slice == "all")].set_index(["system", "era"])
    seasons = pd.read_csv(f"outputs/csv/wowy_{NAME}_seasons.csv")
    seasons = seasons[(seasons.stage == "step4") & (seasons.slice == "all")].pivot(index="season", columns="system",
                                                                                  values="error")
    change = pd.DataFrame({"new": seasons[NAME] - seasons.rd143, "noise": seasons.noise_rd143 - seasons.rd143})
    late = change.loc[FIRST_WITH_INPUTS:2026]
    built, matched, noise = yoy(NAME), yoy("matched147b"), yoy("noise_rd143")
    cover, turnovers = yoy("cover147b"), yoy("turnovers147b")
    lean = pd.read_csv("outputs/wing_defense/lean147_seasons.csv")
    screen = pd.read_csv("outputs/wing_defense/results_screen.csv").set_index("added")
    test_moves = pd.read_csv("outputs/csv/moves147b.csv")
    first_moves = pd.read_csv("outputs/csv/moves147.csv")
    if full:
        assert all((PRODUCT_ANSWER, NAMES_NOTE_FULL, MOVES_NOTE_FULL, HEIGHT_NOTE_FULL, LEADERS_NOTE, SO_FAR_NOTE)), \
            "write the full build's sentences first"
        moves = pd.read_csv("outputs/csv/moves147b_product.csv")
        moves["change_def"] = moves.rating_def_new - moves.rating_def_today
        moves["change_total"] = moves.rating_total_new - moves.rating_total_today
        defense = pd.read_csv("outputs/csv/defense_moves147b_full_2026.csv")
        names_note, moves_note, height_note = NAMES_NOTE_FULL, MOVES_NOTE_FULL, HEIGHT_NOTE_FULL
        today_word = "published"
    else:
        moves, defense = test_moves, pd.read_csv("outputs/csv/defense_moves147b_2026.csv")
        names_note, moves_note, height_note = NAMES_NOTE, MOVES_NOTE, HEIGHT_NOTE
        today_word = "today"

    rows, bold, wide, heads, formats = [], [], [], [], []

    def title(text):
        bold.append(len(rows))
        wide.append(len(rows))
        rows.append([text])

    def line(text):
        wide.append(len(rows))
        rows.append([text])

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
    for text in ANSWER + (PRODUCT_ANSWER if full else []):
        line(text)
    blank()
    title("The two inputs and the two tests")
    for text in TERMS:
        line(text)
    blank()

    title("The tests")
    head(["Test", "Seasons or readings", "Change", "In standard errors", "Better", "Out of", "Nothing-changed rebuild"])
    se = late.new.std(ddof=1) / np.sqrt(len(late))
    body = [["Within-season WOWY", "2018-2026, the seasons with the inputs", round(late.new.mean(), 3),
             round(late.new.mean() / se, 2), int((late.new < 0).sum()), len(late), round(late.noise.mean(), 3)]]
    for era in ("1997-2006", "2007-2016", "2017-2026"):
        mine, control = eras.loc[(NAME, era)], eras.loc[("noise_rd143", era)]
        first, last = (int(v) for v in era.split("-"))
        if last < FIRST_WITH_INPUTS:    # no season here has the inputs: count the seasons whose error differs at all
            moved = change.loc[first:last].new
            moved = moved[moved.abs() > SAME_ERROR]
            body.append(["Within-season WOWY", f"{era}, no season has the inputs", round(mine.mean_change, 3), "",
                         int((moved < 0).sum()), len(moved), round(control.mean_change, 3)])
        else:
            body.append(["Within-season WOWY", era, round(mine.mean_change, 3), round(mine.z, 2),
                         int(mine.seasons_better), int(mine.seasons), round(control.mean_change, 3)])
    for label, diff, is_late in (("the 16 readings from 2018 on", built, True),
                                 ("the 16 readings from 2018 on, widths matched", matched, True)):
        for column, measure in MEASURES.items():
            mean, in_se, better, count = reading(diff, column, is_late)
            body.append([f"Year over year, {measure} error", label, round(mean, 3), round(in_se, 2), better, count,
                         round(reading(noise, column, is_late)[0], 3) if diff is built else ""])
    for label, diff in (("all 56 readings", built), ("all 56 readings, widths matched", matched)):
        mean, in_se, _, _ = reading(diff, "tg", False)
        body.append(["Year over year, team-game error", label, round(mean, 3), round(in_se, 2), "", "",
                     round(reading(noise, "tg", False)[0], 3) if diff is built else ""])
    table(body, "0.000")
    for text in TESTS_NOTE:
        line(text)
    blank()

    title("Within-season WOWY by season")
    head(["Season", "Change", "Nothing-changed rebuild"])
    table([[season_label(s), round(float(r.new), 3), round(float(r.noise), 3)] for s, r in late.iterrows()], "0.000")
    blank()

    title("Is the under-rating the study found gone?")
    head(["Miss scored on", "Trait", "Under-rated by, today", "Standard error", "Seasons above 0, of 9",
          "Under-rated by, new build", "Standard error", "Seasons above 0, of 9"])
    lean = lean[lean.run == "width free"]
    body = []
    for stage in ("defense target", "as scored"):
        for model, what, label in (("alone", "assignment", "Harder cover"),
                                   ("alone", "matchup_turnovers_forced_per100", "Turnovers forced on his own man"),
                                   ("perimeter and big", "matchup_turnovers_forced_per100.perimeter",
                                    "Turnovers forced, perimeter defenders only")):
            part = lean[(lean.stage == stage) & (lean.model == model) & (lean.what == what)]
            record = ["The defense target" if stage == "defense target" else "Points as scored", label]
            for arm in ("today", "new"):
                v = part[part.arm == arm].set_index("season").value
                record += [round(v.mean(), 3), round(v.std(ddof=1) / np.sqrt(len(v)), 3), int((v > 0).sum())]
            body.append(record)
    table(body, "0.000")
    for text in LEAN_NOTE:
        line(text)
    blank()

    title("Which input carries what")
    head(["Input", "Within-season, quick screen", "Within-season, built", "Year over year team-game, 16 readings",
          "Readings better, of 16", "Year over year stint, 16 readings", "Readings better, of 16"])
    body = []
    for label, key, diff in (("Harder cover alone", "assignment, defense", cover),
                             ("Turnovers forced alone", "turnovers_forced, defense", turnovers),
                             ("The pair", "turnovers_forced and assignment, defense", built)):
        team, stint = reading(diff, "tg", True), reading(diff, "mse", True)
        body.append([label, round(float(screen.loc[key, "change"]), 3),
                     round(late.new.mean(), 3) if label == "The pair" else "", round(team[0], 3), team[2],
                     round(stint[0], 3), stint[2]])
    table(body, "0.000")
    for text in WHICH_NOTE:
        line(text)
    blank()

    title("2025-26 top 20")
    for text in names_note:
        line(text)
    head(["Player", f"Offense {today_word}", "Offense new", f"Defense {today_word}", "Defense new",
          f"Total {today_word}", "Total new", "Change"])
    table([[r.player_name, round(r.rating_off_today, 2), round(r.rating_off_new, 2), round(r.rating_def_today, 2),
            round(r.rating_def_new, 2), round(r.rating_total_today, 2), round(r.rating_total_new, 2),
            round(r.change_total, 2)] for r in top_twenty(moves[moves.season == 2026]).itertuples()], "0.00")
    blank()

    guarded, forced = "attackers_guarded_self_creation_over_faced_per100", "matchup_turnovers_forced_per100"
    for label, part in (("2025-26: the 15 largest rises on defense", defense.head(15)),
                        ("2025-26: the 15 largest falls on defense", defense.tail(15).iloc[::-1])):
        title(label)
        if "rises" in label:
            for text in moves_note:
                line(text)
        head(["Player", f"Defense {today_word}", "Defense new", "Change", "Harder cover",
              "Turnovers forced on his own man", "Defensive possessions"])
        table([[r.player_name, round(r.rating_def_today, 2), round(r.rating_def_new, 2), round(r.change_def, 2),
                round(getattr(r, guarded), 2), round(getattr(r, forced), 2), int(r.poss_def)]
               for r in part.itertuples()], "0.00")
        blank()

    title("Mean move on defense by height")
    for text in height_note:
        line(text)
    head(["Height", "Regulars, 2025-26", "Mean move, 2025-26", "Regulars, 2018-2026", "Mean move, 2018-2026"])
    panel = pd.read_parquet("outputs/season_panel.parquet", columns=["season", "player_id", "side", "height_in"])
    panel = panel[panel.side == "O"].drop_duplicates(["season", "player_id"])
    tall = moves.merge(panel[["season", "player_id", "height_in"]], on=["season", "player_id"], how="left")
    tall = tall[tall.season.between(FIRST_WITH_INPUTS, 2026) & (tall.poss_def >= 1000)].dropna(
        subset=["height_in"]).copy()
    tall["height"] = pd.cut(tall.height_in, [0, 76.5, 80.5, 100], labels=["6-4 and under", "6-5 to 6-8", "6-9 and over"])
    body = []
    for name in ("6-9 and over", "6-5 to 6-8", "6-4 and under"):
        record = [name]
        for part in (tall[tall.season == 2026], tall):
            mine = part[part.height == name]
            record += [len(mine), round(float(np.average(mine.change_def, weights=mine.poss_def)), 2)]
        body.append(record)
    table(body, "0.00")
    blank()

    title("Seasons before 2018: the first build and the repaired one")
    for text in EARLY_NOTE:
        line(text)
    head(["Seasons", "Regulars", "Largest move on defense, first build", "Moved 0.1 or more, first build",
          "Largest move on defense, repaired", "Moved 0.1 or more, repaired"])
    body = []
    for first, last in ((1997, 2012), (2013, 2017)):
        record = [f"{first - 1}-{str(first)[-2:]} to {last - 1}-{str(last)[-2:]}"]
        for k, frame in enumerate((first_moves, test_moves)):
            part = frame[frame.season.between(first, last) & (frame.poss_def >= 1000)]
            size = part.change_def.abs()
            record += ([len(part)] if k == 0 else []) + [round(float(size.max()), 3), int((size >= 0.1).sum())]
        body.append(record)
    table(body, "0.000")
    blank()

    if full:
        from_2018 = moves[moves.season >= FIRST_WITH_INPUTS]
        title("The full build against the published tables: each season's top-rated player and WOSA leader")
        for text in LEADERS_NOTE:
            line(text)
        for what, word, number in (("rating_total", "Top-rated", "Rating"), ("wosa", "WOSA leader", "WOSA")):
            head(["Season", f"{word}, published", number, f"{word}, full build", number])
            body = []
            for season, part in from_2018.groupby("season"):
                record = [season_label(int(season))]
                for side in ("today", "new"):
                    best = part.loc[part[f"{what}_{side}"].idxmax()]
                    record += [best.player_name, round(float(best[f"{what}_{side}"]), 2)]
                body.append(record)
            table(body, "0.00")
            blank()

        title("2026-27 so far: top 20 in the full build")
        for text in SO_FAR_NOTE:
            line(text)
        head(["Player", "Offense published", "Offense new", "Defense published", "Defense new", "Total published",
              "Total new", "Change"])
        table([[r.player_name, round(r.rating_off_today, 2), round(r.rating_off_new, 2), round(r.rating_def_today, 2),
                round(r.rating_def_new, 2), round(r.rating_total_today, 2), round(r.rating_total_new, 2),
                round(r.change_total, 2)] for r in top_twenty(moves[moves.season == 2027]).itertuples()], "0.00")
        blank()

    finish(rows, bold, wide, heads, formats, args.sheet_id, args.payload)
    return 0


def finish(rows, bold, wide, heads, formats, sheet, payload, tab=TAB, saved="experiment_tab.json") -> None:
    """Check the rows against the owner's rules for a sheet, write them with their formatting requests beside this
    script, print them, and with `payload` write what the Sheets connector is given.  `bold`, `wide` and `heads` are
    row numbers (a title, a sentence merged across the columns, a table's head); `formats` is (first row, one past
    the last, number pattern) for each table.  53_sheet_prior.py lays its rows out through this too."""
    width = max(len(row) for row in rows)
    assert width <= WIDTH, f"a row of {width} cells, the tab has {WIDTH} columns"
    width = WIDTH
    for k, row in enumerate(rows):
        for j, cell in enumerate(row):
            if isinstance(cell, str):
                assert not (cell and cell[0] in "+-="), (k, cell)
                assert "(" not in cell and ")" not in cell, (k, cell)
            elif isinstance(cell, float) and cell == 0:
                row[j] = 0.0            # a rounded -0.0 is written as 0
    rows = [row + [""] * (width - len(row)) for row in rows]

    def cells(first, last, left=0, right=width):
        return {"sheetId": sheet, "startRowIndex": first, "endRowIndex": last, "startColumnIndex": left,
                "endColumnIndex": right}

    # before the rows are written: the old layout's merged sentences and formats go, or they would swallow new cells
    before, grid_rows = [], GRID_ROWS
    if len(rows) + 2 > GRID_ROWS:
        grid_rows = len(rows) + 10
        before.append({"appendDimension": {"sheetId": sheet, "dimension": "ROWS", "length": grid_rows - GRID_ROWS}})
    before += [{"unmergeCells": {"range": cells(0, grid_rows)}},
               {"repeatCell": {"range": cells(0, grid_rows),
                               "cell": {"userEnteredFormat": {"wrapStrategy": "WRAP", "verticalAlignment": "TOP"}},
                               "fields": "userEnteredFormat"}}]
    after = []
    for first, last in runs(set(bold) | set(heads)):
        after.append({"repeatCell": {"range": cells(first, last),
                                     "cell": {"userEnteredFormat": {"textFormat": {"bold": True}}},
                                     "fields": "userEnteredFormat.textFormat.bold"}})
    for first, last in runs(wide):
        after.append({"mergeCells": {"range": cells(first, last), "mergeType": "MERGE_ROWS"}})
    for first, last, pattern in formats:
        # a column of counts shows whole numbers; any other column of numbers shows the table's decimals
        chosen = []
        for column in range(1, width):
            numbers = [row[column] for row in rows[first:last] if isinstance(row[column], (int, float))]
            chosen.append(None if not numbers else "0" if all(isinstance(c, int) for c in numbers) else pattern)
        start = 0
        while start < len(chosen):
            stop = start
            while stop < len(chosen) and chosen[stop] == chosen[start]:
                stop += 1
            if chosen[start] is not None:
                after.append({"repeatCell": {
                    "range": cells(first, last, 1 + start, 1 + stop),
                    "cell": {"userEnteredFormat": {"numberFormat": {"type": "NUMBER", "pattern": chosen[start]}}},
                    "fields": "userEnteredFormat.numberFormat"}})
            start = stop
    for first, last, pixels in ((0, 1, 270), (1, width, 120)):
        after.append({"updateDimensionProperties": {
            "range": {"sheetId": sheet, "dimension": "COLUMNS", "startIndex": first, "endIndex": last},
            "properties": {"pixelSize": pixels}, "fields": "pixelSize"}})
    # a table's row grows to its wrapped text by itself; a sentence merged across the columns does not, so it is set
    after.append({"autoResizeDimensions": {"dimensions": {"sheetId": sheet, "dimension": "ROWS", "startIndex": 0,
                                                          "endIndex": len(rows)}}})
    heights = {k: 21 * max(1, int(np.ceil(len(rows[k][0]) / PER_LINE))) + 4 for k in wide}
    for first, last in runs(wide):
        k = first
        while k < last:
            stop = k
            while stop < last and heights[stop] == heights[k]:
                stop += 1
            after.append({"updateDimensionProperties": {
                "range": {"sheetId": sheet, "dimension": "ROWS", "startIndex": k, "endIndex": stop},
                "properties": {"pixelSize": heights[k]}, "fields": "pixelSize"}})
            k = stop
    out = {"rows": rows, "width": width, "before": before, "after": after, "bold": bold, "heads": heads, "wide": wide}
    (HERE / saved).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(rows), "rows,", width, "columns;", len(before), "requests before the rows,", len(after), "after")
    for k, row in enumerate(rows, 1):
        print(k, " | ".join(str(c) for c in row if c != "")[:260])

    if payload:
        folder = Path(payload)
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("*.json"):
            old.unlink()

        def typed(cell):
            return "'" + cell if isinstance(cell, str) and LIKE_A_NUMBER.match(cell) else cell

        def write(name, what):
            (folder / name).write_text(json.dumps(what, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

        write("requests_before.json", before)
        for start in range(0, len(rows), CHUNK):
            part = rows[start:start + CHUNK]
            write(f"values_{start + 1:03d}.json",
                  {"range": f"'{tab}'!A{start + 1}:{chr(64 + width)}{start + len(part)}",
                   "values": [[typed(cell) for cell in row] for row in part]})
        for n, start in enumerate(range(0, len(after), 45), 1):
            write(f"requests_after_{n}.json", after[start:start + 45])
        print("payload:", ", ".join(sorted(p.name for p in folder.glob("*.json"))))


if __name__ == "__main__":
    raise SystemExit(main())
