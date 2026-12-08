"""The rows of the results sheet's tab "Two inputs tested": experiment 147's test build for the owner, in plain words.
The short answer, the two inputs, the tests, the by-season result, whether the study's under-rating is gone, which
input carries what, the 2025-26 top 20, the largest moves on defense, the mean move by height and every season's
top-rated player.

Reads outputs/csv/wowy_wing147_eras.csv and wowy_wing147_seasons.csv (check 151), outputs/yoy_<tag>.parquet for
wing147, matched147, noise_rd143, cover147 and turnovers147 (check 63; the last two are teamshift147.py's made-up
tables), outputs/wing_defense/lean147_seasons.csv (lean147.py), outputs/wing_defense/results_screen.csv
(43_results_screen.py), outputs/csv/leaders147.csv, moves147.csv and defense_moves147_2026.csv (leaders147.py) and the
season panel's heights.  The sentences that state a result are at the top, written after the numbers were read.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/51_sheet_experiment.py [--sheet-id 147147]

Writes experiment_tab.json beside this script: the rows, and the formatting requests for the Sheets connector.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.stdout.reconfigure(encoding="utf-8")
WIDTH = 8
TITLE = "The two wing-defense inputs in a real build, December 8, 2026"
ANSWER = [
    "1. The pair passes the within-season WOWY test. Over 2018-2026 the error falls 0.110, which is 4.5 standard "
    "errors, and 8 of the 9 seasons are better. The quick screen had read 0.085.",
    "2. A flaw in this build. Seasons before 2018 have no matchup tables and I said they could not change. They do, on "
    "defense: 123 of 6,845 regulars move 0.1 or more, nearly all in 2012-2017, the largest 0.26. Their test result "
    "does not change. The table near the bottom has the names, the cause and the repair.",
    "3. The year-over-year test does not improve. Over all 56 readings it is 0.007 worse, which is nothing. On the 16 "
    "readings that use ratings from 2018 on, the team-game error is 0.040 worse and the stint error 0.026 better. A "
    "rebuild with nothing changed reads 0.025 on those 16.",
    "4. The under-rating the study found is gone for harder cover: 0.16 before, 0.02 after. For turnovers forced it is "
    "halved: 0.19 before, 0.09 after.",
    "5. Harder cover carries the result. A rough split of each player's move puts the year-over-year softness with "
    "turnovers forced. A build with harder cover alone would settle it.",
    "6. Nothing is adopted or published. The full build of the pair, for every season's leaders and WOSA, was started "
    "at 6:28 PM as agreed.",
]
TERMS = [
    "Harder cover: how much more his own man creates his own shot than the average attacker on the floor against "
    "him, per 100 possessions. In the code: attackers_guarded_self_creation_over_faced_per100.",
    "Turnovers forced on his own man: the turnovers of the players he guarded while he guarded them, less what those "
    "players' turnover rates against everyone else predict, per 100 matchup possessions. In the code: "
    "matchup_turnovers_forced_per100.",
    "Both come from the league's per-game matchup box scores, which start in 2017-18. Both feed Box Adj on the "
    "defense end only, and both are 0 for every earlier season.",
    "Within-season WOWY test: ratings fitted on three quarters of a season's games are scored on the quarter held "
    "back. Year-over-year test: one season's ratings predict the seasons before and after. Below 0 is better in "
    "every table.",
]
TESTS_NOTE = [
    "Change is the new build's error less today's. Nothing-changed rebuild is the same reading for a rebuild of "
    "today's ratings with nothing changed, which shows how large a reading can be by chance.",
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
NAMES_NOTE = [
    "The same 20 players are the top 20 in both tables and the first seven keep their order. No top-20 player moves "
    "0.5.",
]
MOVES_NOTE = [
    "Regulars of 1,000 or more defensive possessions in 2025-26. The largest rises are guards and wings who take the "
    "other team's main scorer. Twelve of the fifteen largest falls are big men, whose own man creates least.",
]
HEIGHT_NOTE = [
    "Mean move on defense among regulars, weighted by possessions. Over the nine seasons the move is inside each "
    "height group, from the easy covers to the hard ones. 2025-26 is the season where big men give up most.",
]
EARLY_NOTE = [
    "Regulars of 1,000 or more defensive possessions, 1996-97 to 2016-17. Neither input exists in these seasons, so "
    "none of these moves has data behind it.",
    "The cause: a season's Box Adj weights are fitted on the other seasons, nearer ones counting more. For 2014-15 "
    "those are mostly seasons from 2018 on, where the old weights shift to make room for the two inputs. 2014-15 gets "
    "the shifted weights without the inputs. The largest shift is on the weight of a player's offense, so good "
    "offensive players' defense rises and poor ones' falls.",
    "The repair, not built: a season that lacks an input is fitted without it. Seasons before 2018 then keep today's "
    "weights and today's ratings exactly, and the weights of 2018 on are untouched. It needs a rebuild of about 7 "
    "hours.",
]
LEADERS_NOTE = [
    "One season changes, 2019-20: James Harden 7.70 ahead of Giannis Antetokounmpo 7.55. Today they are 7.68 and "
    "7.69.",
]
MEASURES = {"tg": "team-game", "mse": "stint"}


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
    """(mean change, in standard errors over scored seasons, readings better, readings)."""
    part = diff[diff.train >= 2018] if late else diff
    seasons = part.groupby("held_out")[column].mean()
    se = seasons.std(ddof=1) / np.sqrt(len(seasons))
    return float(part[column].mean()), float(seasons.mean() / se), int((part[column] < 0).sum()), len(part)


def season_label(season: int) -> str:
    return f"{season - 1}-{str(season)[-2:]}"


def main() -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--sheet-id", type=int, default=147147)
    args = parser.parse_args()
    eras = pd.read_csv("outputs/csv/wowy_wing147_eras.csv")
    eras = eras[(eras.stage == "step4") & (eras.slice == "all")].set_index(["system", "era"])
    seasons = pd.read_csv("outputs/csv/wowy_wing147_seasons.csv")
    seasons = seasons[(seasons.stage == "step4") & (seasons.slice == "all")].pivot(index="season", columns="system",
                                                                                  values="error")
    change = pd.DataFrame({"new": seasons.wing147 - seasons.rd143, "noise": seasons.noise_rd143 - seasons.rd143})
    late = change.loc[2018:2026]
    built, matched, noise = yoy("wing147"), yoy("matched147"), yoy("noise_rd143")
    cover, turnovers = yoy("cover147"), yoy("turnovers147")
    lean = pd.read_csv("outputs/wing_defense/lean147_seasons.csv")
    screen = pd.read_csv("outputs/wing_defense/results_screen.csv").set_index("added")
    leaders = pd.read_csv("outputs/csv/leaders147.csv")
    moves = pd.read_csv("outputs/csv/moves147.csv")
    defense = pd.read_csv("outputs/csv/defense_moves147_2026.csv")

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
    for text in ANSWER:
        line(text)
    blank()
    title("The two inputs and the two tests")
    for text in TERMS:
        line(text)
    blank()

    title("The tests")
    head(["Test", "Seasons or readings", "Change", "In standard errors", "Better", "Out of", "Nothing-changed rebuild"])
    body = []
    for era, label in (("1997-2006", "1997-2006"), ("2007-2016", "2007-2016"), ("2017-2026", "2017-2026")):
        mine, control = eras.loc[("wing147", era)], eras.loc[("noise_rd143", era)]
        body.append(["Within-season WOWY", label, round(mine.mean_change, 3), round(mine.z, 2),
                     int(mine.seasons_better), int(mine.seasons), round(control.mean_change, 3)])
    se = late.new.std(ddof=1) / np.sqrt(len(late))
    body.insert(0, ["Within-season WOWY", "2018-2026, the seasons with the inputs", round(late.new.mean(), 3),
                    round(late.new.mean() / se, 2), int((late.new < 0).sum()), len(late), round(late.noise.mean(), 3)])
    for label, diff, control, is_late in (
            ("all 56 readings", built, noise, False), ("the 16 readings from 2018 on", built, noise, True)):
        for column, measure in MEASURES.items():
            mean, in_se, better, count = reading(diff, column, is_late)
            body.append([f"Year over year, {measure} error", label, round(mean, 3), round(in_se, 2), better, count,
                         round(reading(control, column, is_late)[0], 3)])
    mean, in_se, better, count = reading(matched, "tg", False)
    body.append(["Year over year, team-game error, widths matched", "all 56 readings", round(mean, 3),
                 round(in_se, 2), better, count, ""])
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
    for text in NAMES_NOTE:
        line(text)
    head(["Player", "Offense today", "Offense new", "Defense today", "Defense new", "Total today", "Total new",
          "Change"])
    group = moves[moves.season == 2026].copy()
    group["rank_today"] = group.rating_total_today.rank(ascending=False)
    group["rank_new"] = group.rating_total_new.rank(ascending=False)
    top = group[(group.rank_today <= 20) | (group.rank_new <= 20)].sort_values("rank_new")
    table([[r.player_name, round(r.rating_off_today, 2), round(r.rating_off_new, 2), round(r.rating_def_today, 2),
            round(r.rating_def_new, 2), round(r.rating_total_today, 2), round(r.rating_total_new, 2),
            round(r.change_total, 2)] for r in top.itertuples()], "0.00")
    blank()

    guarded, forced = "attackers_guarded_self_creation_over_faced_per100", "matchup_turnovers_forced_per100"
    for label, part in (("2025-26: the 15 largest rises on defense", defense.head(15)),
                        ("2025-26: the 15 largest falls on defense", defense.tail(15).iloc[::-1])):
        title(label)
        if "rises" in label:
            for text in MOVES_NOTE:
                line(text)
        head(["Player", "Defense today", "Defense new", "Change", "Harder cover", "Turnovers forced on his own man",
              "Defensive possessions"])
        formats.append((len(rows), len(rows) + len(part), "0.00"))
        for r in part.itertuples():
            rows.append([r.player_name, round(r.rating_def_today, 2), round(r.rating_def_new, 2),
                         round(r.change_def, 2), round(getattr(r, guarded), 2), round(getattr(r, forced), 2),
                         int(r.poss_def)])
        blank()

    title("Mean move on defense by height")
    for text in HEIGHT_NOTE:
        line(text)
    head(["Height", "Regulars, 2025-26", "Mean move, 2025-26", "Regulars, 2018-2026", "Mean move, 2018-2026"])
    panel = pd.read_parquet("outputs/season_panel.parquet", columns=["season", "player_id", "side", "height_in"])
    panel = panel[panel.side == "O"].drop_duplicates(["season", "player_id"])
    tall = moves.merge(panel[["season", "player_id", "height_in"]], on=["season", "player_id"], how="left")
    tall = tall[(tall.season >= 2018) & (tall.poss_def >= 1000)].dropna(subset=["height_in"]).copy()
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

    title("Seasons before 2018: moves that should not be there")
    for text in EARLY_NOTE:
        line(text)
    early = moves[(moves.season <= 2017) & (moves.poss_def >= 1000)].copy()
    early["size"] = early.change_def.abs()
    head(["Seasons", "Regulars", "Median move on defense", "Largest move", "Moved 0.1 or more"])
    body = []
    for first, last in ((1997, 2011), (2012, 2013), (2014, 2015), (2016, 2017)):
        part = early[early.season.between(first, last)]
        body.append([f"{first - 1}-{str(first)[-2:]} to {last - 1}-{str(last)[-2:]}", len(part),
                     round(float(part["size"].median()), 3), round(float(part["size"].max()), 3),
                     int((part["size"] >= 0.1).sum())])
    table(body, "0.000")
    blank()
    head(["Player", "Season", "Offense today", "Defense today", "Defense new", "Change"])
    table([[r.player_name, season_label(int(r.season)), round(r.rating_off_today, 2), round(r.rating_def_today, 2),
            round(r.rating_def_new, 2), round(r.change_def, 2)]
           for r in early.sort_values("size", ascending=False).head(12).itertuples()], "0.00")
    blank()

    title("Top-rated player by season")
    for text in LEADERS_NOTE:
        line(text)
    head(["Season", "Top-rated today", "Rating today", "Top-rated in the new build", "Rating new"])
    table([[season_label(int(r["season"])), r["leader today"], round(float(r["rating today"]), 2), r["leader new"],
            round(float(r["rating new"]), 2)] for _, r in leaders.iterrows()], "0.00")

    width = max(WIDTH, max(len(row) for row in rows))
    for k, row in enumerate(rows):
        for cell in row:
            if isinstance(cell, str):
                assert not (cell and cell[0] in "+-="), (k, cell)
                assert "(" not in cell and ")" not in cell, (k, cell)
    sheet = args.sheet_id
    requests = [{"repeatCell": {"range": {"sheetId": sheet, "startRowIndex": 0, "endRowIndex": len(rows),
                                          "startColumnIndex": 0, "endColumnIndex": width},
                                "cell": {"userEnteredFormat": {"wrapStrategy": "WRAP", "verticalAlignment": "TOP"}},
                                "fields": "userEnteredFormat.wrapStrategy,userEnteredFormat.verticalAlignment"}}]
    for k in sorted(set(bold) | set(heads)):
        requests.append({"repeatCell": {"range": {"sheetId": sheet, "startRowIndex": k, "endRowIndex": k + 1,
                                                  "startColumnIndex": 0, "endColumnIndex": width},
                                        "cell": {"userEnteredFormat": {"textFormat": {"bold": True}}},
                                        "fields": "userEnteredFormat.textFormat.bold"}})
    per_line = 150                      # characters of a sentence merged across the tab's columns
    for k in wide:
        requests.append({"mergeCells": {"range": {"sheetId": sheet, "startRowIndex": k, "endRowIndex": k + 1,
                                                  "startColumnIndex": 0, "endColumnIndex": width},
                                        "mergeType": "MERGE_ALL"}})
        lines = max(1, int(np.ceil(len(rows[k][0]) / per_line)))
        requests.append({"updateDimensionProperties": {
            "range": {"sheetId": sheet, "dimension": "ROWS", "startIndex": k, "endIndex": k + 1},
            "properties": {"pixelSize": 21 * lines + 4}, "fields": "pixelSize"}})
    for k in heads:
        requests.append({"updateDimensionProperties": {
            "range": {"sheetId": sheet, "dimension": "ROWS", "startIndex": k, "endIndex": k + 1},
            "properties": {"pixelSize": 46}, "fields": "pixelSize"}})
    for first, last, pattern in formats:
        # a column of counts shows whole numbers; any other column of numbers shows the table's decimals
        chosen = []
        for column in range(1, width):
            cells = [row[column] for row in rows[first:last]
                     if column < len(row) and isinstance(row[column], (int, float))]
            chosen.append(None if not cells else "0" if all(isinstance(c, int) for c in cells) else pattern)
        start = 0
        while start < len(chosen):
            stop = start
            while stop < len(chosen) and chosen[stop] == chosen[start]:
                stop += 1
            if chosen[start] is not None:
                requests.append({"repeatCell": {
                    "range": {"sheetId": sheet, "startRowIndex": first, "endRowIndex": last,
                              "startColumnIndex": 1 + start, "endColumnIndex": 1 + stop},
                    "cell": {"userEnteredFormat": {"numberFormat": {"type": "NUMBER", "pattern": chosen[start]}}},
                    "fields": "userEnteredFormat.numberFormat"}})
            start = stop
    requests.append({"updateDimensionProperties": {
        "range": {"sheetId": sheet, "dimension": "COLUMNS", "startIndex": 0, "endIndex": 1},
        "properties": {"pixelSize": 270}, "fields": "pixelSize"}})
    requests.append({"updateDimensionProperties": {
        "range": {"sheetId": sheet, "dimension": "COLUMNS", "startIndex": 1, "endIndex": width},
        "properties": {"pixelSize": 120}, "fields": "pixelSize"}})
    out = {"rows": [row + [""] * (width - len(row)) for row in rows], "width": width, "requests": requests,
           "bold": bold, "heads": heads, "wide": wide}
    (HERE / "experiment_tab.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(rows), "rows,", width, "columns;", len(requests), "formatting requests")
    for k, row in enumerate(rows, 1):
        print(k, " | ".join(str(c) for c in row if c != "")[:230])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
