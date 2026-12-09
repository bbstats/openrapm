"""The rows of the results sheet's tab "Repair, Dec 9" after experiment 149, for the owner, in plain words: the two
matchup inputs in Box Adj with a player of few matchup possessions padded, beside the same build before the repair
(experiment 147's rebuild), both in the test setting against today's ratings.  The short answer, what was repaired,
the tests, the repaired build against the one before, the by-season result, the players who barely played, whether
the study's under-rating is gone, the 2025-26 top 20, the largest moves on defense, how far the repair moves the
regulars, and what waits.

Reads outputs/csv/wowy_wing149_seasons.csv (check 151: today's, the nothing-changed rebuild, the build before the
repair and the repaired one), outputs/yoy_<tag>.parquet for wing147b, matched147b, wing149, matched_wing149 and
noise_rd143 (check 63), outputs/wing_defense/lean149_seasons.csv (lean147.py), the three test tables
(outputs/season_ratings_<name>.parquet) and outputs/wing149/inputs.parquet (inputs149.py: both inputs as counted and
padded).  The sentences that state a result are at the top, written after the numbers were read.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/54_sheet_repaired.py [--payload DIR] [--draft]

Writes repaired_tab.json beside this script; `--payload DIR` also writes what the Sheets connector is given
(52_sheet_rebuild.py, `finish`).  SHEET149_ARM and SHEET149_LEAN (file:today,before,repaired) put another build
in the repaired one's place, to lay the tab out before the build is done.
"""
import argparse
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.stdout.reconfigure(encoding="utf-8")
TODAY, BEFORE, NOISE = "rd143", "wing147b", "noise_rd143"
REPAIRED = os.environ.get("SHEET149_ARM", "wing149")
LEAN_FILE, _, LEAN_ARMS = os.environ.get("SHEET149_LEAN", "lean149_seasons.csv:today,before,repaired").partition(":")
SEASONS = list(range(2018, 2027))
GUARDED, FORCED = "attackers_guarded_self_creation_over_faced_per100", "matchup_turnovers_forced_per100"
REGULAR, SMALL, BIG = 1000, 100, 0.5
SAME = 1e-9
TAB = "Repair, Dec 9"
TITLE = "The two wing-defense inputs in Box Adj, repaired for players who barely played, December 9, 2026"
ANSWER = [
    "The repair works and costs nothing. Before it, 48 player-seasons with under 100 defensive possessions "
    "moved 0.5 points per 100 or more on defense from today's rating. Now none does. Example: Tahjere McCall, "
    "19 possessions in 2018-19, moved up 2.11 before the repair and moves up 0.12 now.",
    "The gain on the within-season WOWY test is kept: error 0.106 lower than today's over 2017-18 to 2025-26, "
    "which is 5.2 standard errors, better in 9 of 9 seasons. Before the repair it was 0.108 lower, better in "
    "8 of 9.",
    "Players with real minutes are where the build before the repair had them. A regular's defense rating "
    "differs between the two builds by a median of 0.011 and by 0.10 at most. The 2025-26 top 20 is the same "
    "20 players, the first seven in today's order.",
    "Year over year nothing is gained, the same as before the repair: team-games read 0.034 worse and stints "
    "0.026 better, each about what a rebuild with nothing changed moves.",
    "Nothing is adopted or published. What is left is the full build, the one the site's ratings come from: "
    "every season from 1996-97 to 2026-27, about 5 hours, run overnight. That is your call.",
]
TERMS = [
    "Harder cover: how much more his own man creates his own shot than the average attacker on the floor against "
    "him, per 100 possessions. In the code: attackers_guarded_self_creation_over_faced_per100.",
    "Turnovers forced on his own man: the turnovers of the players he guarded while he guarded them, less what those "
    "players' turnover rates against everyone else predict, per 100 matchup possessions. In the code: "
    "matchup_turnovers_forced_per100.",
    "The flaw: a player with a handful of possessions had no real reading of either. His turnovers forced was set to "
    "the average of the few players like him, which is a handful of plays, and his harder cover was whatever his few "
    "possessions gave.",
    "The repair: both numbers are now pulled toward the average, harder the fewer matchup possessions a player has, "
    "and the average of a group of barely-used players is itself pulled toward the season's. It is the method the "
    "box-score rates have used since the early-season padding change of November 2.",
    "Both builds put the two inputs in Box Adj on the defense end, rate 2017-18 to 2025-26 with them and leave every "
    "earlier season as today's.",
    "Within-season WOWY test: ratings fitted on three quarters of a season's games are scored on the quarter held "
    "back. Year-over-year test: one season's ratings predict the seasons before and after. Change is the build's "
    "error less today's. Below 0 is better in every table.",
]
TESTS_NOTE = [
    "The 16 readings are the year-over-year readings whose predicting ratings are from 2018 on. The other 40 "
    "of the 56 cannot move, since seasons before 2018 are today's.",
    "Widths matched: each side of the new ratings is rescaled to today's spread before scoring, so a wider or "
    "narrower table is not what is being scored.",
    "Rebuild with nothing changed: today's ratings rebuilt with the players dealt into different groups when "
    "the prior is trained. On the 16 readings it reads 0.025 and 0.041 better than today in a steady way, so "
    "a difference of that size between two builds can come from that deal alone.",
    "Within-season, both builds beat today's by more than 4 standard errors, where the rebuild with nothing "
    "changed moves 0.002. Year over year, both builds read 0.03 to 0.05 worse on team-games and 0.03 to 0.04 "
    "better on stints, each about the size of what the rebuild with nothing changed moves: nothing gained.",
    "The limit set before the build was a team-game error over all 56 readings not worse than today's by 2 "
    "standard errors. The repaired build reads 1.47, and 1.70 with widths matched: inside the limit.",
]
HEAD_NOTE = [
    "The repair by itself neither costs nor adds on this test: the repaired build is 0.003 worse than the "
    "build before it, which is 0.37 standard errors, better in 5 seasons and worse in 4.",
]
SMALL_NOTE = [
    "In the regulars' standard deviations: 0 is the average regular, 1 is one standard deviation above. A regular "
    "has 1,000 or more defensive possessions.",
]
SMALL_RESULT = [
    "Under 100 defensive possessions there are 443 player-seasons. Before the repair 48 of them moved 0.5 or "
    "more on defense, 45 up and 3 down. Repaired, none does: the largest is Tristan Thompson of 2022-23, up "
    "0.32 on 62 possessions.",
    "All ten of the largest are of 2018-19. That season's 17 players with 20 or fewer possessions had been "
    "handed a turnovers-forced number 10.6 standard deviations above the average regular's. Repaired it is "
    "0.06.",
    "Two players between 100 and 999 possessions still move 0.5. Wade Baldwin IV of 2017-18, 204 possessions, "
    "is up 0.50 where he was up 0.84 before the repair: his harder cover is 2.2 standard deviations above the "
    "average regular's after the padding. Quenton Jackson of 2024-25, 808 possessions, is up 0.51 where he "
    "was up 0.57: his turnovers forced is 2.8 standard deviations above.",
]
LEAN_NOTE = [
    "Under-rated by: what the held-back games say a defender one standard deviation higher in the trait is worth "
    "beyond his rating, in points per 100, scored on what the defense rating is fitted to: points allowed with "
    "opponent threes priced at the shooter's expected rate. A reading near 0 means the rating already gives the "
    "trait its due.",
]
LEAN_RESULT = [
    "Harder cover: the under-rating of 0.16 is gone in both builds, with 0.02 left.",
    "Turnovers forced: about 40% of the under-rating is gone after the repair, 0.19 to 0.12. Before the "
    "repair half was gone, 0.19 to 0.09. The 0.02 more that the repaired build leaves is small and steady: it "
    "is there in 9 of 9 seasons. The weight Box Adj gives turnovers forced is a fifth smaller on the repaired "
    "number; why was not tested.",
]
NAMES_NOTE = [
    "The same 20 players are the top 20 in all three tables, and the first seven are in today's order. "
    "Nobody's total moves 0.5. The largest: Donovan Clingan 4.55 to 4.11, Neemias Queta 4.16 to 3.80, Victor "
    "Wembanyama 9.46 to 9.13, Ausar Thompson 3.79 to 4.10. These are the test tables, built the way every "
    "experiment is compared.",
    "One season's top-rated player changes, in both builds: 2019-20, where James Harden, 7.68 today and 7.69 "
    "repaired, passes Giannis Antetokounmpo, who goes from 7.69 to 7.52.",
]
MOVES_NOTE = [
    "Regulars of 1,000 or more defensive possessions in 2025-26. The names and the sizes are the ones the "
    "build before the repair gave: the two columns of moves differ by 0.05 at most.",
    "Among the 391 regulars the move follows harder cover closely, a correlation of 0.83, and turnovers "
    "forced loosely, 0.29. All 15 risers have harder cover above 0.8 and all 15 fallers have it below -0.5. "
    "Of the 15 fallers 12 are big men, whose own man creates less of his own shot than the average attacker "
    "on the floor.",
    "Harder cover and turnovers forced are the repaired numbers, per 100 possessions. In 2025-26 one standard "
    "deviation among regulars is 0.81 for harder cover and 0.43 for turnovers forced.",
]
SPREAD_RESULT = [
    "For a regular the repair changes almost nothing: against the build before it the median move is 0.011, "
    "nine in ten move less than 0.038 and the largest is 0.101.",
    "Against today's ratings both builds move a regular by a median of 0.09 and by 0.6 at most. In the "
    "repaired build 11 regular seasons move 0.5 or more, all up: Luguentz Dort in 2019-20, 2020-21 and "
    "2025-26, Stephon Castle in 2024-25 and 2025-26, Vince Williams Jr., Jaylen Wells and Davion Mitchell in "
    "2024-25, Elfrid Payton and Dillon Brooks in 2020-21, Toumani Camara in 2025-26.",
    "Offense does not move: the largest change in a regular's offense rating is 0.045.",
]
LIMITS = [
    "The full build. This was the test version: 2017-18 to 2025-26, built the way every experiment is "
    "compared. The ratings the site would show come from the full build of every season from 1996-97 to "
    "2026-27, about 5 hours, run overnight. It has not been run and waits for your word.",
    "The season in progress, 2026-27. The test version does not rate it.",
    "Each input by itself. Both went in together, as you chose. Harder cover alone in Box Adj has not been "
    "built.",
    "Seasons before 2017-18. There is no matchup data for them, so both builds leave their ratings as "
    "today's.",
    "Why a little more of the turnovers-forced under-rating is left after the repair, 0.12 against 0.09, in "
    "9 of 9 seasons.",
]


def shared():
    spec = importlib.util.spec_from_file_location("sheet_rebuild", HERE / "52_sheet_rebuild.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def season_errors() -> pd.DataFrame:
    """season x build: check 151's error at the shipped stage over every stint."""
    frame = pd.read_csv(f"outputs/csv/wowy_{REPAIRED}_seasons.csv").drop_duplicates(
        ["system", "season", "stage", "slice"])
    frame = frame[(frame.stage == "step4") & (frame.slice == "all")]
    return frame.pivot(index="season", columns="system", values="error")


def summary(diff: pd.Series) -> tuple:
    """(mean, standard error, in standard errors, seasons better, seasons worse) of a by-season difference."""
    se = diff.std(ddof=1) / np.sqrt(len(diff))
    return (float(diff.mean()), float(se), float(diff.mean() / se), int((diff < -SAME).sum()),
            int((diff > SAME).sum()))


def main() -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--sheet-id", type=int, default=149149)
    parser.add_argument("--payload", default="", help="a directory for the connector's values and requests")
    parser.add_argument("--draft", action="store_true", help="lay the tables out before the sentences are written")
    args = parser.parse_args()
    sheet = shared()
    written = (ANSWER, TESTS_NOTE, HEAD_NOTE, SMALL_RESULT, LEAN_RESULT, NAMES_NOTE, MOVES_NOTE, SPREAD_RESULT, LIMITS)
    assert args.draft or all(written), "write the sentences that state the result first"

    errors = season_errors()
    late = errors.loc[SEASONS]
    change = {name: late[name] - late[TODAY] for name in (REPAIRED, BEFORE, NOISE)}
    yoy = {REPAIRED: sheet.yoy(REPAIRED), BEFORE: sheet.yoy(BEFORE), NOISE: sheet.yoy(NOISE)}
    matched = {REPAIRED: sheet.yoy(f"matched_{REPAIRED}"), BEFORE: sheet.yoy("matched147b")}
    ratings = {name: pd.read_parquet(f"outputs/season_ratings_{name}.parquet") for name in (TODAY, BEFORE, REPAIRED)}
    version = {REPAIRED: "Box Adj, repaired", BEFORE: "Box Adj, before the repair",
               NOISE: "Rebuild with nothing changed"}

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
    title("The two inputs, the flaw and the repair")
    for text in TERMS:
        line(text)
    blank()

    title("The tests, each build against today's ratings")
    head(["Build", "Within-season change, 2018-2026", "In standard errors", "Seasons better, of 9",
          "Year over year team-game, 16 readings", "In standard errors", "Year over year stint, 16 readings",
          "In standard errors"])
    body = []
    for name in (REPAIRED, BEFORE, NOISE):
        mean, _, in_se, better, _ = summary(change[name])
        team, stint = sheet.reading(yoy[name], "tg", True), sheet.reading(yoy[name], "mse", True)
        body.append([version[name], round(mean, 3), round(in_se, 2), better, round(team[0], 3), round(team[1], 2),
                     round(stint[0], 3), round(stint[1], 2)])
    table(body, "0.000")
    blank()
    head(["Build, widths matched", "Year over year team-game, 16 readings", "In standard errors",
          "Year over year stint, 16 readings", "In standard errors"])
    body = []
    for name in (REPAIRED, BEFORE):
        team, stint = sheet.reading(matched[name], "tg", True), sheet.reading(matched[name], "mse", True)
        body.append([version[name], round(team[0], 3), round(team[1], 2), round(stint[0], 3), round(stint[1], 2)])
    table(body, "0.000")
    blank()
    head(["Build, all 56 readings", "Year over year team-game", "In standard errors",
          "Year over year team-game, widths matched", "In standard errors"])
    body = []
    for name in (REPAIRED, BEFORE):
        plain, same_width = sheet.reading(yoy[name], "tg", False), sheet.reading(matched[name], "tg", False)
        body.append([version[name], round(plain[0], 3), round(plain[1], 2), round(same_width[0], 3),
                     round(same_width[1], 2)])
    table(body, "0.000")
    for text in TESTS_NOTE:
        line(text)
    blank()

    title("The repaired build against the build before the repair, within-season WOWY test, 2018-2026")
    head(["Comparison", "Difference", "Standard error", "In standard errors", "Seasons better", "Seasons worse"])
    mean, se, in_se, better, worse = summary(late[REPAIRED] - late[BEFORE])
    table([["Repaired less before the repair", round(mean, 3), round(se, 3), round(in_se, 2), better, worse]], "0.000")
    for text in HEAD_NOTE:
        line(text)
    blank()

    title("Within-season WOWY by season, each build's error less today's")
    head(["Season", "Box Adj, repaired", "Box Adj, before the repair", "Rebuild with nothing changed",
          "Repaired less before the repair"])
    table([[sheet.season_label(s), round(float(change[REPAIRED][s]), 3), round(float(change[BEFORE][s]), 3),
            round(float(change[NOISE][s]), 3), round(float(late[REPAIRED][s] - late[BEFORE][s]), 3)]
           for s in SEASONS], "0.000")
    blank()

    keys = ["season", "player_id"]
    inputs = pd.read_parquet("outputs/wing149/inputs.parquet")
    title("Players with 20 or fewer defensive possessions: their two inputs before and after the repair")
    for text in SMALL_NOTE:
        line(text)
    head(["Season", "Players", "Turnovers forced, mean, before", "Turnovers forced, mean, repaired",
          "Harder cover, spread, before", "Harder cover, spread, repaired"])
    body = []
    for season, group in inputs.groupby("season"):
        regular, few = group[group.poss_def >= REGULAR], group[group.poss_def <= 20]
        record = [sheet.season_label(int(season)), len(few)]
        for setting in ("built", "padded"):
            column = f"{FORCED}_{setting}"
            record.append(round(float((few[column].mean() - regular[column].mean()) / regular[column].std()), 2))
        for setting in ("built", "padded"):
            column = f"{GUARDED}_{setting}"
            record.append(round(float(few[column].std() / regular[column].std()), 2))
        body.append(record)
    table(body, "0.00")
    blank()

    frame = ratings[TODAY][[*keys, "player_name", "poss_def", "rating_off", "rating_def", "rating_total"]].copy()
    for name in (BEFORE, REPAIRED):
        other = ratings[name][[*keys, "rating_def", "rating_total"]].rename(
            columns={"rating_def": f"def_{name}", "rating_total": f"total_{name}"})
        frame = frame.merge(other, on=keys, how="left")
        frame[f"move_{name}"] = frame[f"def_{name}"] - frame.rating_def
    frame = frame.merge(inputs[[*keys, f"{GUARDED}_padded", f"{FORCED}_padded"]], on=keys, how="left")
    span = frame[frame.season.isin(SEASONS)]

    title("How far each build moves a defense rating from today's, by how much the player played, 2017-18 to 2025-26")
    head(["Defensive possessions", "Player-seasons", "Moved 0.5 or more, before", "Moved 0.5 or more, repaired",
          "Largest move, before", "Largest move, repaired", "Median move, before", "Median move, repaired"])
    body = []
    for low, high, label in ((-1, 20, "20 or fewer"), (20, 99, "21 to 99"), (99, 299, "100 to 299"),
                             (299, 999, "300 to 999"), (999, np.inf, "1,000 or more")):
        part = span[(span.poss_def > low) & (span.poss_def <= high)]
        before, after = part[f"move_{BEFORE}"].abs(), part[f"move_{REPAIRED}"].abs()
        body.append([label, len(part), int((before >= BIG).sum()), int((after >= BIG).sum()),
                     round(float(before.max()), 2), round(float(after.max()), 2), round(float(before.median()), 2),
                     round(float(after.median()), 2)])
    table(body, "0.00")
    blank()
    title("The ten largest moves before the repair among players with under 100 defensive possessions")
    head(["Player", "Season", "Defensive possessions", "Defense today", "Move, before the repair", "Move, repaired"])
    small = span[span.poss_def < SMALL]
    worst = small.reindex(small[f"move_{BEFORE}"].abs().sort_values(ascending=False).index).head(10)
    table([[r.player_name if isinstance(r.player_name, str) else "Name missing", sheet.season_label(int(r.season)),
            int(r.poss_def), round(r.rating_def, 2), round(getattr(r, f"move_{BEFORE}"), 2),
            round(getattr(r, f"move_{REPAIRED}"), 2)] for r in worst.itertuples()], "0.00")
    for text in SMALL_RESULT:
        line(text)
    blank()

    title("Is the under-rating the study found gone?")
    for text in LEAN_NOTE:
        line(text)
    head(["Trait", "Under-rated by, today", "Standard error", "Before the repair", "Standard error", "Repaired",
          "Standard error"])
    lean = pd.read_csv(f"outputs/wing_defense/{LEAN_FILE}")
    lean = lean[(lean.run == "width free") & (lean.stage == "defense target")]
    body = []
    for model, what, label in (("alone", "assignment", "Harder cover"),
                               ("alone", FORCED, "Turnovers forced on his own man"),
                               ("perimeter and big", f"{FORCED}.perimeter",
                                "Turnovers forced, perimeter defenders only")):
        part = lean[(lean.model == model) & (lean.what == what)]
        record = [label]
        for arm in LEAN_ARMS.split(","):
            v = part[part.arm == arm].set_index("season").value
            record += [round(v.mean(), 3), round(v.std(ddof=1) / np.sqrt(len(v)), 3)]
        body.append(record)
    table(body, "0.000")
    for text in LEAN_RESULT:
        line(text)
    blank()

    last = frame[frame.season == 2026].copy()
    title("2025-26 top 20")
    for text in NAMES_NOTE:
        line(text)
    head(["Player", "Total today", "Total, before the repair", "Total, repaired", "Defense today",
          "Defense move, before the repair", "Defense move, repaired"])
    tops = set()
    for column in ("rating_total", f"total_{BEFORE}", f"total_{REPAIRED}"):
        tops |= set(last.nlargest(20, column).player_id)
    top = last[last.player_id.isin(tops)].sort_values(f"total_{REPAIRED}", ascending=False)
    table([[r.player_name, round(r.rating_total, 2), round(getattr(r, f"total_{BEFORE}"), 2),
            round(getattr(r, f"total_{REPAIRED}"), 2), round(r.rating_def, 2), round(getattr(r, f"move_{BEFORE}"), 2),
            round(getattr(r, f"move_{REPAIRED}"), 2)] for r in top.itertuples()], "0.00")
    blank()

    regulars = last[last.poss_def >= REGULAR].sort_values(f"move_{REPAIRED}", ascending=False)
    for label, part in (("2025-26: the 15 largest rises on defense in the repaired build", regulars.head(15)),
                        ("2025-26: the 15 largest falls on defense in the repaired build",
                         regulars.tail(15).iloc[::-1])):
        title(label)
        if "rises" in label:
            for text in MOVES_NOTE:
                line(text)
        head(["Player", "Defense today", "Move, repaired", "Move, before the repair", "Harder cover",
              "Turnovers forced on his own man", "Defensive possessions"])
        table([[r.player_name, round(r.rating_def, 2), round(getattr(r, f"move_{REPAIRED}"), 2),
                round(getattr(r, f"move_{BEFORE}"), 2), round(getattr(r, f"{GUARDED}_padded"), 2),
                round(getattr(r, f"{FORCED}_padded"), 2), int(r.poss_def)] for r in part.itertuples()], "0.00")
        blank()

    title("How far the regulars move on defense, 2017-18 to 2025-26")
    head(["Comparison", "Regulars", "Median move", "Nine in ten move less than", "Largest move", "Moved 0.1 or more"])
    many = span[span.poss_def >= REGULAR]
    body = []
    for label, move in (("Before the repair, against today's", many[f"move_{BEFORE}"]),
                        ("Repaired, against today's", many[f"move_{REPAIRED}"]),
                        ("Repaired, against before the repair", many[f"def_{REPAIRED}"] - many[f"def_{BEFORE}"])):
        body.append([label, len(move), round(float(move.abs().median()), 3), round(float(move.abs().quantile(0.9)), 3),
                     round(float(move.abs().max()), 3), int((move.abs() >= 0.1).sum())])
    table(body, "0.000")
    for text in SPREAD_RESULT:
        line(text)
    blank()

    title("What this did not test")
    for text in LIMITS:
        line(text)

    sheet.finish(rows, bold, wide, heads, formats, args.sheet_id, args.payload, tab=TAB, saved="repaired_tab.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
