"""The rows of the results sheet's tab "Who guards whom": where the matchups come from, how the league pairs a
defender with an attacker, what one row of its table holds, one example, the counting by season, how repeatable a
defender's cover is, what the tables cannot say and what has been tried with them.

Reads outputs/wing_defense/matchup_counting.log (25_matchup_counting.py), measure_reliability.log
(39_measure_reliability.py) and the 2025-26 game files.  Writes who_guards_rows.json beside this script: the rows,
the rows to set in bold, the rows that are one sentence across the tab and the header rows of the tables.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/40_sheet_who_guards.py
"""
import io
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wd  # noqa: E402

WIDTH = 8
# what the check of every game file says of the columns the league leaves empty (matchup_empty_columns.log)
EMPTY_COLUMNS = ("Switches, potential assists and the three help columns are 0 in all 2.16 million rows, so the "
                 "tables say nothing about switches or help.")
EXAMPLES = ("Luguentz Dort", "Dyson Daniels")


def table_between(lines: list, first: str, stop: str) -> pd.DataFrame:
    """The whitespace table of a log that starts at the line beginning with `first` and ends before `stop`."""
    start = next(k for k, line in enumerate(lines) if line.strip().startswith(first))
    end = next(k for k in range(start + 1, len(lines)) if lines[k].strip().startswith(stop))
    return pd.read_csv(io.StringIO("\n".join(lines[start:end])), sep=r"\s+")


def example_rows() -> list:
    frames = []
    for path in sorted(wd.game_folder(2026).glob("*.parquet")):
        frame = pd.read_parquet(path)
        if len(frame):
            frames.append(frame.assign(game_id=path.stem))
    raw = pd.concat(frames, ignore_index=True)
    numeric = ["partialPossessions", "playerPoints", "matchupFieldGoalsAttempted", "matchupTurnovers"]
    raw[numeric] = raw[numeric].apply(pd.to_numeric, errors="coerce")
    raw["attacker"] = raw.firstNameOff + " " + raw.familyNameOff
    raw["defender"] = raw.firstNameDef + " " + raw.familyNameDef
    rows = []
    for name in EXAMPLES:
        mine = raw[raw.defender == name]
        by = mine.groupby("attacker").agg(games=("game_id", "nunique"), poss=("partialPossessions", "sum"),
                                          points=("playerPoints", "sum"), shots=("matchupFieldGoalsAttempted", "sum"),
                                          turnovers=("matchupTurnovers", "sum"))
        for attacker, row in by.sort_values("poss", ascending=False).head(5).iterrows():
            rows.append([name, attacker, int(row.games), round(float(row.poss), 1), int(row.points), int(row.shots),
                         int(row.turnovers), round(100 * float(row.points) / float(row.poss), 1)])
    return rows


def percent(value: float) -> str:
    return f"{100 * value:.0f}%"


def main() -> int:
    counting = pd.read_csv(wd.OUT / "matchup_counting.log", sep=r"\s+")
    lines = (wd.OUT / "measure_reliability.log").read_text(encoding="utf-8").splitlines()
    halves = table_between(lines, "season  defenders", "mean over seasons")
    yearly = table_between(lines, "season  next", "guarded ").set_index("season")
    files = {season: len(list(wd.game_folder(season).glob("*.parquet"))) for season in range(2018, 2027)}

    rows, bold, wide, heads, two, three = [], [], [], [], [], []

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

    def pair(first, second, header=False):
        """A row of a two-column table: a short cell, then text across the rest of the tab."""
        (heads if header else two).append(len(rows))
        if header:
            two.append(len(rows))
        rows.append([first, second])

    def triple(first, second, third, header=False):
        """A row of a three-column table: a short cell, then two texts that share the rest of the tab."""
        if header:
            heads.append(len(rows))
        three.append(len(rows))
        rows.append([first, second, "", "", "", third])

    title("Who guards whom: where it comes from and how good it is")
    line("Written 2026-12-08 in answer to your question. A description of the data. No rating is scored on this tab.")
    blank()
    title("The short answer")
    line("The league's own camera tracking. For every game since 2017-18 the league publishes a table with one row "
         "for each defender and attacker: how long that defender guarded that attacker, and what the attacker did in "
         "that time. Those tables are on disk for every game of 2017-18 through 2025-26, regular season and "
         "playoffs, and this season's are downloaded each morning.")
    line("They are the per-game matchup tables first downloaded in late October, downloaded again for this study. "
         "Nothing in the study guesses a matchup from heights or positions.")
    blank()
    title("How the league decides who is guarding whom")
    pair("Step", "What happens", header=True)
    low, high = counting.split_by_time.min(), counting.split_by_time.max()
    few, many = counting.poss_a_possession_played.min(), counting.poss_a_possession_played.max()
    steps = [
        "Cameras in every arena record where all ten players are, 60 times a second.",
        "For each of the 25 pairs of one defender and one attacker, the league scores from 0 to 1 how much pressure "
        "that defender puts on that attacker at that instant. Seven things go in: how far apart they are; that "
        "distance judged against how far the attacker is from the basket; how close the defender is to the passing "
        "lane when his man does not have the ball; how close he is to the line between the two baskets, with a "
        "penalty when he is farther from the basket than his man; a penalty when another attacker stands between "
        "them, as a screener does; the difference in their speeds; and the difference in their directions.",
        "It then picks the matchups that make the team's total pressure the largest. That is who guards whom at "
        "that instant.",
        "The table credits each pair with a share of every possession, by the time the defender spent on him. A "
        "defender on him for 60% of a possession is credited about 0.6 of it. This study calls that a matchup "
        "possession.",
    ]
    for k, text in enumerate(steps, 1):
        pair(k, text)
    line("Source for steps 1 to 3: the league's official release \"Intro to Defensive Pressure Score\", nba.com, "
         "updated October 1, 2025. Its words: \"an optimization algorithm determines the defensive matchups that "
         "maximize total team defensive pressure. These are the matchups that are used to build our Defensive Box "
         "Score.\"")
    line("What the release leaves out, and what the tables show. It does not say that each attacker has exactly "
         f"one defender at a time: the tables hold {few:.1f} to {many:.1f} matchup possessions for each possession "
         "played, and 5 is what one defender for each attacker gives. It does not say how a possession is split: in "
         "the tables a defender's share of an attacker's possessions follows his share of the time on him almost "
         f"exactly, {low:.2f} to {high:.2f} where 1.00 is exact.")
    line("Not known: whether the seasons before 2025-26 were paired by this same rule. The camera provider changed "
         "once in the nine seasons, from Second Spectrum to Sony's Hawk-Eye in 2023-24. The table by season below "
         "shows what drifts.")
    blank()
    title("What one row of the table holds: one defender, one attacker, one game")
    pair("What", "Detail", header=True)
    pair("Time paired", "In seconds.")
    pair("Matchup possessions", "The possessions split by time, as in step 4.")
    pair("What the attacker did while paired", "His points, shots made and taken, threes, free throws, assists and "
                                               "turnovers.")
    pair("What his team did while paired", "The team's points.")
    pair("What the defender did to him", "Blocks and shooting fouls.")
    pair("Empty in every game", EMPTY_COLUMNS)
    blank()
    title("Example, 2025-26: the five attackers each defender spent the most time on")
    head(["Defender", "Attacker", "Games", "Matchup possessions", "Attacker's points", "Attacker's shots",
          "Attacker's turnovers", "Attacker's points per 100 matchup possessions"])
    rows.extend(example_rows())
    blank()
    title("Coverage and counting by season")
    head(["Season", "Games", "Matchup possessions for a team in a game",
          "Matchup possessions for each possession played", "Share of rows with a whole number of possessions",
          "How closely a possession's split follows the time on him, 1.00 is exact",
          "Defender and attacker pairs for a team in a game",
          "Share of a defender's game on the attacker he guarded most"])
    for row in counting.itertuples():
        rows.append([f"{row.season - 1}-{str(row.season)[2:]}", int(row.games), int(round(row.poss_a_team_game)),
                     round(row.poss_a_possession_played, 2), percent(row.share_whole_numbers),
                     round(row.split_by_time, 2), int(round(row.pairs_a_team_game)),
                     percent(row.share_on_most_guarded)])
    empty = sum(files.values()) - int(counting.games.sum())
    line(f"{sum(files.values()):,} game files are on disk for the nine seasons. {empty} of them hold no pair: the "
         "league answers those games with empty rosters.")
    line("Only 1 row in 10 holds a whole number of possessions in any season, so possessions are split by time in "
         "all nine.")
    first, last = counting.share_on_most_guarded.iloc[0], counting.share_on_most_guarded.iloc[-1]
    line(f"The share of a defender's game spent on one attacker fell from {percent(first)} to {percent(last)}. That "
         "is more switching, or a change in the league's pairing. The tables cannot say which.")
    early, late = counting[counting.season <= 2024], counting[counting.season >= 2025]
    line("The tables show one change, in 2024-25. The last two seasons hold "
         f"{late.poss_a_possession_played.min():.1f} and {late.poss_a_possession_played.max():.1f} matchup possessions "
         f"for each possession played against {early.poss_a_possession_played.min():.1f} to "
         f"{early.poss_a_possession_played.max():.1f} in the seven before, and the split follows time a little less "
         f"exactly: {late.split_by_time.mean():.2f} against {early.split_by_time.mean():.2f}.")
    blank()
    title("How repeatable a defender's cover is")
    line("Each season's games are cut into odd and even games and the number is computed in each half, for the "
         "defenders with 1,000 or more defensive possessions. 1.00 means the two halves agree exactly and 0 means "
         "no relation.")
    line("Guarded is attackers_guarded_self_creation_per100: the self-created shots per 100 possessions of the "
         "attackers he was paired with. Harder cover is that number less the same number for the average attacker "
         "on the floor against him.")
    head(["Season", "Defenders", "Guarded: odd games against even games", "Harder cover: odd games against even "
          "games", "Harder cover: this season against the same defender's next season",
          "Spread of harder cover across defenders, in self-created shots per 100"])
    for row in halves.itertuples():
        nxt = round(float(yearly.assignment[row.season]), 2) if row.season in yearly.index else ""
        rows.append([f"{row.season - 1}-{str(row.season)[2:]}", int(row.defenders), round(row.guarded_halves, 2),
                     round(row.assignment_halves, 2), nxt, round(row.sd_assignment, 2)])
    rows.append(["Average", "", round(halves.guarded_halves.mean(), 2), round(halves.assignment_halves.mean(), 2),
                 round(float(yearly.assignment.mean()), 2), round(halves.sd_assignment.mean(), 2)])
    line(f"A defender's harder cover in his odd games matches his even games at {halves.assignment_halves.mean():.2f}, "
         "so half a season already tells who takes the hard covers. It is a role he keeps: "
         f"{float(yearly.assignment.mean()):.2f} from one season to his next.")
    blank()
    title("What the tables cannot say")
    pair("Limit", "Detail", header=True)
    limits = [
        "They are totals for a game. There is no clock time, so a matchup cannot be tied to one possession, one "
        "shot, one quarter or the last five minutes.",
        "The pairing follows where players stand, not the coach's call. On a switch, in a zone or in help the "
        "pairing moves with the players.",
        "The paired defender is the nearest defender when the shot goes up on about 2 shots in 3. Measured on "
        "2015-16 tracking with the pairing rebuilt here, not by the league's own rule: 68%.",
        "A third of blocked shots are blocked by someone other than the shooter's paired defender: 32.5% of 1,948 "
        "blocks checked in the 2026-27 files.",
        "Nothing before 2017-18.",
    ]
    for k, text in enumerate(limits, 1):
        pair(k, text)
    blank()
    title("What has been tried with these tables as a rating input")
    triple("When", "What was tried", "Result", header=True)
    triple("Oct 14", "Two inputs to the box-score prior from the season totals: the scoring of the attackers he "
                     "guarded, and the mirror for offense.", "Not adopted. Defense was no better than without it.")
    triple("Oct 29 to 30", "Eight inputs to the box-score prior from the per-game tables: heights guarded and "
                           "faced, self-creation and total creation guarded, four shares of time on the top "
                           "creator.", "All eight failed the input screen.")
    triple("Dec 8", "Harder cover as a defense input of Box Adj.",
           "Screen only: the within-season WOWY test improves by 0.065, in 6 of 9 seasons. Not built.")
    triple("Never", "What the attacker did against him: his points, shots and turnovers while paired, against the "
                    "same attacker's numbers against other defenders.",
           "Set aside in October as a result and not an assignment. Open.")
    line("Every try so far used who he guards. None used what happened when he guarded him.")

    for k, row in enumerate(rows):
        assert len(row) <= WIDTH, (k, row)
        for cell in row:
            text = str(cell)
            assert not (text and text[0] in "+-="), (k, text)
            assert "(" not in text and ")" not in text, (k, text)
    merges = ([[k, 0, WIDTH] for k in wide] + [[k, 1, WIDTH] for k in two]
              + [[k, 1, 5] for k in three] + [[k, 5, WIDTH] for k in three])
    out = {"rows": [row + [""] * (WIDTH - len(row)) for row in rows], "bold": bold, "heads": heads,
           "merges": sorted(merges)}
    (HERE / "who_guards_rows.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(rows), "rows; bold", bold, "; heads", heads)
    for k, row in enumerate(rows, 1):
        print(k, " | ".join(str(c) for c in row)[:230])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
