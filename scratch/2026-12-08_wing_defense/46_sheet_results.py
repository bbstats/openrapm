"""The rows of the results sheet's tab "Matchup results": the short answer, what the held-back games say about each
measure, the attacks on the one finding, where its size sits, what the measure is, the quick screen as inputs of Box
Adj, the 2025-26 names, how the league credits a shot to a defender, the two versions of the measures and the limits.

Reads, all under outputs/wing_defense/: results_verdicts.csv and results_lean.csv (42_results_lean.py);
perimeter_joint.csv (49_perimeter_joint.py); turnover_reads.csv (48_turnover_reads.py); results_screen.csv
(43_results_screen.py); event_credit_by_length.csv, event_credit_main_defender.csv and event_credit_groups.csv
(44_event_credit.py); results_describe.csv and results_describe_correlations.csv (41_matchup_results.py describe);
and the names file of 45_names_results.py given as the first argument.  The sentences that state a result are in
ANSWER, FOUND, ATTACKED, MEASURE, SCREENED and NAMES_NOTE at the top, written after the numbers were read.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/46_sheet_results.py <names json>

Writes results_tab_rows.json beside this script: the rows, the rows in bold, the header rows and the merges.
"""
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wd  # noqa: E402

WIDTH = 9
ANSWER = [
    "1. Defenders whose attackers score less or shoot less against them are not rated too low. Among perimeter "
    "defenders the ratings miss nothing there, whichever way the shots are counted.",
    "2. One thing is missed: taking the ball. A perimeter defender one standard deviation higher in turnovers forced "
    "is rated 0.22 points per 100 too low on defense. It shows in 8 of the 9 seasons.",
    "3. The top fifth of perimeter defenders by turnovers forced is rated about 0.4 too low against the middle fifth. "
    "The bottom fifth is rated about 0.2 too high.",
    "4. It is separate from who he guards and from his steals. Last season's number says the same in 8 of 8 seasons, "
    "so it is a skill the rating misses every year and not luck.",
    "5. As a rating input it is small. Alone it is a tie on the within-season WOWY test. Together with harder cover "
    "the pair passes the quick screen. Nothing is built.",
]
FOUND = [
    "Turnovers forced at the event is the one measure found, among all players and among perimeter defenders.",
    "Points and shots at the event read rated too high over all players. That is the counting: big men and helpers "
    "are charged with the shots, and the study already found big men are rated too low. Among perimeter defenders "
    "neither is found.",
    "By time, points read 0. Shots by time read a little below 0, and that goes to 0 once the version at the event "
    "stands beside it.",
    "The control is his team's result with him on the floor, which the rating has already seen. It reads about 0 "
    "among perimeter defenders, so luck is not bending the perimeter result.",
]
ATTACKED = [
    "Nothing takes it away. His steals beside it read 0.01, so the measure holds what steals hold and more.",
    "Last season's number shares no game with this season's rating and still says rated too low. The rating misses "
    "the same thing every year.",
    "On the offense rating the same measure reads 0.04, which is nothing. It is about his defense, not the kind of "
    "player he is.",
    "Counted by time the measure reads 0 over all players and 0.11 among perimeter defenders, which is not "
    "established, and it falls to 0 once the version at the event stands beside it. The credit belongs to the "
    "defender who is on the ball when it is lost, not to time spent guarding players who lose it.",
]
MEASURE = [
    "Steals, deflections and charges drawn together account for 34% of the spread between perimeter regulars. The "
    "box-score prior already has those three.",
    "About a third of the spread shows up again in the other half of his games and is in none of the counts the "
    "rating has.",
]
SCREENED = [
    "Go needs all three: 2 standard errors better, better in 7 or more of the 9 seasons, and 2 better than a "
    "shuffled copy.",
    "One list of 46 is a go: turnovers forced at the event together with harder cover. It is better in 7 of 9 "
    "seasons, and the two losing seasons lose by less than 0.006.",
    "Turnovers forced alone is a tie, not noise: 1.3 standard errors better, better in 6 of 9 seasons, worse in "
    "2020-21, 2023-24 and 2025-26.",
    "For scale: the two defense inputs added to Box Adj on November 19 are worth 0.18 on this test over the same "
    "seasons. This pair reads 0.09, about half of that.",
    "A screen says go or no-go. A real build can come out smaller.",
]
NAMES_NOTE = [
    "Perimeter regulars of 2025-26, sorted by turnovers forced at the event over the whole season. A description of "
    "the measure, not a new rating.",
    "The read above says the highest are rated too low on defense and the lowest too high.",
]
SCREEN_ROWS = [
    ("assignment, defense", "Harder cover"),
    ("turnovers_forced, defense", "Turnovers forced at the event"),
    ("turnovers_forced and assignment, defense", "Turnovers forced at the event and harder cover"),
    ("turnovers_forced_by_time, defense", "Turnovers forced by time"),
    ("points_taken_away, defense", "Points taken away at the event"),
    ("points_taken_away_by_time, defense", "Points taken away by time"),
    ("shots_taken_away, defense", "Shots taken away at the event"),
    ("shots_taken_away_by_time, defense", "Shots taken away by time"),
    ("the three primaries at the event, defense", "Points, shots and turnovers at the event"),
    ("the three primaries by time, defense", "Points, shots and turnovers by time"),
    ("all sixteen, defense", "All sixteen measures"),
]
PLAIN = {"points_taken_away": "Points taken away", "shots_taken_away": "Shots taken away",
         "turnovers_forced": "Turnovers forced", "free_throws_taken_away": "Free throws taken away",
         "threes_taken_away": "Three-point attempts taken away", "assists_taken_away": "Assists taken away",
         "shot_making_taken_away": "Shot making taken away",
         "team_points_taken_away": "His team's result with him on the floor"}
VERDICT = {"under-rated": "Rated too low", "over-rated": "Rated too high", "not established": "Not established"}
BESIDE = [("lost_ball_steals_per100", "Strips: lost_ball_steals_per100"),
          ("deflections_vs_league_avg", "Deflections"), ("steals_per100", "Steals"),
          ("charges_drawn_vs_league_avg", "Charges drawn"), ("fouls_per100", "Fouls"),
          ("bad_pass_steals_per100", "Passes picked off: bad_pass_steals_per100"), ("blocks_per100", "Blocks"),
          ("harder", "Harder cover"), ("height_in", "Height"), ("rating_def", "The published defense rating")]


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


m41 = _load("matchup_results", "41_matchup_results.py")
T = m41.EVENT[2]


def short(trait: str) -> str:
    return trait.replace("matchup_", "").replace("_per100", "")


def words(trait: str) -> tuple:
    """(the measure in plain words, its version)."""
    name = short(trait)
    timed = name.endswith("_by_time")
    return PLAIN[name.replace("_by_time", "")], "By time" if timed else "At the event"


def signed(value: float, digits: int = 2) -> str:
    """A number a sheet will not read as a formula: "up 0.12", "down 0.12" or "0.00"."""
    if round(value, digits) == 0:
        return f"{0:.{digits}f}"
    return f"{'up' if value > 0 else 'down'} {abs(value):.{digits}f}"


def main() -> int:
    verdicts = pd.read_csv(wd.OUT / "results_verdicts.csv")
    lean = pd.read_csv(wd.OUT / "results_lean.csv")
    lean = lean[(lean.end == "defense") & (lean.stage == "defense target") & (lean.run == "width free")]
    joint = pd.read_csv(wd.OUT / "perimeter_joint.csv")
    joint = joint[(joint.stage == "defense target") & (joint.run == "width free")]
    reads = pd.read_csv(wd.OUT / "turnover_reads.csv")
    screen = pd.read_csv(wd.OUT / "results_screen.csv").set_index("added")
    by_length = pd.read_csv(wd.OUT / "event_credit_by_length.csv")
    main_defender = pd.read_csv(wd.OUT / "event_credit_main_defender.csv").drop(columns="season").mean()
    groups = pd.read_csv(wd.OUT / "event_credit_groups.csv").drop(columns="season").groupby("defenders").mean()
    described = pd.read_csv(wd.OUT / "results_describe.csv")
    correlations = pd.read_csv(wd.OUT / "results_describe_correlations.csv", index_col=0)
    names = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")) if len(sys.argv) > 1 else []

    rows, bold, wide, heads, two = [], [], [], [], []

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
        (heads if header else two).append(len(rows))
        if header:
            two.append(len(rows))
        rows.append([first, second])

    def of_all(model, trait, what):
        r = lean[(lean.model == model) & (lean.trait == trait) & (lean.what == what)]
        assert len(r) == 1, (model, trait, what, len(r))
        return r.iloc[0]

    def of_perimeter(fit, what):
        r = joint[(joint.trait == fit) & (joint.what == what)]
        assert len(r) == 1, (fit, what, len(r))
        return r.iloc[0]

    def three(r) -> list:
        return [signed(r["mean"], 2), round(float(r.standard_error), 2),
                f"{int(r.seasons_above_0)} of {int(r.seasons)}"]

    title("What attackers do against each defender, and whether the ratings miss it")
    line("Written 2026-12-08 for your pick, the matchup-results read. Read-only: nothing is built and no rating "
         "changes.")
    blank()
    title("The short answer")
    for text in ANSWER:
        line(text)
    blank()

    title("What the held-back games say")
    line("The test: each rating is built without a quarter of the season's games, and those held-back games are "
         "scored against it. Up means the held-back games say defenders high in the measure are better than rated. "
         "The unit is points per 100 possessions for one defender one standard deviation higher, on the target the "
         "defense rating is fitted to.")
    line("Each measure is what his attackers did against him less what the same attackers do against everyone else, "
         "per 100 matchup possessions. A matchup possession is a possession, or the part of one, in which the "
         "league's tracking pairs this defender with this attacker. Higher is better defense. The two versions are "
         "explained further down.")
    line("Perimeter defenders are those who mostly guard the other team's small or middle players, as in the "
         "earlier tabs.")
    line("A verdict needs all four: 2 standard errors from 0, the same sign in 7 or more of the 9 seasons, the same "
         "result whether or not the test may stretch or shrink the ratings first, and 2 or more away from 100 "
         "shuffled copies. A shuffled copy hands every player another player's numbers, to show what chance alone "
         "gives.")
    head(["Measure", "Version", "Among", "Points per 100 better than rated", "Standard error", "Seasons above 0 of 9",
          "Distance from the shuffled copies", "The same with the ratings scored as they stand", "Verdict"])
    for role in ("primary", "control"):
        for model, among in (("alone", "All players"), ("among the perimeter defenders", "Perimeter defenders")):
            for trait in m41.TRAITS:
                mine = verdicts[(verdicts.trait == trait) & (verdicts.model == model) & (verdicts.role == role)]
                if mine.empty:
                    continue
                r = mine.iloc[0]
                measure, version = words(trait)
                rows.append([measure, version, among, signed(r["width free: mean"], 2),
                             round(float(r["width free: standard error"]), 2), int(r["width free: seasons above 0"]),
                             signed(r["width free: against shuffled"], 1), signed(r["own width: mean"], 2),
                             VERDICT[r.verdict] if role == "primary" else "The control"])
    for text in FOUND:
        line(text)
    blank()

    title("Turnovers forced at the event: what was tried to make it go away")
    line("The same held-back test with other things standing beside the measure. If the measure were only a stand-in "
         "for one of them, it would fall to 0.")
    head(["What stands beside it", "All players: points per 100 better than rated", "Standard error",
          "Seasons above 0", "Perimeter defenders: points per 100 better than rated", "Standard error",
          "Seasons above 0"])
    last = T + ".last_season"
    everything = "beside who he guards, starts and the box score"
    attacks = [
        ("Nothing", of_all("alone", T, T), of_perimeter("alone", T + ".perimeter")),
        ("Who he guards", of_all("beside who he guards", T, T),
         of_perimeter("beside who he guards", T + ".perimeter")),
        ("Who he guards, his starts, steals, blocks, fouls, defensive rebounds and height",
         of_all(everything, T, T), of_perimeter(everything, T + ".perimeter")),
        ("The shots charged to him", of_all("the three primaries together", "at the event", T),
         of_perimeter("beside the shots charged to him", T + ".perimeter")),
        ("All of those at once", of_all("the three primaries " + everything, "at the event", T),
         of_perimeter("beside all of those and the shots charged to him", T + ".perimeter")),
        ("The same measure counted by time", of_all("at the event beside by time", T, T),
         of_perimeter("beside the by-time version", T + ".perimeter")),
        ("Last season's number in place of this season's, 8 seasons", of_all("last season's", T, last),
         of_perimeter("last season's", last + ".perimeter")),
    ]
    for label, everyone, perimeter in attacks:
        rows.append([label, *three(everyone), *three(perimeter)])
    line("In the all-players column the two rows with the shots charged to him also hold the points charged to him.")
    for text in ATTACKED:
        line(text)
    blank()

    title("Where the size sits")
    line("Defenders in fifths by turnovers forced at the event, each fifth against the middle fifth.")
    head(["Fifth", "All players: points per 100 better than rated", "Standard error", "Seasons above 0",
          "Perimeter defenders: points per 100 better than rated", "Standard error", "Seasons above 0"])
    for label in ("bottom fifth", "second fifth", "fourth fifth", "top fifth"):
        everyone = of_all("fifths of everyone", T, f"{T}.everyone.{label}")
        perimeter = of_all("fifths of the perimeter defenders", T, f"{T}.perimeter.{label}")
        rows.append([label.capitalize(), *three(everyone), *three(perimeter)])
    blank()

    title("What the measure is")
    line("Correlations among 2,160 perimeter regular seasons of 2017-18 to 2025-26. 1.00 is the same thing and 0 is "
         "no relation.")
    head(["Turnovers forced at the event, beside his", "Correlation"])
    mine = reads[(reads.among == "perimeter regulars") & (reads.kind == "correlation")].set_index("beside").value
    for column, label in BESIDE:
        rows.append([label, round(float(mine[column]), 2)])
    for text in MEASURE:
        line(text)
    blank()

    title("As a rating input: the quick screen")
    line("Each measure is added to Box Adj on defense and scored on the within-season WOWY test for the nine seasons "
         "with matchup data. Down means the test's error falls, which is better.")
    head(["Added to Box Adj on defense", "Change in the test's error", "In standard errors", "Seasons better of 9",
          "Against a shuffled copy, in standard errors", "Go"])
    for label, plain in SCREEN_ROWS:
        r = screen.loc[label]
        rows.append([plain, signed(r.change, 3), signed(r.z, 2), int(r.seasons_better),
                     signed(r.against_shuffled_z, 2), "Yes" if bool(r.go) else "No"])
    for text in SCREENED:
        line(text)
    blank()

    if names:
        title("2025-26 names")
        for text in NAMES_NOTE:
            line(text)
        for row in names:
            if len(row) == 1:
                bold.append(len(rows))
                wide.append(len(rows))
                rows.append(row)
            elif row and row[0] == "Player":
                head(row)
            else:
                rows.append(row if row else [""])
        blank()

    title("How the league counts a shot against a defender")
    line("A matchup possession is split among the defenders by the time each spent on the attacker. A shot, a point "
         "or a turnover is not split. It goes whole to the defender who is on the attacker at the moment it happens.")
    line("The proof is in the rows. If shots were split by time like possessions, a row's shots per 100 matchup "
         "possessions would not depend on how long the pair was matched.")
    head(["How long the pair was matched in the game, in matchup possessions", "Share of all matchup possessions",
          "Attacker's shots per 100 matchup possessions", "Attacker's points per 100 matchup possessions",
          "Attacker's turnovers per 100 matchup possessions"])
    means = by_length.drop(columns="season").groupby("row length", sort=False).mean()
    for label, row in means.iterrows():
        rows.append([label.capitalize(), f"{100 * row['share of possessions']:.0f}%", round(row["fga per 100"], 1),
                     round(row["points per 100"], 1), round(row["turnovers per 100"], 2)])
    line("Averages of the nine seasons 2017-18 to 2025-26. Every season shows the same step.")
    line(f"The defender who spends the most time on an attacker in a game has "
         f"{100 * main_defender['share of possessions']:.0f}% of the attacker's matchup possessions and is charged "
         f"with {100 * main_defender['share of fga']:.0f}% of his shots, "
         f"{100 * main_defender['share of points']:.0f}% of his points and "
         f"{100 * main_defender['share of turnovers']:.0f}% of his turnovers.")
    big, small = groups.loc["guards the big"], groups.loc["perimeter"]
    line(f"Big men are charged with {big['fga per 100']:.1f} shots per 100 of their own matchup possessions and "
         f"perimeter defenders with {small['fga per 100']:.1f}. The offense scores the same with either on the "
         f"floor: {big['team_points per 100']:.1f} and {small['team_points per 100']:.1f} points per 100.")
    line("So when an attacker beats his man and a helper picks him up at the rim, the shot is charged to the helper. "
         "A number built from the rows as they are rewards the defender who was beaten.")
    blank()

    title("The two versions of each measure")
    pair("Version", "What it is", header=True)
    pair("At the event", "The counts as the league's rows hold them: what the attacker did while this defender was "
                         "the one on him at that moment, less what the same attacker does per matchup possession "
                         "against everyone else.")
    pair("By time", "Each attacker's whole game is spread over his defenders by the time each spent on him, wherever "
                    "the shots were taken. Example: an attacker takes 20 shots on 80 matchup possessions in a game "
                    "and 48 of those possessions were against one defender. 12 shots count on that defender. Then "
                    "the same subtraction.")
    line("By time cannot be bent by who was nearest at the shot. Its price: it also holds what the attacker did "
         "against the other defenders in that game, and it is about half as repeatable.")
    line("Both come from the games the rating was built on only, so the held-back games never enter a measure.")
    head(["Measure", "Version", "Odd games against even games", "This season against his next season",
          "With his blocks", "With his height", "With harder cover", "With the published defense rating"])
    halves = described[described.table == "halves"]
    yearly = described[described.table == "next season"]
    for trait in (*m41.PRIMARY, m41.CONTROL):
        name = short(trait)
        measure, version = words(trait)
        rows.append([measure, version, round(float(halves[f"halves.{name}"].mean()), 2),
                     round(float(yearly[name].mean()), 2), round(float(correlations.loc["blocks_per100", name]), 2),
                     round(float(correlations.loc["height_in", name]), 2),
                     round(float(correlations.loc["assignment", name]), 2),
                     round(float(correlations.loc["rating_def", name]), 2)])
    line("Defenders with 1,000 or more defensive possessions, 3,324 player-seasons. The first two columns say how "
         "well one half of the games predicts the other and one season the next. The last four are correlations.")
    line("Harder cover is the study's measure of who he guards: attackers_guarded_self_creation_per100 less the same "
         "number for the average attacker on the floor against him.")
    blank()

    title("What this read cannot say")
    pair("Limit", "Detail", header=True)
    limits = [
        "The league pairs players by where they stand, not by the coach's call, and records no switch and no help.",
        "The rows cannot say what kind of turnover it was or who caused it. The credit goes to the defender on the "
        "attacker when the ball is lost, so a helper's digs are in the measure.",
        "A defender's number holds the help behind him. A guard in front of a rim protector takes shots away that "
        "the big man took away.",
        "Totals for a game only: nothing by quarter, by clock or by possession.",
        "Nine seasons. Nothing before 2017-18.",
    ]
    for k, text in enumerate(limits, 1):
        pair(k, text)

    width = max(WIDTH, max(len(row) for row in rows))
    for k, row in enumerate(rows):
        for cell in row:
            if isinstance(cell, str):
                assert not (cell and cell[0] in "+-="), (k, cell)
                assert "(" not in cell and ")" not in cell, (k, cell)
    merges = [[k, 0, width] for k in wide] + [[k, 1, width] for k in two]
    out = {"rows": [row + [""] * (width - len(row)) for row in rows], "bold": bold, "heads": heads,
           "merges": sorted(merges), "width": width}
    (HERE / "results_tab_rows.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(rows), "rows,", width, "columns; bold", bold, "; heads", heads)
    for k, row in enumerate(rows, 1):
        print(k, " | ".join(str(c) for c in row)[:260])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
