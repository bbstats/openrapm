"""The "Read me" tab of the results sheet as rows: the claim part by part with a verdict and its number, the three
things the claim does not mention, how to read the numbers, the tabs, and what the two reviews changed.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/38_sheet_readme.py <file to write>

The numbers that come from this study's last fits are read from the files (36, the second review's fifths, the two
screens, the matchup-results read of 42); the rest are quoted from the other tabs, whose rows were checked against the logs when they were written.  Prints the
bold rows and the rows that hold one sentence across the tab (0-based).
"""
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wd  # noqa: E402

spec = importlib.util.spec_from_file_location("head", HERE / "37_sheet_head.py")
head = importlib.util.module_from_spec(spec)
spec.loader.exec_module(head)
CREATION = head.CREATION
TURNOVERS = "matchup_turnovers_forced_per100"


def main() -> int:
    table = pd.read_csv(wd.OUT / "own_target.csv")
    table = table[(table.run == head.RUN) & (table.end == "defense")]

    def value(source, model, trait, what, stage, column="mean"):
        part = table[(table.source == source) & (table.model == model) & (table.trait == trait)
                     & (table.what == what) & (table.stage == stage)]
        assert len(part) == 1, (source, model, trait, what, stage, len(part))
        return float(part[column].iloc[0])

    average = head.average_player()
    line = value("line", "everyone", CREATION, CREATION, "defense target")
    harder = value("assignment", "faced and assignment", "assignment", "assignment", "defense target")
    cases = value("test cases", "every stint", "flag", "flag", "defense target")
    cases_error = value("test cases", "every stint", "flag", "flag", "defense target", "standard_error")
    playoffs = pd.read_csv(wd.OUT / "verdicts.csv")
    top, top_scored = average["pq5"]["target_miss"][0], average["pq5"]["miss"][0]
    bottom, second, big = (average[name]["target_miss"][0] for name in ("pq1", "pq2", "bigflag"))
    threes, big_threes = average["pq5"]["three_part"], average["bigflag"]["three_part"]
    few = value("fifths", "top fifth by steals", "assignment", "top fifth, few steals", "defense target")
    many = value("fifths", "top fifth by steals", "assignment", "top fifth, many steals", "defense target")
    screen = pd.read_csv(wd.OUT / "screen.csv").set_index("added").loc["assignment, defense"]
    low, high = sorted((abs(second), abs(bottom)))

    rows, bold, wide = [], [], []

    def sentence(text, strong=False):
        if strong:
            bold.append(len(rows))
        wide.append(len(rows))
        rows.append([text])

    sentence("The wing defense problem: what is true and what is not", True)
    sentence("Run 2026-12-08 on OpenRAPM's data: 30 seasons of games, and the league's matchup tables for 2018 to 2026. "
             "Two adversarial reviews were run against the findings; what they changed is at the bottom.")
    rows.append([])
    sentence("The short answer", True)
    sentence("The claim's conclusion is right in direction and small in size. The reason it gives is wrong.")
    sentence(f"A defender who takes the hardest covers is rated a little too low on defense: about {top:.1f} points per "
             f"100 on what the rating is fitted to, about {top_scored:.1f} if opponents' missed threes with him on the "
             "floor count as his.")
    sentence("It is not steals and blocks. Stoppers get more steals than other perimeter defenders, not fewer.")
    sentence(f"The bigger error is at the other end. Perimeter defenders with the easiest covers are rated {low:.1f} to "
             f"{high:.1f} too high. Big men are rated about {big:.1f} too low.")
    sentence("Nothing extra is established for the playoffs or late in close games.")
    rows.append([])
    sentence("The claim, part by part", True)
    bold.append(len(rows))
    rows.append(["Part of the claim", "Verdict", "The number", "Tab"])
    rows.append(["Guards and big men top the defensive metrics", "Big men yes, guards no",
                 "Of the top 30 defenders of each season, 2018 to 2026, big men hold 217 of 270 spots and the players "
                 "who guard the small hold 22. By chance each group would hold about 90.", "Who rates well"])
    rows.append(["They top them because of steals and blocks", "No: the games agree without the box score",
                 "With no box score read at all, a player of the tallest third goes with 1.04 fewer points allowed per "
                 f"100, in 30 of 30 seasons. On games the rating never saw, big men are still {big:.2f} too low.",
                 "Who rates well, Stoppers vs ratings"])
    rows.append(["Guarding the best player costs a wing steals and blocks", "False",
                 "A game with all of his matchup time on the other team's top creator against a game with none: 0.11 "
                 "to 0.15 more steals per 100, 0.5 to 0.6 more deflections, 0.04 to 0.08 fewer blocks. On nights the "
                 "top creator sat out, the stoppers' steals did not rise: 0.02, standard error 0.03.",
                 "Steals and blocks"])
    rows.append(["Guarding isolation players leads to fewer steals and blocks anyway",
                 "False for the defender, true per play",
                 "An isolation ends in a turnover 9.4% of the time against 15.6% for a pick-and-roll ball handler. But "
                 "the same defender forces 1.78 more turnovers per 100 matchup possessions on a top creator than on "
                 "anyone else, on a base of 2.37, because the ball comes to his man more.",
                 "Steals and blocks, How the game changes"])
    rows.append(["The game slows and turns to isolations in the playoffs and late", "True, and small",
                 "Isolations are 7.3% of plays in the regular season and 9.6% in the playoffs. Pace falls by 2.7 "
                 "possessions per 48. The stoppers' covers get harder: the attackers they guard go from 11.8 to 13.0 "
                 "self-created shots per 100.", "How the game changes"])
    rows.append(["So the under-rating is larger in the playoffs and late", "Not established",
                 "Among perimeter defenders the number changes by 0.07 in the playoffs, standard error 0.19, and by "
                 "0.42 late in close games, standard error 0.27. A playoff finding from the first run was withdrawn: "
                 "most of it was opponents' three-point makes.", "Stoppers vs ratings, Playoffs, 30 seasons"])
    rows.append(["So all-in-one metrics under-value the on-ball stopper", "True in direction, small in size",
                 f"{min(line, harder):.2f} to {max(line, harder):.2f} points per 100 for each standard deviation harder "
                 f"the cover, in 8 of 9 seasons. The top fifth of perimeter defenders: {top:.2f} too low on what the "
                 f"rating is fitted to, {top_scored:.2f} on points as scored. Your 72 named playoff stoppers: "
                 f"{abs(cases):.2f} the other way, standard error {cases_error:.2f}.",
                 "Stoppers vs ratings, Test cases"])
    rows.append(["Your doubt: a lockdown defender can still get steals off the ball", "Supported",
                 "The top fifth of perimeter defenders by time on the top creator has the most steals, 1.83 per 100 "
                 "against 1.44 for the bottom fifth, and a defender's steals of passes rise in the seasons he guards "
                 f"the top creator more. The stoppers with few steals are no more under-rated than the ones with many: "
                 f"{few:.2f} against {many:.2f}.", "Steals and blocks, Stoppers vs ratings"])
    rows.append([])
    sentence("Three things the study found that the claim does not mention", True)
    sentence(f"The rating does not know who a defender guards. Perimeter players hidden on the weakest attacker are "
             f"rated {low:.1f} to {high:.1f} too high on defense. This season's easiest covers: Morant, Ingram, Brunson, "
             "Gilgeous-Alexander, DeRozan, Curry.")
    sentence(f"With a stopper on the floor, opponents make fewer threes than the same shooters usually do: worth "
             f"{threes[0]:.2f} for the top fifth, in {threes[2]} seasons, and it holds when his cover is taken from the "
             f"season before. With a big man on the floor they make more: {abs(big_threes[0]):.2f}. The defense rating "
             "takes three quarters of that out on purpose, as luck. Whether a defender should get credit for it is a "
             "decision about how opponents' threes are counted.")
    verdicts = pd.read_csv(wd.OUT / "results_verdicts.csv")
    forced = verdicts[(verdicts.trait == TURNOVERS) & (verdicts.model == "among the perimeter defenders")].iloc[0]
    lean = pd.read_csv(wd.OUT / "results_lean.csv")
    top = lean[(lean.model == "fifths of the perimeter defenders") & (lean.what == TURNOVERS + ".perimeter.top fifth")
               & (lean.end == "defense") & (lean.stage == "defense target") & (lean.run == head.RUN)].iloc[0]
    sentence(f"Taking the ball is rated too low. A perimeter defender one standard deviation higher in turnovers forced "
             f"on the attacker he is on is rated {forced['width free: mean']:.2f} too low on defense, in "
             f"{int(forced['width free: seasons above 0'])} of 9 seasons, apart from who he guards and from his "
             f"steals. The top fifth is about {top['mean']:.1f} too low. What his attackers score or shoot against him "
             "adds nothing. This season's highest: Harkless, Shead, Camara, Goodwin, Cissoko, Watkins.")
    rows.append([])
    sentence("Would a fix help", True)
    sentence(f"Adding harder cover to Box Adj as a defense input improves the within-season WOWY test by "
             f"{abs(float(screen.change)):.3f} over 2018 to 2026: {abs(float(screen.z)):.1f} standard errors, better "
             f"in {int(screen.seasons_better)} of {int(screen.seasons)} seasons. That is about a third of what the two "
             "defense inputs adopted in November gave over 2017 to 2026. The input can only exist from 2018 on, when "
             "the matchup tables start. Nothing is built.")
    pair = pd.read_csv(wd.OUT / "results_screen.csv").set_index("added").loc[
        "turnovers_forced and assignment, defense"]
    assert bool(pair.go)
    sentence(f"Adding turnovers forced beside harder cover takes that to {abs(float(pair.change)):.3f}: "
             f"{abs(float(pair.z)):.1f} standard errors, better in {int(pair.seasons_better)} of {int(pair.seasons)} "
             "seasons, the one list of 46 screened that passes. That is about half of what the two November inputs "
             "gave over the same seasons. Nothing is built.")
    rows.append([])
    sentence("How to read the numbers", True)
    sentence("Points per 100 possessions. Too low means his team defends better with him on the floor than the ratings "
             "say, on games the rating never saw.")
    sentence("Standard error: how far a number moves from season to season, divided by the square root of the count of "
             "seasons. A number twice its standard error is unlikely to be chance. Under 0.1 is nothing.")
    sentence(f"Harder cover: the self-created shots per 100 of the attackers he guards, which is {CREATION}, less the "
             "same number for the average attacker on the floor against him. It separates the defender who takes the "
             "top creator from the one who only plays against strong fives.")
    sentence("What the rating is fitted to: points with free throws at the shooter's usual rate, and with three "
             "quarters of the luck in opponents' threes taken out.")
    rows.append([])
    sentence("The tabs", True)
    bold.append(len(rows))
    rows.append(["Tab", "What it holds"])
    for name, holds in (
            ("Test cases", "Your list: for each season, the defender on each team that won a playoff round who spent "
                           "the most time on the other team's top self-creators. 72 players with their ratings."),
            ("Stoppers vs ratings", "Every test of whether stoppers are rated too low. The answer is its first six "
                                    "lines."),
            ("2026 names", "This season's 15 hardest and 15 easiest covers among perimeter regulars."),
            ("Playoffs, 30 seasons", "Steals, blocks and height in the playoffs, 1997 to 2026, and why the first "
                                     "result was withdrawn."),
            ("Steals and blocks", "Does the assignment cost steals and blocks: eight tables."),
            ("Who rates well", "Who holds the top of the defensive ratings and where the stoppers stand."),
            ("How the game changes", "Pace, isolations and shot creation in the playoffs and late in close games."),
            ("Who guards whom", "Where the matchups come from: how the league pairs a defender with an attacker, how "
                                "repeatable it is, what the tables cannot say and what has been tried with them."),
            ("Matchup results", "What attackers score, shoot and turn over against each defender, and whether the "
                                "ratings miss it. The answer is its first five lines.")):
        wide.append(-len(rows))                    # merged from column B on
        rows.append([name, holds])
    rows.append([])
    sentence("What others have published", True)
    sentence("The claim's founding example is Shane Battier in the New York Times Magazine, 2009: few steals or blocks, "
             "guards the top scorers. The same article gives his plus-minus as strongly positive, so plus-minus found "
             "him.")
    sentence("Published work agrees that big men top defensive plus-minus with no box score input, and that a defender "
             "changes how often his man shoots far more than whether the shot goes in.")
    sentence("Nobody found has published data for the steals-and-blocks reason or for the playoff part.")
    rows.append([])
    sentence("What the two reviews changed", True)
    sentence("The first review found that my tests scored the ratings on points as scored, while the defense rating is "
             "fitted with most of the luck in opponents' threes taken out. Redone on what the rating is fitted to, the "
             "playoff finding fell from 0.87 to 0.45 and was withdrawn, and big men turned out to be rated too low by "
             "more than the first run said.")
    sentence("The second review tried to break the stopper finding: games leaking between the fit and the test, the "
             "defender's own offense, height, garbage time, last season's cover in place of this season's, the top "
             "players dropped, any one team dropped, stricter versions of the shuffled-players test. It held each "
             "time. The review also showed that the larger part of the error is the easy covers rated too high.")
    sentence("Still open: your 72 named stoppers do not show the under-rating and no split of the data explains why; "
             "and whether opponents' missed threes with a stopper on the floor are his doing.")
    width = 4
    full = [r + [""] * (width - len(r)) for r in rows]
    for i, r in enumerate(full):
        for c in r:
            assert not (isinstance(c, str) and c and (c[0] in "+-=" or "(" in c or ")" in c)), (i, c)
    with open(sys.argv[1], "w", encoding="utf-8") as handle:
        json.dump(full, handle, ensure_ascii=False)
    print(f"{len(full)} rows; bold {bold}; one sentence across {[w for w in wide if w >= 0]}; "
          f"from column B {[-w for w in wide if w < 0]}")
    print(f"playoff lines of verdicts.csv on disk: {len(playoffs)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
