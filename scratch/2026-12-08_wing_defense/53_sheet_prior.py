"""The rows of the results sheet's tab "Two inputs tested" after experiment 148, for the owner, in plain words: the two
matchup inputs in the box-score prior beside the same two in Box Adj (experiment 147's rebuild), both in the test
setting against today's ratings.  The short answer, the two inputs and the two places, the tests for each version and
head to head, the by-season result, whether the study's under-rating is gone, the 2025-26 top 20, the largest moves on
defense, how each version moves the regulars, the move by height, and what was not tested.  It replaces
52_sheet_rebuild.py's rows, which were the Box Adj version alone.

Reads outputs/csv/wowy_prior148_seasons.csv and wowy_prior148p_seasons.csv (check 151: today's, the nothing-changed
rebuild, the Box Adj version and one of the two new builds each), outputs/yoy_<tag>.parquet for wing147b, matched147b,
prior148, matched_prior148, prior148p, matched_prior148p and noise_rd143 (check 63),
outputs/wing_defense/lean148_seasons.csv (lean147.py with the two new builds added), the four test tables
(outputs/season_ratings_<name>.parquet) and the side season panel (the two inputs and the heights).  The sentences
that state a result are at the top, written after the numbers were read.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/53_sheet_prior.py [--payload DIR]

Writes prior_tab.json beside this script; `--payload DIR` also writes what the Sheets connector is given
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
TODAY, BOX_ADJ, PRIOR, COPIES, NOISE = "rd143", "wing147b", "prior148", "prior148p", "noise_rd143"
SEASONS = list(range(2018, 2027))
GUARDED, FORCED = "attackers_guarded_self_creation_over_faced_per100", "matchup_turnovers_forced_per100"
REGULAR = 1000
SAME = 1e-9
TITLE = "The two wing-defense inputs: in the box-score prior or in Box Adj, December 8, 2026"
ANSWER = [               # written once the numbers were read
    "1. Box Adj is the right place for the two inputs. In the box-score prior they do almost nothing: the "
    "within-season error falls 0.007, against 0.108 in Box Adj. Head to head Box Adj is better by 0.101, which is "
    "4.4 standard errors, in 8 of the 9 seasons.",
    "2. The box-score prior version does what its shuffled copies do. With the two inputs dealt out at random the "
    "error falls 0.003, and the same players move the same way. What is left for the real inputs is 0.004, which is "
    "1.8 standard errors and under the line of 2 set beforehand.",
    "3. Players barely move in the box-score prior version. Among regulars the median move on defense is 0.02 and "
    "the largest 0.15. Box Adj moves them a median 0.09 and up to 0.62. The stoppers' under-rating the study found "
    "stays at 0.15 for harder cover against 0.16 today. Box Adj takes it to 0.02.",
    "4. Why: the prior's model leans on steals and blocks and gives little to any stat that exists only in recent "
    "seasons. Harder cover gets 0.1% of its weight and turnovers forced 0.3%. The six hustle stats, which start in "
    "2016-17 and 2017-18, get 0.05% to 1.4%.",
    "5. The signal is there for the prior to find. The prior's model is trained to predict a player's career RAPM on "
    "defense. A player one standard deviation harder in cover has a career RAPM 0.12 to 0.24 better than his box "
    "score predicts. Turnovers forced on his own man adds little there beyond steals and deflections. The model as "
    "it is set cannot use either.",
    "6. Separately, both versions share a flaw for players who barely play. A player with 20 or fewer defensive "
    "possessions has no real turnovers-forced reading and is set to a number made of a handful of plays. In the Box "
    "Adj version 45 of the 443 player-seasons with under 100 defensive possessions rise 0.5 or more on defense, the "
    "largest 2.11 for Tahjere McCall on 19 possessions in 2018-19. It needs a repair before a full build.",
]
TERMS = [
    "Harder cover: how much more his own man creates his own shot than the average attacker on the floor against "
    "him, per 100 possessions. In the code: attackers_guarded_self_creation_over_faced_per100.",
    "Turnovers forced on his own man: the turnovers of the players he guarded while he guarded them, less what those "
    "players' turnover rates against everyone else predict, per 100 matchup possessions. In the code: "
    "matchup_turnovers_forced_per100.",
    "Both come from the league's per-game matchup box scores, which start in 2017-18, and both are used on the "
    "defense end only.",
    "In Box Adj: the two inputs join the correction learned from lineup swaps. The box-score prior is today's. This "
    "is the version built earlier today.",
    "In the box-score prior: the two inputs join the 18 defensive inputs of the model that predicts a player's "
    "rating from his own stats. Box Adj is today's. This is the version you asked for tonight.",
    "Shuffled copies: the same build as the box-score prior version with each input's values dealt out at random "
    "among the season's players. It shows what two more columns do to the box-score prior with no information in "
    "them.",
    "Both versions rate 2017-18 to 2025-26 with the inputs and leave every earlier season as today's.",
    "Within-season WOWY test: ratings fitted on three quarters of a season's games are scored on the quarter held "
    "back. Year-over-year test: one season's ratings predict the seasons before and after. Change is the build's "
    "error less today's. Below 0 is better in every table.",
]
TESTS_NOTE = [
    "The 16 readings are the year-over-year readings whose predicting ratings are from 2018 on. The other 40 of the "
    "56 cannot move, since seasons before 2018 are today's.",
    "Widths matched: each side of the new ratings is rescaled to today's spread before scoring, so a wider or "
    "narrower table is not what is being scored.",
    "Rebuild with nothing changed: today's ratings rebuilt with the players dealt into different groups when the "
    "prior is trained. On the 16 readings it reads 0.025 and 0.041 better than today in a steady way, so a "
    "difference of that size between two builds can come from that deal alone.",
]
HEAD_NOTE = [
    "Above 0 means the box-score prior version has the larger error. The third row first takes off what two extra "
    "columns do by themselves.",
]
SEASON_NOTE = [
    "2025-26 is the one season where the box-score prior version reads better than the Box Adj version. It is also "
    "the one season where the Box Adj version is not better than today.",
]
LEAN_NOTE = [
    "Under-rated by: what the held-back games say a defender one standard deviation higher in the trait is worth "
    "beyond his rating, in points per 100, scored on what the defense rating is fitted to: points allowed with "
    "opponent threes priced at the shooter's expected rate. A reading near 0 means the rating already gives the "
    "trait its due.",
]
LEAN_RESULT = [
    "Box Adj removes the under-rating for harder cover and halves it for turnovers forced. The box-score prior "
    "version leaves both where they were, and so do its shuffled copies.",
]
NAMES_NOTE = [
    "The same 20 players are the top 20 in all three tables, and the first seven keep their order. In the box-score "
    "prior version no top-20 player's total moves more than 0.12, and its shuffled copies move them the same way. "
    "These are the test tables, built the way every experiment is compared.",
]
MOVES_NOTE = [
    "Regulars of 1,000 or more defensive possessions in 2025-26, ordered by the move in the box-score prior version. "
    "Its largest rise is 0.09 and its largest fall 0.08. Box Adj's are 0.58 and 0.47.",
]
SPREAD_NOTE = [
    "Regulars of 1,000 or more defensive possessions, 2017-18 to 2025-26. Follows is the correlation between a "
    "player's move on defense and the input: 1 means the move is the input, 0 means no relation.",
]
SPREAD_RESULT = [
    "The box-score prior version and its shuffled copies move the regulars alike: the correlation between the two "
    "sets of moves is 0.95. Between the box-score prior version and the Box Adj version it is 0.21.",
    "The shuffled copies hold no information, yet their moves lean toward harder cover at 0.26. Two more columns "
    "change which stats each tree of the prior's model is shown, and that alone lifts guards and wings a little. So "
    "most of the 0.31 of the box-score prior version is that, not the input.",
    "Per standard deviation of harder cover a regular gains 0.107 on defense in the Box Adj version and 0.010 in "
    "the box-score prior version, of which 0.007 is there with the shuffled copies too. Per standard deviation of "
    "turnovers forced he gains 0.060 in the Box Adj version and 0.001 in the box-score prior version.",
]
HEIGHT_NOTE = [
    "Mean move on defense, weighted by possessions. Box Adj moves a little credit from big men to guards. The "
    "box-score prior version moves about a quarter as much the same way.",
]
LIMITS = [               # what was not tested, written with the result
    "Box Adj was left as it is today in the box-score prior version. Its weights were not refit beside the changed "
    "prior. With moves this small a refit would change little.",
    "The two inputs in both places at once: not built.",
    "A box-score prior that can use a stat from recent seasons only, for example a straight line fitted on the "
    "seasons from 2018 on: not built. It is a proposal.",
    "The six hustle stats as Box Adj inputs: not screened. They sit in the same model of the prior at 0.05% to 1.4% "
    "of its weight.",
    "Harder cover alone in Box Adj: not built. Point 5 above leans toward it without settling it.",
    "The repair for players with few possessions: not made yet.",
]


def shared():
    spec = importlib.util.spec_from_file_location("sheet_rebuild", HERE / "52_sheet_rebuild.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def season_errors() -> pd.DataFrame:
    """season x build: check 151's error at the shipped stage over every stint."""
    frames = [pd.read_csv(f"outputs/csv/wowy_{tag}_seasons.csv") for tag in (PRIOR, COPIES)]
    frame = pd.concat(frames, ignore_index=True).drop_duplicates(["system", "season", "stage", "slice"])
    frame = frame[(frame.stage == "step4") & (frame.slice == "all")]
    return frame.pivot(index="season", columns="system", values="error")


def summary(diff: pd.Series) -> tuple:
    """(mean, standard error, in standard errors, seasons better, seasons worse) of a by-season difference."""
    se = diff.std(ddof=1) / np.sqrt(len(diff))
    return (float(diff.mean()), float(se), float(diff.mean() / se), int((diff < -SAME).sum()),
            int((diff > SAME).sum()))


def main() -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--sheet-id", type=int, default=147147)
    parser.add_argument("--payload", default="", help="a directory for the connector's values and requests")
    parser.add_argument("--draft", action="store_true", help="lay the tables out before the sentences are written")
    args = parser.parse_args()
    sheet = shared()
    written = (ANSWER, TESTS_NOTE, HEAD_NOTE, LEAN_RESULT, NAMES_NOTE, MOVES_NOTE, SPREAD_RESULT, LIMITS)
    assert args.draft or all(written), "write the sentences that state the result first"

    errors = season_errors()
    late = errors.loc[SEASONS]
    change = {name: late[name] - late[TODAY] for name in (BOX_ADJ, PRIOR, COPIES, NOISE)}
    yoy = {name: sheet.yoy(name) for name in (BOX_ADJ, PRIOR, COPIES, NOISE)}
    matched = {BOX_ADJ: sheet.yoy("matched147b"), PRIOR: sheet.yoy(f"matched_{PRIOR}"),
               COPIES: sheet.yoy(f"matched_{COPIES}")}
    ratings = {name: pd.read_parquet(f"outputs/season_ratings_{name}.parquet")
               for name in (TODAY, BOX_ADJ, PRIOR, COPIES)}
    version = {BOX_ADJ: "In Box Adj", PRIOR: "In the box-score prior",
               COPIES: "Shuffled copies in the box-score prior", NOISE: "Rebuild with nothing changed"}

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
    title("The two inputs, the two places and the two tests")
    for text in TERMS:
        line(text)
    blank()

    title("The tests, each version against today's ratings")
    head(["Version", "Within-season change, 2018-2026", "In standard errors", "Seasons better, of 9",
          "Year over year team-game, 16 readings", "In standard errors", "Year over year stint, 16 readings",
          "In standard errors"])
    body = []
    for name in (BOX_ADJ, PRIOR, COPIES, NOISE):
        mean, _, in_se, better, _ = summary(change[name])
        team, stint = sheet.reading(yoy[name], "tg", True), sheet.reading(yoy[name], "mse", True)
        body.append([version[name], round(mean, 3), round(in_se, 2), better, round(team[0], 3), round(team[1], 2),
                     round(stint[0], 3), round(stint[1], 2)])
    table(body, "0.000")
    blank()
    head(["Version, widths matched", "Year over year team-game, 16 readings", "In standard errors",
          "Year over year stint, 16 readings", "In standard errors"])
    body = []
    for name in (BOX_ADJ, PRIOR, COPIES):
        team, stint = sheet.reading(matched[name], "tg", True), sheet.reading(matched[name], "mse", True)
        body.append([version[name], round(team[0], 3), round(team[1], 2), round(stint[0], 3), round(stint[1], 2)])
    table(body, "0.000")
    blank()
    head(["Version, all 56 readings", "Year over year team-game", "In standard errors",
          "Year over year team-game, widths matched", "In standard errors"])
    body = []
    for name in (BOX_ADJ, PRIOR, COPIES):
        plain, same_width = sheet.reading(yoy[name], "tg", False), sheet.reading(matched[name], "tg", False)
        body.append([version[name], round(plain[0], 3), round(plain[1], 2), round(same_width[0], 3),
                     round(same_width[1], 2)])
    table(body, "0.000")
    for text in TESTS_NOTE:
        line(text)
    blank()

    title("Head to head on the within-season WOWY test, 2018-2026")
    head(["Comparison", "Difference", "Standard error", "In standard errors", "Seasons better", "Seasons worse"])
    pairs = (("Box-score prior version less Box Adj version", late[PRIOR] - late[BOX_ADJ]),
             ("Box-score prior version less its shuffled copies", late[PRIOR] - late[COPIES]),
             ("Box-score prior version over its shuffled copies, less Box Adj version over today's",
              (late[PRIOR] - late[COPIES]) - (late[BOX_ADJ] - late[TODAY])))
    body = []
    for label, diff in pairs:
        mean, se, in_se, better, worse = summary(diff)
        body.append([label, round(mean, 3), round(se, 3), round(in_se, 2), better, worse])
    table(body, "0.000")
    for text in HEAD_NOTE:
        line(text)
    blank()

    title("Within-season WOWY by season, each build's error less today's")
    head(["Season", "In Box Adj", "In the box-score prior", "Shuffled copies", "Rebuild with nothing changed",
          "Box-score prior less Box Adj"])
    table([[sheet.season_label(s), round(float(change[BOX_ADJ][s]), 3), round(float(change[PRIOR][s]), 3),
            round(float(change[COPIES][s]), 3), round(float(change[NOISE][s]), 3),
            round(float(late[PRIOR][s] - late[BOX_ADJ][s]), 3)] for s in SEASONS], "0.000")
    for text in SEASON_NOTE:
        line(text)
    blank()

    title("Is the under-rating the study found gone?")
    for text in LEAN_NOTE:
        line(text)
    head(["Trait", "Under-rated by, today", "Standard error", "In Box Adj", "Standard error",
          "In the box-score prior", "Standard error", "Shuffled copies"])
    lean = pd.read_csv("outputs/wing_defense/lean148_seasons.csv")
    lean = lean[(lean.run == "width free") & (lean.stage == "defense target")]
    body = []
    for model, what, label in (("alone", "assignment", "Harder cover"),
                               ("alone", FORCED, "Turnovers forced on his own man"),
                               ("perimeter and big", f"{FORCED}.perimeter",
                                "Turnovers forced, perimeter defenders only")):
        part = lean[(lean.model == model) & (lean.what == what)]
        record = [label]
        for arm in ("today", "new", "prior"):
            v = part[part.arm == arm].set_index("season").value
            record += [round(v.mean(), 3), round(v.std(ddof=1) / np.sqrt(len(v)), 3)]
        record.append(round(part[part.arm == "control"].value.mean(), 3))
        body.append(record)
    table(body, "0.000")
    for text in LEAN_RESULT:
        line(text)
    blank()

    keys = ["season", "player_id"]
    frame = ratings[TODAY][[*keys, "player_name", "poss_def", "rating_off", "rating_def", "rating_total"]].copy()
    for name in (BOX_ADJ, PRIOR, COPIES):
        other = ratings[name][[*keys, "rating_def", "rating_total"]].rename(
            columns={"rating_def": f"def_{name}", "rating_total": f"total_{name}"})
        frame = frame.merge(other, on=keys, how="left")
        frame[f"move_{name}"] = frame[f"def_{name}"] - frame.rating_def
    panel = pd.read_parquet("outputs/prior148/season_panel.parquet",
                            columns=[*keys, "side", GUARDED, FORCED, "height_in"])
    panel = panel[panel.side == "D"].drop(columns="side")
    frame = frame.merge(panel, on=keys, how="left")
    last = frame[frame.season == 2026].copy()

    title("2025-26 top 20")
    for text in NAMES_NOTE:
        line(text)
    head(["Player", "Total today", "Total, in Box Adj", "Total, in the box-score prior", "Defense today",
          "Defense move, in Box Adj", "Defense move, in the box-score prior"])
    tops = set()
    for column in ("rating_total", f"total_{BOX_ADJ}", f"total_{PRIOR}"):
        tops |= set(last.nlargest(20, column).player_id)
    top = last[last.player_id.isin(tops)].sort_values(f"total_{PRIOR}", ascending=False)
    table([[r.player_name, round(r.rating_total, 2), round(getattr(r, f"total_{BOX_ADJ}"), 2),
            round(getattr(r, f"total_{PRIOR}"), 2), round(r.rating_def, 2), round(getattr(r, f"move_{BOX_ADJ}"), 2),
            round(getattr(r, f"move_{PRIOR}"), 2)] for r in top.itertuples()], "0.00")
    blank()

    regulars = last[last.poss_def >= REGULAR].sort_values(f"move_{PRIOR}", ascending=False)
    for label, part in (("2025-26: the 12 largest rises on defense in the box-score prior version", regulars.head(12)),
                        ("2025-26: the 12 largest falls on defense in the box-score prior version",
                         regulars.tail(12).iloc[::-1])):
        title(label)
        if "rises" in label:
            for text in MOVES_NOTE:
                line(text)
        head(["Player", "Defense today", "Move, in the box-score prior", "Move, in Box Adj", "Harder cover",
              "Turnovers forced on his own man", "Defensive possessions"])
        table([[r.player_name, round(r.rating_def, 2), round(getattr(r, f"move_{PRIOR}"), 2),
                round(getattr(r, f"move_{BOX_ADJ}"), 2), round(getattr(r, GUARDED), 2), round(getattr(r, FORCED), 2),
                int(r.poss_def)] for r in part.itertuples()], "0.00")
        blank()

    title("How each version moves the regulars on defense")
    for text in SPREAD_NOTE:
        line(text)
    head(["Version", "Regulars", "Median move", "Largest move", "Moved 0.1 or more", "Follows harder cover",
          "Follows turnovers forced"])
    many = frame[frame.season.isin(SEASONS) & (frame.poss_def >= REGULAR)]
    body = []
    for name in (BOX_ADJ, PRIOR, COPIES):
        move = many[f"move_{name}"]
        both = many[[f"move_{name}", GUARDED, FORCED]].dropna()
        body.append([version[name], len(move), round(float(move.abs().median()), 3), round(float(move.abs().max()), 3),
                     int((move.abs() >= 0.1).sum()),
                     round(float(np.corrcoef(both[f"move_{name}"], both[GUARDED])[0, 1]), 2),
                     round(float(np.corrcoef(both[f"move_{name}"], both[FORCED])[0, 1]), 2)])
    table(body, "0.000")
    for text in SPREAD_RESULT:
        line(text)
    blank()

    title("Mean move on defense by height, regulars of 2017-18 to 2025-26")
    for text in HEIGHT_NOTE:
        line(text)
    head(["Height", "Regulars", "Mean move, in Box Adj", "Mean move, in the box-score prior"])
    tall = many.dropna(subset=["height_in"]).copy()
    tall["height"] = pd.cut(tall.height_in, [0, 76.5, 80.5, 100], labels=["6-4 and under", "6-5 to 6-8", "6-9 and over"])
    body = []
    for name in ("6-9 and over", "6-5 to 6-8", "6-4 and under"):
        mine = tall[tall.height == name]
        body.append([name, len(mine)] + [round(float(np.average(mine[f"move_{arm}"], weights=mine.poss_def)), 2)
                                         for arm in (BOX_ADJ, PRIOR)])
    table(body, "0.00")
    blank()

    title("What this did not test")
    for text in LIMITS:
        line(text)

    sheet.finish(rows, bold, wide, heads, formats, args.sheet_id, args.payload, saved="prior_tab.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
