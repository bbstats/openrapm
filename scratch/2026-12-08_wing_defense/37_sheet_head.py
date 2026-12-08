"""The head of the "Stoppers vs ratings" tab and its last section, as rows for the results sheet.

The head: each headline read three ways (36): on points as scored, on what the defense rating is fitted to, and the
part that is opponents' three-point makes; then the perimeter fifths and the big men against the average player (the
second review's table, outputs/wing_defense/review2/p4_real_seasons.csv).  The last section: the screen (33).

    .venv/Scripts/python scratch/2026-12-08_wing_defense/37_sheet_head.py <head file> <screen file>

Each file is a JSON list of rows; the bold rows' numbers (0-based, inside the file) are printed.
"""
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wd  # noqa: E402

CREATION = "attackers_guarded_self_creation_per100"
SHARE = "top_self_creator_guarded_share"
RUN = "width free"
PARTS = ("as scored", "defense target", "three-point part")


def cell(value, digits=3):
    return "" if pd.isna(value) else round(float(value), digits)


def average_player() -> dict:
    """The second review's fit of perimeter fifths and big men, each group against the average player: for each group
    and part of the miss, the mean over seasons, its standard error and the count of seasons above 0."""
    real = pd.read_csv(wd.OUT / "review2" / "p4_real_seasons.csv")
    fifths = real[(real.model == "perimeter fifths") & (real.run == RUN) & (real.end == "defense")]
    weights = {"pq1": 2 / 15, "pq2": 2 / 15, "pq4": 2 / 15, "pq5": 2 / 15, "bigflag": 1 / 3}
    out = {}
    for stage in ("miss", "target_miss", "three_part"):
        wide = fifths[fifths.stage == stage].pivot(index="season", columns="trait", values="value")
        mean_player = sum(wide[name] * weight for name, weight in weights.items())
        for name in (*weights, "middle"):
            v = (0.0 - mean_player) if name == "middle" else (wide[name] - mean_player)
            out.setdefault(name, {})[stage] = (float(v.mean()), float(v.std(ddof=1) / len(v) ** 0.5),
                                               f"{int((v > 0).sum())} of {len(v)}")
    return out


def head_rows() -> tuple[list, list]:
    table = pd.read_csv(wd.OUT / "own_target.csv")
    table = table[(table.run == RUN) & (table.end == "defense")]

    def read(label, source, model, trait, what):
        part = table[(table.source == source) & (table.model == model) & (table.trait == trait) & (table.what == what)]
        part = part.set_index("stage")
        assert set(PARTS) <= set(part.index), (label, sorted(part.index))
        row = [label]
        for stage in PARTS:
            r = part.loc[stage]
            row += [cell(r["mean"]), cell(r["standard_error"]), f"{int(r.seasons_above_0)} of {int(r.seasons)}"]
            if stage == "defense target":
                row.append(cell(r.get("against_shuffled"), 1))
        return row

    def value(source, model, trait, what, stage, column="mean"):
        part = table[(table.source == source) & (table.model == model) & (table.trait == trait)
                     & (table.what == what) & (table.stage == stage)]
        assert len(part) == 1, (source, model, trait, what, stage, len(part))
        return float(part[column].iloc[0])

    average = average_player()
    line = value("line", "everyone", CREATION, CREATION, "defense target")
    harder = value("assignment", "faced and assignment", "assignment", "assignment", "defense target")
    cases = value("test cases", "every stint", "flag", "flag", "defense target")
    cases_error = value("test cases", "every stint", "flag", "flag", "defense target", "standard_error")
    top, bottom, second, big = (average[name]["target_miss"][0] for name in ("pq5", "pq1", "pq2", "bigflag"))
    threes = average["pq5"]["three_part"]
    rows, bold = [], []
    bold.append(len(rows))
    rows.append(["Are the stoppers rated too low on defense? Yes, a little. The bigger error is at the other end: "
                 "perimeter defenders with the easiest covers are rated too high."])
    rows.append(["2018 to 2026, the nine seasons with matchup data, on games the rating never saw. Points per 100 "
                 "possessions. Plus: his team defends better with him on the floor than the ratings say."])
    rows.append([f"For each standard deviation harder the cover, the defense rating is {min(line, harder):.2f} to "
                 f"{max(line, harder):.2f} too low on what it is fitted to, in 8 of 9 seasons."])
    rows.append([f"Against the average player: the top fifth of perimeter defenders by harder cover is {top:.2f} too "
                 f"low, the bottom two fifths are {abs(second):.2f} and {abs(bottom):.2f} too high, the big men are "
                 f"{big:.2f} too low."])
    rows.append([f"Opponents also make fewer threes than the same shooters usually do when a stopper is on the floor: "
                 f"worth {threes[0]:.2f} for the top fifth, in {threes[2]} seasons. The rating leaves that part out on "
                 "purpose, as luck."])
    rows.append([f"Your 72 named playoff stoppers do not show it: the games put them {abs(cases):.2f} "
                 f"{'below' if cases < 0 else 'above'} their ratings, standard error {cases_error:.2f}."])
    rows.append([])
    bold.append(len(rows))
    rows.append(["How to read the three versions"])
    rows.append(["The defense rating is not fitted to points as scored. It counts free throws at the shooter's usual "
                 "rate, and it takes out three quarters of how far opponents' three-point makes ran over or under the "
                 "shooters' own percentages. So each result is shown on points as scored, on what the rating is fitted "
                 "to, and for the three-point part alone, which is the three quarters taken out."])
    rows.append(["Each line is one defender one standard deviation higher in the measure, or one defender of the named "
                 "group on the floor. Against shuffled players: how many spreads the result stands above the same fit "
                 "with every player handed another player's career of the measure; 2 or more is beyond chance. The "
                 "ratings are free to stretch here; with the ratings as published every number is within 0.1 of "
                 "these."])
    rows.append([])
    bold.append(len(rows))
    rows.append(["What is read", "On points as scored", "Standard error", "Seasons with a plus sign",
                 "On what the defense rating is fitted to", "Standard error", "Seasons with a plus sign",
                 "Against shuffled players", "The part that is opponents' three-point makes", "Standard error",
                 "Seasons with a plus sign"])
    rows.append(read(f"{CREATION}, every player", "line", "everyone", CREATION, CREATION))
    rows.append(read(f"{SHARE}, every player", "line", "everyone", SHARE, SHARE))
    rows.append(read(f"{CREATION}, among perimeter defenders", "line", "perimeter and big", CREATION,
                     CREATION + ".perimeter"))
    rows.append(read("Harder cover than the rest of his five, with the average attacker on the floor beside it",
                     "assignment", "faced and assignment", "assignment", "assignment"))
    rows.append(read("The average attacker on the floor against him, with harder cover beside it",
                     "assignment", "faced and assignment", "faced", "faced"))
    rows.append(read("Top fifth of perimeter defenders by harder cover, against the middle fifth",
                     "fifths", "fifths", "assignment", "top fifth"))
    rows.append(read("Bottom fifth of perimeter defenders by harder cover, against the middle fifth",
                     "fifths", "fifths", "assignment", "bottom fifth"))
    rows.append(read(f"Top fifth of perimeter defenders by {CREATION}, against the middle fifth",
                     "fifths", "fifths", CREATION, "top fifth"))
    rows.append(read(f"Bottom fifth of perimeter defenders by {CREATION}, against the middle fifth",
                     "fifths", "fifths", CREATION, "bottom fifth"))
    rows.append(read("Your 72 test cases, one of them on the floor. For this line and the next the shuffled column "
                     "compares with another rotation player of the same team.", "test cases", "every stint", "flag",
                     "flag"))
    rows.append(read("The wings among the test cases", "test cases", "every stint", "wing", "wing"))
    rows.append([])

    # the second review's table: against the average player
    names = (("pq1", "Perimeter defenders, bottom fifth by harder cover"), ("pq2", "Perimeter defenders, second fifth"),
             ("middle", "Perimeter defenders, middle fifth"), ("pq4", "Perimeter defenders, fourth fifth"),
             ("pq5", "Perimeter defenders, top fifth: the stoppers"), ("bigflag", "The big men"))
    bold.append(len(rows))
    rows.append(["The same against the average player: perimeter defenders by fifths of harder cover, and the big "
                 "men. One such player on the floor."])
    bold.append(len(rows))
    rows.append(["Group", "On points as scored", "Standard error", "Seasons with a plus sign",
                 "On what the defense rating is fitted to", "Standard error", "Seasons with a plus sign", "",
                 "The part that is opponents' three-point makes", "Standard error", "Seasons with a plus sign"])
    out = {name: [label] for name, label in names}
    for stage in ("miss", "target_miss", "three_part"):
        for name, _ in names:
            mean, error, count = average[name][stage]
            out[name] += [cell(mean), cell(error), count]
            if stage == "target_miss":
                out[name].append("")
    rows += [out[name] for name, _ in names]
    rows.append([])
    rows.append(["Sections 1 to 11 below are the first run, on points as scored."])
    rows.append([])
    return rows, bold


def screen_rows() -> tuple[list, list]:
    screen = pd.read_csv(wd.OUT / "screen.csv").set_index("added")
    labels = ((f"{CREATION}, defense", f"{CREATION} on the defense end"),
              (f"{CREATION}, both ends", f"{CREATION} on both ends"),
              ("assignment, defense", "Harder cover than the rest of his five, on the defense end"),
              ("assignment, both ends", "Harder cover than the rest of his five, on both ends"),
              (f"{SHARE}, defense", f"{SHARE} on the defense end"),
              (f"{SHARE}_on_shared_floor, defense", f"{SHARE}_on_shared_floor on the defense end"),
              (f"{SHARE}_on_shared_floor, both ends", f"{SHARE}_on_shared_floor on both ends"),
              ("faced, defense", "The average attacker on the floor against him, on the defense end"),
              ("faced and assignment, defense", "Harder cover and the average attacker together, on the defense end"))
    rows, bold = [[]], []
    bold.append(len(rows))
    rows.append(["12. Would the measure help the rating? Each measure added as an input of Box Adj, the part of the "
                 "prior that reads a player's role, and scored on the within-season test for 2018 to 2026. Minus is "
                 "better. For scale: the two defense inputs adopted in November scored -0.180 over 2017 to 2026 once "
                 "built. A read like this one is for go or no-go on a build, not a promised size."])
    bold.append(len(rows))
    rows.append(["Added to Box Adj", "Change in the test's error", "In standard errors", "Seasons better",
                 "Against shuffled copies of the measure, in standard errors"])
    for key, label in labels:
        r = screen.loc[key]
        rows.append([label, cell(r.change), cell(r.z, 1), f"{int(r.seasons_better)} of {int(r.seasons)}",
                     cell(r.against_shuffled_z, 1)])
    return rows, bold


def main() -> int:
    for path, (rows, bold) in zip(sys.argv[1:3], (head_rows(), screen_rows())):
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(rows, handle, ensure_ascii=False)
        print(f"{path}: {len(rows)} rows, bold {bold}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
