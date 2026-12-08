"""outputs/wing_defense/verdicts.csv (23) as rows for the results sheet's tab on the stoppers: plain row names, one
quantity per column, both width runs side by side.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/28_sheet_verdicts.py <file to write>

Writes a JSON list of rows.  Prints the row number (0-based) of every heading and header row, for the bold format.
"""
import json
import sys

import pandas as pd

import wd

CREATION = "attackers_guarded_self_creation_per100"
SHARE = "top_self_creator_guarded_share"
STARTS = "games_started_share"
HEADER = ["What is read", "Points better than rated, ratings free to stretch", "Standard error",
          "Seasons with a plus sign", "Against shuffled players", "Points better than rated, ratings as published",
          "Standard error", "Seasons with a plus sign", "Against shuffled players", "Passes the rule",
          "At most this far under-rated"]
SETTING = {"playoffs": "In the playoffs", "late": "Late in close games",
           "top_on": "Against a five that holds its team's top creator",
           "star_on": "Against a five that holds one of the league's 30 top creators"}


def number(value, digits=3):
    return "" if pd.isna(value) or value == "" else round(float(value), digits)


def rule(value) -> str:
    return {"True": "yes", "False": "no"}.get(str(value), "")


def line(label: str, r, bound=None, against="vs_shuffled") -> list:
    return [label, number(r.get("lean_free")), number(r.get("se_free")), r.get("above0_free", ""),
            number(r.get(f"{against}_free"), 1), number(r.get("lean_own")), number(r.get("se_own")),
            r.get("above0_own", ""), number(r.get(f"{against}_own"), 1), rule(r.get("rule_met")),
            number(bound, 2) if bound is not None and rule(r.get("rule_met")) != "yes" else ""]

HARDER = ("Harder cover than the rest of his five: the self-creation of the attackers he guards minus that of the "
          "average attacker on the floor against him")
FACED = "The average attacker on the floor against him, self-created shots per 100"


def pair(table: pd.DataFrame, keys: dict, label: str, last: str = "") -> list:
    """One sheet row from a summary csv of 30 or 32: the width free run then the own width run."""
    out = [label]
    for run in ("width free", "own width"):
        part = table[table.run == run]
        for name, value in keys.items():
            part = part[part[name] == value]
        if len(part) != 1:
            return []
        r = part.iloc[0]
        against = r.get("against_shuffled", "")
        out += [number(r["mean"]), number(r["standard_error"]), f"{int(r.seasons_above_0)} of {int(r.seasons)}",
                number(against, 1)]
    return out + [last, ""]


def more(rows: list, heading) -> None:
    """The reads added after the verdicts: who he guards or who he is on the floor against (30), the fifths (32),
    and the floor part over 30 seasons."""
    nine = pd.read_csv(wd.OUT / "floor_or_assignment_nine.csv")
    nine = nine[nine.stage == "shipped"]
    defense, offense = nine[nine.end == "defense"], nine[nine.end == "offense"]
    heading("8. Every game. Is it who he guards, or who he is on the floor against? One defender one standard "
            "deviation higher", HEADER[:9] + ["", ""])
    picks = [(defense, "guarded alone", "guarded", f"{CREATION} before padding, alone"),
             (defense, "faced and assignment", "assignment", HARDER),
             (defense, "faced and assignment", "faced", FACED),
             (defense, "faced and assignment beside starts", "assignment",
              "Harder cover, with games_started_share beside it too"),
             (defense, "faced and assignment beside starts and the box score", "assignment",
              "Harder cover, with games_started_share, steals, blocks, fouls, defensive rebounds and height beside it"),
             (defense, "faced and assignment beside starts", STARTS,
              "games_started_share, with the two measures beside it"),
             (offense, "faced and assignment", "assignment", "Harder cover: his team's offense with him on the floor"),
             (offense, "faced and assignment", "faced",
              "The average attacker on the floor against him: his team's offense with him on the floor")]
    for table, model, trait, label in picks:
        row = pair(table, dict(model=model, trait=trait), label)
        if row:
            rows.append(row)
    shape = pd.read_csv(wd.OUT / "shape.csv")
    shape = shape[shape.stage == "shipped"]
    heading("9. Every game. Perimeter defenders by fifths, each against the middle fifth: one of them on the floor",
            HEADER[:4] + [""] + HEADER[5:8] + ["", "", ""])
    for measure, words in ((CREATION, CREATION), ("assignment", "harder cover")):
        for end in ("defense", "offense"):
            for fifth in ("bottom fifth", "second fifth", "fourth fifth", "top fifth"):
                row = pair(shape[shape.end == end], dict(measure=measure, model="fifths", what=fifth),
                           f"{fifth.capitalize()} by {words}, his team's {end}")
                if row:
                    rows.append(row)
    heading("10. Every game. The top fifth cut in two, each half against the other four fifths: defense",
            HEADER[:4] + [""] + HEADER[5:8] + ["", "", ""])
    for measure, words in ((CREATION, CREATION), ("assignment", "harder cover")):
        for split, halves in (("steals", ("few steals", "many steals")), ("team", ("no playoffs", "playoff team")),
                              ("rating", ("rated low", "rated high")),
                              ("starts", ("mostly off the bench", "starter"))):
            for half in halves:
                row = pair(shape[shape.end == "defense"],
                           dict(measure=measure, model=f"top fifth by {split}", what=f"top fifth, {half}"),
                           f"Top fifth by {words}: {half}")
                if row:
                    rows.append(row)
    every = pd.read_csv(wd.OUT / "floor_or_assignment_all.csv")
    every = every[every.stage == "shipped"]
    heading("11. Every game, all 30 seasons 1997 to 2026. The average attacker on the floor against him, one "
            "standard deviation higher", HEADER[:9] + ["", ""])
    for end, model, label in (("defense", "faced alone", "His team's defense with him on the floor"),
                              ("defense", "faced beside starts", "The same with games_started_share beside it"),
                              ("offense", "faced alone", "His team's offense with him on the floor")):
        row = pair(every[every.end == end], dict(model=model, trait="faced"), label)
        if row:
            rows.append(row)
    eras = every[(every.end == "defense") & (every.model == "faced alone") & (every.run == "width free")].iloc[0]
    rows.append([f"Defense by era, ratings free to stretch: 1997 to 2006 {eras['1997-2006']:+.3f}, 2007 to 2016 "
                 f"{eras['2007-2016']:+.3f}, 2017 to 2026 {eras['2017-2026']:+.3f}"])


def main() -> int:
    v = pd.read_csv(wd.OUT / "verdicts.csv").fillna("")
    by = {title: group.set_index("read") for title, group in v.groupby("table", sort=False)}

    def table(start: str):
        for title, group in by.items():
            if title.startswith(start):
                return group
        return pd.DataFrame()

    rows, bold = [], []

    def heading(text: str, header: list | None = None):
        if rows:
            rows.append([""])
        bold.append(len(rows))
        rows.append([text])
        bold.append(len(rows))
        rows.append(header or HEADER)

    def add(source: pd.DataFrame, picks: list, bound: str | None = None, against="vs_shuffled"):
        for label, key in picks:
            if key in source.index:
                r = source.loc[key]
                rows.append(line(label, r, r.get(bound) if bound else None, against))

    one = table("read 1, the line over all players")
    heading("1. Every game. One defender one standard deviation higher in the measure: every player in the fit")
    add(one, [(CREATION, CREATION), (SHARE, SHARE), (SHARE + "_on_shared_floor", SHARE + "_on_shared_floor"),
              ("top_total_creator_guarded_share", "top_total_creator_guarded_share")], "bound_at_0.30_share")
    inside = table("read 1 inside a group, stage shipped")
    heading("2. Every game. The same among perimeter defenders only, the measure in standard deviations of that group")
    add(inside, [(CREATION, f"{CREATION}, perimeter"), (SHARE, f"{SHARE}, perimeter"),
                 (SHARE + "_on_shared_floor", f"{SHARE}_on_shared_floor, perimeter")])
    tail = table("the tail")
    heading("3. Every game. The heaviest assignments as a group: one such perimeter defender on the floor")
    add(tail, [(f"Top fifth by {CREATION}", f"top fifth, {CREATION}"), (f"Top tenth by {CREATION}", f"top tenth, {CREATION}"),
               (f"Top fifth by {SHARE}", f"top fifth, {SHARE}"), (f"Top tenth by {SHARE}", f"top tenth, {SHARE}")],
        "bound_one_flagged_defender")
    prior = table("read 2")
    inside_prior = table("read 1 inside a group, stage prior")
    heading("4. Every game. The prior alone, before the season's games add their part",
            HEADER[:9] + ["", ""])
    add(prior, [(f"{CREATION}, every player", CREATION), (f"{SHARE}, every player", SHARE)])
    add(inside_prior, [(f"{CREATION}, perimeter defenders", f"{CREATION}, perimeter"),
                       (f"{SHARE}, perimeter defenders", f"{SHARE}, perimeter")])
    for setting, words in SETTING.items():
        t = table(f"reads 3 and 4, the difference in the setting '{setting}'")
        if t.empty:
            continue
        heading(f"5. {words}: how much the number changes there. Plus: more under-rated there")
        picks = [(f"Perimeter defenders, {CREATION}", f"{setting}: perimeter line, {CREATION}"),
                 (f"Perimeter defenders, {SHARE}", f"{setting}: perimeter line, {SHARE}"),
                 (f"Top fifth by {CREATION}, one on the floor", f"{setting}: top fifth, {CREATION}"),
                 (f"Top fifth by {SHARE}, one on the floor", f"{setting}: top fifth, {SHARE}"),
                 (f"Every player, {CREATION}", f"all players, {CREATION}"),
                 (f"Every player, {SHARE}", f"all players, {SHARE}"),
                 ("A player who guards the big, against one who guards the middle", f"{setting}: guards the big, group level"),
                 ("A player who guards the small, against one who guards the middle", f"{setting}: guards the small, group level")]
        if setting == "playoffs":
            picks += [(f"Inside each playoff team: perimeter defenders, {CREATION}", f"playoffs own-team: perimeter line, {CREATION}"),
                      (f"Inside each playoff team: perimeter defenders, {SHARE}", f"playoffs own-team: perimeter line, {SHARE}"),
                      (f"Inside each playoff team: top fifth by {CREATION}", f"playoffs own-team: top fifth, {CREATION}"),
                      (f"Inside each playoff team: top fifth by {SHARE}", f"playoffs own-team: top fifth, {SHARE}"),
                      ("Inside each playoff team: guards the big against the middle", "playoffs own-team: guards the big, group level"),
                      ("Inside each playoff team: guards the small against the middle", "playoffs own-team: guards the small, group level")]
        add(t, picks)
    cases = table("the owner's test cases")
    heading("6. Your test cases: one of them on the floor, against another rotation player of the same playoff team",
            [HEADER[0], HEADER[1], HEADER[2], HEADER[3], "Against the other rotation players", HEADER[5], HEADER[6],
             HEADER[7], "Against the other rotation players", "", HEADER[10]])
    add(cases, [("All 72 listed, every game", "flag: every stint"),
                ("All 72 listed, change in the playoffs, inside each playoff team", "flag: playoff difference, own-team levels"),
                ("All 72 listed, change against a five with its top creator", "flag: top creator on, difference"),
                ("All 72 listed, change against a five with a top-30 creator", "flag: star on, difference"),
                ("The wings among them, every game", "wing: every stint"),
                ("The wings among them, change in the playoffs, inside each playoff team", "wing: playoff difference, own-team levels"),
                ("The wings among them, change against a five with its top creator", "wing: top creator on, difference"),
                ("The wings among them, change against a five with a top-30 creator", "wing: star on, difference")],
        "bound", against="vs_control")
    groups = table("read 6")
    heading("7. Every game. By who a player guards, against a player who guards the middle", HEADER[:9] + ["", ""])
    add(groups, [("Guards the small", "guards the small"), ("Guards the big", "guards the big"),
                 ("Guards the small, the prior alone", "guards the small, prior stage"),
                 ("Guards the big, the prior alone", "guards the big, prior stage")])
    more(rows, heading)
    with open(sys.argv[1], "w", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False)
    print(f"{len(rows)} rows; bold rows {bold}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
