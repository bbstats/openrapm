"""The registered rules of notes/DECISIONS.md ("The wing defense problem") applied to what 09, 18 and 19 saved: one
compact table per read, defense end, both width runs side by side.

  read 1        the line over all players, and among the perimeter defenders alone; rule: positive, beyond 2 standard
                errors, 7 or more of the seasons, both width runs, beyond 2 against shuffled.  The bound when it fails:
                lean plus 2 standard errors, times 3.0 standard deviations (a 0.30 share)
  the tail      the top fifth and top tenth flags, same rule; the bound is lean plus 2 standard errors for one flagged
                defender on the floor
  read 2        read 1's rows at the prior stage
  reads 3, 4    each setting's difference: all players (as fitted now and as first registered), the perimeter line, the
                top fifth flag, and the group levels' own difference; rule: positive beyond 2 standard errors and beyond
                2 against shuffled
  read 6        the height guarded
  test cases    19's flags against their control

    .venv/Scripts/python scratch/2026-12-08_wing_defense/23_verdicts.py

Writes outputs/wing_defense/verdicts.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lean  # noqa: E402
import wd  # noqa: E402

from openrapm.commands.console import use_utf8  # noqa: E402

CREATION = "attackers_guarded_self_creation_per100"
SHARE = "top_self_creator_guarded_share"
LEAD = (CREATION, SHARE)
BESIDE = (SHARE + "_on_shared_floor", "top_total_creator_guarded_share", CREATION + "_raw", SHARE + "_raw")
SETTINGS = ("playoffs", "late", "top_on", "star_on")
RUNS = ("width free", "own width")
KEYS = ["stage", "run", "model", "trait", "what", "end"]
SHARE_IN_DEVIATIONS = 3.0


def folder(name: str):
    real = sorted((wd.OUT / name).glob("real_*.parquet"))
    if not real:
        return None
    nulls = sorted((wd.OUT / name).glob("null_*.parquet"))
    real = pd.concat([pd.read_parquet(p) for p in real], ignore_index=True)
    null = pd.concat([pd.read_parquet(p) for p in nulls], ignore_index=True) if nulls else None
    table = lean.summarize(real, null, KEYS)
    return table[table.end == "defense"]


def wide(table: pd.DataFrame, picks: list, against: str = "against_shuffled") -> pd.DataFrame:
    """One row per pick (label, stage, model, trait, what), the two width runs side by side."""
    rows = []
    for label, stage, model, trait, what in picks:
        row = {"read": label}
        for run in RUNS:
            mine = table[(table.stage == stage) & (table.run == run) & (table.model == model) & (table.trait == trait)
                         & (table.what == what)]
            if mine.empty:
                continue
            m = mine.iloc[0]
            short = "free" if run == "width free" else "own"
            row[f"lean_{short}"] = m["mean"]
            row[f"se_{short}"] = m["standard_error"]
            row[f"above0_{short}"] = f"{int(m['seasons_above_0'])} of {int(m['seasons'])}"
            row[f"in_se_{short}"] = m["in_standard_errors"]
            row[f"vs_shuffled_{short}"] = m.get(against, np.nan)
        if len(row) > 1:
            rows.append(row)
    return pd.DataFrame(rows)


def level_rule(t: pd.DataFrame, seasons_needed: int) -> pd.Series:
    """Read 1's rule: positive, beyond 2 standard errors, the seasons, both runs, beyond 2 against shuffled."""
    ok = pd.Series(True, index=t.index)
    for short in ("free", "own"):
        above = t[f"above0_{short}"].str.split(" of ").str[0].astype(int)
        ok &= (t[f"lean_{short}"] > 0) & (t[f"in_se_{short}"] > 2) & (above >= seasons_needed) \
            & (t[f"vs_shuffled_{short}"] > 2)
    return ok


def difference_rule(t: pd.DataFrame) -> pd.Series:
    """Reads 3 and 4: positive beyond 2 standard errors and beyond 2 against shuffled (both width runs)."""
    ok = pd.Series(True, index=t.index)
    for short in ("free", "own"):
        ok &= (t[f"lean_{short}"] > 0) & (t[f"in_se_{short}"] > 2) & (t[f"vs_shuffled_{short}"] > 2)
    return ok


def show(title: str, t: pd.DataFrame) -> pd.DataFrame:
    print(f"\n== {title}")
    if t.empty:
        print("  nothing on disk")
        return t
    print(t.round(3).to_string(index=False))
    return t.assign(table=title)


def main() -> int:
    use_utf8()
    pd.set_option("display.width", 320)
    pd.set_option("display.max_rows", 400)
    pd.set_option("display.max_colwidth", 60)
    out = []
    matchup, tail = folder("matchup_lean"), folder("tail_lean")
    if matchup is not None:
        seasons = int(matchup.seasons.max())
        needed = int(np.ceil(seasons * 7 / 9))
        print(f"matchup reads: {seasons} seasons; the rule asks for {needed} or more above 0; 2 standard errors over "
              f"{seasons} seasons is a two-sided chance of 0.08 at nine")
        for stage, title in (("shipped", "read 1, the line over all players"), ("prior", "read 2, the same at the "
                                                                                         "prior stage")):
            t = wide(matchup, [(trait, stage, "everyone", trait, trait) for trait in (*LEAD, *BESIDE)])
            if len(t):
                t["rule_met"] = level_rule(t, needed) if stage == "shipped" else ""
                t["bound_at_0.30_share"] = (t.lean_free + 2 * t.se_free) * SHARE_IN_DEVIATIONS
            out.append(show(title + ": points per 100 for one standard deviation of one defender", t))
        for stage in ("shipped", "prior"):
            t = wide(matchup, [(f"{trait}, {group}", stage, "perimeter and big", trait, f"{trait}.{group}")
                               for trait in (*LEAD, *BESIDE[:2]) for group in ("perimeter", "big")])
            if len(t):
                t["rule_met"] = level_rule(t, needed) if stage == "shipped" else ""
            out.append(show(f"read 1 inside a group, stage {stage}: the trait standardized among the perimeter "
                            "defenders, and among the big men", t))
        t = wide(matchup, [("guards the small", "shipped", "thirds", "height guarded", "small"),
                           ("guards the big", "shipped", "thirds", "height guarded", "big"),
                           ("height guarded, a line", "shipped", "everyone", "attackers_guarded_height_in",
                            "attackers_guarded_height_in"),
                           ("guards the small, prior stage", "prior", "thirds", "height guarded", "small"),
                           ("guards the big, prior stage", "prior", "thirds", "height guarded", "big")])
        out.append(show("read 6, the height guarded: each group against the middle third, points per 100 a player", t))
    if tail is not None:
        seasons = int(tail.seasons.max())
        needed = int(np.ceil(seasons * 7 / 9))
        t = wide(tail, [(f"top {kind}, {trait}", "shipped", kind, trait, f"{trait}.{kind}")
                        for trait in LEAD for kind in ("fifth", "tenth")])
        if len(t):
            t["rule_met"] = level_rule(t, needed)
            t["bound_one_flagged_defender"] = t.lean_free + 2 * t.se_free
        out.append(show("the tail: one flagged perimeter defender on the floor, points per 100", t))
    for setting in SETTINGS:
        picks = []
        if matchup is not None:
            for trait in LEAD:
                picks.append((f"all players, {trait}", "shipped", setting, trait, f"{trait}.x.{setting}"))
                picks.append((f"all players as registered, {trait}", "shipped", f"{setting} as registered", trait,
                              f"{trait}.x.{setting}"))
        t = wide(matchup, picks) if picks else pd.DataFrame()
        if tail is not None:
            more = []
            labels = [setting] + (["playoffs own-team"] if setting == "playoffs" else [])
            for label in labels:
                for trait in LEAD:
                    more.append((f"{label}: perimeter line, {trait}", "shipped", f"{label} line", trait,
                                 f"{trait}.line.x.{setting}"))
                    more.append((f"{label}: top fifth, {trait}", "shipped", f"{label} fifth", trait,
                                 f"{trait}.fifth.x.{setting}"))
                for group in ("small", "big"):
                    more.append((f"{label}: guards the {group}, group level", "shipped", f"{label} groups",
                                 "height guarded", f"{group}.x.{setting}"))
            t = pd.concat([t, wide(tail, more)], ignore_index=True)
        if len(t):
            t["rule_met"] = difference_rule(t)
        out.append(show(f"reads 3 and 4, the difference in the setting '{setting}': positive means more under-rated "
                        "there", t))
    stoppers = wd.OUT / "playoff_stoppers_lean_seasons.csv"
    control = wd.OUT / "playoff_stoppers_lean_control.parquet"
    if stoppers.exists() and control.exists():
        table = lean.summarize(pd.read_csv(stoppers), pd.read_parquet(control), KEYS)
        table = table[table.end == "defense"]
        picks = []
        for name in ("flag", "wing"):
            picks.append((f"{name}: every stint", "shipped", "every stint", name, name))
            picks.append((f"{name}: playoff difference, own-team levels", "shipped", "playoffs", name,
                          f"{name}.x.playoffs"))
            picks.append((f"{name}: playoff difference, no team levels", "shipped", "playoffs, no team levels", name,
                          f"{name}.x.playoffs"))
            picks.append((f"{name}: top creator on, difference", "shipped", "top_on", name, f"{name}.x.top_on"))
            picks.append((f"{name}: star on, difference", "shipped", "star_on", name, f"{name}.x.star_on"))
        t = wide(table, picks).rename(columns={"vs_shuffled_free": "vs_control_free",
                                               "vs_shuffled_own": "vs_control_own"})
        if len(t):
            t["bound"] = t.lean_free + 2 * t.se_free
        out.append(show("the owner's test cases: points per 100 with one of them on the floor ('flag' all listed, "
                        "'wing' those who guard the small or the middle); against the control of teammates", t))
    out = [t for t in out if len(t)]
    if out:
        pd.concat(out, ignore_index=True).to_csv(wd.OUT / "verdicts.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
