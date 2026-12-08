"""Compact tables of the matchup-results read from outputs/wing_defense/results_lean.csv (42_results_lean.py): one
row per fitted column, the defense target's lean with its standard error, seasons above 0 and distance from the
shuffled copies, and the mean lean on the other parts of the held-back miss beside it.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/47_results_tables.py <section> [run]

Sections: groups, parts, offense, beside, together, split, both, fifths, last, rivals.  Run: "width free" (default)
or "own width".
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wd  # noqa: E402

KEYS = ["model", "trait", "what"]


def load(run: str) -> pd.DataFrame:
    table = pd.read_csv(wd.OUT / "results_lean.csv")
    for column in ("trait", "what"):
        table[column] = table[column].str.replace("matchup_", "").str.replace("_per100", "")
    return table[table.run == run]


def flat(part: pd.DataFrame, main: str, others: tuple) -> pd.DataFrame:
    """One row per fitted column: the main stage's numbers, then the mean and seasons above 0 of the others."""
    first = part[part.stage == main][[*KEYS, "mean", "standard_error", "seasons_above_0", "seasons",
                                      "against_shuffled"]]
    first = first.rename(columns={"standard_error": "se", "seasons_above_0": "n+", "seasons": "n",
                                  "against_shuffled": "shuffled"})
    for stage in others:
        extra = part[part.stage == stage][[*KEYS, "mean", "standard_error", "seasons_above_0"]]
        short = stage.replace("three-point part", "threes").replace("free-throw part", "ft") \
            .replace("as scored", "scored").replace("defense target", "def").replace("offense target", "off")
        extra = extra.rename(columns={"mean": f"{short}", "standard_error": f"{short} se",
                                      "seasons_above_0": f"{short} n+"})
        first = first.merge(extra, on=KEYS, how="left")
    return first


def main() -> int:
    pd.set_option("display.width", 320)
    pd.set_option("display.max_rows", 900)
    pd.set_option("display.max_colwidth", 64)
    section = sys.argv[1]
    run = sys.argv[2] if len(sys.argv) > 2 else "width free"
    table = load(run)
    d, o = table[table.end == "defense"], table[table.end == "offense"]
    others = ("three-point part", "as scored")
    if section == "groups":
        part = d[(d.model == "perimeter and big") & ~d.what.isin(["small", "big"])]
        print(flat(part, "defense target", others).drop(columns=["model", "trait"]).round(3).to_string(index=False))
    elif section == "parts":
        part = d[d.model == "alone"]
        print(flat(part, "defense target", ("three-point part", "free-throw part", "as scored"))
              .drop(columns=["model", "trait"]).round(3).to_string(index=False))
    elif section == "offense":
        for model in ("alone", "perimeter and big", "last season's"):
            part = o[(o.model == model) & ~o.what.isin(["small", "big"])]
            print(f"\n-- offense end, {model}")
            print(flat(part, "offense target", ("as scored",)).drop(columns=["model", "trait"]).round(3)
                  .to_string(index=False))
    elif section == "beside":
        for model in ("beside the control", "beside who he guards", "beside who he guards, starts and the box score"):
            part = d[d.model == model]
            print(f"\n-- {model}")
            print(flat(part, "defense target", others).drop(columns=["model"]).round(3).to_string(index=False))
    elif section == "together":
        part = d[d.model.str.startswith("the three primaries")]
        print(flat(part, "defense target", others).round(3).to_string(index=False))
    elif section == "split":
        part = d[d.model == "the points split"]
        print(flat(part, "defense target", others).round(3).to_string(index=False))
    elif section == "both":
        part = d[d.model == "at the event beside by time"]
        print(flat(part, "defense target", others).drop(columns=["model"]).round(3).to_string(index=False))
    elif section == "fifths":
        for model in ("fifths of everyone", "fifths of the perimeter defenders"):
            part = d[(d.model == model) & ~d.what.isin(["small", "big"])]
            print(f"\n-- {model}")
            print(flat(part, "defense target", others).drop(columns=["model", "trait"]).round(3)
                  .to_string(index=False))
    elif section == "last":
        for model in ("last season's", "this season's beside last season's"):
            part = d[d.model == model]
            print(f"\n-- {model}")
            print(flat(part, "defense target", others).drop(columns=["model"]).round(3).to_string(index=False))
    elif section == "rivals":
        part = d[d.model.isin(["beside who he guards, starts and the box score"])
                 & d.trait.isin(sys.argv[3].split(",") if len(sys.argv) > 3 else ["turnovers_forced"])]
        print(flat(part, "defense target", others).round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
