"""Does the playoff result of 22 hold in a season it was not fitted on?  1997-2026.

22 fits, season by season, how much a five's steals, blocks and height are worth in the playoffs beyond the ratings.
Here, for each season, the three playoff differences are averaged over the OTHER 29 seasons and applied to this
season's lineups as one column, "shift": the points per 100 those averages say a five gains in the playoffs.  The
season's own held-back playoff stints then fit one slope on that column, inside each playoff team with playing time's
own playoff slope (22's second fit).  A slope of 1: the other seasons' sizes hold here.  0: nothing carries over.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/27_playoff_out_of_season.py

Reads outputs/wing_defense/playoff_joint_seasons.csv; writes outputs/wing_defense/playoff_out_of_season.csv.
"""
import importlib.util
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lean  # noqa: E402
import wd  # noqa: E402

from openrapm.commands.console import one_thread, use_utf8  # noqa: E402


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


m15 = _load("settings_box_lean", "15_settings_box_lean.py")
m20 = _load("playoff_within_team", "20_playoff_within_team.py")
m22 = _load("playoff_joint", "22_playoff_joint.py")

THREE = ("steals_per100", "blocks_per100", "height_in")
ENDS = ("offense", "defense")
FIT = "playoffs own-team, time"


def with_shift(columns, sizes: dict):
    """`sizes[end][trait]` in the reported sign (positive: better than rated in the playoffs).  The column carries the
    sign the fit sees, so its reported slope is 1 when the sizes hold: on defense a five that is better than rated
    gives up fewer points, and `m22.signed` turns the defense coefficient over."""
    def both(k, fold):
        out = columns(k, fold)
        for end in ENDS:
            out[f"shift|{end}"] = sum(sizes[end][t] * out[f"{t}.x.playoffs|{end}"] for t in THREE)
        return out
    return both


def models(teams: list) -> dict:
    levels = [f"po_{side}.{team}" for team in teams for side in ("def", "off")]
    base = [f"{t}|{end}" for t in THREE for end in ENDS] + ["playoffs.sum_off", "playoffs.sum_def"] + levels \
        + ["playoffs.time_off", "playoffs.time_def"]
    return {f"{FIT}::both ends": base + [f"shift|{end}" for end in ENDS],
            f"{FIT}::defense only": base + ["shift|defense"]}


def main() -> int:
    use_utf8()
    wd.low_priority()
    joint = pd.read_csv(wd.OUT / "playoff_joint_seasons.csv")
    joint = joint[(joint.run == "width free") & (joint.model == FIT) & (joint.together == "three")
                  & (joint.what == "playoff difference")]
    started = time.time()
    rows = []
    with one_thread():
        for season in sorted(joint.season.unique()):
            others = joint[joint.season != season].groupby(["end", "trait"]).value.mean()
            sizes = {end: {t: float(others[(end, t)]) for t in THREE} for end in ENDS}
            data = lean.load_season(int(season), m15.TRAITS)
            fixed = [dict(flags=m15.settings_of(f), sum_off=f.stints.rating_sum_off.to_numpy(float),
                          sum_def=f.stints.rating_sum_def.to_numpy(float)) for f in data.folds]
            teams = m20.playoff_teams(data.folds)
            own = m15.columns_from(lambda k, fold: fold.players[list(m15.TRAITS)].to_numpy(float), fixed)
            fits = data.fit(with_shift(m20.with_teams(own, fixed, teams), sizes), models(teams), runs=("width free",))
            for row in m22.signed(fits, season=int(season)):
                if row["trait"] == "shift":
                    rows.append(row | {f"size_{t}": sizes["defense"][t] for t in THREE})
            print(f"  {season} ({time.time() - started:.0f}s)", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(wd.OUT / "playoff_out_of_season.csv", index=False)
    pd.set_option("display.width", 250)
    out = []
    for (together, end), group in table.groupby(["together", "end"], sort=False):
        row = dict(fit=together, end=end) | lean.across_seasons(group.set_index("season").value)
        for label, lo, hi in m15.ERAS[1:]:
            row[label] = group[(group.season >= lo) & (group.season <= hi)].value.mean()
        row["median"] = group.value.median()
        out.append(row)
    out = pd.DataFrame(out)
    out["in_standard_errors"] = out["mean"] / out["standard_error"]
    print("\n== the slope on the other seasons' playoff shift: 1 means their sizes hold in this season, 0 that nothing "
          "carries over")
    print(out.round(3).to_string(index=False))
    print("\nthe other seasons' sizes on defense, their range over the 30 seasons left out in turn:")
    print(table[table.end == "defense"].drop_duplicates("season")[[f"size_{t}" for t in THREE]].describe()
          .loc[["min", "mean", "max"]].round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
