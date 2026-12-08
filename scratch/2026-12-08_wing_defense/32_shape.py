"""The shape of the stoppers' lean, 2018-2026: which part of the perimeter defenders carries it, and why the owner's
72 test cases do not show it.

Among the defenders who guard the small or the middle (09's groups), by each of two measures (the padded
attackers_guarded_self_creation_per100; assignment, the raw guarded minus faced of 30):

  fifths        a flag for each fifth of the group's possessions, the middle fifth left out: every fifth's lean
                against the middle one (is it the top that is under-rated or the bottom that is over-rated)
  top fifth by  the top fifth's flag cut in two by a second fact about the player, each half against the other four
                fifths: his steals (above or below the group's median), his team (played in that season's playoffs
                or not), his published defensive rating (above or below the group's median) and his starts (half of
                his games or more)

The count of flagged defenders on the floor stands where read 1 has the summed trait, the group levels (guards the
small, guards the big) free beside it, as in 18.  Positive: the games say better than rated; points per 100 for one
flagged defender on the floor.  No shuffled copies: the standard error is the season-to-season spread.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/32_shape.py

Writes outputs/wing_defense/shape_seasons.csv and shape.csv.
"""
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lean  # noqa: E402
import wd  # noqa: E402

from openrapm.commands.console import one_thread, use_utf8  # noqa: E402

spec = importlib.util.spec_from_file_location("matchup_lean", HERE / "09_matchup_lean.py")
m09 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m09)

CREATION = "attackers_guarded_self_creation_per100"
MEASURES = (CREATION, "assignment")
SEASONS = range(2018, 2027)
ENDS = ("offense", "defense")
FIFTHS = ("bottom fifth", "second fifth", "fourth fifth", "top fifth")
SPLITS = ("steals", "team", "rating", "starts")
HALVES = {"steals": ("few steals", "many steals"), "team": ("no playoffs", "playoff team"),
          "rating": ("rated low", "rated high"), "starts": ("mostly off the bench", "starter")}


def fifth_of(values: np.ndarray, poss: np.ndarray, member: np.ndarray) -> np.ndarray:
    """0 to 4 for the members by fifths of their possessions, lowest values first; -1 for everyone else."""
    ok = member & np.isfinite(values) & (poss > 0)
    order = np.argsort(values[ok], kind="stable")
    held = np.cumsum(poss[ok][order]) / poss[ok].sum()
    out = np.full(len(values), -1)
    out[np.flatnonzero(ok)[order]] = np.minimum((held * 5 - 1e-9).astype(int), 4)
    return out


def above_median(values: np.ndarray, poss: np.ndarray, member: np.ndarray) -> np.ndarray:
    ok = member & np.isfinite(values) & (poss > 0)
    order = np.argsort(values[ok], kind="stable")
    held = np.cumsum(poss[ok][order]) / poss[ok].sum()
    out = np.zeros(len(values), dtype=bool)
    out[np.flatnonzero(ok)[order][held > 0.5]] = True
    return out


def facts_of(season: int, fold) -> dict:
    """The second facts, one flag per player of the fold: True for the second half of each split's name."""
    rows = pd.read_parquet(lean.fold_file(season, fold.repeat, fold.fold),
                           columns=["player_id", "side", "team_id", "rating_def", "steals_per100",
                                    "games_started_share"])
    rows = rows[rows.side == "D"].drop_duplicates("player_id").set_index("player_id").reindex(fold.ids)
    playoff_teams = set(fold.stints.team_def[fold.stints.playoffs == 1])
    return {"steals": rows.steals_per100.to_numpy(float), "rating": rows.rating_def.to_numpy(float),
            "team": rows.team_id.isin(playoff_teams).to_numpy(), "starts": rows.games_started_share.to_numpy(float) >= 0.5}


def columns_of(season: int, faced: pd.DataFrame, fixed: list):
    def columns(k, fold):
        keep = fixed[k]
        member = keep["perimeter"]
        mine = faced[(faced.repeat == fold.repeat) & (faced.fold == fold.fold)].set_index("player_id").faced
        values = {CREATION: fold.players[CREATION].to_numpy(float),
                  "assignment": fold.players[CREATION + "_raw"].to_numpy(float) - mine.reindex(fold.ids).to_numpy(float)}
        facts = facts_of(season, fold)
        second = {"steals": above_median(facts["steals"], fold.poss, member),
                  "rating": above_median(facts["rating"], fold.poss, member),
                  "team": facts["team"], "starts": facts["starts"]}
        flags, names = [keep["small"], keep["big"]], ["small", "big"]
        for measure in MEASURES:
            fifth = fifth_of(values[measure], fold.poss, member)
            for q, label in zip((0, 1, 3, 4), FIFTHS):
                flags.append((fifth == q).astype(float))
                names.append(f"{measure}.{label}")
            for split in SPLITS:
                for half, label in enumerate(HALVES[split]):
                    flags.append(((fifth == 4) & (second[split] == bool(half))).astype(float))
                    names.append(f"{measure}.top fifth, {label}")
        stacked = np.column_stack(flags)
        out = {}
        for end, p in lean.ENDS:
            sums = lean.lineup_sum(stacked, fold.where[p])
            for j, name in enumerate(names):
                out[f"{name}|{end}"] = sums[:, j]
        return out
    return columns


def both(*names) -> list:
    return [f"{n}|{end}" for n in names for end in ENDS]


def models() -> dict:
    out = {}
    for measure in MEASURES:
        out[f"{measure}::fifths"] = both("small", "big", *[f"{measure}.{label}" for label in FIFTHS])
        for split in SPLITS:
            out[f"{measure}::top fifth by {split}"] = both("small", "big", *[f"{measure}.top fifth, {label}"
                                                                          for label in HALVES[split]])
    return out


def main() -> int:
    use_utf8()
    wd.low_priority()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    started = time.time()
    rows, counts = [], []
    with one_thread():
        for season in SEASONS:
            data = lean.load_season(season, (), with_matchups=True)
            fixed = [m09.fixed_of(fold) for fold in data.folds]
            faced = pd.read_parquet(wd.OUT / "faced" / f"{season}.parquet")
            fits = data.fit(columns_of(season, faced, fixed), models(), stages=tuple(lean.STAGES))
            for (stage, run, model, column), value in fits.items():
                name, end = column.split("|")
                if name in ("small", "big"):
                    continue
                measure, what = model.split("::")
                rows.append(dict(season=season, stage=stage, run=run, measure=measure, model=what,
                                 what=name.split(".", 1)[1] if name.startswith(measure) else name, end=end,
                                 value=-value if end == "defense" else value))
            print(f"  {season} ({time.time() - started:.0f}s)", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(wd.OUT / "shape_seasons.csv", index=False)
    keys = ["stage", "run", "measure", "model", "what", "end"]
    out = []
    for key, group in table.groupby(keys, sort=False):
        out.append(dict(zip(keys, key)) | lean.across_seasons(group.set_index("season").value))
    out = pd.DataFrame(out)
    out["in_standard_errors"] = out["mean"] / out["standard_error"]
    out.to_csv(wd.OUT / "shape.csv", index=False)
    for stage, end in (("shipped", "defense"), ("shipped", "offense"), ("prior", "defense")):
        part = out[(out.stage == stage) & (out.end == end)].drop(columns=["stage", "end"])
        print(f"\n== {end}, stage {stage}: one flagged perimeter defender on the floor, points per 100 better than "
              f"rated")
        print(part.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
