"""Read-only: did experiment 147 remove what the study found?  The study's held-back leans of the two inputs, read
again with the ratings of the test build `wing147` beside the incumbent's (`rd143`), 2018-2026.

The lean is the study's (lean.py): on the held-back games of each fold, the miss of the ten players' ratings is
regressed on the defending five's summed standing in a trait, the trait from the fold's fit games alone.  Positive: the
games say the defenders high in the trait are better than rated; points per 100 for one player one standard deviation
higher.  The fits are 42_results_lean.py's, on the defense target and on points as scored, width free:

  turnovers forced, alone                 matchup_turnovers_forced_per100 over all players
  turnovers forced, perimeter and big     standardized among the perimeter defenders and among the big men
  harder cover, alone                     how much more his own man creates than the average attacker he faced
  the two together                        both in one fit

The new build's held-back stints must be extracted first:
    .venv/Scripts/python scratch/2026-12-08_wing_defense/05_extract.py --folds wing147 \
        --out outputs/wing_defense/stints147 --first=2018 --last=2026
    .venv/Scripts/python scratch/2026-12-08_wing_defense/lean147.py [--arms today,new] [--seasons 2018-2026]

A season's line is fitted on the seasons more than one from it, so its own held-back games are not in its weights.
Writes outputs/wing_defense/lean147_seasons.csv and prints the two arms side by side.
"""
import argparse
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

pd.set_option("display.width", 220)
TURNOVERS = "matchup_turnovers_forced_per100"
ASSIGNMENT = "assignment"
STAGES = ("defense target", "as scored")
ARMS = {"today": ("stints", "rd143"), "new": ("stints147", "wing147")}


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def use_arm(arm: str) -> None:
    """Point lean.py at one build's held-back stints and fold files."""
    stints, prefix = ARMS[arm]
    lean.STINTS = wd.OUT / stints

    def fold_file(season: int, repeat: int, fold: int) -> Path:
        name = f"players_{season}_r{repeat}_f{fold}.parquet"
        for folder in (f"{prefix}_early", f"{prefix}_within"):
            if (lean.WITHIN / folder / name).exists():
                return lean.WITHIN / folder / name
        raise FileNotFoundError(name)
    lean.fold_file = fold_file


def parse_seasons(text: str) -> list:
    first, _, last = text.partition("-")
    return list(range(int(first), int(last or first) + 1))


def main() -> int:
    use_utf8()
    wd.low_priority()
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--arms", default="today,new")
    parser.add_argument("--seasons", type=parse_seasons, default=parse_seasons("2018-2026"))
    parser.add_argument("--add-arm", action="append", default=[], metavar="NAME=STINTS:FOLDS",
                        help="one more arm: its held-back stints' folder under outputs/wing_defense and its fold "
                             "folders' prefix, e.g. prior=stints148:prior148 (experiment 148)")
    parser.add_argument("--out", default="lean147_seasons.csv", help="the file written to outputs/wing_defense")
    args = parser.parse_args()
    for spec in args.add_arm:
        name, _, where = spec.partition("=")
        ARMS[name] = tuple(where.split(":"))
    m42 = _load("results_lean", "42_results_lean.py")
    m36, m09 = m42.m36, m42.m09
    both = m42.both
    models = {f"alone::{TURNOVERS}": both(TURNOVERS),
              f"perimeter and big::{TURNOVERS}": [f"{TURNOVERS}.{g}|{end}" for g in ("perimeter", "big")
                                                  for end in m42.ENDS] + both("small", "big"),
              f"alone::{ASSIGNMENT}": both(ASSIGNMENT),
              f"the two together::{TURNOVERS}": both(TURNOVERS, ASSIGNMENT)}
    from openrapm.data.designs import DesignCache
    cache = DesignCache(wd.config(), keep=3)
    started = time.time()
    rows = []
    with one_thread():
        for season in args.seasons:
            for arm in args.arms.split(","):
                use_arm(arm)
                tables = m42.raw_tables(season)
                data = lean.load_season(season, (), with_matchups=True)
                m36.add_parts(data, cache)
                fixed = [m09.fixed_of(fold) for fold in data.folds]
                assert all((f.ids == ids).all() for f, (ids, _, _) in zip(data.folds, tables))
                raw = [t.to_numpy(float) for _, _, t in tables]
                columns = m42.columns_from(lambda k, fold: raw[k], m42.COLUMNS, fixed)
                fits = data.fit(columns, models, stages=STAGES, runs=("width free",))
                rows += m42.signed(fits, season=season, arm=arm, error=data.baseline("shipped"))
            print(f"  {season} ({time.time() - started:.0f}s)", flush=True)
    frame = pd.DataFrame(rows)
    frame = frame[frame.end == "defense"]            # "small" and "big" are the two groups' own levels
    frame.to_csv(wd.OUT / args.out, index=False)
    table = []
    for (stage, model, what), group in frame.groupby(["stage", "model", "what"], sort=False):
        record = {"miss": stage, "fit": model, "trait": what}
        for arm, part in group.groupby("arm", sort=False):
            v = part.set_index("season").value
            record[f"{arm} lean"] = v.mean()
            record[f"{arm} standard error"] = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
            record[f"{arm} seasons above 0"] = int((v > 0).sum())
        record["seasons"] = group.season.nunique()
        table.append(record)
    print("\nthe held-back lean on the defense end, width free; positive: better than rated")
    print(pd.DataFrame(table).round(3).to_string(index=False))
    error = frame.drop_duplicates(["season", "arm"]).pivot(index="season", columns="arm", values="error")
    print("\nthe held-back error of each arm's ratings by season, team levels out (check 151's)")
    print(error.round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
