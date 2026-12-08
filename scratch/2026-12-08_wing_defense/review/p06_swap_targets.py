"""Review probe 6: the held-back points repriced two ways (every opponent three at the shooter's expected value; the
shipped defense target, which keeps a quarter of the three-point luck and leaves heaves as scored), then the playoff
contrast, the all-stint leans (C1) and the late split (C5) on each.  One process, one thread.
Writes outputs/wing_defense/review/p06_seasons.csv."""
import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import lean  # noqa: E402
import wd  # noqa: E402
import p02_refits as p02  # noqa: E402

from openrapm.commands.console import one_thread, use_utf8  # noqa: E402
from openrapm.data.designs import DesignCache  # noqa: E402

THREE, KEY = p02.THREE, p02.KEY
ALTS = {"threes at expected": "points_with_expected_opponent_threes_all",
        "shipped target": "points_with_expected_opponent_threes_late_as_scored"}


def main(argv=None) -> int:
    use_utf8()
    wd.low_priority()
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--first", type=int, default=1997)
    parser.add_argument("--last", type=int, default=2026)
    args = parser.parse_args(argv)
    started, rows = time.time(), []
    cache = DesignCache(wd.config(), keep=1)

    def keep(season, key, values):
        for name, value in values.items():
            rows.append(dict(season=season, key=key, what=name, value=float(value)))

    with one_thread():
        for season in range(args.first, args.last + 1):
            swapped = {}
            for label, target in ALTS.items():
                design = cache.season(season, target)
                key = design.rows["stint"].to_numpy(np.int64) * 2 + design.rows["is_home_off"].to_numpy().astype(np.int64)
                swapped[label] = pd.Series(np.asarray(design.y, float), index=key)
                del design
            cache.clear()
            gc.collect()
            data = lean.load_season(season, THREE)
            pooled = pd.concat([f.stints[["game_id", "team_off", "team_def", "playoffs", "w"]] for f in data.folds])
            po = pooled[pooled.playoffs == 1]
            teams = sorted(set(po.team_def) | set(po.team_off))
            rnd, num = p02.season_maps(pooled)
            b = p02.Builder(data, teams, rnd, num)
            keys = [f.stints["stint"].to_numpy(np.int64) * 2 + f.stints.is_home_off.to_numpy().astype(np.int64) for f in data.folds]
            for label in ("as scored", *ALTS):
                if label != "as scored":
                    for f, mine in zip(data.folds, keys):
                        f.stints = f.stints.assign(y=swapped[label].reindex(mine).to_numpy())
                    data = lean.Season(season, data.folds)
                fits = data.fit(b.splits, {"own": b.own, "plain": b.base}, runs=("width free", "own width"))
                for run in ("width free", "own width"):
                    for model in ("own", "plain"):
                        coefs = {t: -fits[("shipped", run, model, f"{t}.x.po|defense")] for t in THREE}
                        coefs["contrast"] = coefs[THREE[0]] - coefs[THREE[1]] - coefs[THREE[2]]
                        keep(season, f"{label}|{run}|playoff {model}", coefs)
                b.late_share = []
                fits = data.fit(b.groups, b.group_models(), runs=("width free", "own width"))
                for run in ("width free", "own width"):
                    for t in THREE:
                        k = ("shipped", run)
                        not_trailing = -fits[(*k, f"late split::{t}", f"{t}.x.late|defense")]
                        keep(season, f"{label}|{run}|{t}", {
                            "line": -fits[(*k, f"line::{t}", f"{t}|defense")],
                            "late": -fits[(*k, f"late::{t}", f"{t}.x.late|defense")],
                            "late, defense not trailing": not_trailing,
                            "late, defense trailing": not_trailing - fits[(*k, f"late split::{t}", f"{t}.x.trail|defense")]})
                    for t in THREE[:2]:
                        k = ("shipped", run)
                        keep(season, f"{label}|{run}|{t}", {"top tenth beside the line": -fits[(*k, f"top tenth::{t}", f"{t}.top|defense")]})
            print(f"  {season} ({time.time() - started:.0f}s)", flush=True)
    try:
        import psutil
        print(f"memory at the end {psutil.Process().memory_info().rss / 1e6:.0f} MB", flush=True)
    except ImportError:
        pass
    pd.DataFrame(rows).to_csv(p02.REVIEW / "p06_seasons.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
