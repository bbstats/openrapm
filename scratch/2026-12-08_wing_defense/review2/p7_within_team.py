"""Review 2, probe 7: is the lean read inside a team-season only?  A column that is one number per defending team
(and one per attacking team) must be wiped out by the fold's team levels; and the share of the summed assignment's
weighted spread that is left after the levels says how much of it is between lineups of one team."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rv  # noqa: E402
from rv import lean, wd  # noqa: E402

from openrapm.commands.console import one_thread, use_utf8  # noqa: E402


def main() -> int:
    use_utf8()
    wd.low_priority()
    rng = np.random.default_rng(1)
    with one_thread():
        for season in (2018, 2024):
            data = rv.load_season(season)
            tables = rv.raw_tables(season)
            left, kept = [], []
            for fold, (ids, poss, table) in zip(data.folds, tables):
                g = fold.stints
                per_def = dict(zip(g.team_def.unique(), rng.normal(size=g.team_def.nunique())))
                per_off = dict(zip(g.team_off.unique(), rng.normal(size=g.team_off.nunique())))
                team = np.column_stack([g.team_def.map(per_def).to_numpy(float), g.team_off.map(per_off).to_numpy(float)])
                left.append(np.abs(fold.project(team)).max())
                z = lean.standardize(table[["assignment"]].to_numpy(float), poss)
                s = lean.lineup_sum(z, fold.where["d"])
                centred = s - np.average(s, axis=0, weights=fold.w)
                after = fold.project(s)
                kept.append(float(np.average(after[:, 0] ** 2, weights=fold.w)
                                  / np.average(centred[:, 0] ** 2, weights=fold.w)))
            print(f"{season}: a team-constant column after the levels, largest value left {max(left):.2e}; share of "
                  f"the summed assignment's spread that is inside a team-season {np.mean(kept):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
