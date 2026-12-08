"""An attack on one result of 42_results_lean.py: among the perimeter defenders, "turnovers forced at the event" reads
under-rated on the held-back games.  Here the same held-back fit puts other columns beside it, the trait still
standardized among the perimeter defenders and among the big men with the groups' levels free:

- the shots charged to him at the event, which says how often the ball is near him;
- his steals; who he guards (faced and assignment); starts and the box score; all of those at once;
- the by-time version of the same trait;
- and last season's trait in place of this season's, standardized the same way (rated seasons 2019-2026).

    .venv/Scripts/python scratch/2026-12-08_wing_defense/49_perimeter_joint.py

The real fits only, no shuffled copies.  Writes outputs/wing_defense/perimeter_joint_seasons.csv and
perimeter_joint.csv.  Positive: the games say better than rated.
"""
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wd  # noqa: E402


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


m42 = _load("results_lean", "42_results_lean.py")
lean, m36, m09, m41 = m42.lean, m42.m36, m42.m09, m42.m41
T, S, TIMED = m41.EVENT[2], m41.EVENT[1], m41.BY_TIME[2]
LAST = T + ".last_season"
ENDS = m42.ENDS
SHOWN = ("defense target", "three-point part", "as scored")


def grouped(*names) -> list:
    return [f"{n}.{g}|{end}" for n in names for g in ("perimeter", "big") for end in ENDS]


def models(with_last: bool) -> dict:
    levels = m42.both("small", "big")
    out = {"alone": grouped(T) + levels,
           "beside the shots charged to him": grouped(T, S) + levels,
           "beside his steals": grouped(T) + levels + m42.both("steals_per100"),
           "beside who he guards": grouped(T) + levels + m42.both(*m42.ROLE),
           "beside who he guards, starts and the box score": grouped(T) + levels + m42.both(*m42.ROLE, *m42.RIVALS),
           "beside all of those and the shots charged to him":
               grouped(T, S) + levels + m42.both(*m42.ROLE, *m42.RIVALS),
           "beside the by-time version": grouped(T, TIMED) + levels}
    if with_last:
        out["last season's"] = grouped(LAST) + levels
        out["this season's beside last season's"] = grouped(T, LAST) + levels
    return {f"perimeter::{name}": columns for name, columns in out.items()}


def main() -> int:
    from openrapm.data.designs import DesignCache
    wd.low_priority()
    started = time.time()
    cache = DesignCache(wd.config(), keep=3)
    j = m42.COLUMNS.index(LAST)
    rows = []
    for season in m42.SEASONS:
        tables = m42.raw_tables(season)
        data = lean.load_season(season, (), with_matchups=True)
        m36.add_parts(data, cache)
        fixed = [m09.fixed_of(fold) for fold in data.folds]
        assert all((f.ids == ids).all() for f, (ids, _, _) in zip(data.folds, tables))
        raw = [t.to_numpy(float) for _, _, t in tables]
        line = m42.columns_from(lambda k, fold: raw[k], m42.COLUMNS, fixed)

        def columns(k, fold):
            out = line(k, fold)
            for group, member in (("perimeter", fixed[k]["perimeter"]), ("big", fixed[k]["bigs"])):
                z = lean.standardize(raw[k][:, [j]], fold.poss, member)
                for end, p in lean.ENDS:
                    out[f"{LAST}.{group}|{end}"] = lean.lineup_sum(z, fold.where[p])[:, 0]
            return out
        rows += m42.signed(data.fit(columns, models(season > m42.SEASONS[0]), stages=m36.PARTS), season=season)
        print(f"  {season}: fitted ({time.time() - started:.0f}s)", flush=True)
    table = pd.DataFrame(rows)
    table = table[(table.end == "defense") & table.stage.isin(SHOWN)]
    table.to_csv(wd.OUT / "perimeter_joint_seasons.csv", index=False)
    keys = ["run", "trait", "what", "stage"]
    summary = table.groupby(keys, sort=False).value.agg(
        mean="mean", standard_error=lambda v: v.std(ddof=1) / np.sqrt(len(v)), seasons_above_0=lambda v: (v > 0).sum(),
        seasons="count").reset_index()
    summary.to_csv(wd.OUT / "perimeter_joint.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 400)
    short = summary.copy()
    short["what"] = short.what.str.replace("matchup_", "").str.replace("_per100", "")
    for run in ("width free", "own width"):
        part = short[(short.run == run) & ~short.what.isin(["small", "big"])]
        wide = part[part.stage == "defense target"].drop(columns=["run", "stage"])
        for stage in SHOWN[1:]:
            extra = part[part.stage == stage][["trait", "what", "mean", "seasons_above_0"]].rename(
                columns={"mean": stage, "seasons_above_0": f"{stage} n+"})
            wide = wide.merge(extra, on=["trait", "what"], how="left")
        print(f"\n-- {run}: the defense target, then the three-point part and as scored")
        print(wide.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
