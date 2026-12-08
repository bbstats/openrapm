"""Review 2, probe 2: refits of the assignment lean under rival readings.  Stage shipped, both runs, 2018-2026.

  total            offense + defense from the joint fit, and one constrained column (offense five's sum minus defense
                   five's sum): is the defense lean a wrong split of a right total?
  top or bottom    the positive and the negative part of the standardized trait apart; fifths against the middle fifth
  role, position   the defender's own offense (self-creation, assists, used possessions, threes), the height he
                   guards, his height, a level for the big men; and everything at once
  inside groups    standardized among perimeter defenders alone, and among big men alone
  concentration    winsorized at 2.5; players with 500 matchup possessions only; the 10 and 30 highest (lowest) regulars
                   a season given their own level; one team's stints dropped at a time
  another sample   last season's assignment in place of this season's (no noise shared with the fit games)
  stint filters    regular season only; no garbage time
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rv  # noqa: E402
from rv import lean, wd  # noqa: E402

from openrapm.commands.console import one_thread, use_utf8  # noqa: E402

BASE = ("assignment", "guarded", "faced", rv.STARTS, *rv.BOX, *rv.ROLE, rv.HEIGHT_GUARDED)
SHORT = {"assignment": "a", "guarded": "g", "faced": "faced", rv.STARTS: "starts", rv.HEIGHT_GUARDED: "height_guarded"}
NAMES = [SHORT.get(n, n) for n in BASE] + [
    "a_pos", "a_neg", "q1", "q2", "q4", "q5", "a_w", "a_min", "a_perim", "a_big", "bigflag",
    "a_ex10", "flag10", "a_ex30", "flag30", "a_exb10", "flagb10", "a_exb30", "flagb30", "a_lag",
    "g_pos", "g_neg", "gq1", "gq2", "gq4", "gq5"]
REGULAR = 1000


def season_mean(tables: list, column: str) -> pd.Series:
    """player -> his possession-weighted mean of a raw trait over the season's folds."""
    rows = []
    for ids, poss, table in tables:
        v = table[column].to_numpy(float)
        ok = np.isfinite(v)
        rows.append(pd.DataFrame({"player_id": ids[ok], "top": v[ok] * poss[ok], "bottom": poss[ok]}))
    total = pd.concat(rows).groupby("player_id").sum()
    return (total.top / total.bottom)[total.bottom > 0]


def top_flag(values: np.ndarray, poss: np.ndarray, count: int, highest: bool) -> np.ndarray:
    ok = np.isfinite(values) & (poss >= REGULAR)
    order = np.argsort(-values[ok] if highest else values[ok], kind="stable")[:count]
    flag = np.zeros(len(values))
    flag[np.flatnonzero(ok)[order]] = 1.0
    return flag


def z_of(table: pd.DataFrame, poss: np.ndarray, lagged: pd.Series | None) -> np.ndarray:
    raw = table[list(BASE)].to_numpy(float)
    z = lean.standardize(raw, poss)
    a, g = z[:, 0], z[:, 1]
    raw_a, raw_g = raw[:, 0], raw[:, 1]
    everyone = np.ones(len(a), dtype=bool)
    fifths = rv.quantile_flags(raw_a, poss, everyone, (0.2, 0.4, 0.6, 0.8))
    held = table[rv.HEIGHT_GUARDED].to_numpy(float)
    thirds = rv.quantile_flags(held, poss, everyone, (1 / 3, 2 / 3))
    big = thirds[:, 2] == 1
    perimeter = np.isfinite(held) & ~big
    enough = table.matchup_possessions.to_numpy(float) >= 500
    cols = [z, np.maximum(a, 0)[:, None], np.minimum(a, 0)[:, None], fifths[:, [0, 1, 3, 4]],
            np.clip(a, -2.5, 2.5)[:, None], lean.standardize(raw_a[:, None], poss, enough),
            lean.standardize(raw_a[:, None], poss, perimeter), lean.standardize(raw_a[:, None], poss, big),
            big.astype(float)[:, None]]
    for count, highest in ((10, True), (30, True), (10, False), (30, False)):
        flag = top_flag(raw_a, poss, count, highest)
        cols += [np.where(flag == 1, 0.0, a)[:, None], flag[:, None]]
    lag = np.full(len(a), np.nan) if lagged is None else lagged.reindex(table.index).to_numpy(float)
    cols.append(lean.standardize(lag[:, None], poss))
    gfifths = rv.quantile_flags(raw_g, poss, perimeter, (0.2, 0.4, 0.6, 0.8))
    cols += [np.maximum(g, 0)[:, None], np.minimum(g, 0)[:, None], gfifths[:, [0, 1, 3, 4]]]
    out = np.column_stack(cols)
    assert out.shape[1] == len(NAMES), (out.shape, len(NAMES))
    return out


def models(teams: list, full: bool) -> dict:
    both = rv.both
    out = {"assignment alone": both("a"), "top or bottom": both("a_pos", "a_neg")}
    if not full:
        return out
    out |= {
        "total constrained": ["atotal|offense"],
        "guarded alone": both("g"), "guarded total constrained": ["gtotal|offense"],
        "fifths": both("q1", "q2", "q4", "q5"),
        "beside own role": both("a", *rv.ROLE),
        "beside position": both("a", "height_guarded", "height_in", "bigflag"),
        "beside everything": both("a", "faced", "starts", *rv.BOX, *rv.ROLE, "height_guarded", "bigflag"),
        "inside groups": both("a_perim", "a_big", "bigflag"),
        "winsorized at 2.5": both("a_w"), "500 matchup possessions": both("a_min"),
        "without the top 10": both("a_ex10", "flag10"), "without the top 30": both("a_ex30", "flag30"),
        "without the bottom 10": both("a_exb10", "flagb10"), "without the bottom 30": both("a_exb30", "flagb30"),
        "last season's assignment": both("a_lag"), "this and last season's": both("a", "a_lag"),
        "guarded top or bottom": both("g_pos", "g_neg"),
        "guarded fifths among perimeter": both("gq1", "gq2", "gq4", "gq5", "bigflag"),
    }
    for team in teams:
        out[f"drop team::{team}"] = [f"aT{team}|offense", f"aT{team}|defense"]
    return out


def run(season: int, tables: list, lagged, keep, label: str, full: bool) -> list:
    data = rv.load_season(season, keep)
    by_fold = {(r, f): (ids, poss, table) for (ids, poss, table), (r, f) in
               zip(tables, [(r, f) for r in range(3) for f in range(4)])}
    teams = sorted(set(np.concatenate([np.unique(f.stints.team_def.to_numpy()) for f in data.folds])))
    base = rv.columns_from(lambda k, fold: z_of(by_fold[(fold.repeat, fold.fold)][2], fold.poss, lagged), NAMES)

    def columns(k, fold):
        assert (fold.ids == by_fold[(fold.repeat, fold.fold)][0]).all()
        out = base(k, fold)
        if full:
            out["atotal|offense"] = out["a|offense"] - out["a|defense"]
            out["gtotal|offense"] = out["g|offense"] - out["g|defense"]
            team_def, team_off = fold.stints.team_def.to_numpy(), fold.stints.team_off.to_numpy()
            for team in teams:
                out[f"aT{team}|defense"] = out["a|defense"] * (team_def != team)
                out[f"aT{team}|offense"] = out["a|offense"] * (team_off != team)
        return out
    rows = rv.signed(data.fit(columns, models(teams, full), stages=("shipped",)), season=season, stints=label)
    return rows


def main() -> int:
    use_utf8()
    wd.low_priority()
    started = time.time()
    rows = []
    with one_thread():
        tables = {s: rv.raw_tables(s) for s in rv.SEASONS}
        print(f"tables ({time.time() - started:.0f}s)", flush=True)
        for season in rv.SEASONS:
            lagged = season_mean(tables[season - 1], "assignment") if season - 1 in tables else None
            rows += run(season, tables[season], lagged, None, "every stint", True)
            rows += run(season, tables[season], lagged, lambda g: g.playoffs == 0, "regular season", False)
            rows += run(season, tables[season], lagged, lambda g: g.is_gt == 0, "no garbage time", False)
            rows += run(season, tables[season], lagged, lambda g: g.is_gt == 1, "garbage time only", False)
            print(f"  {season} ({time.time() - started:.0f}s)", flush=True)
    frame = pd.DataFrame(rows)
    frame = frame[~(frame.model.str.contains("last season") & (frame.season == 2018))]
    frame.to_csv(rv.OUT / "p2_seasons.csv", index=False)
    print(f"done in {time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
