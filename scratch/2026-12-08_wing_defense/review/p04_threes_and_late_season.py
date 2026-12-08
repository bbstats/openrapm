"""Review probe 4: (a) the playoff contrast when the opponents' threes are priced at their expected value in the
held-back points (so no three-point make or miss can carry it); (b) a placebo in time: regular-season games of the
last 15% of the schedule in the playoffs' place.  One process, one thread.
Writes outputs/wing_defense/review/p04_seasons.csv."""
import argparse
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

THREE, ENDS, KEY = p02.THREE, p02.ENDS, p02.KEY
ALT = "points_with_expected_opponent_threes_all"


def late_season(b, cutoff: dict, both_playoff_teams: bool):
    def columns(k, fold):
        out, sums, po, _, _ = b.core(fold)
        g = fold.stints
        flag = (po == 0) & g.game_id.map(cutoff).fillna(False).to_numpy(bool)
        if both_playoff_teams:
            flag &= g.team_def.isin(b.teams).to_numpy() & g.team_off.isin(b.teams).to_numpy()
        flag = flag.astype(float)
        for end, _ in ENDS:
            for j, t in enumerate(THREE):
                out[f"{t}.x.ls|{end}"] = sums[end][:, j] * flag
        out["ls.flag"] = flag
        out["ls.sum_off"], out["ls.sum_def"] = flag * g.rating_sum_off.to_numpy(float), flag * g.rating_sum_def.to_numpy(float)
        out["ls.time_off"], out["ls.time_def"] = flag * g.playing_time.to_numpy(float), flag * g.playing_time_def.to_numpy(float)
        for team in b.all_teams:
            out[f"ls_def.{team}"] = flag * (g.team_def == team).to_numpy(float)
            out[f"ls_off.{team}"] = flag * (g.team_off == team).to_numpy(float)
        b.ls_share.append((float((fold.w * flag).sum()), float(fold.w.sum())))
        return out
    return columns


def late_models(b) -> dict:
    extra = [f"{t}.x.ls|{end}" for t in THREE for end, _ in ENDS] + ["ls.flag", "ls.sum_off", "ls.sum_def", "ls.time_off",
                                                                    "ls.time_def"]
    return {"late season": b.own + extra + [f"ls_{side}.{team}" for team in b.all_teams for side in ("def", "off")]}


def main(argv=None) -> int:
    use_utf8()
    wd.low_priority()
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--first", type=int, default=1997)
    parser.add_argument("--last", type=int, default=2026)
    parser.add_argument("--swap", type=int, default=1)
    args = parser.parse_args(argv)
    started, rows = time.time(), []
    if args.swap:
        from openrapm.data.designs import DesignCache
        cache = DesignCache(wd.config(), keep=1)

    def keep(season, key, values):
        for name, value in values.items():
            rows.append(dict(season=season, key=key, what=name, value=float(value)))

    with one_thread():
        for season in range(args.first, args.last + 1):
            data = lean.load_season(season, THREE)
            pooled = pd.concat([f.stints[["game_id", "team_off", "team_def", "playoffs", "w"]] for f in data.folds])
            po = pooled[pooled.playoffs == 1]
            teams = sorted(set(po.team_def) | set(po.team_off))
            rnd, num = p02.season_maps(pooled)
            b = p02.Builder(data, teams, rnd, num)
            b.all_teams = sorted(set(pooled.team_def) | set(pooled.team_off))
            # (b) the last 15% of the regular season's games, by game id
            regular = np.sort(pooled.game_id[pooled.playoffs == 0].unique())
            cutoff = {g: True for g in regular[int(0.85 * len(regular)):]}
            for label, both in (("late season, any teams", False), ("late season, two playoff teams", True)):
                b.ls_share = []
                fits = data.fit(late_season(b, cutoff, both), late_models(b), runs=("width free",))
                keep(season, label, p02.contrast(fits, "late season", suffix=".x.ls"))
                keep(season, "share", {label: sum(a for a, _ in b.ls_share) / sum(t for _, t in b.ls_share)})
            # (a) the opponents' threes at their expected value
            if args.swap:
                pts = cache.season(season, "pts")
                key = pts.rows["stint"].to_numpy(np.int64) * 2 + pts.rows["is_home_off"].to_numpy().astype(np.int64)
                y_pts = pd.Series(np.asarray(pts.y, float), index=key)
                alt = cache.season(season, ALT)
                key_alt = alt.rows["stint"].to_numpy(np.int64) * 2 + alt.rows["is_home_off"].to_numpy().astype(np.int64)
                y_alt = pd.Series(np.asarray(alt.y, float), index=key_alt)
                worst, luck_sd = 0.0, []
                for f in data.folds:
                    mine = f.stints["stint"].to_numpy(np.int64) * 2 + f.stints.is_home_off.to_numpy().astype(np.int64)
                    worst = max(worst, float(np.abs(y_pts.reindex(mine).to_numpy() - f.stints.y.to_numpy(float)).max()))
                    swapped = y_alt.reindex(mine).to_numpy()
                    luck_sd.append(float(np.sqrt(np.average((f.stints.y.to_numpy(float) - swapped) ** 2, weights=f.w))))
                    f.stints = f.stints.assign(y=swapped)
                swapped_season = lean.Season(season, data.folds)
                fits = swapped_season.fit(b.splits, {"own": b.own, "plain": b.base}, runs=("width free",))
                keep(season, "threes at expected, own", p02.contrast(fits, "own"))
                keep(season, "threes at expected, plain", p02.contrast(fits, "plain"))
                keep(season, "share", {"worst mismatch of the points": worst, "spread of the swap per stint": np.mean(luck_sd)})
                del pts, alt, swapped_season
            print(f"  {season} ({time.time() - started:.0f}s)", flush=True)
            try:
                import psutil
                print(f"     memory {psutil.Process().memory_info().rss / 1e6:.0f} MB", flush=True)
            except ImportError:
                pass
    table = pd.DataFrame(rows)
    table.to_csv(p02.REVIEW / f"p04_seasons_{args.first}_{args.last}.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
