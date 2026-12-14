"""The Power forecast's last-10 zone stats with the arena correction (the owner, 2026-12-14: "sure you can check the
power stuff").  Read-only.

Unlike Box Adj's zone inputs, the forecast's stats are team totals, centered over the 30 teams only, so a team's own
scorer reaches them in about half of its last 10 games.  For each day of check 166 where the stats count (7%, 10%,
17.5% and 25% of a season, flat shares, all 14 stats, on est151a's Power folders), the forecast of each team's next 10
margins is fitted with each season held out (check 160's direct fit), once on each version of the game table:

    raw        the zone counts as logged
    same       each arena-season's correction (make_stints.py's factors, fitted on the whole regular season: it sees
               the zone shares of later games, never a margin)
    previous   the arena's correction of the season before: what a table of the season in progress could use
    placebo    the same season's corrections handed to the wrong arenas, make_stints.py's permutation

Scored as checks 165 and 166 score, squared error per game, paired by season, against raw.

    python scratch/2026-12-13_court_factors/power_check.py
"""
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

os.environ["POWER_NEXT10_FAMILY"] = "est151a_power"
ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.stdout.reconfigure(encoding="utf-8")

spec = importlib.util.spec_from_file_location("check166", ROOT / "scripts" / "checks" / "166_power_forecast_refit.py")
C166 = importlib.util.module_from_spec(spec)
sys.modules["check166"] = C166
spec.loader.exec_module(C166)
C165, C163, C160, C159 = C166.C165, C166.C163, C166.C160, C166.C159
from openrapm.data.config import load_config, resolve  # noqa: E402

FAMILY = C159.FAMILY
DAYS = {"7%": f"{FAMILY}_cut0715_held", "10%": f"{FAMILY}_cut10_held", "17.5%": f"{FAMILY}_cut175_held",
        "25%": f"{FAMILY}_cut25_line"}
ZONES = ["rim", "smid", "lmid", "lthr"]


def load_factors() -> dict:
    """{season: arena team id x factor columns}, and the placebo the same way make_stints.py drew it."""
    same, placebo = {}, {}
    rng = np.random.default_rng(152)
    for season in range(1997, 2027):
        f = pd.read_csv(HERE / "out" / "factors" / f"factors_{season}.csv", index_col="arena").drop(columns="season")
        order = rng.permutation(len(f))
        while (order == np.arange(len(f))).any():
            order = rng.permutation(len(f))
        same[season] = f
        placebo[season] = pd.DataFrame(f.to_numpy()[order], index=f.index, columns=f.columns)
    return same, placebo


def corrected(table: pd.DataFrame, f: pd.DataFrame | None, abbreviations: pd.Series) -> pd.DataFrame:
    """The game table with both teams' zone counts in each game scaled by its arena's factors."""
    if f is None:
        return table
    t = table.copy()
    arena_abbr = np.where(t.home == 1, t.tm, np.where(t.home == -1, t.opp, None))
    arena = pd.Series(arena_abbr, index=t.index).map(abbreviations)
    for end in "od":
        for zone, key in [*((z, z) for z in ZONES), ("thr", "zthr")]:
            made, att = t[f"fgm_{zone}_{end}"].astype(float), t[f"fga_{zone}_{end}"].astype(float)
            km = arena.map(f[f"{key}_m"]).fillna(1.0)
            kx = arena.map(f[f"{key}_x"]).fillna(1.0)
            t[f"fgm_{zone}_{end}"], t[f"fga_{zone}_{end}"] = made * km, made * km + (att - made) * kx
    return t


def main() -> int:
    cfg = load_config()
    within = ROOT / "outputs" / "within"
    wowy = C159.load_wowy()
    same, placebo = load_factors()
    raw_tables = {s: C159.season_game_table(s, cfg) for s in C159.SEASONS}
    abbr = {}
    for s in C159.SEASONS:
        log = pd.read_parquet(resolve(cfg, "raw") / "gamelog" / f"{s}_RS.parquet",
                              columns=["TEAM_ID", "TEAM_ABBREVIATION"]).drop_duplicates("TEAM_ABBREVIATION")
        abbr[s] = log.set_index("TEAM_ABBREVIATION").TEAM_ID
    versions = {
        "raw": raw_tables,
        "same": {s: corrected(t, same[s], abbr[s]) for s, t in raw_tables.items()},
        "previous": {s: corrected(t, same.get(s - 1), abbr[s]) for s, t in raw_tables.items()},
        "placebo": {s: corrected(t, placebo[s], abbr[s]) for s, t in raw_tables.items()},
    }
    stints = {s: C159.season_stints_ids(s, cfg) for s in C159.SEASONS}
    teams = {s: C166.with_unlogged_players(C159.regular_game_teams(s, cfg), stints[s]) for s in C159.SEASONS}
    rows = []
    for name, folder in DAYS.items():
        ratings = C159.day_ratings(wowy, within, folder, step4="published")
        preds, ys, game_rows = {}, None, None
        for version, tables in versions.items():
            stats, power, games = C163.day_tables(name, ratings, tables, stints, teams, False)
            day = C163.make_day(stats[C165.FLAT[0]], power[C165.FLAT[1]], games)
            pred = np.full(len(day.y), np.nan)
            alone = np.full(len(day.y), np.nan)
            for season in day.seasons:
                train = [s for s in day.seasons if s != season]
                mask = day.masks[season]
                pred[mask] = day.x[mask][:, C163.ALL_STATS] @ C160.fitted(day, train, C163.ALL_STATS)
                alone[mask] = day.x[mask][:, C166.POWER_ONLY] @ C160.fitted(day, train, C166.POWER_ONLY)
            if ys is None:
                ys, game_rows = day.y, day.game_rows
                preds["Power alone"] = alone
            else:
                assert np.allclose(ys, day.y)
            preds[version] = pred
        for version in ("same", "previous", "placebo", "Power alone"):
            rows += [dict(day=name, version=version, **r)
                     for r in C165.paired(game_rows, ys, preds[version], preds["raw"])]
        print(f"  {name} read", flush=True)
    table = pd.DataFrame(rows)
    (HERE / "out").mkdir(exist_ok=True)
    table.to_csv(HERE / "out" / "power_check.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nforecast of the next 10 games, squared error per game, against the raw stats; below 0 is better")
    print(table.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
