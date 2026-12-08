"""What his attackers do against him: eight traits of every defender from the league's per-game matchup tables
(registered in notes/DECISIONS.md, 2026-12-08 2:07 PM, "what his attackers do against him, registered").

For one row of a matchup table (an attacker, a defender, a game) with w matchup possessions and a count c:

    the attacker's rate against everyone else = (his count over the games - his count against this defender
                                                 + 50 x the league's rate)
                                                / (his matchup possessions - those against this defender + 50)
    over expected = c - w x that rate

A defender's trait is 100 x the sum over his rows / his matchup possessions, signed so that HIGH is good defense,
padded as the package pads its matchup inputs (data/matchups.padded_average: toward the average of his
matchup-possession bin, by a pad from his odd against his even games) and unpadded (suffix _raw).

Two sets of the same eight traits (the addition of 2:18 PM in notes/DECISIONS.md):

    at the event   the counts as the rows hold them.  The league credits a possession by time and a count to the
                   defender matched with the attacker at the moment of the event (44_event_credit.py), so a helper at
                   the rim is charged with the shot and the defender who was beaten is not
    by time        suffix _by_time: each attacker's whole game, the sum of his rows, spread over his defenders by the
                   matchup possessions each spent on him.  An attacker with 20 shots on 80 matchup possessions, 48 of
                   them against one defender: 12 shots count on that defender wherever they were taken

    matchup_points_taken_away_per100        playerPoints
    matchup_shots_taken_away_per100         field goal attempts
    matchup_turnovers_forced_per100         matchupTurnovers, over expected
    matchup_free_throws_taken_away_per100   free throw attempts
    matchup_threes_taken_away_per100        three-point attempts
    matchup_assists_taken_away_per100       matchupAssists
    matchup_shot_making_taken_away_per100   points less his true shot attempts (field goal attempts + 0.44 x free
                                            throw attempts) x the attacker's points per true shot attempt against
                                            everyone else
    matchup_team_points_taken_away_per100   teamPoints, the attacking team's points while the pair is matched: the
                                            whole floor's result, the control

    .venv/Scripts/python scratch/2026-12-08_wing_defense/41_matchup_results.py folds
    .venv/Scripts/python scratch/2026-12-08_wing_defense/41_matchup_results.py seasons
    .venv/Scripts/python scratch/2026-12-08_wing_defense/41_matchup_results.py describe

folds     for every fold of the within-season test, from the fold's fit games alone (the run stops if a held-back
          game is among them): outputs/wing_defense/results_traits/<season>.parquet (repeat, fold, player_id, the
          eight traits, the same unpadded, matchup_possessions) and results_pads.csv (the pad of every trait and fold)
seasons   the same from all of a season's games, for last season's trait, the names and the description:
          outputs/wing_defense/results_season/<season>.parquet, and results_halves.parquet (each defender's unpadded
          traits over his odd and his even games)
describe  how repeatable each trait is (a regular's odd against his even games, one season against the next) and
          what it stands beside (who he guards, the box score, the published defense rating); prints, writes nothing
          but results_describe.csv

A season on disk is skipped.
"""
from __future__ import annotations

import argparse
import importlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wd  # noqa: E402

from openrapm.box_rates import K_MAX, split_half_k  # noqa: E402
from openrapm.commands.console import one_thread, use_utf8  # noqa: E402
from openrapm.data.matchups import FALLBACK_PAD, padded_average  # noqa: E402

SIGNED = {"matchup_points_taken_away_per100": ("points", -1.0),
          "matchup_shots_taken_away_per100": ("fga", -1.0),
          "matchup_turnovers_forced_per100": ("turnovers", 1.0),
          "matchup_free_throws_taken_away_per100": ("fta", -1.0),
          "matchup_threes_taken_away_per100": ("fg3a", -1.0),
          "matchup_assists_taken_away_per100": ("assists", -1.0),
          "matchup_shot_making_taken_away_per100": ("making", -1.0),
          "matchup_team_points_taken_away_per100": ("team_points", -1.0)}
EVENT = tuple(SIGNED)
BY_TIME = tuple(t.replace("_per100", "_by_time_per100") for t in EVENT)
TRAITS = (*EVENT, *BY_TIME)
PRIMARY = (*EVENT[:3], *BY_TIME[:3])
CONTROL = EVENT[-1]
RAW = tuple(t + "_raw" for t in TRAITS)
COUNTS = ("points", "fga", "turnovers", "fta", "fg3a", "assists", "team_points")
ATTACKER_PAD = 50.0                 # matchup possessions at the league's rate, the package's light pad
TRUE_SHOT = 0.44
SEASONS = range(2018, 2027)
FOLDS = wd.OUT / "results_traits"
WHOLE = wd.OUT / "results_season"
REGULAR = 1000.0                    # defensive possessions of a regular, as 39_measure_reliability.py


def over_expected(pairs: pd.DataFrame) -> pd.DataFrame:
    """One row per row of `pairs`: every count, and the shot making, over what the attacker's rate against everyone
    else expects of the row's matchup possessions (of its true shot attempts for the shot making)."""
    frame = pairs[list(COUNTS)].astype(float).reset_index(drop=True)
    frame["true_shots"] = frame.fga + TRUE_SHOT * frame.fta
    frame["poss"] = pairs.poss.to_numpy(float)
    league = frame.sum() / frame.poss.sum()
    attacker, defender = pairs.attacker_id.to_numpy(), pairs.defender_id.to_numpy()
    rest = frame.groupby(attacker).transform("sum") - frame.groupby([attacker, defender]).transform("sum")
    assert (rest.poss > -1e-6).all()
    out = {}
    for count in COUNTS:
        rate = (rest[count] + ATTACKER_PAD * league[count]) / (rest.poss + ATTACKER_PAD)
        out[count] = frame[count] - frame.poss * rate
    per_shot = (rest.points + ATTACKER_PAD * league.points) / (rest.true_shots + ATTACKER_PAD * league.true_shots)
    out["making"] = frame.points - frame.true_shots * per_shot
    return pd.DataFrame(out)


def by_time(pairs: pd.DataFrame) -> pd.DataFrame:
    """`pairs` with every count replaced by the attacker's whole game, the sum of his rows, spread over his
    defenders by the matchup possessions each spent on him."""
    keys = [pairs.game_id.to_numpy(), pairs.attacker_id.to_numpy()]
    totals = pairs[["poss", *COUNTS]].astype(float).groupby(keys).transform("sum")
    share = pairs.poss.to_numpy(float) / totals.poss.to_numpy(float)
    out = pairs.copy()
    for count in COUNTS:
        out[count] = share * totals[count].to_numpy(float)
    return out


def per_game_rows(pairs: pd.DataFrame) -> pd.DataFrame:
    """One row per defender and game: his matchup possessions and each trait's signed sum, at the event and by
    time."""
    rows = {"player": pairs.defender_id.to_numpy(), "game_id": pairs.game_id.to_numpy(),
            "weight": pairs.poss.to_numpy(float)}
    for names, source in ((EVENT, pairs), (BY_TIME, by_time(pairs))):
        over = over_expected(source)
        for name, (count, sign) in zip(names, SIGNED.values()):
            rows[name] = sign * over[count].to_numpy(float)
    return pd.DataFrame(rows).groupby(["player", "game_id"], as_index=False).sum()         .sort_values(["player", "game_id"], kind="stable")


def defender_traits(pairs: pd.DataFrame) -> tuple:
    """(player_id -> the traits padded, the same unpadded and his matchup possessions; {trait: the pad used}; the
    per-game rows behind them)."""
    per_game = per_game_rows(pairs)
    ids = np.unique(per_game.player.to_numpy())
    player = np.searchsorted(ids, per_game.player.to_numpy())
    game = pd.factorize(per_game.game_id, sort=True)[0]
    weight = per_game.weight.to_numpy(float)
    table = pd.DataFrame(index=pd.Index(ids.astype(np.int64), name="player_id"))
    pads, raw = {}, {}
    for trait in TRAITS:
        counts = per_game[trait].to_numpy(float)
        k = split_half_k(player, game, counts[:, None], weight, np.zeros(len(ids), dtype=int), 1)[0, 0]
        k = FALLBACK_PAD if np.isnan(k) else float(k)            # as padded_average does without a pad given
        pads[trait] = k
        table[trait] = 100.0 * padded_average(player, game, counts, weight, len(ids), k)
        raw[trait + "_raw"] = 100.0 * padded_average(player, game, counts, weight, len(ids), 0.0)
    table = table.assign(**raw)
    table["matchup_possessions"] = np.bincount(player, weights=weight, minlength=len(ids))
    return table, pads, per_game


def run_folds(seasons) -> None:
    floor = importlib.import_module("30_floor_or_assignment")
    FOLDS.mkdir(parents=True, exist_ok=True)
    started = time.time()
    pad_rows = []
    pads_path = wd.OUT / "results_pads.csv"
    for season in seasons:
        target = FOLDS / f"{season}.parquet"
        if target.exists():
            print(f"  {season}: on disk", flush=True)
            continue
        folds = floor.season_folds(season)
        on_disk = {path.stem for path in wd.game_folder(season).glob("*.parquet")}
        missing = sorted(set(folds.index) - on_disk)
        assert not missing, f"{season}: {len(missing)} games have no matchup file"
        pairs = wd.game_matchups(season)
        rows = []
        for repeat in range(folds.shape[1]):
            column = folds[f"r{repeat}"]
            for fold in sorted(column.unique()):
                fit, held = set(column.index[column != fold]), set(column.index[column == fold])
                fit_pairs = pairs[pairs.game_id.isin(fit)].reset_index(drop=True)
                assert not set(fit_pairs.game_id) & held, "a held-back game is among the fit games"
                assert len(fit_pairs) and len(held)
                table, pads, _ = defender_traits(fit_pairs)
                table.insert(0, "fold", np.int8(fold))
                table.insert(0, "repeat", np.int8(repeat))
                rows.append(table.reset_index())
                pad_rows += [dict(season=season, repeat=repeat, fold=int(fold), trait=t, pad=k)
                             for t, k in pads.items()]
        table = pd.concat(rows, ignore_index=True)
        table.to_parquet(target, index=False)
        print(f"  {season}: {len(table):,} rows, {table.groupby(['repeat', 'fold']).ngroups} folds "
              f"({time.time() - started:.0f}s)", flush=True)
    if pad_rows:
        old = pd.read_csv(pads_path) if pads_path.exists() else None
        new = pd.DataFrame(pad_rows)
        if old is not None:
            new = pd.concat([old[~old.season.isin(new.season.unique())], new], ignore_index=True)
        new.sort_values(["season", "repeat", "fold"], kind="stable").to_csv(pads_path, index=False)


def run_seasons(seasons) -> None:
    WHOLE.mkdir(parents=True, exist_ok=True)
    started = time.time()
    halves = []
    for season in seasons:
        target, half_file = WHOLE / f"{season}.parquet", WHOLE / f"halves_{season}.parquet"
        if target.exists() and half_file.exists():
            print(f"  {season}: on disk", flush=True)
            continue
        table, pads, per_game = defender_traits(wd.game_matchups(season))
        table = table.assign(**{f"pad.{t}": k for t, k in pads.items()})
        table.reset_index().to_parquet(target, index=False)
        # his odd and his even games, in the order he played them: the unpadded traits of each half
        per_game = per_game.assign(half=per_game.groupby("player").cumcount() % 2)
        sums = per_game.groupby(["player", "half"])[["weight", *TRAITS]].sum()
        half = sums[list(TRAITS)].mul(100.0).div(sums.weight, axis=0).assign(weight=sums.weight).reset_index()
        half.rename(columns={"player": "player_id"}).to_parquet(half_file, index=False)
        print(f"  {season}: {len(table):,} defenders ({time.time() - started:.0f}s)", flush=True)


def describe() -> None:
    pd.set_option("display.width", 260)
    pd.set_option("display.max_rows", 500)
    short = {t: t.replace("matchup_", "").replace("_per100", "") for t in TRAITS}
    pads = pd.read_csv(wd.OUT / "results_pads.csv")
    print("the pad of each trait, in matchup possessions: the median of a season's 12 folds; a pad at "
          f"{K_MAX:.0f} means no repeatable spread between defenders was measured")
    wide = pads.groupby(["season", "trait"]).pad.median().unstack("trait")[list(TRAITS)].rename(columns=short)
    print(wide.round(0).to_string())
    print("folds with the pad at the cap, of 12 a season:")
    print(pads.assign(cap=pads["pad"] >= K_MAX).groupby(["season", "trait"]).cap.sum().unstack("trait")[list(TRAITS)]
          .rename(columns=short).to_string())
    rows, whole = [], {}
    for season in SEASONS:
        players = wd.player_seasons(season)
        regulars = players.index[players.poss_def >= REGULAR]
        weight = players.poss_def.reindex(regulars).to_numpy(float)
        table = pd.read_parquet(WHOLE / f"{season}.parquet").set_index("player_id")
        half = pd.read_parquet(WHOLE / f"halves_{season}.parquet")
        a = half[half.half == 0].set_index("player_id").reindex(regulars)
        b = half[half.half == 1].set_index("player_id").reindex(regulars)
        whole[season] = table.reindex(regulars).assign(weight=weight)
        row = {"season": season, "regulars": len(regulars),
               "matchup_possessions": float(np.average(table.matchup_possessions.reindex(regulars).fillna(0),
                                                       weights=weight))}
        for trait in TRAITS:
            r = wd.weighted_corr(a[trait].to_numpy(float), b[trait].to_numpy(float), weight)
            row[f"halves.{short[trait]}"] = r
        for trait in TRAITS:
            values = table[trait + "_raw"].reindex(regulars).to_numpy(float)
            keep = np.isfinite(values)
            mean = np.average(values[keep], weights=weight[keep])
            row[f"sd.{short[trait]}"] = float(np.sqrt(np.average((values[keep] - mean) ** 2, weights=weight[keep])))
        rows.append(row)
    table = pd.DataFrame(rows)
    print("\na regular's odd against his even games, unpadded, weighted by defensive possessions; then the spread of "
          "the unpadded trait over regulars, per 100 matchup possessions")
    print(table.round(3).to_string(index=False))
    print("mean over seasons")
    means = table.drop(columns=["season"]).mean()
    print(means.round(3).to_string())
    yearly = []
    for season in list(SEASONS)[:-1]:
        both = whole[season].join(whole[season + 1], lsuffix="_a", rsuffix="_b", how="inner")
        w = np.minimum(both.weight_a, both.weight_b).to_numpy(float)
        yearly.append({"season": season, "regulars_in_both": len(both),
                       **{short[t]: wd.weighted_corr(both[f"{t}_raw_a"].to_numpy(float),
                                                     both[f"{t}_raw_b"].to_numpy(float), w) for t in TRAITS}})
    yearly = pd.DataFrame(yearly)
    print("\nthe same defender, one season and the next, unpadded")
    print(yearly.round(3).to_string(index=False))
    print(yearly.drop(columns=["season", "regulars_in_both"]).mean().round(3).to_string())
    # what each trait stands beside, among regulars, every season pooled after standardizing within the season
    floor = importlib.import_module("30_floor_or_assignment")
    reliability = importlib.import_module("39_measure_reliability")
    beside = ["assignment", "guarded", "faced", "steals_per100", "blocks_per100", "fouls_per100",
              "def_rebounds_per100", "height_in", "games_started_share", "rating_def", "box_adj_def", "prior_def"]
    frames = []
    for season in SEASONS:
        players = wd.player_seasons(season)
        regulars = players.index[players.poss_def >= REGULAR]
        role = reliability.traits_of(wd.game_matchups(season), floor.season_stints(season),
                                     players.self_creation.astype(float)).reindex(regulars)
        frame = whole[season][list(TRAITS)].join(role).join(players.loc[regulars, beside[3:]])
        weight = whole[season].weight.to_numpy(float)
        for column in frame.columns:
            values = frame[column].to_numpy(float)
            keep = np.isfinite(values)
            mean = np.average(values[keep], weights=weight[keep])
            frame[column] = (values - mean) / np.sqrt(np.average((values[keep] - mean) ** 2, weights=weight[keep]))
        frames.append(frame.assign(weight=weight))
    pooled = pd.concat(frames)
    w = pooled.weight.to_numpy(float)
    names = [*TRAITS, *beside]
    corr = pd.DataFrame({short.get(x, x): [wd.weighted_corr(pooled[x].to_numpy(float), pooled[y].to_numpy(float), w)
                                           for y in names] for x in TRAITS},
                        index=[short.get(y, y) for y in names])
    print(f"\ncorrelations among regulars, 2018-2026 pooled ({len(pooled):,} player-seasons), each column "
          "standardized within its season; the padded traits")
    print(corr.round(2).to_string())
    out = table.assign(table="halves").merge(yearly.assign(table="next season"), how="outer")
    out.to_csv(wd.OUT / "results_describe.csv", index=False)
    corr.to_csv(wd.OUT / "results_describe_correlations.csv")


def main(argv=None) -> int:
    use_utf8()
    wd.low_priority()
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("command", choices=("folds", "seasons", "describe"))
    parser.add_argument("--first", type=int, default=2018)
    parser.add_argument("--last", type=int, default=2026)
    args = parser.parse_args(argv)
    seasons = list(range(args.first, args.last + 1))
    with one_thread():
        if args.command == "folds":
            run_folds(seasons)
        elif args.command == "seasons":
            run_seasons(seasons)
        else:
            describe()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
