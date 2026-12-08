"""Review 2, probe 1: leaks, bugs and the make-up of the assignment trait.

  a. every held-back stint of (repeat, fold) is a game the folds table holds back in that fold
  b. the fold's matchup possessions (fold_traits) are the raw per-game pairs of the fit games only, one fold checked
  c. faced on disk equals a fresh build the right way round, and differs from the wrong way round
  d. sign: slope of the points on each rating sum
  e. what the defense five's summed assignment is made of: its spread against five independent players, the share of
     weight on players with no value, the weight of extreme values, and how the trait sits with position and role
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

HOME = [f"h{k}" for k in range(1, 6)]
AWAY = [f"a{k}" for k in range(1, 6)]


def folds_table(season: int) -> pd.DataFrame:
    for folder in ("rd143_early", "rd143_within"):
        path = lean.WITHIN / folder / f"folds_{season}.parquet"
        if path.exists():
            folds = pd.read_parquet(path)
            folds.index = folds.index.astype(str)
            return folds
    raise FileNotFoundError(season)


def check_membership(seasons) -> None:
    print("\n== a. held-back stints against the folds table")
    for season in seasons:
        stints = pd.read_parquet(lean.STINTS / f"stints_{season}.parquet", columns=["repeat", "fold", "game_id"])
        folds = folds_table(season)
        pairs = stints.drop_duplicates()
        wrong = 0
        for repeat, fold, game in pairs.itertuples(index=False):
            wrong += int(folds.at[game, f"r{int(repeat)}"] != fold)
        print(f"  {season}: {len(pairs):,} game-folds, {wrong} not held back in their fold, "
              f"games {pairs.game_id.nunique()} of {len(folds)}", flush=True)


def check_fit_only(season: int, repeat: int, fold: int) -> None:
    print(f"\n== b. matchup possessions of the fit games only: {season} repeat {repeat} fold {fold}")
    folds = folds_table(season)
    column = folds[f"r{repeat}"]
    held = set(column.index[column == fold])
    pairs = wd.game_matchups(season)
    fit_sum = pairs[~pairs.game_id.isin(held)].groupby("defender_id").poss.sum()
    all_sum = pairs.groupby("defender_id").poss.sum()
    traits = pd.read_parquet(lean.FOLD_TRAITS / f"{season}.parquet")
    mine = traits[(traits.repeat == repeat) & (traits.fold == fold)].set_index("player_id").matchup_possessions
    joined = pd.DataFrame({"file": mine, "fit": fit_sum.reindex(mine.index).fillna(0.0),
                           "all": all_sum.reindex(mine.index).fillna(0.0)})
    print(f"  largest gap to the fit games' sum {np.abs(joined.file - joined.fit).max():.4f}; "
          f"largest gap to the whole season's sum {np.abs(joined.file - joined['all']).max():.1f}; "
          f"file total over whole season {joined.file.sum() / joined['all'].sum():.3f}")
    # the trait itself, rebuilt from the fit games only with plain arithmetic
    players = pd.read_parquet(lean.fold_file(season, repeat, fold), columns=["player_id", "side", "self_creation_per100"])
    creation = players[players.side == "O"].set_index("player_id").self_creation_per100.astype(float)
    fit_pairs = pairs[~pairs.game_id.isin(held)]
    value = fit_pairs.attacker_id.map(creation)
    ok = value.notna()
    top = (fit_pairs.poss[ok] * value[ok]).groupby(fit_pairs.defender_id[ok]).sum()
    bottom = fit_pairs.poss[ok].groupby(fit_pairs.defender_id[ok]).sum()
    rebuilt = (top / bottom)
    on_file = traits[(traits.repeat == repeat) & (traits.fold == fold)].set_index("player_id")[rv.GUARDED]
    gap = (rebuilt.reindex(on_file.index) - on_file).abs()
    print(f"  guarded rebuilt from the fit games against the file: largest gap {gap.max():.5f}, "
          f"players compared {gap.notna().sum()}")


def faced_two_ways(season: int, repeat: int, fold: int) -> None:
    print(f"\n== c. faced, the right and the wrong way round: {season} repeat {repeat} fold {fold}")
    folds = folds_table(season)
    column = folds[f"r{repeat}"]
    fit = set(column.index[column != fold])
    from openrapm.data.ingest import played_phases
    stints = pd.concat([pd.read_parquet(wd.ROOT / f"data/stints/{season}_{phase}.parquet",
                                        columns=["game_id", *HOME, *AWAY, "poss_h", "poss_a", "pts_h", "pts_a"])
                        for phase in played_phases(season, wd.config())], ignore_index=True)
    stints = stints.assign(game_id=stints.game_id.astype(str))
    stints = stints[stints.game_id.isin(fit)]
    players = pd.read_parquet(lean.fold_file(season, repeat, fold), columns=["player_id", "side", "self_creation_per100"])
    creation = players[players.side == "O"].set_index("player_id").self_creation_per100.astype(float)
    home, away = stints[HOME].to_numpy(np.int64), stints[AWAY].to_numpy(np.int64)
    of_home = np.nanmean(creation.reindex(home.ravel()).to_numpy(float).reshape(-1, 5), axis=1)
    of_away = np.nanmean(creation.reindex(away.ravel()).to_numpy(float).reshape(-1, 5), axis=1)

    def build(value_for_away, value_for_home, weight_for_away, weight_for_home):
        who = np.concatenate([away.ravel(), home.ravel()])
        value = np.concatenate([np.repeat(value_for_away, 5), np.repeat(value_for_home, 5)])
        weight = np.concatenate([np.repeat(weight_for_away, 5), np.repeat(weight_for_home, 5)])
        ok = np.isfinite(value) & (weight > 0)
        sums = pd.DataFrame({"p": who[ok], "t": value[ok] * weight[ok], "b": weight[ok]}).groupby("p").sum()
        return sums.t / sums.b
    ph, pa = stints.poss_h.to_numpy(float), stints.poss_a.to_numpy(float)
    right = build(of_home, of_away, ph, pa)          # the away five defends the home possessions
    wrong = build(of_away, of_home, pa, ph)          # his own five's attackers: the wrong way round
    on_file = pd.read_parquet(wd.OUT / "faced" / f"{season}.parquet")
    on_file = on_file[(on_file.repeat == repeat) & (on_file.fold == fold)].set_index("player_id").faced
    print(f"  file against right: largest gap {(right.reindex(on_file.index) - on_file).abs().max():.6f}; "
          f"file against wrong: largest gap {(wrong.reindex(on_file.index) - on_file).abs().max():.3f}, "
          f"correlation {np.corrcoef(wrong.reindex(on_file.index).fillna(0), on_file)[0, 1]:.3f}")
    print(f"  poss_h is the home team's offensive possessions: points per poss_h of pts_h "
          f"{stints.pts_h.sum() / stints.poss_h.sum():.3f}, pts_a per poss_a {stints.pts_a.sum() / stints.poss_a.sum():.3f}")


def make_up(seasons) -> None:
    print("\n== d and e. sign, and what the summed assignment is made of")
    rows, corrs = [], []
    for season in seasons:
        data = lean.load_season(season, ())
        tables = rv.raw_tables(season)
        num = den = 0.0
        stats = dict(season=season)
        pieces = {k: [] for k in ("sum", "w", "missing_share", "extreme", "low_time")}
        slopes = []
        for fold, (ids, poss, table) in zip(data.folds, tables):
            assert (fold.ids == ids).all()
            z = lean.standardize(table[["assignment"]].to_numpy(float), poss)[:, 0]
            where = fold.where["d"]
            picked = np.where(where >= 0, z[np.maximum(where, 0)], 0.0)
            missing = (where < 0) | ~np.isfinite(table.assignment.to_numpy(float))[np.maximum(where, 0)]
            pieces["sum"].append(picked.sum(axis=1))
            pieces["w"].append(fold.w)
            pieces["missing_share"].append(missing.mean(axis=1))
            pieces["extreme"].append((np.abs(picked) > 3).sum(axis=1))
            pieces["low_time"].append(((poss[np.maximum(where, 0)] < lean.MIN_SHOWN) | (where < 0)).mean(axis=1))
            # pairwise: each defender's z against the mean of the other four on the floor
            own = picked.ravel()
            others = ((picked.sum(axis=1)[:, None] - picked) / 4.0).ravel()
            ww = np.repeat(fold.w, 5)
            slopes.append(wd.weighted_corr(own, others, ww))
            g = fold.stints
            y = fold.project(np.column_stack([g.y.to_numpy(float), g.rating_sum_off.to_numpy(float),
                                              g.rating_sum_def.to_numpy(float)]))
            coef = np.linalg.lstsq(y[:, 1:] * np.sqrt(fold.w)[:, None], y[:, 0] * np.sqrt(fold.w), rcond=None)[0]
            num += coef * fold.w.sum()
            den += fold.w.sum()
            if fold.repeat == 0 and fold.fold == 0:
                shown = poss >= 500
                frame = table[shown]
                keep = ["assignment", "guarded", "faced", rv.HEIGHT_GUARDED, "height_in", "self_creation_per100",
                        "assists_per100_uncentred", "used_possessions_per100", "three_point_attempts_per100",
                        rv.STARTS, "team_possession_share", "steals_per100", "blocks_per100", "def_rebounds_per100"]
                c = frame[keep].corr().loc["assignment"]
                corrs.append(c.rename(season))
                rated = pd.read_parquet(lean.fold_file(season, 0, 0), columns=["player_id", "side", "rating_off",
                                                                              "rating_def", "prior_off", "prior_def"])
                rated = rated.groupby("player_id").mean(numeric_only=True).reindex(frame.index)
                corrs[-1] = pd.concat([corrs[-1], pd.Series({
                    "rating_def": frame.assignment.corr(rated.rating_def), "rating_off": frame.assignment.corr(rated.rating_off),
                    "prior_def": frame.assignment.corr(rated.prior_def), "prior_off": frame.assignment.corr(rated.prior_off)})]).rename(season)
        s, w = np.concatenate(pieces["sum"]), np.concatenate(pieces["w"])
        stats["var_of_five_sum"] = float(np.average((s - np.average(s, weights=w)) ** 2, weights=w))
        stats["own_vs_other_four_corr"] = float(np.mean(slopes))
        stats["weight_share_no_value"] = float(np.average(np.concatenate(pieces["missing_share"]), weights=w))
        stats["weight_share_under_60_poss"] = float(np.average(np.concatenate(pieces["low_time"]), weights=w))
        stats["stints_weight_with_abs_z_over_3"] = float(np.average(np.concatenate(pieces["extreme"]) > 0, weights=w))
        stats["slope_on_rating_sum_off"], stats["slope_on_rating_sum_def"] = (num / den)
        rows.append(stats)
        print(f"  {season} done", flush=True)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print("\ncorrelation of raw assignment with other traits, players with 500 or more possessions, one fold a season")
    print(pd.DataFrame(corrs).round(2).T.assign(mean=lambda f: f.mean(axis=1).round(2)).to_string())


def main() -> int:
    use_utf8()
    wd.low_priority()
    started = time.time()
    with one_thread():
        check_membership(rv.SEASONS)
        check_fit_only(2024, 1, 2)
        faced_two_ways(2024, 1, 2)
        make_up(rv.SEASONS)
    print(f"\ndone in {time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
