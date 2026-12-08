"""Read-only: the stoppers' measures as inputs of Box Adj's line, scored on the within-season test by the package's own
code.  This is experiment 143's direct screen (scratch/2026-11-19_box_adj_reads/screen.py and read.py) on today's
line, `rd143_line` (models `rebuilt_base`, folds `rebuilt_base_early,rebuilt_base_within`, 58 inputs an end).

Each fold behind the line gets its share of the test's normal equations over today's 58 inputs an end followed by
every candidate and a copy of each candidate shuffled among the fold's players.  The first 2 + 2 x 58 columns must
give back `rd143_line`'s own sums_<season>.npz: `build` checks that for every season.

Candidates, each from the fold's fit games alone (the fold files' own matchup columns are season totals holding the
held-back games; experiment 143's screen dropped them as leaks, so they were never screened):
    attackers_guarded_self_creation_per100, top_self_creator_guarded_share,
    top_self_creator_guarded_share_on_shared_floor      06_fold_traits.py, padded as the package pads them
    faced                                               30_floor_or_assignment.py: the average attacker of the fives
                                                        he was on the floor against
    assignment                                          the unpadded guarded self-creation minus faced

The folds of `rebuilt_base_within` hold the same games back as `rd143_within`'s, which 06 and 30 were built on
(checked 2026-12-08: the folds_<season>.parquet files are equal).  Matchup data starts in 2018, so only 2018-2026 are
built; a season before has the candidates at 0 and its sums are the line's own.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/33_screen.py prepare
    .venv/Scripts/python scratch/2026-12-08_wing_defense/33_screen.py build --seasons 2018,2019,2020
    .venv/Scripts/python scratch/2026-12-08_wing_defense/33_screen.py read

`read` solves every line for each rated season on the seasons more than one from it, each counted
second_prior.season_weight(other, rated, 8), at the line's penalty, and scores it on the rated season's sums
(read.py's rule).  Writes outputs/direct/wing_defense/ and outputs/wing_defense/screen.csv.
"""
import argparse
import json
import os
import re
import sys
import time
from dataclasses import replace
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np
import pandas as pd

from openrapm import rating_line, second_prior
from openrapm.commands.build import season_lineup_rows, step4_folds
from openrapm.commands.second_prior import (RatingSeason, check_fit_designs, fold_answers, fold_players,
                                            held_back_stints, stored_box)
from openrapm.commands.within_season import load_models, season_models
from openrapm.data.config import load_config, resolve
from openrapm.data.designs import DesignCache
from openrapm.data.panel import fit_designs
from openrapm.data.within_folds import fold_games
from openrapm.prior_shrink import WITHIN_COLUMNS
from openrapm.rapm import design_blocks
from openrapm.settings import TEST

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wd  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
FOLDS_TAG = "rebuilt_base_early,rebuilt_base_within"
MODELS = "rebuilt_base"
LINE = "rd143_line"
INPUT_SET = "context_types_no_age_team_zones_defence_only_centred"
TAG = "wing_defense"
ALL_SEASONS = list(range(1997, 2027))
BUILT_SEASONS = list(range(2018, 2027))
CREATION = "attackers_guarded_self_creation_per100"
SHARE = "top_self_creator_guarded_share"
CANDIDATES = [CREATION, SHARE, SHARE + "_on_shared_floor", "faced", "assignment"]
HALF_LIFE = 8.0
PENALTY = 1e-4
ERAS = (("1997-2006", 1997, 2006), ("2007-2016", 2007, 2016), ("2017-2026", 2017, 2026))


def out_dir(cfg) -> Path:
    return resolve(cfg, "outputs") / "direct" / TAG


def prepare(args) -> int:
    cfg = load_config()
    out = out_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    today = list(second_prior.INPUT_SETS[INPUT_SET])
    shipped = json.loads((resolve(cfg, "outputs") / "second_prior" / LINE / "run.json").read_text())
    assert shipped["inputs"] == today, "the line's run.json names other inputs"
    per_side = [*today, *CANDIDATES, *[f"shuffled_{c}" for c in CANDIDATES]]
    names = ["O:fitted", "D:fitted", *[f"O:{c}" for c in per_side], *[f"D:{c}" for c in per_side]]
    # the within layer experiment 143's screen computed for these folds; `build` checks today's columns against the
    # line's own sums, which fails if it is not the layer the line was built with
    within = pd.read_csv(resolve(cfg, "outputs") / "direct" / "reads143" / "within.csv")
    within.to_csv(out / "within.csv", index=False)
    (out / "names.json").write_text(json.dumps(dict(names=names, today=today, candidates=CANDIDATES,
                                                    scale=shipped["type_scale"]), indent=0))
    print(f"{len(today)} inputs an end today, {len(CANDIDATES)} candidates; {len(names)} columns")
    return 0


def candidate_values(season: int, repeat: int, fold: int) -> pd.DataFrame:
    """player_id -> the candidates of one fold, from its fit games."""
    traits = pd.read_parquet(wd.OUT / "fold_traits" / f"{season}.parquet")
    traits = traits[(traits.repeat == repeat) & (traits.fold == fold)].set_index("player_id")
    faced = pd.read_parquet(wd.OUT / "faced" / f"{season}.parquet")
    faced = faced[(faced.repeat == repeat) & (faced.fold == fold)].set_index("player_id").faced
    table = traits[[CREATION, SHARE, SHARE + "_on_shared_floor"]].copy()
    table["faced"] = faced.reindex(table.index)
    table["assignment"] = traits[CREATION + "_raw"] - table.faced
    return table[CANDIDATES]


def with_candidates(inputs: dict, meta: dict, values: pd.DataFrame, rng) -> dict:
    """{"O", "D"}: today's inputs followed by every candidate and its shuffled copy, one row per player of `inputs`.
    A player with no value stands at the end's mean, as experiment 143's screen fills them."""
    out = {}
    for side in ("O", "D"):
        frame = inputs[side]
        mine = values.reindex(frame.index.to_numpy(dtype=np.int64)).to_numpy(float)
        means = np.nanmean(mine, axis=0)
        mine = np.where(np.isfinite(mine), mine, np.where(np.isfinite(means), means, 0.0))
        shuffled = np.column_stack([rng.permutation(mine[:, j]) for j in range(mine.shape[1])])
        extra = pd.DataFrame(np.column_stack([mine, shuffled]), index=frame.index,
                             columns=[*meta["candidates"], *[f"shuffled_{c}" for c in meta["candidates"]]])
        out[side] = pd.concat([frame[meta["today"]].astype(float), extra], axis=1)
    return out


def build(args) -> int:
    wd.low_priority()
    cfg = load_config()
    out = out_dir(cfg)
    meta = json.loads((out / "names.json").read_text())
    within = pd.read_csv(out / "within.csv").set_index("season")
    shrink = replace(TEST.shrink, folds_tag=FOLDS_TAG)
    folds, where = step4_folds(cfg, shrink)
    saved_all = load_models(resolve(cfg, "outputs"), MODELS)
    designs = DesignCache(cfg, keep=1)
    k_today, k_all = len(meta["today"]), len(meta["names"]) // 2 - 1
    today_at = np.concatenate([[0, 1], 2 + np.arange(k_today), 2 + k_all + np.arange(k_today)])
    seasons = BUILT_SEASONS if not args.seasons else [int(s) for s in args.seasons.split(",")]
    started = time.time()
    for season in seasons:
        path = out / f"season_{season}.npz"
        if path.exists():
            continue
        stints = season_lineup_rows(cfg, season)
        whole = {t: designs.season(season, t) for t in ("pts", TEST.targets.offence, TEST.targets.defence)}
        row = within.loc[season]
        shared = RatingSeason(cfg, whole, design_blocks(whole["pts"])[0],
                              tuple(float(row[c]) for c in WITHIN_COLUMNS), TEST.ridge.penalty)
        saved = season_models(saved_all, season)
        rng = np.random.default_rng(season)
        total = None
        for number, fold in enumerate(f for f in folds if f.season == season):
            directory = where[fold.stem]
            repeat, held = (int(g) for g in re.search(r"_r(\d+)_f(\d+)$", fold.stem).groups())
            fit_ids, _ = fold_games(directory, fold)
            players = fold_players(directory, fold.stem)
            answers, gap = fold_answers(players, saved)
            assert gap < 1e-9, (fold.stem, gap)
            fit_stints = stints[stints.game_id.astype(str).isin(fit_ids).to_numpy()]
            context = second_prior.context_numbers(fit_stints, answers["O"], answers["D"])
            types = second_prior.standardised_types(players[players.side == "O"], meta["scale"])
            inputs = second_prior.side_inputs(stored_box(players), context, types, INPUT_SET,
                                              second_prior.team_rate_numbers(fit_stints))
            inputs = with_candidates(inputs, meta, candidate_values(season, repeat, held), rng)
            fit = fit_designs(season, cfg, whole, fit_ids)
            if number == 0:
                ridge_gap = check_fit_designs(fold, fit, shared.penalty)
                assert ridge_gap < 1e-3, (fold.stem, ridge_gap)
            design = fit[TEST.targets.offence]
            z, context_columns = design_blocks(design)
            ids = design.spec.players["player_id"].to_numpy(dtype=np.int64)
            team_poss = {side: second_prior.team_possessions(fit_stints, side) for side in ("O", "D")}
            priors = rating_line.prior_columns(inputs, ids, team_poss)
            offence, defence, explained = rating_line.ridge_parts(
                z, context_columns, np.asarray(design.w, dtype=float), np.asarray(design.y, dtype=float),
                np.asarray(fit[TEST.targets.defence].y, dtype=float), priors, shared.penalty)
            sums = rating_line.held_back_sums(held_back_stints(shared, directory, fold), (offence, defence), priors,
                                              explained, shared.within)
            total = sums if total is None else total + sums
        with np.load(resolve(cfg, "outputs") / "second_prior" / LINE / f"sums_{season}.npz") as line:
            gap_q = np.max(np.abs(total.Q[np.ix_(today_at, today_at)] - line["Q"])) / np.max(np.abs(line["Q"]))
            gap_c = np.max(np.abs(total.c[today_at] - line["c"])) / np.max(np.abs(line["c"]))
            gap_y = abs(total.yy - float(line["yy"])) / float(line["yy"])
        np.savez(path, Q=total.Q, c=total.c, yy=total.yy, sw=total.sw, gap=max(gap_q, gap_c, gap_y))
        print(f"{season}: today's columns against {LINE}'s sums, largest relative gap Q {gap_q:.1e}, c {gap_c:.1e}, "
              f"yy {gap_y:.1e} ({time.time() - started:.0f}s)", flush=True)
    return 0


class Screen:
    """Every season's sums over all columns: built here for 2018-2026, the line's own with the candidates at 0
    before."""

    def __init__(self):
        cfg = load_config()
        directory = out_dir(cfg)
        self.meta = json.loads((directory / "names.json").read_text())
        self.names = self.meta["names"]
        self.at = {name: i for i, name in enumerate(self.names)}
        k_today, k_all = len(self.meta["today"]), len(self.names) // 2 - 1
        today_at = np.concatenate([[0, 1], 2 + np.arange(k_today), 2 + k_all + np.arange(k_today)])
        self.sums = {}
        for season in ALL_SEASONS:
            path = directory / f"season_{season}.npz"
            if path.exists():
                with np.load(path) as data:
                    assert float(data["gap"]) < 1e-9, (season, float(data["gap"]))
                    self.sums[season] = rating_line.RatingSums(Q=data["Q"], c=data["c"], yy=float(data["yy"]),
                                                               sw=float(data["sw"]))
                continue
            assert season not in BUILT_SEASONS, f"{season} is not built yet"
            with np.load(resolve(cfg, "outputs") / "second_prior" / LINE / f"sums_{season}.npz") as line:
                q, c = np.zeros((len(self.names), len(self.names))), np.zeros(len(self.names))
                q[np.ix_(today_at, today_at)] = line["Q"]
                c[today_at] = line["c"]
                self.sums[season] = rating_line.RatingSums(Q=q, c=c, yy=float(line["yy"]), sw=float(line["sw"]))
        self.train = {}
        for rated in ALL_SEASONS:
            parts = [self.sums[s].scaled(second_prior.season_weight(s, rated, HALF_LIFE))
                     for s in ALL_SEASONS if abs(s - rated) > 1]
            self.train[rated] = sum(parts[1:], parts[0])

    def errors(self, columns, seasons) -> np.ndarray:
        at = np.array([self.at[c] for c in columns])
        out = []
        for rated in seasons:
            w = rating_line._solve(self.train[rated], at, PENALTY)
            s = self.sums[rated]
            out.append((s.yy - 2.0 * w @ s.c[at] + w @ s.Q[np.ix_(at, at)] @ w) / s.sw)
        return np.array(out)

    def weight(self, columns, name: str, seasons) -> float:
        at = np.array([self.at[c] for c in columns])
        return float(np.mean([rating_line._solve(self.train[rated], at, PENALTY)[columns.index(name)]
                              for rated in seasons]))


def summary(change: np.ndarray) -> dict:
    return {"change": change.mean(), "z": change.mean() / (change.std(ddof=1) / np.sqrt(len(change))),
            "seasons_better": int((change < 0).sum()), "seasons": len(change)}


def read(args) -> int:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    s = Screen()
    today = s.meta["today"]
    base = ["O:fitted", "D:fitted", *[f"O:{n}" for n in today], *[f"D:{n}" for n in today]]
    rated = BUILT_SEASONS
    base_err = s.errors(base, rated)
    every = s.errors(base, ALL_SEASONS)
    print(f"today's line: mean error {every.mean():.4f} over the 30 rated seasons, {base_err.mean():.4f} over "
          f"2018-2026\n")
    lists = {}
    for name in CANDIDATES:
        lists[f"{name}, defense"] = [f"D:{name}"]
        lists[f"{name}, offense"] = [f"O:{name}"]
        lists[f"{name}, both ends"] = [f"D:{name}", f"O:{name}"]
    lists["faced and assignment, defense"] = ["D:faced", "D:assignment"]
    lists["faced and assignment, both ends"] = ["D:faced", "D:assignment", "O:faced", "O:assignment"]
    lists[f"{CREATION} and {SHARE}, defense"] = [f"D:{CREATION}", f"D:{SHARE}"]
    lists["every candidate, defense"] = [f"D:{c}" for c in CANDIDATES]
    lists["every candidate, both ends"] = [f"{e}:{c}" for e in "DO" for c in CANDIDATES]
    rows = []
    for label, names in lists.items():
        real = s.errors([*base, *names], rated) - base_err
        null = s.errors([*base, *[n.replace(":", ":shuffled_") for n in names]], rated) - base_err
        paired = real - null
        row = dict(added=label, **summary(real), shuffled_change=null.mean(),
                   shuffled_z=null.mean() / (null.std(ddof=1) / np.sqrt(len(null))),
                   against_shuffled_z=paired.mean() / (paired.std(ddof=1) / np.sqrt(len(paired))))
        if len(names) == 1:
            row["weight"] = s.weight([*base, *names], names[0], rated)
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(wd.OUT / "screen.csv", index=False)
    print("Each list added to today's line, minus today's line, on the rated seasons 2018-2026; below 0 is better")
    print(table.round(4).to_string(index=False))
    by_season = pd.DataFrame({"season": rated, "today": base_err})
    for label in (f"{CREATION}, defense", "assignment, defense", "faced and assignment, defense"):
        by_season[label] = s.errors([*base, *lists[label]], rated) - base_err
    by_season.to_csv(wd.OUT / "screen_seasons.csv", index=False)
    print("\nby rated season:")
    print(by_season.round(4).to_string(index=False))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "build", "read"))
    parser.add_argument("--seasons", default="")
    args = parser.parse_args()
    return {"prepare": prepare, "build": build, "read": read}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
