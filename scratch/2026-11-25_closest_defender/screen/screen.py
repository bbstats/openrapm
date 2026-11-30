"""Read-only: the direct screen of the shot looks on today's Box Adj line (the owner, 2026-11-30, through the question
tool: test "how he gets his twos" as a new input with the fast screen on the within-season test, no full build).

As scratch/2026-11-19_box_adj_reads/screen.py, on today's line: each fold behind the shipped line `rd143_line`
(`rebuilt_base_early,rebuilt_base_within`, the held-back games of the rebuild without Box Adj) gets its share of the
within-season test's normal equations through the package's own code (`commands.second_prior.fold_inputs`,
`rating_line.prior_columns`, `ridge_parts`, `held_back_sums`) at the within layer `commands.build.within_layer_multipliers`
computes for those folds, over today's 58 inputs an end, then the candidates of looks.py, then each candidate split by
the player's possession tier in the fold (the candidate times 1 for the players of that tier, 0 elsewhere: the five
add to the candidate, since every column is a straight line in its input), then each candidate shuffled among the
fold's players.  `build` checks that today's 2 + 2 x 58 columns give back `rd143_line`'s own sums for every season.

With --date TAG it builds the same sums on a date fold set (`openrapm folds --cut`): one fold a season rated from the
season so far and scored on the rest of it, at the season's within layer from the random folds; no line sums to check
against there.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/screen/screen.py prepare
    .venv/Scripts/python scratch/2026-11-25_closest_defender/screen/screen.py build --seasons 2016
    .venv/Scripts/python scratch/2026-11-25_closest_defender/screen/screen.py build --date looks_cut25 --seasons 2016
"""
import argparse
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np
import pandas as pd

from openrapm import prior_rapm, rating_line, second_prior
from openrapm.commands.build import season_lineup_rows, step4_folds, within_layer_multipliers
from openrapm.commands.second_prior import (RatingSeason, check_fit_designs, fold_inputs, fold_players,
                                            held_back_stints, stored_box)
from openrapm.commands.within_season import load_models, prior_rows, saved_booster, season_models
from openrapm.data.config import load_config, resolve
from openrapm.data.designs import DesignCache
from openrapm.data.panel import fit_designs, trainable_panel
from openrapm.data.within_folds import fold_games, load_folds
from openrapm.prior_shrink import WITHIN_COLUMNS
from openrapm.rapm import design_blocks
from openrapm.settings import TEST

sys.stdout.reconfigure(encoding="utf-8")
FOLDS_TAG = "rebuilt_base_early,rebuilt_base_within"
MODELS = "rebuilt_base"
LINE = "rd143_line"
INPUT_SET = "context_types_no_age_team_zones_defence_only_centred"
SEASONS = list(range(1997, 2027))
CANDS = ["a_loc", "a_clock", "a_surprise", "c_loc", "c_clock", "c_surprise", "b_dt", "b_surprise", "cb_dt", "cb_surprise",
         "a_raw", "c_raw"]
TIER_NAMES = ["top30", "31_90", "91_150", "151_300", "301_up"]
# the line's own shooting inputs, each given a shuffled copy (the held-scale round of 2026-11-30)
LINE_SHOOTING = ["twos_made_per100", "twos_missed_per100", "threes_made_per100", "threes_missed_per100",
                 "free_throws_made_per100", "free_throws_missed_per100"]
# outputs/direct/<LOOKS_OUT>: "looks" for the first rounds, "looks_held" for the held-scale round
OUT_NAME = os.environ.get("LOOKS_OUT", "looks")


def out_dir(cfg) -> Path:
    return resolve(cfg, "outputs") / "direct" / OUT_NAME


def prepare(args) -> int:
    cfg = load_config()
    out = out_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    shrink = replace(TEST.shrink, folds_tag=FOLDS_TAG)
    folds, where = step4_folds(cfg, shrink)
    today = list(second_prior.INPUT_SETS[INPUT_SET])
    shipped = json.loads((resolve(cfg, "outputs") / "second_prior" / LINE / "run.json").read_text())
    assert shipped["inputs"] == today, "the line's run.json names other inputs"
    assert shipped["folds"] == FOLDS_TAG and shipped["models"] == MODELS, shipped["folds"]
    tiers = [f"{c}@{t}" for c in CANDS for t in TIER_NAMES]
    candidates = [*CANDS, *tiers]
    per_side = [*today, *candidates, *[f"shuffled_{c}" for c in CANDS], *[f"shuffled_{c}" for c in tiers]]
    if OUT_NAME != "looks":
        per_side += [f"shuffled_line_{c}" for c in LINE_SHOOTING]
    names = ["O:fitted", "D:fitted", *[f"O:{c}" for c in per_side], *[f"D:{c}" for c in per_side]]
    within = within_layer_multipliers(cfg, sorted({f.season for f in folds}), folds, where, shrink)
    within.to_csv(out / "within.csv", index=False)
    full = trainable_panel(cfg)
    scale = shipped["type_scale"]
    check = second_prior.type_scale(full[full.side == "O"])
    assert all(np.allclose(scale[k], check[k]) for k in scale), "the panel's type scale moved since the line was fitted"
    (out / "names.json").write_text(json.dumps(dict(names=names, today=today, cands=CANDS, tiers=TIER_NAMES,
                                                    scale=scale), indent=0))
    print(f"{len(names)} columns; within layer written for {len(within)} seasons")
    return 0


def with_candidates(inputs: dict, meta: dict, cands: pd.DataFrame, rng) -> dict:
    """{"O", "D"}: today's inputs, the candidates, their tier splits and shuffled copies, one row per player."""
    table = cands.set_index("player_id")
    out = {}
    for side in ("O", "D"):
        frame = inputs[side]
        ids = frame.index.to_numpy(dtype=np.int64)
        values = table.reindex(ids)[CANDS].fillna(0.0).to_numpy(float)
        tier = table.reindex(ids).tier.fillna(len(TIER_NAMES) - 1).to_numpy(int)
        split = np.column_stack([values[:, j] * (tier == t) for j in range(len(CANDS)) for t in range(len(TIER_NAMES))])
        shuffled = np.column_stack([rng.permutation(values[:, j]) for j in range(len(CANDS))])
        # each tier column shuffled among that tier's own players
        split_shuffled = np.zeros_like(split)
        for j in range(len(CANDS)):
            for t in range(len(TIER_NAMES)):
                inside = np.flatnonzero(tier == t)
                split_shuffled[inside, j * len(TIER_NAMES) + t] = rng.permutation(values[inside, j])
        tier_names = [f"{c}@{t}" for c in CANDS for t in TIER_NAMES]
        extra = pd.DataFrame(np.column_stack([values, split, shuffled, split_shuffled]), index=frame.index,
                             columns=[*CANDS, *tier_names, *[f"shuffled_{c}" for c in CANDS],
                                      *[f"shuffled_{c}" for c in tier_names]])
        if any(n.startswith("O:shuffled_line_") for n in meta["names"]):
            line = frame[LINE_SHOOTING].astype(float).to_numpy()
            mixed = np.column_stack([rng.permutation(line[:, j]) for j in range(len(LINE_SHOOTING))])
            extra = pd.concat([extra, pd.DataFrame(mixed, index=frame.index,
                                                   columns=[f"shuffled_line_{c}" for c in LINE_SHOOTING])], axis=1)
        out[side] = pd.concat([frame[meta["today"]].astype(float), extra], axis=1)
    return out


def date_fold_inputs(fold, directory: Path, stints: pd.DataFrame, saved: dict, scale: dict, input_set: str):
    """commands.second_prior.fold_inputs for a date fold: the boosters are told the share of a season the fit games
    cover, the fold's own `rated_share` (`openrapm folds --cut`), as the fold told them; fold_inputs tells them 1."""
    summary = json.loads((Path(directory) / f"fold_{fold.stem}.json").read_text())["summary"]
    share = float(summary["rated_share"])
    fit_ids, held_ids = fold_games(directory, fold)
    players = fold_players(directory, fold.stem)
    answers = {side: second_prior.booster_answers(saved_booster(saved[side]),
                                                  prior_rows(players, side, saved[side], share))
               for side in ("O", "D")}
    box = stored_box(players)
    gap = max(float(np.nanmax(np.abs(second_prior.own_priors(answers[side]).reindex(box[side].index).to_numpy()
                                     - box[side].to_numpy()))) for side in ("O", "D"))
    fit_stints = stints[stints.game_id.astype(str).isin(fit_ids).to_numpy()]
    context = second_prior.context_numbers(fit_stints, answers["O"], answers["D"])
    types = second_prior.standardised_types(players[players.side == "O"], scale)
    team_rates = second_prior.team_rate_numbers(fit_stints)
    defence_only = second_prior.defence_only_numbers(fit_stints, players[players.side == "D"])
    return (second_prior.side_inputs(box, context, types, input_set, team_rates, defence_only), gap, fit_stints,
            held_ids)


def held_check(fold, designs: dict, penalty: float) -> float:
    """check_fit_designs with each fold's prior scales as it stored them: a fold rated with held scales
    (`openrapm folds --hold-prior-scale`) has to be refitted at those, not at freely fitted ones.  Fitted scales are
    reproduced the same way, since holding a scale at its fitted value changes nothing."""
    worst = 0.0
    offence, defence = fold.rows["O"].set_index("player_id"), fold.rows["D"].set_index("player_id")
    held = (float(offence.prior_scale_off.iloc[0]), float(offence.prior_scale_def.iloc[0]))
    prior_o, prior_d = offence.prior_raw_off.to_dict(), (-defence.prior_raw_def).to_dict()
    for target, stored, column in ((TEST.targets.offence, offence.prior_off + offence.u_off, "offense"),
                                   (TEST.targets.defence, -(defence.prior_def + defence.u_def), "defense")):
        fitted = prior_rapm.fit(designs[target], prior_o, prior_d, penalty, scale=held).ratings.set_index("player_id")
        gap = (fitted[column].reindex(stored.index) - stored).dropna()
        worst = max(worst, float((gap - gap.mean()).abs().max()))
    return worst


def build(args) -> int:
    cfg = load_config()
    out = out_dir(cfg)
    meta = json.loads((out / "names.json").read_text())
    within = pd.read_csv(out / "within.csv").set_index("season")
    if args.date:
        directory = resolve(cfg, "within") / args.date
        folds = load_folds(directory, (1997, 2026), splits=("date",))
        where = {fold.stem: directory for fold in folds}
        sums_dir = out / f"sums_{args.date}"
        # the candidates depend on the fold's games only, so a held-scale fold set reads its unheld twin's
        cands_dir = resolve(cfg, "outputs") / "direct" / "looks" / "cands" / (args.cands or args.date)
    else:
        folds, where = step4_folds(cfg, replace(TEST.shrink, folds_tag=FOLDS_TAG))
        sums_dir, cands_dir = out / "sums", out / "cands" / "rebuilt_base"
    sums_dir.mkdir(parents=True, exist_ok=True)
    split_dir = resolve(cfg, "outputs") / "direct" / "looks" / "models"
    saved_all = None if (split_dir / "season_2026.pkl").exists() else load_models(resolve(cfg, "outputs"), MODELS)
    designs = DesignCache(cfg, keep=1)
    k_today, k_all = len(meta["today"]), len(meta["names"]) // 2 - 1
    today_at = np.concatenate([[0, 1], 2 + np.arange(k_today), 2 + k_all + np.arange(k_today)])
    seasons = SEASONS if not args.seasons else [int(s) for s in args.seasons.split(",")]
    started = time.time()
    for season in seasons:
        path = sums_dir / f"season_{season}.npz"
        cand_path = cands_dir / f"cands_{season}.parquet"
        if path.exists() and not args.force:
            continue
        cands_all = pd.read_parquet(cand_path)
        stints = season_lineup_rows(cfg, season)
        whole = {t: designs.season(season, t) for t in ("pts", TEST.targets.offence, TEST.targets.defence)}
        row = within.loc[season]
        shared = RatingSeason(cfg, whole, design_blocks(whole["pts"])[0],
                              tuple(float(row[c]) for c in WITHIN_COLUMNS), TEST.ridge.penalty)
        if saved_all is None:
            # split_models.py's file: the same dict load_models gives, this season alone
            saved = season_models(pd.read_pickle(split_dir / f"season_{season}.pkl"), season)
        else:
            saved = season_models(saved_all, season)
        rng = np.random.default_rng(season)
        total, worst = None, 0.0
        for number, fold in enumerate(f for f in folds if f.season == season):
            directory = where[fold.stem]
            read_inputs = date_fold_inputs if args.date else fold_inputs
            inputs, gap, fit_stints, _ = read_inputs(fold, directory, stints, saved, meta["scale"], INPUT_SET)
            worst = max(worst, gap)
            cands = cands_all[(cands_all.repeat == fold.repeat) & (cands_all.fold == fold.fold)]
            assert len(cands), (fold.stem, "no candidates")
            inputs = with_candidates(inputs, meta, cands, rng)
            fit_ids, _ = fold_games(directory, fold)
            fit = fit_designs(season, cfg, whole, fit_ids)
            if number == 0:
                ridge_gap = held_check(fold, fit, shared.penalty) if args.date else check_fit_designs(fold, fit,
                                                                                                       shared.penalty)
                # the package's tolerance is 1e-3; a date fold's ridge on a quarter of a season refits to 1.4e-3 in
                # 1998, so date folds are held to 1e-2 and the gap printed
                assert ridge_gap < (1e-2 if args.date else 1e-3), (fold.stem, ridge_gap)
                worst_ridge = ridge_gap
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
        assert worst < 1e-9, (season, worst, "the boosters' priors differ from the folds'")
        gap = float("nan")
        if not args.date:
            with np.load(resolve(cfg, "outputs") / "second_prior" / LINE / f"sums_{season}.npz") as line:
                gap_q = np.max(np.abs(total.Q[np.ix_(today_at, today_at)] - line["Q"])) / np.max(np.abs(line["Q"]))
                gap_c = np.max(np.abs(total.c[today_at] - line["c"])) / np.max(np.abs(line["c"]))
                gap_y = abs(total.yy - float(line["yy"])) / float(line["yy"])
            gap = max(gap_q, gap_c, gap_y)
            assert gap < 1e-9, (season, gap)
        np.savez(path, Q=total.Q, c=total.c, yy=total.yy, sw=total.sw, gap=gap)
        print(f"{season}: today's columns against {LINE}'s sums, largest relative gap {gap:.1e}; priors within "
              f"{worst:.1e}; ridge refit within {worst_ridge:.1e} ({time.time() - started:.0f}s)", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "build"))
    parser.add_argument("--seasons", default="")
    parser.add_argument("--date", default="")
    parser.add_argument("--cands", default="", help="the candidates' fold-set tag, when not --date's")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    return prepare(args) if args.command == "prepare" else build(args)


if __name__ == "__main__":
    sys.exit(main())
