"""Read-only: the within-season test's sums on season-so-far fold sets for the early-season weights (notes/DECISIONS.md,
"Box Adj's weights by how much of the season has been played: the design and its rule", registered 2026-11-30).

The screen's date-fold path (scratch/2026-11-25_closest_defender/screen/screen.py `build --date`), imported, not
copied, for its two helpers: each fold's line inputs from its own fit games (`date_fold_inputs`, the boosters told the
share the fold covers), the ridge refitted at the fold's held prior scales and checked against the stored ratings
(`held_check`), then the package's own `rating_line.prior_columns`, `ridge_parts` and `held_back_sums` at the season's
within layer.  Columns, per end: today's 58 inputs of `rd143_line`, then a copy of each of the 13 inputs the line reads
from a player's own box score shuffled among the fold's players (`OWN_BOX`).  No shot-look candidates.

An early column is an input of the line times the fade g(s), a number per fold, and every column is a straight line in
its own input (rating_line.prior_columns moves each column on its own so team totals are held), so the early columns'
sums are these columns' sums scaled by g: early_read.py builds them from these files.

The within layer is the screen's (outputs/direct/looks_held/within.csv, read only): the layer `rd143_line` was fitted
at, from `rebuilt_base`'s random folds.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/early/early_sums.py --tags looks_cut10_held,looks_cut25_held
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "screen"))
from screen import date_fold_inputs, held_check  # noqa: E402

from openrapm import rating_line, second_prior  # noqa: E402
from openrapm.commands.build import season_lineup_rows  # noqa: E402
from openrapm.commands.second_prior import RatingSeason, check_fit_designs, held_back_stints  # noqa: E402
from openrapm.commands.within_season import load_models, season_models  # noqa: E402
from openrapm.data.config import load_config, resolve  # noqa: E402
from openrapm.data.designs import DesignCache  # noqa: E402
from openrapm.data.panel import fit_designs  # noqa: E402
from openrapm.data.within_folds import fold_games, load_folds  # noqa: E402
from openrapm.prior_shrink import WITHIN_COLUMNS  # noqa: E402
from openrapm.rapm import design_blocks  # noqa: E402
from openrapm.settings import TEST  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
MODELS = "rebuilt_base"
LINE = "rd143_line"
INPUT_SET = "context_types_no_age_team_zones_defence_only_centred"
SEASONS = list(range(1997, 2027))
OWN_BOX = ["threes_made_per100", "threes_missed_per100", "twos_made_per100", "twos_missed_per100",
           "free_throws_made_per100", "free_throws_missed_per100", "off_rebounds_per100", "def_rebounds_per100",
           "assists_per100", "turnovers_per100", "steals_per100", "blocks_per100", "fouls_per100"]


# --second (the lead's follow-up of 2026-11-30): also the role and body inputs shuffled, and a second shuffle of every
# own-box input, each from its own random draw, so the first shuffle stays as it was; written to sums2_<tag>
ROLE = ["height_in", "weight_lb", "games_started_share", "team_possession_share"]


# --third (notes/DECISIONS.md, "The rest of Box Adj's line offered an early column", registered 2026-11-30): every input
# shuffled, each group of the line's inputs as one column (each input times the weight its season's own line gives it,
# outputs/direct/early/line_weights.json) and each group shuffled; written to sums3_<tag>
_TODAY = list(second_prior.INPUT_SETS[INPUT_SET])
GROUPS = {
    "own_box": OWN_BOX,
    "box_prior": ["box_prior"],
    "other_box": ["box_prior_other_end"],
    "role": ["team_possession_share", "games_started_share", "garbage_time_share"],
    "body": ["height_in", "weight_lb"],
    "on_court": ["teammates_offence_on", "teammates_defence_on", "opponents_offence_on", "opponents_defence_on"],
    "bench": ["teammates_offence_bench", "teammates_defence_bench", "opponents_offence_bench",
              "opponents_defence_bench"],
    "team_on": [n for n in _TODAY if n.startswith("team_") and n.endswith("_on") and n != "team_possession_share"],
    "team_off": [n for n in _TODAY if n.startswith("team_") and n.endswith("_off")],
    "d143": ["off_rebound_share", "close_game_share_over_share"],
}


# --fourth (the pass registered at the end of "The rest of Box Adj's line offered an early column"): the two role inputs
# split into five tiers by offensive possessions in the fit games, each tier shuffled among its own players, and the
# missed-games gap with its shuffled copy (early_extra.py); written to sums4_<tag>
SPLIT = ["team_possession_share", "garbage_time_share"]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from early_extra import TIER_NAMES, gap as missed_gap, tier_of  # noqa: E402


def names(second: bool = False, third: bool = False, fourth: bool = False) -> list:
    today = list(second_prior.INPUT_SETS[INPUT_SET])
    per_side = [*today, *[f"shuffled_{n}" for n in OWN_BOX]]
    if second:
        per_side += [*[f"shuffled_{n}" for n in ROLE], *[f"shuffled2_{n}" for n in OWN_BOX]]
    if third:
        per_side = [*today, *[f"shuffledall_{n}" for n in today], *[f"group_{g}" for g in GROUPS],
                    *[f"shuffledgroup_{g}" for g in GROUPS]]
    if fourth:
        per_side = [*today, *[f"shuffledall_{n}" for n in today],
                    *[f"{kind}_{n}@{t}" for n in SPLIT for kind in ("tier", "shuffledtier") for t in TIER_NAMES],
                    "gap", "shuffledgap"]
    return ["O:fitted", "D:fitted", *[f"O:{c}" for c in per_side], *[f"D:{c}" for c in per_side]]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tags", required=True, help="fold-set tags under outputs/within, comma separated")
    parser.add_argument("--seasons", default="")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--second", action="store_true", help="the role and body shuffles and a second shuffle too")
    parser.add_argument("--third", action="store_true", help="every input shuffled, the groups and their shuffles")
    parser.add_argument("--fourth", action="store_true", help="every input shuffled, the role tiers and the gap")
    args = parser.parse_args()
    prefix, names_file = ("sums2_", "names2.json") if args.second else ("sums_", "names.json")
    if args.fourth:
        prefix, names_file = "sums4_", "names4.json"
    if args.third:
        prefix, names_file = "sums3_", "names3.json"
        line_weights = json.loads((resolve(load_config(), "outputs") / "direct" / "early" / "line_weights.json")
                                  .read_text())
    cfg = load_config()
    outputs = resolve(cfg, "outputs")
    out = outputs / "direct" / "early"
    out.mkdir(parents=True, exist_ok=True)
    today = list(second_prior.INPUT_SETS[INPUT_SET])
    shipped = json.loads((outputs / "second_prior" / LINE / "run.json").read_text())
    assert shipped["inputs"] == today, "the line's run.json names other inputs"
    scale = shipped["type_scale"]
    (out / names_file).write_text(json.dumps(dict(names=names(args.second, args.third, args.fourth), today=today,
                                                  own_box=OWN_BOX, split=SPLIT, tiers=TIER_NAMES,
                                                  role=ROLE, groups=GROUPS), indent=0))
    within = pd.read_csv(outputs / "direct" / "looks_held" / "within.csv").set_index("season")
    seasons = SEASONS if not args.seasons else [int(s) for s in args.seasons.split(",")]
    saved_all = load_models(outputs, MODELS)
    designs = DesignCache(cfg, keep=1)
    started = time.time()
    for season in seasons:
        stints = whole = shared = None
        saved = season_models(saved_all, season)
        for tag in args.tags.split(","):
            sums_dir = out / f"{prefix}{tag}"
            sums_dir.mkdir(parents=True, exist_ok=True)
            path = sums_dir / f"season_{season}.npz"
            if path.exists() and not args.force:
                continue
            if stints is None:
                stints = season_lineup_rows(cfg, season)
                whole = {t: designs.season(season, t) for t in ("pts", TEST.targets.offence, TEST.targets.defence)}
                row = within.loc[season]
                shared = RatingSeason(cfg, whole, design_blocks(whole["pts"])[0],
                                      tuple(float(row[c]) for c in WITHIN_COLUMNS), TEST.ridge.penalty)
            directory = resolve(cfg, "within") / tag
            folds = [f for f in load_folds(directory, (season, season), splits=("date",)) if f.season == season]
            assert len(folds) == 1, (tag, season, len(folds))
            fold = folds[0]
            summary = json.loads((directory / f"fold_{fold.stem}.json").read_text())["summary"]
            rng = np.random.default_rng([season, 2611])
            inputs, gap, fit_stints, _ = date_fold_inputs(fold, directory, stints, saved, scale, INPUT_SET)
            assert gap < 1e-9, (tag, season, gap, "the boosters' priors differ from the fold's")
            extra = {}
            for side in ("O", "D"):
                frame = inputs[side][today].astype(float)
                mixed = np.column_stack([rng.permutation(frame[c].to_numpy()) for c in OWN_BOX])
                extra[side] = pd.concat([frame, pd.DataFrame(mixed, index=frame.index,
                                                             columns=[f"shuffled_{c}" for c in OWN_BOX])], axis=1)
            if args.fourth:
                rng_all, rng_tier = np.random.default_rng([season, 2614]), np.random.default_rng([season, 2616])
                for side in ("O", "D"):
                    frame = inputs[side][today].astype(float)
                    ids = frame.index.to_numpy(dtype=np.int64)
                    mixed = pd.DataFrame(np.column_stack([rng_all.permutation(frame[c].to_numpy()) for c in today]),
                                         index=frame.index, columns=[f"shuffledall_{c}" for c in today])
                    tier = tier_of(fit_stints, ids).to_numpy()
                    cols = {}
                    for n in SPLIT:
                        values = frame[n].to_numpy()
                        for kind in ("tier", "shuffledtier"):
                            for k, t in enumerate(TIER_NAMES):
                                inside = tier == k
                                column = np.zeros(len(values))
                                column[inside] = (values[inside] if kind == "tier"
                                                  else rng_tier.permutation(values[inside]))
                                cols[f"{kind}_{n}@{t}"] = column
                    g_values = missed_gap(fit_stints, side, ids).to_numpy()
                    cols["gap"], cols["shuffledgap"] = g_values, rng_tier.permutation(g_values)
                    extra[side] = pd.concat([frame, mixed, pd.DataFrame(cols, index=frame.index)], axis=1)
            if args.third:
                rng_all, rng_group = np.random.default_rng([season, 2614]), np.random.default_rng([season, 2615])
                weights = line_weights[str(season)]
                for side in ("O", "D"):
                    frame = inputs[side][today].astype(float)
                    mixed = pd.DataFrame(np.column_stack([rng_all.permutation(frame[c].to_numpy()) for c in today]),
                                         index=frame.index, columns=[f"shuffledall_{c}" for c in today])
                    group = pd.DataFrame({f"group_{g}": sum(weights[f"{side}:{n}"] * frame[n] for n in members)
                                          for g, members in GROUPS.items()}, index=frame.index)
                    shuffled = pd.DataFrame({f"shuffledgroup_{g}": rng_group.permutation(group[f"group_{g}"].to_numpy())
                                             for g in GROUPS}, index=frame.index)
                    extra[side] = pd.concat([frame, mixed, group, shuffled], axis=1)
            if args.second:
                rng_role, rng_two = np.random.default_rng([season, 2612]), np.random.default_rng([season, 2613])
                for side in ("O", "D"):
                    frame = inputs[side][today].astype(float)
                    role = np.column_stack([rng_role.permutation(frame[c].to_numpy()) for c in ROLE])
                    two = np.column_stack([rng_two.permutation(frame[c].to_numpy()) for c in OWN_BOX])
                    extra[side] = pd.concat([extra[side],
                                             pd.DataFrame(role, index=frame.index, columns=[f"shuffled_{c}" for c in ROLE]),
                                             pd.DataFrame(two, index=frame.index,
                                                          columns=[f"shuffled2_{c}" for c in OWN_BOX])], axis=1)
            fit_ids, _ = fold_games(directory, fold)
            fit = fit_designs(season, cfg, whole, fit_ids)
            # from three quarters on the fold's prior scales are its own fitted ones (blended all the way), so its
            # ridge is checked as the package checks a fold with fitted scales
            if float(summary["season_share"]) >= 0.75:
                ridge_gap, how = check_fit_designs(fold, fit, shared.penalty), "fitted scales"
            else:
                ridge_gap, how = held_check(fold, fit, shared.penalty), "held scales"
            assert ridge_gap < 1e-2, (tag, season, ridge_gap, how)
            design = fit[TEST.targets.offence]
            z, context_columns = design_blocks(design)
            ids = design.spec.players["player_id"].to_numpy(dtype=np.int64)
            team_poss = {side: second_prior.team_possessions(fit_stints, side) for side in ("O", "D")}
            priors = rating_line.prior_columns(extra, ids, team_poss)
            offence, defence, explained = rating_line.ridge_parts(
                z, context_columns, np.asarray(design.w, dtype=float), np.asarray(design.y, dtype=float),
                np.asarray(fit[TEST.targets.defence].y, dtype=float), priors, shared.penalty)
            sums = rating_line.held_back_sums(held_back_stints(shared, directory, fold), (offence, defence), priors,
                                              explained, shared.within)
            np.savez(path, Q=sums.Q, c=sums.c, yy=sums.yy, sw=sums.sw, season_share=float(summary["season_share"]),
                     rated_share=float(summary["rated_share"]))
            print(f"{tag} {season}: share {summary['season_share']:.4f}; priors within {gap:.1e}; ridge refit within "
                  f"{ridge_gap:.1e} at {how} ({time.time() - started:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
