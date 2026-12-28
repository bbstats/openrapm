"""Experiment 155: `openrapm rate` at the test setting on poly152's saved box-score prior, not trained again
(notes/DECISIONS.md, "Experiment 155", "A shorter first step").  Every other part is the package's own rate_table: the
labels, Box Adj at the share asked for, the ridge.  Writes the step-3 table and the boosters `openrapm folds` reads, with
the share in their settings.

    .venv/Scripts/python scratch/2026-12-28_pairs_share/rate_saved.py SHARE NAME [SEASONS]
    .venv/Scripts/python scratch/2026-12-28_pairs_share/rate_saved.py 1.0 share155_check 2005,2015,2019,2026
"""
import sys
import time

import numpy as np
import pandas as pd

from openrapm import box_prior
from openrapm.commands import build, cli, within_season
from openrapm.data.config import load_config, resolve

FROM = "poly152"
FLAGS = ["rate", "--setting", "test", "--defensive-target", "points_with_expected_opponent_threes_late_as_scored",
         "--booster-params", "lgb1_tune2", "--features", "hustle_no_three_pct_self_creation_no_body", "--early-columns="]


def main() -> None:
    share, name = float(sys.argv[1]), sys.argv[2]
    argv = [*FLAGS, "--product-share", f"{share:g}", "--name", name, "--save-models", name]
    if len(sys.argv) > 3:
        argv += ["--seasons", sys.argv[3]]
    else:
        argv += ["--seasons", "1997-2026"]
    args = cli.build_parser().parse_args(argv)
    cfg = load_config()
    settings = cli.chosen_settings(args)
    seasons = build.check_seasons(args.seasons, cfg)
    outputs = resolve(cfg, "outputs")
    saved = within_season.load_models(outputs, FROM, seasons)
    # the saved build's prior settings must be this run's, but for the share
    then, now = saved["meta"]["settings"]["prior"], build.asdict(settings)["prior"]
    changed = {key: (then.get(key), now[key]) for key in now if then.get(key) != now[key]}
    assert set(changed) <= {"product_share"}, changed
    print("prior settings that differ from the saved build's:", changed, flush=True)

    def season_priors(labels, panel, season, unseen, settings, params, outside=None, part_seasons=None, rated=None,
                      share=1.0):
        out = {}
        for side in ("O", "D"):
            old = within_season.season_models(saved, season)[side]
            assert old["params"] == dict(params[side]) and list(old["unseen"]) == list(unseen)
            model = within_season.saved_booster(old)
            rows = box_prior.rated_rows(panel[(panel.side == side) & (panel.season == season)], old["feats"], share,
                                        box_prior.least_share(settings))
            values = dict(zip(rows.player_id.to_numpy(), box_prior.predict(model, rows)))
            gap = max(abs(values[player] - value) for player, value in old["prior"].items())
            assert set(values) == set(old["prior"]) and gap == 0.0, (season, side, gap)
            out[side] = box_prior.SidePrior(values=values, model=model, feature_names=list(old["feats"]))
        return out

    box_prior.season_priors = season_priors
    started = time.time()
    table, models = build.rate_table(cfg, settings, seasons, keep_models=True)
    path = outputs / f"season_ratings_{name}_step3.parquet"
    build.write_table(table, path, started)
    build.write_models(models, settings, name, name, argv, cfg)
    if share == 1.0:                  # one thread, as the package runs: six move the last digits
        base = pd.read_parquet(outputs / f"season_ratings_{FROM}_step3.parquet")
        base = base[base.season.isin(seasons)].reset_index(drop=True)
        assert list(base.columns) == list(table.columns) and len(base) == len(table)
        numbers = base.select_dtypes(np.number).columns
        gap = float(np.nanmax(np.abs(base[numbers].to_numpy(float) - table[numbers].to_numpy(float))))
        print(f"share 1.0 against {FROM}'s step 3, {len(base)} rows of {seasons}: largest gap {gap:.1e}, "
              f"identical {base.equals(table)}", flush=True)
        assert base.equals(table)


if __name__ == "__main__":
    main()
