"""A planted under-rating, to check the sign, the unit and the dilution of the matchup read (09_matchup_lean.py).

One season.  Every defender is given a hidden extra defense of DELTA points per 100 for each standard deviation of his
whole-season trait (the possession-weighted mean of his fold values, in standard deviations of the season's players):
the held-back points are lowered by DELTA times the defending five's summed standing.  The lean is then measured with
each fold's own trait, exactly as 09 does, and the planted part is what the lean gained.

  everywhere        planted on every held-back stint: the plain lean should gain DELTA, less whatever the fold's trait
                    loses against the whole season's
  in one setting    planted on the setting's stints only (playoffs; late and close; the attacking five holds its top
                    creator): the setting's difference should gain DELTA and the lean outside it nothing

    .venv/Scripts/python scratch/2026-12-08_wing_defense/17_planted.py [--season=2026]
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lean  # noqa: E402
import wd  # noqa: E402

from openrapm.commands.console import one_thread, use_utf8  # noqa: E402

spec = importlib.util.spec_from_file_location("matchup_lean", HERE / "09_matchup_lean.py")
m09 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m09)

DELTA = 0.5
PLANTED = (m09.SHARE, m09.SHARE + "_raw", "attackers_guarded_self_creation_per100",
           "attackers_guarded_self_creation_per100_raw")


def main(argv=None) -> int:
    use_utf8()
    wd.low_priority()
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--season", type=int, default=2026)
    args = parser.parse_args(argv)
    pd.set_option("display.width", 220)
    with one_thread():
        careers = lean.Careers(lean.career_tables([args.season], (), True), m09.TRAITS)
        data = lean.load_season(args.season, (), with_matchups=True)
        players = np.unique(np.concatenate([f.ids for f in data.folds]))
        own = careers.donated(np.arange(len(careers.players)), players, args.season)     # each player his own donor
        fixed = [m09.fixed_of(fold) for fold in data.folds]
        columns = m09.columns_from(lambda k, fold: fold.players[list(m09.TRAITS)].to_numpy(float), fixed, False)
        models = m09.models(False)
        y0 = data.y["shipped"].copy()

        def leans() -> pd.DataFrame:
            return pd.DataFrame(m09.signed(data.fit(columns, models))).set_index(
                ["run", "model", "trait", "what", "end"]).value

        base = leans()
        rows = []
        for trait in PLANTED:
            standing = [np.nan_to_num(own[trait].reindex(f.ids).to_numpy(float)) for f in data.folds]
            five = [lean.lineup_sum(z[:, None], f.where["d"])[:, 0] for z, f in zip(standing, data.folds)]
            agree = np.mean([np.corrcoef(lean.standardize(f.players[[trait]].to_numpy(float), f.poss)[:, 0][f.poss >= 60],
                                         z[f.poss >= 60])[0, 1] for z, f in zip(standing, data.folds)])
            for where in ("everywhere", *m09.SETTINGS):
                flags = [np.ones(len(f.w)) if where == "everywhere" else keep["settings"][where]
                         for f, keep in zip(data.folds, fixed)]
                planted = np.concatenate([f.project((DELTA * s * flag)[:, None])[:, 0]
                                          for f, s, flag in zip(data.folds, five, flags)])
                data.y["shipped"] = y0 - planted                 # the offence scores less than the ratings say
                gained = (leans() - base) / DELTA
                data.y["shipped"] = y0
                for run in lean.RUNS:
                    row = dict(trait=trait, planted=where, run=run, fold_trait_against_season=agree,
                               plain_lean=gained[(run, "everyone", trait, trait, "defense")],
                               offense_end=gained[(run, "everyone", trait, trait, "offense")])
                    if trait in m09.SETTING_TRAITS:
                        for setting in m09.SETTINGS:
                            row[f"{setting}_outside"] = gained[(run, setting, trait, trait, "defense")]
                            row[f"{setting}_difference"] = gained[(run, setting, trait, f"{trait}.x.{setting}",
                                                                   "defense")]
                    rows.append(row)
    table = pd.DataFrame(rows)
    print(f"{args.season}: the share of a planted {DELTA} points per 100 that each reading recovers "
          "(1.000 = all of it, with the right sign)")
    print(table.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
