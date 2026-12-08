"""Review probe 5 (C4): the plain ridge plus-minus and the height-group level on RAW points, beside the shipped
defense target (opponents' threes priced at their expected value) the study used.  2018-2026 by default.
One process, one thread.  Writes outputs/wing_defense/review/p05_plain_raw.parquet and p05_levels.csv."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import wd  # noqa: E402

from openrapm import prior_rapm  # noqa: E402
from openrapm.commands.console import one_thread, use_utf8  # noqa: E402
from openrapm.data.designs import DesignCache  # noqa: E402
from openrapm.settings import PRODUCT  # noqa: E402

REVIEW = wd.OUT / "review"
HEIGHT_GROUPS = ["shortest third", "middle third", "tallest third"]


def thirds(values: pd.Series, weights: pd.Series, names: list) -> pd.Series:
    order = values.sort_values(kind="stable").index
    share = weights.loc[order].cumsum() / weights.sum()
    return pd.Series(np.where(share <= 1 / 3, names[0], np.where(share <= 2 / 3, names[1], names[2])), index=order)


def main(argv=None) -> int:
    use_utf8()
    wd.low_priority()
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--first", type=int, default=2018)
    parser.add_argument("--last", type=int, default=2026)
    parser.add_argument("--levels", type=int, default=1)
    args = parser.parse_args(argv)
    cache = DesignCache(wd.config(), keep=1)
    panel = wd.panel()
    defence = panel[panel.side == "D"]
    shipped = PRODUCT.targets.defence
    started, plain, levels = time.time(), [], []
    with one_thread():
        for season in range(args.first, args.last + 1):
            for target in ("pts", shipped):
                design = cache.season(season, target)
                if target == "pts":
                    for penalty in (3000.0, 13037.0):
                        fit = prior_rapm.fit(design, {}, {}, penalty, scale=(0.0, 0.0))
                        r = fit.ratings
                        table = pd.DataFrame({"player_id": r.player_id.to_numpy(), "season": season, "penalty": penalty,
                                              "raw_def": -r.defense.to_numpy(), "poss_off": r.possessions.to_numpy()})
                        table["raw_def"] -= np.average(table.raw_def, weights=table.poss_off)
                        plain.append(table)
                if args.levels:
                    rows = defence[defence.season == season].set_index("player_id")
                    rows = rows[rows.possessions > 0]
                    by_height = thirds(rows.height_in + 1e-6 * rows.weight_lb, rows.possessions, HEIGHT_GROUPS)
                    for low in (HEIGHT_GROUPS[0], HEIGHT_GROUPS[2]):
                        flag = {player: 1.0 for player, group in by_height.items() if group == low}
                        fit = prior_rapm.fit(design, {}, flag, PRODUCT.ridge.penalty)
                        levels.append(dict(season=season, target="raw points" if target == "pts" else "shipped", group=low,
                                           points_allowed_per_player=float(fit.prior_scale[1])))
                print(f"  {season} {target} ({time.time() - started:.0f}s)", flush=True)
            try:
                import psutil
                print(f"     memory {psutil.Process().memory_info().rss / 1e6:.0f} MB", flush=True)
            except ImportError:
                pass
    REVIEW.mkdir(parents=True, exist_ok=True)
    pd.concat(plain, ignore_index=True).to_parquet(REVIEW / f"p05_plain_raw_{args.first}_{args.last}.parquet", index=False)
    if levels:
        pd.DataFrame(levels).to_csv(REVIEW / f"p05_levels_{args.first}_{args.last}.csv", index=False)
        print(pd.DataFrame(levels).round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
