"""Read-only: the season in progress rated as the morning job rates it, then again with Box Adj's early columns
(notes/DECISIONS.md, "Box Adj's weights by how much of the season has been played: the design and its rule", check 4).

The package's own functions, at the settings `openrapm build --seasons 2027` makes from its flags (the morning job's
command, without --replace-seasons and with nothing written under the published name): steps 1 to 3
(`build.rate_table`: the part-season panel, the boosters told the share played, the held prior scales and their blend,
Box Adj's line `rd143_line` with team totals held), the shrink (`build.shrink_seasons`) and the swap step, off
(`build.swap_seasons`).  WOSA is not recomputed: no rating depends on it.

The early columns enter as the design has them: an early column is the input as the line reads it times
g(s) = 1 - s / 0.75, with one weight w per column, so the line's weight on that input becomes its own plus g(s) x w.
`second_prior.season_coefficients` is wrapped to add that for the rated season; every other weight, the team totals
held by the line (`second_prior.hold_team_totals`, the same projection whatever the weights), the ridge and the shrink
are as shipped.  s is `data.seasons.share_played`, the share the build itself rates the season at; for a finished
season it is 1 and g is 0.

Writes outputs/direct/early/rated_<season>_{shipped,early}.parquet and the tables under outputs/direct/early/.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/early/rate_2027.py              # 2027, both ways
    .venv/Scripts/python scratch/2026-11-25_closest_defender/early/rate_2027.py --season 2026   # a finished season
"""
import argparse
import json
import os
import sys
from dataclasses import replace

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np
import pandas as pd

from openrapm import second_prior
from openrapm.commands import build as B
from openrapm.commands.cli import build_parser, chosen_settings, shrink_options, swap_options
from openrapm.data.config import load_config, resolve
from openrapm.data.seasons import share_played
from openrapm.settings import PRODUCT

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from early_extra import gap as missed_gap, tier_of  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 300)
FULL = 0.75
ORIGINAL = second_prior.season_coefficients
LOG = {}


def fade(share: float) -> float:
    return max(0.0, 1.0 - float(share) / FULL)


def wrapped(early: dict, rated: int, cfg: dict, names: list):
    def season_coefficients(grams, season, *args, **kwargs):
        out = ORIGINAL(grams, season, *args, **kwargs)
        if out is None or int(season) != rated:
            return out
        LOG["line"] = {side: out[side][-1].copy() for side in ("O", "D")}
        if not early:
            return out
        g = fade(share_played(season, cfg))
        out = {side: array.copy() for side, array in out.items()}
        for (side, name), weight in early.items():
            out[side][:, names.index(name)] += g * weight
        LOG["fade"] = g
        LOG["share"] = share_played(season, cfg)
        return out
    return season_coefficients


def rate(cfg, settings, season: int, early: dict) -> pd.DataFrame:
    names = list(second_prior.INPUT_SETS[settings.prior.second_prior_inputs])
    second_prior.season_coefficients = wrapped(early, season, cfg, names)
    try:
        step3, _ = B.rate_table(cfg, settings, [season])
        folds, where = B.step4_folds(cfg, settings.shrink)
        step4, multipliers = B.shrink_seasons(cfg, step3, settings, folds, where)
        final = B.swap_seasons(cfg, step4, settings, folds, where, multipliers)[0]
    finally:
        second_prior.season_coefficients = ORIGINAL
    return final


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--season", type=int, default=2027)
    parser.add_argument("--weights", default="weights_2027.json", help="the early weights, in outputs/direct/early")
    parser.add_argument("--arms", default="shipped,early")
    parser.add_argument("--label", default="early", help="the early arm's name in the file written")
    args = parser.parse_args()
    cfg = load_config()
    out = resolve(cfg, "outputs") / "direct" / "early"
    flags = build_parser().parse_args(["build", "--seasons", str(args.season)])
    settings = chosen_settings(flags)
    settings = replace(settings, shrink=shrink_options(settings.shrink, flags), swap=swap_options(settings.swap, flags))
    print(f"the settings `openrapm build --seasons {args.season}` makes equal the package's PRODUCT: "
          f"{settings == PRODUCT}", flush=True)
    found = json.loads((out / args.weights).read_text())
    if "additions" in found:
        # ext_read.py: each column's weight laid on the line's inputs (a group's by the line's own weights)
        early = {(side, name): w for side, part in found["additions"].items() for name, w in part.items()}
    else:
        early = {(side, name): w for (side, name), w in zip(found["inputs"], found["early_weights"])}
    original_inputs = second_prior.season_second_priors
    extras = found.get("extras", [])
    ACTIVE = {"on": False}

    def keep_inputs(*a, **k):
        values, inputs = original_inputs(*a, **k)
        LOG["inputs"] = inputs
        if extras and ACTIVE["on"]:
            # ext2_read.py's tier and gap columns: per player, so added to Box Adj's value and moved so each team's
            # total is held, the projection the line itself uses (hold_team_totals with an anchor of 0); the tiers
            # read the role inputs before the season's centering, as the tests' inputs are
            stints, types = a[0], a[6]
            g = fade(share_played(args.season, cfg))
            kept = []
            for side in ("O", "D"):
                ids = inputs[side].index.to_numpy(dtype=np.int64)
                tiers = tier_of(stints, ids).to_numpy()
                total = np.zeros(len(ids))
                for e in (e for e in extras if e["side"] == side):
                    if e["kind"] == "tier":
                        x = types.reindex(ids)[e["input"]].fillna(0.0).to_numpy() * (tiers == e["tier"])
                        name = f"{side} {e['input']} tier {e['tier'] + 1}"
                    else:
                        x = missed_gap(stints, side, ids).to_numpy()
                        name = f"{side} missed-games gap"
                    piece = g * e["weight"] * x
                    total += piece
                    kept.append(pd.DataFrame({"player_id": ids, "column": name, "piece": piece}))
                moved = second_prior.hold_team_totals(pd.Series(total, index=ids), pd.Series(0.0, index=ids),
                                                      second_prior.team_possessions(stints, side))
                values[side] = {pid: v + float(moved.get(pid, 0.0)) for pid, v in values[side].items()}
            LOG["extras"] = pd.concat(kept, ignore_index=True)
        return values, inputs
    second_prior.season_second_priors = keep_inputs
    print(f"early columns: {early}; share played {share_played(args.season, cfg):.4f}, fade "
          f"{fade(share_played(args.season, cfg)):.4f}", flush=True)
    tables = {}
    for arm, chosen in (("shipped", {}), (args.label, early)):
        path = out / f"rated_{args.season}_{arm}.parquet"
        if arm == "shipped" and "shipped" not in args.arms.split(","):
            tables[arm] = pd.read_parquet(path)
            continue
        LOG.clear()
        ACTIVE["on"] = arm != "shipped"
        tables[arm] = rate(cfg, settings, args.season, chosen)
        tables[arm].to_parquet(path, index=False)
        if "extras" in LOG:
            LOG["extras"].to_parquet(out / f"extras_{args.season}_{arm}.parquet", index=False)
        pd.concat([frame.assign(side=side) for side, frame in LOG["inputs"].items()]).reset_index().to_parquet(
            out / f"inputs_{args.season}.parquet", index=False)
        line = LOG["line"]
        print(f"{arm}: the line the build fitted for {args.season}, offense box_prior {line['O'][0]:+.4f}, "
              f"twos_made_per100 {line['O'][12]:+.4f}; defense box_prior {line['D'][0]:+.4f}", flush=True)
    a, b = tables["shipped"], tables[args.label]
    tables = {"shipped": a, "early": b}
    keys = ["player_id", "rating_off", "rating_def", "rating_total", "prior_off", "prior_def", "u_off", "u_def"]
    a, b = (tables[arm][keys].set_index("player_id") for arm in ("shipped", "early"))
    moved = (b - a.reindex(b.index))
    print(f"largest movement, offense {moved.rating_off.abs().max():.3e}, defense {moved.rating_def.abs().max():.3e}, "
          f"bytes equal {a.equals(b.reindex(a.index))}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
