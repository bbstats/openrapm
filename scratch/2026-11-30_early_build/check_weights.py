"""Read-only: the package's early weights (second_prior.season_early_weights on outputs/early_columns/<tag>/) against
the read's, recomputed here from the read's own files by the read's own formula (scratch/2026-11-25_closest_defender/
early/ext2_read.py `solve`: outputs/direct/early/sums4_<folds>/ and line_weights.json), for every season 1997-2026 as
the tests rate it, the season's neighbors left out.  Then 2027's weights as the product would fit them.

    python scratch/2026-11-30_early_build/check_weights.py [--tag rd143_so_far]
"""
import argparse
import json
import sys

import numpy as np

from openrapm import early_columns, rating_line, second_prior
from openrapm.data.config import load_config, resolve
from openrapm.data.second_prior_files import load_early_sums, load_grams, read_run, early_directory

sys.stdout.reconfigure(encoding="utf-8")
parser = argparse.ArgumentParser()
parser.add_argument("--tag", default="rd143_so_far")
args = parser.parse_args()
cfg = load_config()
out = resolve(cfg, "outputs")
INPUT_SET = "context_types_no_age_team_zones_defence_only_centred"
names = list(second_prior.INPUT_SETS[INPUT_SET])
SEASONS = list(range(1997, 2027))
grams = load_grams(cfg, "rd143_line")
early = load_early_sums(cfg, args.tag, names)
folds = read_run(early_directory(cfg, args.tag))["folds"]

# ---------------------------------------------------------------- the read's formula on the read's files
D = out / "direct" / "early"
meta = json.loads((D / "names4.json").read_text())
at = {name: i for i, name in enumerate(meta["names"])}
base = ["O:fitted", "D:fitted", *[f"O:{n}" for n in names], *[f"D:{n}" for n in names]]
chosen = ["O:twos_made_per100", "O:twos_missed_per100", "O:gap"]
line_weights = json.loads((D / "line_weights.json").read_text())
M = {}
for tag in folds:
    for season in SEASONS:
        with np.load(D / f"sums4_{tag}" / f"season_{season}.npz") as data:
            g = max(0.0, 1.0 - float(data["season_share"]) / 0.75)
            select = np.zeros((len(meta["names"]), len(base) + len(chosen)))
            select[[at[b] for b in base], np.arange(len(base))] = 1.0
            select[[at[c] for c in chosen], len(base) + np.arange(len(chosen))] = g
            M[(tag, season)] = rating_line.RatingSums(Q=select.T @ data["Q"] @ select, c=select.T @ data["c"],
                                                      yy=float(data["yy"]), sw=float(data["sw"]))


def read_solve(rated: int) -> np.ndarray:
    parts = [M[(tag, y)].scaled(second_prior.season_weight(y, rated, 8.0)) for tag in folds for y in SEASONS
             if abs(y - rated) > 1]
    train = sum(parts[1:], parts[0])
    rest, first = np.arange(len(base), len(base) + len(chosen)), np.arange(len(base))
    line = np.array([line_weights[str(rated)][b] for b in base])
    gram = train.Q[np.ix_(rest, rest)]
    right = train.c[rest] - train.Q[np.ix_(rest, first)] @ line
    scale = 1.0 / np.sqrt(np.maximum(np.diag(gram) / train.sw, 1e-14))
    scaled = gram * np.outer(scale, scale)
    return np.linalg.solve(scaled + 1e-4 * np.mean(np.diag(scaled)) * np.eye(len(rest)), right * scale) * scale


worst, gaps = 0.0, []
for season in SEASONS:
    mine = second_prior.season_early_weights(grams, early, season, set(SEASONS), 1, 1e-4, 0, INPUT_SET, 8.0)
    mine = np.array([mine["O"]["twos_made_per100"], mine["O"]["twos_missed_per100"], mine["O"][early_columns.GAP]])
    theirs = read_solve(season)
    worst = max(worst, float(np.max(np.abs(mine - theirs) / np.abs(theirs))))
    gaps.append(mine[2])
print(f"30 seasons as the tests rate them: the package's three early weights against the read's, largest relative "
      f"gap {worst:.1e}; the gap's weight {min(gaps):+.3f} to {max(gaps):+.3f} (the read: +7.63 to +10.14)")
for label, near in (("as the product fits them, every finished season", 0), ("with 2026 left out, as the read had it", 1)):
    w = second_prior.season_early_weights(grams, early, 2027, set(SEASONS), near, 1e-4, 0, INPUT_SET, 8.0)["O"]
    print(f"2027 {label}: made twos {w['twos_made_per100']:+.4f}, missed twos {w['twos_missed_per100']:+.4f}, "
          f"gap {w[early_columns.GAP]:+.4f}")
ref = json.loads((D / "weights_gap_2027.json").read_text())
print(f"the read's 2027 weights: {ref['early_weights']}")
pair = second_prior.season_early_weights(grams, early, 2027, set(SEASONS), 0, 1e-4, 0, INPUT_SET, 8.0, "twos")["O"]
print(f"2027, the two-point pair alone: {pair}")
