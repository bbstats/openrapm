"""Starting point of "how hard each pair is held back" (notes/HANDOFF.md, "NEXT").  Reads outputs/second_prior/poly152_line
alone and writes nothing.  `solve` is rating_line._solve_heavy with one strength per pair where the package has one for all.

    .venv/Scripts/python scratch/2026-12-26_quiet_pairs/start.py     # checks solve() against the package, 3 seasons
"""
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from openrapm import rating_line, second_prior as sp
from openrapm.data import second_prior_files as files
from openrapm.settings import PRODUCT

SET, PENALTY, HALF_LIFE = PRODUCT.prior.second_prior_inputs, PRODUCT.prior.second_prior_penalty, 8.0
SEASONS = list(range(1997, 2027))
FOLDER = Path("outputs/second_prior/poly152_line")
INPUTS = sp.INPUT_SETS[sp.PRODUCT_BASE]                 # the 60 inputs
FIRST, SECOND = np.array(sp.PRODUCT_PAIRS).T            # each pair's two inputs, positions in INPUTS
P = len(sp.PRODUCT_NAMES)                               # 1,830 an end; offense's pairs first, then defense's
HEAVY = sp.heavy_columns(SET)
# a player's surroundings: his teammates' and opponents' priors and his team's shooting; the other 24 are his own
SURROUNDINGS = np.array([n.startswith(("teammates_", "opponents_")) or (n.startswith("team_") and n.endswith(("_on", "_off")))
                         for n in INPUTS])


def read() -> dict:
    return {s: files.read_rating_sums(files.rating_sums_path(FOLDER, s)) for s in SEASONS}


def training(sums: dict, rated: int) -> rating_line.RatingSums:
    """The sums the rated season's weights are solved on: every season more than one from it, faded."""
    return rating_line._total(sp._line_parts(sums, rated, [s for s in SEASONS if abs(s - rated) > 1], HALF_LIFE))


def solve(total: rating_line.RatingSums, left_out, strength: np.ndarray) -> np.ndarray:
    """One weight per column.  `strength`: 2 x P numbers, offense's pairs then defense's, 3.2 each as shipped.  The ridge on
    a pair is its strength x the pairs in the solve / 1,000, the count taken before any is held back harder, so holding one
    pair harder never makes the others lighter."""
    at = np.setdiff1d(np.arange(total.Q.shape[0]), np.asarray(left_out, dtype=int))
    square = np.diag(total.Q)[at] / total.sw
    at, square = at[square > rating_line.NO_SPREAD], square[square > rating_line.NO_SPREAD]
    scale = 1.0 / np.sqrt(square)
    each = np.full(total.Q.shape[0], np.nan)
    each[HEAVY.columns] = strength
    mine = each[at]
    ridge = np.where(np.isnan(mine), PENALTY, mine * np.isfinite(mine).sum() / 1000.0)
    gram = total.Q[np.ix_(at, at)] * np.outer(scale, scale) / total.sw
    gram[np.diag_indices_from(gram)] += ridge
    weights = np.zeros(total.Q.shape[0])
    weights[at] = cho_solve(cho_factor(gram, check_finite=False), total.c[at] * scale / total.sw) * scale
    return weights


if __name__ == "__main__":
    own = int((~SURROUNDINGS).sum())
    kinds = np.bincount(SURROUNDINGS[FIRST].astype(int) + SURROUNDINGS[SECOND].astype(int))
    print(f"{own} own inputs, {len(INPUTS) - own} surroundings; pairs own x own {kinds[0]}, mixed {kinds[1]}, surroundings {kinds[2]}")
    sums = read()
    for rated in (2005, 2015, 2026):
        total, out = training(sums, rated), sp.missing_columns(sums, rated, SET)
        package = rating_line.every_weight([total], PENALTY, out, HEAVY)
        mine = solve(total, out, np.full(2 * P, 3.2))
        line = rating_line.every_weight([total], PENALTY, np.union1d(out, HEAVY.columns).astype(int))
        print(f"{rated}: line {sums[rated].error(line):.3f}, pairs {sums[rated].error(mine) - sums[rated].error(line):+.3f}, "
              f"largest gap to the package {np.abs(mine - package).max():.1e}")
