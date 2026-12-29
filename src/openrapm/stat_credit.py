"""What each stat adds to a player's rating: his box-score prior and Box Adj, split over the stats they read.

A rating is two parts: what his stats say, the second prior after the prior scale and the shrink, and what his team's
games add on top, the games' part.  This module splits the first part into one number per stat, in the rating's own
points per 100, so the stats and the games' part add up to the rating (the owner, 2026-12-28: "the SUM of all
contributions of ANY stats from box prior + box adj are counted").  It reads a build that is already made and changes
no rating.

Words used below
    credit          what one stat adds to one number of a player's, against the average player of his season
    booster         one LightGBM model of the box-score prior.  Its leaves hold straight lines, not single numbers
                    (`linear_tree`), so LightGBM's own SHAP refuses it: "not implemented for linear trees"
    the league      every player rated that season on that end, each counted by his possessions on it
    box-score prior step 2's answer for a player, the mean over the bags of the boosters that never saw him
    line            Box Adj: one weight on each of its 60 inputs and one on each product of two of them
                    (second_prior.PRODUCT_NAMES)
    boosters apart  the part of the difference between two players' box-score priors that no stat explains: a different
                    booster answered for each, the one that never saw him (`APART`)

The rule for sharing credit is Shapley's.  Take a function v of several stats and two players, x and z.  Start at z and
hand him x's stats one at a time; a stat's credit is what v moves by when it is handed over, averaged over every order
the stats can be handed over in:

    credit_j(x, z) = sum over sets S of the other stats   |S|! (d - 1 - |S|)! / d!  x  (v(S and j) - v(S))

    d       how many stats v reads
    v(S)    v with x's value on the stats of S and z's on the rest

The credits add up to v(x) - v(z), whatever v is.  A player's credit is then the mean of credit_j(x, z) over the league.

Example: v = assists x steals, x has 6 and 3, z has 4 and 1.  Assists first: (6 - 4) x 1 = 2, then steals 6 x (3 - 1) =
12; steals first: 4 x 2 = 8, then assists 2 x 3 = 6.  Assists get (2 + 6) / 2 = 4 and steals (12 + 8) / 2 = 10,
together 14 = 18 - 4.

1. The box-score prior (`booster_credits`).  A booster is a sum of leaves, and a leaf is reached when each input it
   tests is inside its range, so on the set S a leaf reads

       v(S) = [x inside on S] [z inside off S] (constant + sum over S of slope x_j + sum off S of slope z_j)

   which is a sum of three products of a number of x's and a number of z's.  A leaf tests at most six inputs, so every S
   is written out and all pairs of players are done at once as matrix products (`_leaf_terms`).  A leaf whose line reads
   a missing value answers with its own single number, as LightGBM does.

2. The line (`line_credits`).  A weight b on an input gives b (x - league mean).  A product's weight g on u_a u_b, u an
   input at mean 0 and standard deviation 1 held inside +-3, gives input a the credit g (u_a - z_a) (u_b + z_b) / 2, the
   formula above for d = 2; with G the matrix of the products' weights, half on each side of the diagonal,

       credit_a(x, z) = (u_a - z_a) x [G (u + z)]_a

   Two of the line's inputs are box-score priors, this end's and the other end's.  Their credit is handed on to the
   stats of those priors in proportion: a stat that made 30% of the difference between x and z gets 30% of what the
   difference is worth in the line.

3. The team totals (`second_prior_credits`).  Everything but b x this end's box-score prior is held to 0 on each team
   (second_prior.hold_team_totals), which is a weighted average taken off, so each stat's column is held on its own.

4. The prior scale and the shrink (`rating_credits`): each stat's column times the season's scale, then split into its
   team mean and the player's deviation from it, each times its multiplier (prior_shrink).

Steps 3 and 4 are linear, so the stats still add up after them, but for one constant per season and end, the
re-centering that puts the average rating at 0.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import factorial

import numpy as np
import pandas as pd

from . import box_prior, second_prior
from .early_columns import GAP
from .prior_shrink import team_split

__all__ = ["APART", "BoxCredits", "LeafGroup", "leaf_groups", "leaf_credits", "booster_credits", "line_credits",
           "second_prior_credits", "rating_credits"]

APART = "boosters_apart"
OTHER_END = {"O": "D", "D": "O"}
MOST_INPUTS = 12        # a leaf's sets are written out, 2 ** inputs of them


# ------------------------------------------------------------------------------- a booster's leaves
@dataclass
class LeafGroup:
    """The leaves of one booster that read the same number d of inputs, L of them.

    inputs            (L, d): the position of each input the leaf tests or its line reads
    low, high         (L, d): the leaf is reached when low < value <= high on every one of them
    missing_inside    (L, d): whether a missing value passes the leaf's tests on that input
    slope             (L, d): the leaf's line, 0 on an input it only tests
    constant          (L,): the line's constant
    when_missing      (L,): the leaf's answer when an input of its line is missing
    """
    inputs: np.ndarray
    low: np.ndarray
    high: np.ndarray
    missing_inside: np.ndarray
    slope: np.ndarray
    constant: np.ndarray
    when_missing: np.ndarray


def _missing_goes_left(node: dict) -> bool:
    """Which way a missing value goes at one split: LightGBM's default side where the split knows missing values, else
    where 0 goes, which is how it reads a missing value there."""
    if node["decision_type"] != "<=" or node["missing_type"] not in ("NaN", "None"):
        raise ValueError(f"a split on {node['decision_type']!r} with missing values as {node['missing_type']!r}: only "
                         "plain thresholds are read")
    return bool(node["default_left"]) if node["missing_type"] == "NaN" else 0.0 <= node["threshold"]


def _tree_leaves(node: dict, tests: dict):
    """(tests, leaf) of every leaf under `node`, `tests` {input: (low, high, whether a missing value passes)}."""
    if "split_feature" not in node:
        yield tests, node
        return
    at, threshold, left = node["split_feature"], node["threshold"], _missing_goes_left(node)
    low, high, passes = tests.get(at, (-np.inf, np.inf, True))
    yield from _tree_leaves(node["left_child"], {**tests, at: (low, min(high, threshold), passes and left)})
    yield from _tree_leaves(node["right_child"], {**tests, at: (max(low, threshold), high, passes and not left)})


def leaf_groups(model) -> list:
    """`model`'s leaves (a fitted lightgbm.LGBMRegressor) as `LeafGroup`s, one per number of inputs a leaf reads.  A
    tree that never splits answers everyone alike and is left out."""
    if isinstance(model, box_prior.ClippedBooster):
        raise ValueError("a booster that clips its inputs (box_prior.INPUT_CLIP) is not split into stats")
    by_size: dict = {}
    for tree in model.booster_.dump_model()["tree_info"]:
        for tests, leaf in _tree_leaves(tree["tree_structure"], {}):
            slopes = dict(zip(leaf.get("leaf_features", []), leaf.get("leaf_coeff", [])))
            inputs = sorted({*tests, *slopes})
            if inputs:
                by_size.setdefault(len(inputs), []).append((inputs, tests, slopes, leaf))
    return [_group(leaves) for _, leaves in sorted(by_size.items())]


def _group(leaves: list) -> LeafGroup:
    ranges = np.array([[tests.get(at, (-np.inf, np.inf, True)) for at in inputs] for inputs, tests, _, _ in leaves],
                      dtype=float)
    return LeafGroup(inputs=np.array([inputs for inputs, _, _, _ in leaves], dtype=int), low=ranges[:, :, 0],
                     high=ranges[:, :, 1], missing_inside=ranges[:, :, 2].astype(bool),
                     slope=np.array([[slopes.get(at, 0.0) for at in inputs] for inputs, _, slopes, _ in leaves],
                                    dtype=float),
                     constant=np.array([leaf.get("leaf_const", leaf["leaf_value"]) for *_, leaf in leaves],
                                       dtype=float),
                     when_missing=np.array([leaf["leaf_value"] for *_, leaf in leaves], dtype=float))


# ------------------------------------------------------------------------------- one booster, every pair of players
def _sets(size: int) -> tuple[np.ndarray, np.ndarray]:
    """(the 2 ** size sets of `size` inputs, a row each, True on its members; the weight of v(S) in each input's
    credit): (s - 1)! (d - s)! / d! for an input in S, -s! (d - s - 1)! / d! for one outside, s the size of S."""
    if size > MOST_INPUTS:
        raise ValueError(f"a leaf reads {size} inputs; {MOST_INPUTS} is the most whose sets are written out")
    members = (np.arange(2 ** size)[:, None] >> np.arange(size)) % 2 == 1
    weights = np.zeros((2 ** size, size))
    for row, inside in enumerate(members):
        s = int(inside.sum())
        for at in range(size):
            weights[row, at] = (factorial(s - 1) * factorial(size - s) if inside[at]
                                else -factorial(s) * factorial(size - s - 1)) / factorial(size)
    return members, weights


def _on_sets(values: np.ndarray, group: LeafGroup, members: np.ndarray) -> tuple:
    """For each row of `values`, leaf and set: whether the row's values on the set pass the leaf's tests, the leaf's
    line over them, and whether none its line reads is missing; three arrays (rows, leaves, sets)."""
    read = values[:, group.inputs]
    missing = np.isnan(read)
    inside = np.where(missing, group.missing_inside, (read > group.low) & (read <= group.high))
    passes = np.all(inside[:, :, None, :] | ~members, axis=3)
    line = np.einsum("rld,sd->rls", np.where(missing, 0.0, read) * group.slope, members.astype(float), optimize=True)
    known = np.all(~(missing & (group.slope != 0.0))[:, :, None, :] | ~members, axis=3)
    return passes.astype(float), line, known.astype(float)


def _leaf_terms(his: np.ndarray, league: np.ndarray, group: LeafGroup, members: np.ndarray) -> list:
    """v(S) of every leaf and set as a sum of products: [(his part, the league's part), ...], each (rows, leaves, sets).

    With I whether a side's values pass and K whether they are all there, his marked x and the other player's z,

        v = I_x I_z (m + K_x K_z (c - m + line_x + line_z))        c the leaf's constant, m its answer when missing
    """
    passes_x, line_x, known_x = _on_sets(his, group, members)
    passes_z, line_z, known_z = _on_sets(league, group, ~members)
    constant, when_missing = group.constant[:, None], group.when_missing[:, None]
    if known_x.all() and known_z.all():
        return [(passes_x * line_x, passes_z), (passes_x, passes_z * (constant + line_z))]
    return [(passes_x * known_x * line_x, passes_z * known_z),
            (passes_x * known_x, passes_z * known_z * (constant - when_missing + line_z)),
            (passes_x, passes_z * when_missing)]


def leaf_credits(groups: list, his: np.ndarray, league: np.ndarray) -> np.ndarray:
    """(rows of `his`, rows of `league`, inputs): each input's credit for one booster's answer to a row of `his` over
    its answer to a row of `league`, from the booster's `leaf_groups`.  Summed over the inputs it is the difference
    between the two answers."""
    out = np.zeros((len(his), len(league), his.shape[1]))
    for group in groups:
        members, weights = _sets(group.inputs.shape[1])
        terms = _leaf_terms(his, league, group, members)
        for at in np.unique(group.inputs):
            leaf, place = np.nonzero(group.inputs == at)
            weight = weights[:, place].T
            for mine, theirs in terms:
                left = (mine[:, leaf] * weight).reshape(len(his), -1)
                out[:, :, at] += left @ theirs[:, leaf].reshape(len(league), -1).T
    return out


# ------------------------------------------------------------------------------- the box-score prior
@dataclass
class BoxCredits:
    """One end's box-score prior split over its inputs, for every pair of its rated players.

    player_ids   (n,) the players
    names        the F inputs
    pairs        (n, n, F): input f's credit for player i's answers over player j's, both from the boosters that never
                 saw player i, averaged over the bags
    """
    player_ids: np.ndarray
    names: list
    pairs: np.ndarray

    def of(self, ids) -> np.ndarray:
        """`pairs` with a row and a column per id of `ids`, 0 for a player the boosters were not asked about."""
        at = pd.Index(self.player_ids).get_indexer(ids)
        known = at >= 0
        out = np.zeros((len(at), len(at), len(self.names)))
        out[np.ix_(known, known)] = self.pairs[np.ix_(at[known], at[known])]
        return out


def booster_credits(prior, answers: second_prior.BoosterAnswers, rows: pd.DataFrame) -> BoxCredits:
    """`BoxCredits` of a bagged box-score prior (box_prior.BaggedPrior) over `rows`, the rows `answers`
    (second_prior.booster_answers) was read from."""
    if answers.choice is None:
        raise ValueError("an out-of-bag prior is not split into stats")
    members = prior.members if isinstance(prior, box_prior.BaggedPrior) else [prior]
    values = rows[prior.inputs].to_numpy(float)
    pairs = np.zeros((len(values), len(values), values.shape[1]))
    column = 0
    for bag, member in enumerate(members):
        for model in [member.full, *member.fold_models]:
            mine = np.flatnonzero(answers.choice[:, bag] == column)
            column += 1
            if len(mine):
                pairs[mine] += leaf_credits(leaf_groups(model), values[mine], values) / len(members)
    return BoxCredits(player_ids=answers.player_ids, names=list(prior.inputs), pairs=pairs)


# ------------------------------------------------------------------------------- the line
@dataclass
class _Line:
    """One end's line on its inputs: `weights` (K,) on the inputs, `product_weights` (K, K) with half of each product's
    weight on each side of the diagonal, `gap_weight` on the missed-games gap, 0 without it."""
    weights: np.ndarray
    product_weights: np.ndarray
    gap_weight: float


def _read_line(coefficients: np.ndarray, with_gap: bool) -> _Line:
    """`coefficients` (second_prior.season_coefficients' array for one end) as a `_Line`.  Every row must be the same
    line, as a line fitted on the rating is; one fitted on swaps gives each player fold its own."""
    rows = np.asarray(coefficients, dtype=float)
    if np.ptp(rows, axis=0).max() > 0.0:
        raise ValueError("the line differs between player folds; the credits read one line for everyone")
    k, n_products = len(second_prior.INPUT_SETS[second_prior.PRODUCT_BASE]), len(second_prior.PRODUCT_PAIRS)
    if rows.shape[1] != k + n_products + int(with_gap):
        raise ValueError(f"the line has {rows.shape[1]} weights for {k + n_products + int(with_gap)} inputs")
    products = np.zeros((k, k))
    first, second = np.array(second_prior.PRODUCT_PAIRS).T
    products[first, second] = rows[0, k:k + n_products]
    return _Line(rows[0, :k], (products + products.T) / 2.0, float(rows[0, -1]) if with_gap else 0.0)


def _unit(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(the inputs as second_prior.with_products multiplies them, the standard deviations they were divided by)."""
    spread = values.std(axis=0)
    spread = np.where(spread > 1e-9, spread, 1.0)
    return np.clip((values - values.mean(axis=0)) / spread, -second_prior.PRODUCT_CAP, second_prior.PRODUCT_CAP), spread


def _own_credits(values: np.ndarray, unit: np.ndarray, line: _Line, share: np.ndarray) -> np.ndarray:
    """(players, inputs): each input's credit in the line against the league, `share` each player's share of its
    possessions: b x + the league mean of (u - z) [G (u + z)], the inputs already centered."""
    crossed = unit @ line.product_weights
    mean, mean_crossed = share @ unit, share @ crossed
    return (values * line.weights + unit * crossed + unit * mean_crossed - mean * crossed
            - share @ (unit * crossed))


def _handed_on(at: int, values: np.ndarray, unit: np.ndarray, spread: np.ndarray, line: _Line, share: np.ndarray,
               box: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The credit of the line's input `at`, a box-score prior, handed on to that prior's stats: (players, stats + 1)
    from its weight and the same from its products, the last column `APART`.

    `box` is `BoxCredits.of` for the line's players.  The difference in the input between players i and j is the sum of
    the stats' credits and what they leave; each gets the same rate, b and r [G (u + z)] per unit of the input, r the
    difference in u over the difference in the input: 1 / its standard deviation unless one of them is held at +-3."""
    gap = values[:, at][:, None] - values[:, at]
    parts = np.concatenate([box, (gap - box.sum(axis=2))[:, :, None]], axis=2)
    apart = np.abs(gap) > 1e-12
    unit_gap = unit[:, at][:, None] - unit[:, at]
    rate = np.where(apart, unit_gap / np.where(apart, gap, 1.0), 1.0 / spread[at])
    crossed = unit @ line.product_weights[:, at]
    rate = rate * (crossed[:, None] + crossed) * share
    return (line.weights[at] * np.einsum("ijf,j->if", parts, share, optimize=True),
            np.einsum("ijf,ij->if", parts, rate, optimize=True))


def _added(columns: dict, names, values: np.ndarray) -> None:
    for name, column in zip(names, values.T):
        columns[name] = columns.get(name, 0.0) + column


def line_credits(inputs: pd.DataFrame, coefficients: np.ndarray, possessions: pd.Series, side: str,
                 box: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(player_id x stat, the credits of b x this end's box-score prior; player_id x stat, the credits of everything
    else in the line), raw sign and the line's units, the same columns in both.

    `inputs` and `coefficients` are one end's from second_prior.season_second_priors, `possessions` player_id -> his
    possessions on this end, `box` {"O", "D"}: `BoxCredits`."""
    names = second_prior.INPUT_SETS[second_prior.PRODUCT_BASE]
    line = _read_line(coefficients, GAP in inputs.columns)
    values = inputs[names].to_numpy(float)
    unit, spread = _unit(values)
    share = possessions.reindex(inputs.index).fillna(0.0).to_numpy(float)
    share = share / share.sum()
    own = _own_credits(values, unit, line, share)
    priors = {second_prior.BOX: side, second_prior.OTHER_BOX: OTHER_END[side]}
    anchor, rest = {}, {}
    kept = [at for at, name in enumerate(names) if name not in priors]
    _added(rest, [names[at] for at in kept], own[:, kept])
    if GAP in inputs.columns:
        _added(rest, [GAP], line.gap_weight * inputs[[GAP]].to_numpy(float))
    for name, end in priors.items():
        weighed, crossed = _handed_on(names.index(name), values, unit, spread, line, share, box[end].of(inputs.index))
        stats = [*box[end].names, APART]
        _added(anchor if name == second_prior.BOX else rest, stats, weighed)
        _added(rest, stats, crossed)
    columns = sorted({*anchor, *rest})
    return tuple(pd.DataFrame(part, index=inputs.index).reindex(columns=columns, fill_value=0.0)
                 for part in (anchor, rest))


# ------------------------------------------------------------------------------- the second prior and the rating
def second_prior_credits(inputs: pd.DataFrame, coefficients: np.ndarray, team_poss: pd.DataFrame, side: str,
                         box: dict) -> pd.DataFrame:
    """player_id x stat: one end's second prior split over the stats, raw sign, team totals held
    (second_prior.hold_team_totals); a row adds up to the player's second prior less one constant, the same for every
    player.  `team_poss` is second_prior.team_possessions for this end; the rest as `line_credits`."""
    anchor, rest = line_credits(inputs, coefficients, team_poss.groupby("player_id").poss.sum(), side, box)
    nothing = pd.Series(0.0, index=rest.index)
    held = pd.DataFrame({name: second_prior.hold_team_totals(column, nothing, team_poss)
                         for name, column in rest.items()})
    return anchor + held


def rating_credits(credits: pd.DataFrame, table: pd.DataFrame, team, side: str, factors: tuple) -> pd.DataFrame:
    """player_id x stat: `second_prior_credits` in the published rating's points per 100, positive good on both ends.

    `table` is the season's step-3 rows (player_id, the prior scale and the possessions of this end), `team` each row's
    main team, a number of his own for a player without one, and `factors` prior_shrink.season_factors' eight.  A rated
    player without a second prior has a prior of 0 there, so 0 here before the shrink."""
    end, sign = {"O": ("off", 1.0), "D": ("def", -1.0)}[side]
    team_multiplier, within_multiplier = {"O": (factors[0], factors[4]), "D": (factors[1], factors[6])}[side]
    scale = sign * float(table[f"prior_scale_{end}"].iloc[0])
    scaled = credits.reindex(table.player_id.to_numpy()).fillna(0.0) * scale
    possessions = table[f"poss_{end}"].to_numpy(float)
    out = {}
    for name, column in scaled.items():
        mean, deviation = team_split(team, column.to_numpy(float), possessions)
        out[name] = team_multiplier * mean + within_multiplier * deviation
    return pd.DataFrame(out, index=scaled.index)
