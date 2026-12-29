"""stat_credit.py: a rating's stats part split over the stats, against Shapley's rule counted out by hand."""
from itertools import combinations
from math import factorial

import lightgbm
import numpy as np
import pandas as pd
import pytest

from openrapm import box_prior, prior_shrink, stat_credit
from openrapm import second_prior as sp
from openrapm.early_columns import GAP

BASE = sp.INPUT_SETS[sp.PRODUCT_BASE]
K = len(BASE)


def counted_out(answer, x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Every input's Shapley credit for answer(x) over answer(z), every subset of the inputs asked for on its own."""
    n = len(x)
    sets = [set(chosen) for size in range(n + 1) for chosen in combinations(range(n), size)]
    mixed = np.array([[x[at] if at in chosen else z[at] for at in range(n)] for chosen in sets])
    value = {frozenset(chosen): got for chosen, got in zip(sets, answer(mixed))}
    out = np.zeros(n)
    for chosen in sets:
        for at in set(range(n)) - chosen:
            weight = factorial(len(chosen)) * factorial(n - len(chosen) - 1) / factorial(n)
            out[at] += weight * (value[frozenset(chosen | {at})] - value[frozenset(chosen)])
    return out


def linear_tree_booster(missing: bool, leaves: int = 7, trees: int = 12):
    rng = np.random.default_rng(3)
    rows = rng.normal(size=(600, 5))
    label = rows[:, 0] * rows[:, 1] + np.where(rows[:, 2] > 0, rows[:, 3], -0.5) + 0.2 * rng.normal(size=600)
    if missing:
        rows[rng.random(rows.shape) < 0.2] = np.nan
        rows[:, 4] = np.nan                                       # an input the season does not have at all
    model = lightgbm.LGBMRegressor(n_estimators=trees, num_leaves=leaves, linear_tree=True, min_child_samples=10,
                                   n_jobs=1, verbose=-1)
    return model.fit(rows, label), rows


# ------------------------------------------------------------------------------------------- a booster
@pytest.mark.parametrize("missing", [False, True])
def test_a_boosters_credits_are_shapleys(missing):
    model, rows = linear_tree_booster(missing)
    his, league = rows[:4], rows[4:9]
    got = stat_credit.leaf_credits(stat_credit.leaf_groups(model), his, league)
    for i, x in enumerate(his):
        for j, z in enumerate(league):
            np.testing.assert_allclose(got[i, j], counted_out(model.predict, x, z), atol=1e-12)
    answers = model.predict(rows[:9])
    np.testing.assert_allclose(got.sum(axis=2), answers[:4, None] - answers[None, 4:], atol=1e-12)


def test_the_docstrings_example():
    """Assists 6 and steals 3 against 4 and 1, multiplied: 4 to assists, 10 to steals."""
    np.testing.assert_allclose(counted_out(lambda rows: rows[:, 0] * rows[:, 1], np.array([6.0, 3.0]),
                                           np.array([4.0, 1.0])), [4.0, 10.0])


def test_a_booster_that_clips_its_inputs_is_refused():
    model, _ = linear_tree_booster(False)
    with pytest.raises(ValueError, match="clips"):
        stat_credit.leaf_groups(box_prior.ClippedBooster(model, np.zeros(5), np.ones(5)))


# ------------------------------------------------------------------------------------------- a whole end
STATS = ["assists_per100", "steals_per100", "blocks_per100"]


def bagged_prior(seed: int) -> box_prior.BaggedPrior:
    """Two bags of a full booster and two that each left a third of the players out."""
    rng = np.random.default_rng(seed)
    rows, members = rng.normal(size=(300, 3)), []
    for bag in range(2):
        label = rows @ np.array([0.5, 0.3 + seed, -0.4]) + rows[:, 0] * rows[:, 1] + 0.1 * rng.normal(size=300)
        models = [lightgbm.LGBMRegressor(n_estimators=6, num_leaves=4, linear_tree=True, min_child_samples=10, n_jobs=1,
                                         verbose=-1).fit(rows[start:], label[start:]) for start in (0, 40, 90)]
        members.append(box_prior.OutOfPlayerPrior(full=models[0], fold_models=models[1:],
                                                  held_out_players=[{1, 4, 7, 10}, {2 + bag, 5, 8}], inputs=STATS))
    return box_prior.BaggedPrior(members, STATS)


def one_end(side: str = "O", gap: bool = False):
    """One end of a made-up season of 24 players on 3 teams, two of them traded: what `season_second_priors` reads and
    answers, from its own functions."""
    rng = np.random.default_rng(11)
    ids = np.arange(1, 25)
    rows = pd.DataFrame(rng.normal(size=(24, 3)), columns=STATS).assign(player_id=ids)
    rows.loc[0, "blocks_per100"] = 9.0                              # held at 3 standard deviations in the products
    priors = {"O": bagged_prior(1), "D": bagged_prior(2)}
    answers = {end: sp.booster_answers(prior, rows) for end, prior in priors.items()}
    box = {end: stat_credit.booster_credits(priors[end], answers[end], rows) for end in priors}
    team_poss = pd.DataFrame({"player_id": [*ids, 3, 9], "team": [*(ids % 3), 1, 2],
                              "poss": rng.integers(50, 4000, 26).astype(float)})
    frame = pd.DataFrame(rng.normal(size=(24, K)), columns=BASE, index=pd.Index(ids, name="player_id"))
    frame[sp.BOX] = sp.own_priors(answers[side])
    frame[sp.OTHER_BOX] = sp.own_priors(answers[stat_credit.OTHER_END[side]])
    frame[STATS] = rows.set_index("player_id")[STATS]
    frame = sp.with_products(frame)
    if gap:
        frame[GAP] = rng.normal(size=24)
    poss = team_poss.groupby("player_id").poss.sum()
    inputs = sp.centred(frame, poss)
    weights = np.concatenate([rng.normal(size=K), 0.05 * rng.normal(size=len(sp.PRODUCT_PAIRS)), [0.7] if gap else []])
    weights[0] = 1.3
    line = np.tile(weights, (6, 1))
    whole = sp.second_priors(inputs, line, 5)
    anchor = pd.Series(1.3 * inputs[sp.BOX].to_numpy(float), index=inputs.index)
    return inputs, line, team_poss, box, sp.hold_team_totals(whole, anchor, team_poss)


@pytest.mark.parametrize("side, gap", [("O", False), ("D", True)])
def test_a_second_priors_stats_add_up_to_it_but_for_one_constant(side, gap):
    inputs, line, team_poss, box, second = one_end(side, gap)
    credits = stat_credit.second_prior_credits(inputs, line, team_poss, side, box)
    left = second - credits.sum(axis=1)
    assert np.ptp(left.to_numpy()) < 1e-10
    assert (GAP in credits.columns) == gap
    assert stat_credit.APART in credits.columns
    assert sp.BOX not in credits.columns and sp.OTHER_BOX not in credits.columns


def test_the_lines_own_inputs_get_shapleys_credit_against_the_league():
    """An input of the line alone, by the rule counted out over three inputs, every other weight at 0."""
    inputs, line, team_poss, box, _ = one_end()
    chosen = ["steals_per100", "fouls_per100", "team_turnovers_on"]
    at = [BASE.index(name) for name in chosen]
    keep = np.zeros(line.shape[1], dtype=bool)
    keep[at] = True
    for place, (first, second) in enumerate(sp.PRODUCT_PAIRS):
        keep[K + place] = first in at and second in at
    line = line * keep
    poss = team_poss.groupby("player_id").poss.sum()
    share = (poss.reindex(inputs.index) / poss.sum()).to_numpy()
    _, rest = stat_credit.line_credits(inputs, line, poss, "O", box)
    values = inputs[chosen].to_numpy(float)
    unit, _ = stat_credit._unit(inputs[BASE].to_numpy(float))
    together = np.column_stack([values, unit[:, at]])

    def answer(rows):                                              # an input and its unit value move together
        total = rows[:, :3] @ line[0, at]
        for place, (first, second) in enumerate(sp.PRODUCT_PAIRS):
            if keep[K + place]:
                total = total + line[0, K + place] * rows[:, 3 + at.index(first)] * rows[:, 3 + at.index(second)]
        return total

    def credits(x, z):
        return counted_out(lambda picked: answer(np.where(np.tile(picked, 2) == 1.0, x, z)), np.ones(3), np.zeros(3))
    for player in (0, 5, 17):
        expected = sum(weight * credits(together[player], z) for weight, z in zip(share, together))
        np.testing.assert_allclose(rest[chosen].to_numpy()[player], expected, atol=1e-10)


def test_a_box_score_priors_credit_goes_to_its_stats_in_proportion():
    """With the line reading this end's box-score prior alone, weight 1.3, a stat gets 1.3 x its share of the prior."""
    inputs, line, team_poss, box, _ = one_end()
    only = np.zeros_like(line)
    only[:, 0] = 1.3
    poss = team_poss.groupby("player_id").poss.sum()
    anchor, rest = stat_credit.line_credits(inputs, only, poss, "O", box)
    share = (poss.reindex(inputs.index) / poss.sum()).to_numpy()
    np.testing.assert_allclose(anchor[STATS], 1.3 * np.einsum("ijf,j->if", box["O"].pairs, share), atol=1e-12)
    assert np.abs(rest.to_numpy()).max() < 1e-12
    np.testing.assert_allclose(anchor.sum(axis=1), 1.3 * inputs[sp.BOX], atol=1e-10)


def test_a_line_that_differs_between_players_is_refused():
    inputs, line, team_poss, box, _ = one_end()
    line = line.copy()
    line[2, 5] += 0.1
    with pytest.raises(ValueError, match="differs"):
        stat_credit.second_prior_credits(inputs, line, team_poss, "O", box)


def test_a_player_without_a_row_on_the_other_end_adds_up_too():
    """His other end's box-score prior stands at the mean and no stat explains it: the difference is `APART`'s."""
    inputs, line, team_poss, box, second = one_end()
    missing = 6
    box["D"] = stat_credit.BoxCredits(box["D"].player_ids[box["D"].player_ids != missing], box["D"].names,
                                      np.delete(np.delete(box["D"].pairs, missing - 1, 0), missing - 1, 1))
    credits = stat_credit.second_prior_credits(inputs, line, team_poss, "O", box)
    assert np.ptp((second - credits.sum(axis=1)).to_numpy()) < 1e-10


# ------------------------------------------------------------------------------------------- the shrink
@pytest.mark.parametrize("side", ["O", "D"])
def test_the_stats_add_up_to_the_shrunk_prior_part_but_for_one_constant(side):
    """Through prior_shrink's own season step: a player without a second prior and one without a team are in it."""
    inputs, line, team_poss, box, second = one_end(side)
    credits = stat_credit.second_prior_credits(inputs, line, team_poss, side, box)
    rng = np.random.default_rng(5)
    ids = [*inputs.index, 99]                                     # 99 was rated and has no second prior
    end, sign = {"O": ("off", 1.0), "D": ("def", -1.0)}[side]
    table = pd.DataFrame({"player_id": ids, "season": 2003, "u_off": rng.normal(size=25), "u_def": rng.normal(size=25),
                          "poss_off": rng.integers(60, 5000, 25), "poss_def": rng.integers(60, 5000, 25),
                          "prior_scale_off": 0.8, "prior_scale_def": 1.1, "prior_off": 0.0, "prior_def": 0.0})
    prior = second.reindex(ids).fillna(0.0).to_numpy() * sign * table[f"prior_scale_{end}"].to_numpy()
    table[f"prior_{end}"] = prior - 0.17                          # step 3 centers the season
    teams = pd.DataFrame({"player_id": ids[:-1], "season": 2003, "team_id": [pid % 3 for pid in ids[:-1]]})
    multipliers = pd.DataFrame([[2003, 0.67, 0.62, 1.34, 1.27, 0.79, 1.37, 0.74, 1.24]],
                               columns=["season", *prior_shrink.MULTIPLIER_COLUMNS])
    columns = [*table.columns, "rating_off", "rating_def", "rating_total"]
    shrunk = prior_shrink.shrink(table.reindex(columns=columns), multipliers, teams)
    team = np.array([*teams.team_id.to_numpy(float), -1.0])
    got = stat_credit.rating_credits(credits, table, team, side, prior_shrink.season_factors(multipliers, 2003))
    left = shrunk[f"prior_{end}"].to_numpy() - got.sum(axis=1).to_numpy()
    assert np.ptp(left) < 1e-10
