"""The shipped settings (src/openrapm/settings.py), pinned: changing one is an experiment, not a refactor."""
import json
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from openrapm.data.config import booster_params, load_config
from openrapm.settings import PRODUCT, TEST, describe_factors, factor_for

ROOT = Path(__file__).resolve().parents[1]
BOOSTER_KEYS = {"learning_rate", "n_estimators", "num_leaves", "max_depth", "min_child_samples", "reg_lambda",
                "reg_alpha", "max_bin", "path_smooth", "linear_tree", "linear_lambda",
                "colsample_bytree"}            # each tree's share of the inputs, since experiment 63


def test_the_label_settings():
    labels = PRODUCT.labels
    assert (labels.offense_penalty, labels.defense_penalty, labels.context_penalty) == (40000.0, 40000.0, 0.0)
    assert labels.min_possessions == 100.0
    assert labels.tier_edges == (0.0, 500.0, 1500.0, 4444.0)
    assert labels.full_trust_possessions == 4444.0
    assert labels.unshrink_columns == ("defense",)
    assert (labels.team_offense_penalty, labels.team_defense_penalty) == (0.0, 0.0)   # no team-season flags
    assert not labels.team_flags
    assert replace(labels, team_defense_penalty=500.0).team_flags


def test_the_targets_prior_and_ridge():
    assert (PRODUCT.targets.offence, PRODUCT.targets.defence) == (   # experiment 95, adopted 2026-10-22
        "points_with_expected_free_throws", "points_with_expected_opponent_threes_late_as_scored")
    assert PRODUCT.prior.chunk_sizes == (1, 2, 3)
    assert PRODUCT.prior.n_folds == 5 and PRODUCT.prior.fold_assignment == 0
    assert PRODUCT.prior.feature_set == "hustle_no_three_pct_self_creation_no_body"     # experiments 110 and 150
    assert PRODUCT.prior.booster_file == "params/booster_params_lgb1_tune2.json"
    assert PRODUCT.prior.era_halflife == 0.0                 # every training season counts the same
    assert PRODUCT.prior.bags == 10                          # experiment 78, adopted 2026-10-17
    assert PRODUCT.prior.second_prior == "poly152_line"     # experiment 152, the products of two inputs
    assert PRODUCT.prior.second_prior_team_totals == "held"
    assert PRODUCT.prior.second_prior_inputs == (            # experiment 152
        "context_types_no_age_no_body_estimate_team_zones_defence_only_matchups_products_centred")
    assert PRODUCT.prior.second_prior_nearest == 0 and PRODUCT.prior.second_prior_halflife == 8.0   # experiment 141
    assert PRODUCT.prior.product_share == 1.0                # the products' weights as solved (experiment 155)
    assert PRODUCT.prior.part_season_shares == (0.25, 0.5, 0.75)             # experiment 107, adopted 2026-10-23
    assert PRODUCT.prior.early_columns == "poly152_so_far"   # experiment 146, adopted 2026-12-01:
    assert PRODUCT.prior.early_columns_set == "missed_games"   # the offense's missed-games gap alone
    assert PRODUCT.ridge.penalty == 13037.0
    assert PRODUCT.exclude_neighbours == 0


def test_each_distinct_target_is_fitted_once():
    assert PRODUCT.targets.distinct() == ["points_with_expected_free_throws",
                                          "points_with_expected_opponent_threes_late_as_scored"]
    assert replace(PRODUCT.targets, defence="points_with_expected_free_throws").distinct() == [
        "points_with_expected_free_throws"]


def test_the_shrink_and_swap_settings():
    assert PRODUCT.shrink.fold_seasons == (1997, 2026) and PRODUCT.shrink.nearest == 8
    assert PRODUCT.shrink.folds_tag == "poly152_early,poly152_within"     # experiment 152's
    assert PRODUCT.shrink.defence_factors == ((0, 0.8687), (2017, 0.8875))    # experiment 152, adopted 2026-12-25
    assert PRODUCT.shrink.within_factors == (0.7619, 0.9738)                  # experiment 152, adopted 2026-12-25
    assert PRODUCT.shrink.extrapolate_folds_tag == "poly152_k10"           # experiments 101 and 152
    assert [PRODUCT.shrink.defence_factor_for(s) for s in (1997, 2016, 2017, 2026, 2027)] == [0.8687, 0.8687, 0.8875,
                                                                                              0.8875, 0.8875]
    swap = PRODUCT.swap
    assert (swap.applied_share, swap.type_model_penalty, swap.n_folds) == (0.0, 1e-4, 5)   # step 5 off, experiment 82


def test_the_config_pads_a_player_of_few_matchup_possessions():
    """Box Adj's shipped line was fitted on the two matchup inputs padded (experiment 149, adopted 2026-12-09), and
    the key unset makes experiment 147's numbers (data/matchups.py): config.yaml has to say so."""
    from openrapm import second_prior
    from openrapm.data.matchups import FEW_POSSESSIONS
    assert second_prior.reads_matchup_defence(PRODUCT.prior.second_prior_inputs)
    assert load_config()["matchup_defence_few_possessions"] == "padded" == FEW_POSSESSIONS[1]


def test_the_config_fills_the_estimate_box_adj_reads():
    """Box Adj's shipped list reads height and weight estimated from the counts (experiment 151, adopted 2026-12-11),
    which a panel holds only under panel_body_estimate: config.yaml has to say so."""
    from openrapm import features, second_prior
    assert set(features.BODY_ESTIMATE) <= set(second_prior.INPUT_SETS[PRODUCT.prior.second_prior_inputs])
    assert load_config()["panel_body_estimate"] is True


def test_a_factor_by_era_holds_from_its_first_season_until_the_next():
    factors = ((0, 0.9), (2007, 0.88), (2017, 0.84))
    assert [factor_for(factors, s) for s in (1990, 2006, 2007, 2016, 2017, 2030)] == [0.9, 0.9, 0.88, 0.88, 0.84,
                                                                                      0.84]
    assert factor_for(((0, 0.866),), 2026) == 0.866
    assert factor_for(((1997, 0.9),), 1990) == 0.9          # before the first pair: the first pair's
    assert describe_factors(((0, 0.866),)) == "0.866 every season"
    assert describe_factors(((0, 0.89), (2017, 0.84))) == "0.89 before 2017, 0.84 from 2017"


def test_the_test_setting_differs_in_three_places_only():
    assert TEST.exclude_neighbours == 1
    assert TEST.shrink.rule == "test" and PRODUCT.shrink.rule == "product"
    assert TEST.swap.exclude_near == 1 and PRODUCT.swap.exclude_near == 0
    same = [name for name in ("targets", "labels", "prior", "ridge", "wins")]
    assert all(getattr(TEST, name) == getattr(PRODUCT, name) for name in same)


def test_the_wins_settings():
    assert PRODUCT.wins.starters == 150 and PRODUCT.wins.phases == ("RS",)
    assert PRODUCT.wins.pace_penalty == 30000.0 and PRODUCT.wins.pace_min_seconds == 15.0
    assert PRODUCT.wins.points_per_win == 30.0


def test_the_settings_cannot_be_changed_in_place():
    with pytest.raises(FrozenInstanceError):
        PRODUCT.ridge.penalty = 1.0


def test_the_booster_file_names_lightgbm_with_the_shipped_keys():
    spec = json.loads((ROOT / PRODUCT.prior.booster_file).read_text(encoding="utf-8"))
    for side in ("O", "D"):
        assert spec[side]["learner"] == "lightgbm"
        assert set(spec[side]["params"]) == BOOSTER_KEYS
    loaded = booster_params(load_config(), PRODUCT.prior.booster_file)
    assert loaded == {side: spec[side]["params"] for side in ("O", "D")}
    assert loaded["O"]["n_estimators"] == 1091 and loaded["D"]["n_estimators"] == 130      # experiment 76


def test_the_unshrink_option_names_the_shipped_labels_and_both():
    """`openrapm rate --unshrink-labels`: "defense" is the shipped setting, "both" experiment 102's."""
    from openrapm.commands import cli
    from openrapm.settings import PRODUCT, UNSHRINK_LABELS
    assert UNSHRINK_LABELS[cli.SHIPPED_UNSHRINK] == PRODUCT.labels.unshrink_columns
    assert UNSHRINK_LABELS["both"] == ("offense", "defense")
