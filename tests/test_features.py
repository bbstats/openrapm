"""The feature catalog (src/openrapm/features.py): the shipped lists, the formulas, and that every name is defined.

The shipped lists are pinned here in full because the booster reads its inputs by POSITION: a reordered list
would load the published models and silently feed each tree the wrong column.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from openrapm import features as feat
from openrapm.commands.glossary import END, START, generated_block, run_glossary

ROOT = Path(__file__).resolve().parents[1]

# DESIGN.md E, the shipped input order: the old alphabetical order of the codes, kept under the plain names
SHIPPED_O = ["assists_per100", "assists_minus_turnovers_per100", "effective_fg_pct", "career_possessions_before_k",
             "seasons_before", "three_point_pct", "shots_per100", "free_throw_attempts_per100", "off_rebounds_per100",
             "off_rebound_share", "three_point_attempt_share", "team_possession_share", "points_per100",
             "steals_per100", "seasons_with_team", "true_shooting_pct", "weight_lb"]
SHIPPED_D = ["blocks_per100", "def_rebounds_per100", "career_possessions_before_k", "seasons_before", "shots_per100",
             "games_started_share", "height_in", "team_possession_share", "points_per100", "steals_per100",
             "steals_plus_blocks_per100", "true_shooting_pct", "used_possessions_per100", "weight_lb"]
OLD_SHIPPED_O = ["ast", "creation", "efg", "exp_poss", "exp_yrs", "fg3p", "fga", "fta", "orb", "orbsh", "p3r",
                 "poss_pct", "pts", "stl", "tenure", "ts", "weight"]
OLD_SHIPPED_D = ["blk", "drb", "exp_poss", "exp_yrs", "fga", "gs_pct", "height", "poss_pct", "pts", "stl", "stocks",
                 "ts", "usage", "weight"]


def test_the_shipped_lists_are_pinned_in_order():
    assert feat.SHIPPED == {"O": SHIPPED_O, "D": SHIPPED_D}
    assert feat.FEATURE_SETS["box_score_and_bio"] == feat.SHIPPED
    assert feat.ROW_FEATURES == ["row_possessions", "row_seasons"]


def test_the_stat_splits_lists_append_their_parts_where_the_box_count_is_read():
    """Experiments 52-55: every shipped input keeps its position; a part goes on each list that reads its count."""
    rebounds = ["def_rebounds_of_free_throws_per100", "def_rebounds_of_threes_per100",
                "def_rebounds_of_rim_twos_per100", "def_rebounds_of_outside_twos_per100"]
    steals = ["bad_pass_steals_per100", "lost_ball_steals_per100"]
    points = ["assisted_points_per100", "unassisted_points_per100", "free_throws_made_per100"]
    threes = ["corner_threes_attempted_per100", "above_break_threes_attempted_per100", "assisted_threes_made_per100",
              "unassisted_threes_made_per100", "free_throw_pct"]
    assert feat.FEATURE_SETS == {
        "box_score_and_bio": feat.SHIPPED,
        "rebound_parts": {"O": SHIPPED_O, "D": SHIPPED_D + rebounds},
        "steal_parts": {"O": SHIPPED_O + steals, "D": SHIPPED_D + steals},
        "points_parts": {"O": SHIPPED_O + points, "D": SHIPPED_D + points},
        "three_point_parts": {"O": SHIPPED_O + threes, "D": SHIPPED_D},
        "stepwise_early": {"O": SHIPPED_O + ["def_rebounds_of_threes_per100"],
                           "D": SHIPPED_D + ["assists_to_mid_range_per100"]},
        "stepwise_late": {"O": SHIPPED_O + ["corner_threes_attempted_per100"],
                          "D": SHIPPED_D + ["free_throws_made_per100"]},
        "ratios_vs_league": {"O": [f"{name}_vs_league" if name in feat.RATIOS else name for name in SHIPPED_O],
                             "D": [f"{name}_vs_league" if name in feat.RATIOS else name for name in SHIPPED_D]},
        "career_from_debut": {"O": [feat.FROM_DEBUT.get(name, name) for name in SHIPPED_O],
                              "D": [feat.FROM_DEBUT.get(name, name) for name in SHIPPED_D]},
        "no_career_counts": {"O": [name for name in SHIPPED_O if name not in feat.FROM_DEBUT],
                             "D": [name for name in SHIPPED_D if name not in feat.FROM_DEBUT]},
        "no_career_counts_no_body": {
            "O": [name for name in SHIPPED_O
                  if name not in feat.FROM_DEBUT and name not in ("height_in", "weight_lb")],
            "D": [name for name in SHIPPED_D
                  if name not in feat.FROM_DEBUT and name not in ("height_in", "weight_lb")]},
        "no_career_era_marker": {
            "O": [name for name in SHIPPED_O if name not in feat.FROM_DEBUT] + ["season_from_2017"],
            "D": [name for name in SHIPPED_D if name not in feat.FROM_DEBUT] + ["season_from_2017"]},
        "no_career_points_parts": {"O": [name for name in SHIPPED_O if name not in feat.FROM_DEBUT] + points,
                                   "D": [name for name in SHIPPED_D if name not in feat.FROM_DEBUT] + points},
        "no_career_plus_age": {"O": [name for name in SHIPPED_O if name not in feat.FROM_DEBUT] + ["age"],
                               "D": [name for name in SHIPPED_D if name not in feat.FROM_DEBUT] + ["age"]},
        "no_career_ratios_vs_league": {
            "O": [f"{name}_vs_league" if name in feat.RATIOS else name for name in SHIPPED_O
                  if name not in feat.FROM_DEBUT],
            "D": [f"{name}_vs_league" if name in feat.RATIOS else name for name in SHIPPED_D
                  if name not in feat.FROM_DEBUT]},
        **{name: feat.FEATURE_SETS[name] for name in ("tracking", "hustle", "hustle_placebo", "tracking_and_hustle",
                                                 "matchups", "hustle_and_tracking_games")},
        "hustle_era_marker": {side: feat.FEATURE_SETS["hustle"][side] + ["season_from_2017"] for side in ("O", "D")},
        # experiment 77, shipped 2026-10-17: three-point % off the offensive list, the defensive list unchanged
        "hustle_no_three_pct": {"O": [name for name in feat.FEATURE_SETS["hustle"]["O"] if name != "three_point_pct"],
                                "D": feat.FEATURE_SETS["hustle"]["D"]},
        "hustle_no_three_pct_self_creation": {
            "O": [name for name in feat.FEATURE_SETS["hustle"]["O"] if name != "three_point_pct"] + feat.CREATION,
            "D": feat.FEATURE_SETS["hustle"]["D"]},
        # experiment 111: the same with the self-creation of estimated passes in its place
        "hustle_no_three_pct_self_creation_estimated": {
            "O": [name for name in feat.FEATURE_SETS["hustle"]["O"] if name != "three_point_pct"]
            + feat.CREATION_ESTIMATED,
            "D": feat.FEATURE_SETS["hustle"]["D"]},
        # experiment 112: the shipped lists with every candidate of the screen appended
        "screen112_pool": {side: feat.FEATURE_SETS["hustle_no_three_pct_self_creation"][side]
                           + feat.SCREEN_CANDIDATES[side] for side in ("O", "D")},
        # experiment 119: the same for its play-by-play counts and counts over expected
        "screen119_pool": {side: feat.FEATURE_SETS["hustle_no_three_pct_self_creation"][side]
                           + feat.SCREEN_CANDIDATES_119[side] for side in ("O", "D")},
        # experiment 120: the same for the matchup inputs
        "screen120_pool": {side: feat.FEATURE_SETS["hustle_no_three_pct_self_creation"][side]
                           + feat.SCREEN_CANDIDATES_MATCHUPS[side] for side in ("O", "D")},
        # experiment 148: Box Adj's two matchup inputs appended on defense, and the same with each shuffled
        "hustle_no_three_pct_self_creation_matchup_defence": {
            "O": feat.FEATURE_SETS["hustle_no_three_pct_self_creation"]["O"],
            "D": feat.FEATURE_SETS["hustle_no_three_pct_self_creation"]["D"]
            + ["attackers_guarded_self_creation_over_faced_per100", "matchup_turnovers_forced_per100"]},
        "hustle_no_three_pct_self_creation_matchup_defence_placebo": {
            "O": feat.FEATURE_SETS["hustle_no_three_pct_self_creation"]["O"],
            "D": feat.FEATURE_SETS["hustle_no_three_pct_self_creation"]["D"]
            + ["attackers_guarded_self_creation_over_faced_per100_shuffled",
               "matchup_turnovers_forced_per100_shuffled"]},
        # experiments 121 and 122: the blend's booster inputs, and the line's every input ever screened
        "passed121": feat.PASSED_121,
        "everything121": {"O": feat.EVERYTHING_121, "D": feat.EVERYTHING_121},
        "selected122": feat.SELECTED_122,
        "hustle_no_three_pct_self_creation_unassisted_inside": {
            "O": feat.FEATURE_SETS["hustle_no_three_pct_self_creation"]["O"] + ["unassisted_makes_inside_per100"],
            "D": feat.FEATURE_SETS["hustle_no_three_pct_self_creation"]["D"]},
        # experiment 150: the shipped lists without height and weight
        "hustle_no_three_pct_self_creation_no_body": {
            side: [name for name in feat.FEATURE_SETS["hustle_no_three_pct_self_creation"][side]
                   if name not in ("height_in", "weight_lb")] for side in ("O", "D")},
        # experiment 151: experiment 150's lists with height and weight estimated from the counts, and the control
        "hustle_no_three_pct_self_creation_no_body_estimate": {
            "O": feat.FEATURE_SETS["hustle_no_three_pct_self_creation_no_body"]["O"] + ["weight_lb_from_stats"],
            "D": feat.FEATURE_SETS["hustle_no_three_pct_self_creation_no_body"]["D"]
            + ["height_in_from_stats", "weight_lb_from_stats"]},
        "hustle_no_three_pct_self_creation_no_body_estimate_placebo": {
            "O": feat.FEATURE_SETS["hustle_no_three_pct_self_creation_no_body"]["O"]
            + ["weight_lb_from_stats_shuffled"],
            "D": feat.FEATURE_SETS["hustle_no_three_pct_self_creation_no_body"]["D"]
            + ["height_in_from_stats_shuffled", "weight_lb_from_stats_shuffled"]}}
    wider = ["russell_blocks_per100", "rim_blocks_per100", "mid_range_blocks_per100", "three_point_blocks_per100",
             "offensive_fouls_per100", "stolen_turnovers_per100", "assists_to_rim_per100",
             "assists_to_mid_range_per100", "assists_to_corner_threes_per100", "assists_to_above_break_threes_per100"]
    assert feat.EVENT_RATES == rebounds + steals + points[:2] + threes[:4] + wider
    assert "def_rebounds_per100" in SHIPPED_D and "def_rebounds_per100" not in SHIPPED_O
    assert all("steals_per100" in side and "points_per100" in side for side in (SHIPPED_O, SHIPPED_D))
    assert "three_point_attempt_share" in SHIPPED_O and "three_point_attempt_share" not in SHIPPED_D


def test_the_shipped_lists_are_the_old_ones_renamed_position_by_position():
    """The published boosters were trained on the old lists; each position must hold the same column."""
    from openrapm.data.legacy_names import column_name
    assert [column_name(code) for code in OLD_SHIPPED_O] == feat.SHIPPED["O"]
    assert [column_name(code) for code in OLD_SHIPPED_D] == feat.SHIPPED["D"]
    assert [column_name(code) for code in ("chunk_poss", "chunk_seasons")] == feat.ROW_FEATURES


def test_the_term_order_of_the_sums_is_kept():
    """A sum is computed in the listed order, and float addition is not associative."""
    assert list(feat.DERIVED) == ["points_per100", "shots_per100", "free_throw_attempts_per100",
                                  "three_point_attempts_per100", "used_possessions_per100", "rebounds_per100",
                                  "steals_plus_blocks_per100", "assists_minus_turnovers_per100",
                                  "threes_minus_twos_attempted_per100", "potential_assists_estimated_per100"]
    assert list(feat.DERIVED["used_possessions_per100"]) == [
        "twos_made_per100", "twos_missed_per100", "threes_made_per100", "threes_missed_per100",
        "free_throws_made_per100", "free_throws_missed_per100", "turnovers_per100"]
    assert list(feat.DERIVED["used_possessions_per100"].values()) == [1.0, 1.0, 1.0, 1.0, 0.44, 0.44, 1.0]
    assert list(feat.RATIOS) == ["effective_fg_pct", "true_shooting_pct", "three_point_attempt_share",
                                 "free_throws_per_shot", "three_point_pct", "two_point_pct", "free_throw_pct",
                                 "assists_per_used_possession", "turnovers_per_used_possession", "off_rebound_share"]
    assert feat.RATIOS["true_shooting_pct"][2:] == (6.0, 0.54)
    assert list(feat.SHOTQ_PADS.values()) == [50.0, 50.0, 250.0, 450.0, 100.0, 300.0]
    assert feat.SHOTQ == ["two_point_expected_pct", "three_point_expected_pct", "two_point_pct_over_expected",
                          "three_point_pct_over_expected", "expected_points_per_shot", "points_per_shot_over_expected"]


def test_the_box_rates_follow_the_box_counts():
    """The padding returns its rates in config.yaml's box_counts order (design.FEATURES); BOX_RATES names them."""
    from openrapm.data.legacy_names import column_name
    from openrapm.design import FEATURES
    assert [column_name(count) for count in FEATURES] == feat.BOX_RATES
    assert feat.UNCENTRED_RATES == [f"{rate}_uncentred" for rate in feat.BOX_RATES]


def _one_row():
    row = {c: 1.0 for c in feat.BOX_RATES}
    row.update(twos_made_per100=2.0, threes_made_per100=0.5, free_throws_made_per100=-1.0, steals_per100=0.25,
               blocks_per100=0.75, assists_per100=3.0, turnovers_per100=1.0)
    row.update({c: 4.0 for c in feat.UNCENTRED_RATES})
    row.update(twos_made_per100_uncentred=6.0, twos_missed_per100_uncentred=6.0, threes_made_per100_uncentred=2.0,
               threes_missed_per100_uncentred=4.0, off_rebounds_per100_uncentred=3.0,
               def_rebounds_per100_uncentred=9.0)
    row.update(shot_twos_attempted=400.0, shot_twos_made=210.0, shot_twos_expected_made=200.0,
               shot_threes_attempted=300.0, shot_threes_made=111.0, shot_threes_expected_made=105.0,
               league_two_point_pct=0.5, league_three_point_pct=0.35, league_points_per_shot=1.0)
    return pd.DataFrame([row])


def test_the_formulas_on_one_row():
    out = feat.add_features(_one_row(), ["points_per100", "steals_plus_blocks_per100",
                                         "assists_minus_turnovers_per100", "effective_fg_pct", "off_rebound_share",
                                         "two_point_expected_pct", "three_point_pct_over_expected",
                                         "points_per_shot_over_expected"])
    assert out.points_per100[0] == 2 * 2.0 + 3 * 0.5 - 1.0
    assert out.steals_plus_blocks_per100[0] == 1.0 and out.assists_minus_turnovers_per100[0] == 2.0
    assert out.effective_fg_pct[0] == pytest.approx((6.0 + 1.5 * 2.0 + 3.0 * 0.5) / (6.0 + 6.0 + 2.0 + 4.0 + 3.0))
    assert out.off_rebound_share[0] == pytest.approx((3.0 + 3.0 * 0.22) / (3.0 + 9.0 + 3.0))
    assert out.two_point_expected_pct[0] == pytest.approx((200.0 + 50 * 0.5) / (400.0 + 50))
    assert out.three_point_pct_over_expected[0] == pytest.approx((111.0 - 105.0) / (300.0 + 450))
    assert out.points_per_shot_over_expected[0] == pytest.approx((2 * 10.0 + 3 * 6.0) / (700.0 + 300))


def test_the_ratios_against_the_league_on_one_row():
    """Experiment 56: (numerator - L x denominator) / (denominator + pad), L from the league's rates (uncentered minus
    centered); the same as padding toward L and subtracting it."""
    row = _one_row()                       # league offensive rebounds 3.0 - 1.0 = 2.0, defensive 9.0 - 1.0 = 8.0
    out = feat.add_features(row, ["off_rebound_share_vs_league", "true_shooting_pct_vs_league"])
    level = 2.0 / (2.0 + 8.0)
    assert out.off_rebound_share_vs_league[0] == pytest.approx((3.0 - level * 12.0) / (12.0 + 3.0))
    assert out.off_rebound_share_vs_league[0] == pytest.approx((3.0 + 3.0 * level) / (12.0 + 3.0) - level)
    num, den, pad, _ = feat.RATIOS["true_shooting_pct"]
    own = {rate: float(row[f"{rate}_uncentred"][0]) for rate in set(num) | set(den)}
    league = {rate: own[rate] - float(row[rate][0]) for rate in own}
    top, bottom = (sum(k * own[r] for r, k in num.items()), sum(k * own[r] for r, k in den.items()))
    level = sum(k * league[r] for r, k in num.items()) / sum(k * league[r] for r, k in den.items())
    assert out.true_shooting_pct_vs_league[0] == pytest.approx((top - level * bottom) / (bottom + pad))


def test_a_league_average_player_and_a_player_without_attempts_read_zero():
    row = _one_row()
    for rate in feat.BOX_RATES:            # his rates are the league's: every centered rate 0
        row[rate] = 0.0
    average = feat.add_features(row.copy(), list(feat.VS_LEAGUE))
    assert np.allclose(average[list(feat.VS_LEAGUE)].to_numpy(), 0.0)
    silent = _one_row()
    for rate in feat.BOX_RATES:            # no counts at all, the league's rates kept
        silent[rate] = -silent[f"{rate}_uncentred"]
        silent[f"{rate}_uncentred"] = 0.0
    assert np.allclose(feat.add_features(silent, list(feat.VS_LEAGUE))[list(feat.VS_LEAGUE)].to_numpy(), 0.0)


def test_each_ratio_has_one_twin_against_the_league():
    assert list(feat.VS_LEAGUE) == [f"{name}_vs_league" for name in feat.RATIOS]
    by_name = {f.name: f for f in feat.CATALOGUE}
    assert by_name["true_shooting_pct_vs_league"].meaning == "true shooting % above the league's"
    assert {by_name[name].scale for name in feat.VS_LEAGUE} == {"centered"}


def test_a_column_already_present_is_left_alone():
    frame = _one_row().assign(points_per100=99.0)
    assert feat.add_features(frame, ["points_per100"]).points_per100[0] == 99.0


def test_a_name_that_cannot_be_built_raises():
    with pytest.raises(KeyError, match="cannot build"):
        feat.add_features(_one_row().drop(columns=["threes_made_per100_uncentred"]), ["effective_fg_pct"])


def test_every_name_the_prior_can_read_is_in_the_catalogue():
    names = [f.name for f in feat.CATALOGUE]
    assert len(names) == len(set(names))
    wanted = set(feat.PANEL_INPUTS) | set(feat.PRIOR_FEATURES) | set(feat.ROW_FEATURES)
    wanted |= set(feat.SHIPPED["O"]) | set(feat.SHIPPED["D"]) | set(feat.OFF_COURT) | set(feat.ON_MINUS_OFF)
    assert not wanted - set(names)
    assert {f.scale for f in feat.CATALOGUE} <= {"centered", "level"}
    assert all(f.meaning and f.formula and f.unit and f.group for f in feat.CATALOGUE)
    assert len(feat.PRIOR_FEATURES) == len(set(feat.PRIOR_FEATURES)) == 166


def test_self_creation_is_the_owners_formula_on_the_uncentred_rates_and_its_share_is_clipped():
    """LeBron James 2026, one fold: self-creation 17.75 (scripts/checks/154_self_creation.py has the same example).
    A player with 25 assists and 12 makes per 100 has a share assisted below 0, so it is clipped and all his 30
    attempts count."""
    names = ["twos_made", "twos_missed", "threes_made", "threes_missed", "free_throws_made", "free_throws_missed",
             "assists"]
    rows = pd.DataFrame({f"{name}_per100_uncentred": values for name, values in zip(
        names, ([9.246003, 10.0], [7.040046, 18.0], [2.070452, 2.0], [4.011177, 0.0], [5.583307, 0.0],
                [2.125459, 0.0], [10.199733, 25.0]))})
    feat.add_features(rows, feat.CREATION)
    assert rows.self_creation_per100.tolist() == pytest.approx([17.752, 30.0], abs=1e-3)
    assert feat.CREATION[0] in feat.FEATURE_SETS["hustle_no_three_pct_self_creation"]["O"]
    assert feat.CREATION[0] not in feat.FEATURE_SETS["hustle_no_three_pct_self_creation"]["D"]


def test_self_creation_estimated_reads_his_lean_in_each_spot_group_and_holds_each_part_to_his_count():
    """Experiment 111, Shai Gilgeous-Alexander 2026, the whole season, his unassisted makes, inside shots and trips
    only (the other twos and threes set to 0): 11.68 unassisted makes and a lean of 0.433 inside.  A second player:
    lean (4 + 0.5) / (1 + 0.5) = 3 inside, so 3 x 2 expected passes would pass his
    4 misses and are held at them; no makes elsewhere, so his lean there is 1 and only the expected passes count."""
    groups = feat.CREATION_GROUPS
    values = {"assisted_makes": ([1.4678, 4.0], [0.0, 0.0], [0.0, 0.0]),
              "expected_assisted_makes": ([4.0456, 1.0], [0.0, 0.0], [0.0, 0.0]),
              "misses": ([3.9907, 4.0], [0.0, 2.0], [0.0, 1.0]),
              "expected_passed_misses": ([2.0869, 2.0], [0.0, 1.0], [0.0, 0.5])}
    rows = pd.DataFrame({f"{name}_{g}_per100_uncentred": per_group[i] for name, per_group in values.items()
                         for i, g in enumerate(groups)})
    rows["trips_without_make_per100_uncentred"] = [5.5608, 2.0]
    rows["expected_passed_trips_per100_uncentred"] = [1.6738, 1.0]
    rows["unassisted_points_per100_uncentred"] = [24.945, 8.0]
    rows["unassisted_threes_made_per100_uncentred"] = [1.5906, 0.0]
    rows["twos_made_per100_uncentred"], rows["threes_made_per100_uncentred"] = [12.0, 8.0], [2.0, 0.0]
    lean = (1.4678 + 0.5) / (4.0456 + 0.5)
    sga = (24.945 - 1.5906) / 2 + 3.9907 - lean * 2.0869 + 5.5608 - lean * 1.6738
    other = 4.0 + 0.0 + (2.0 - 1.0) + (1.0 - 0.5) + 0.0
    feat.add_features(rows, feat.CREATION_ESTIMATED)
    assert rows.self_creation_estimated_per100.tolist() == pytest.approx([sga, other], abs=1e-9)
    assert (24.945 - 1.5906) / 2 == pytest.approx(11.68, abs=0.01) and lean == pytest.approx(0.433, abs=0.001)
    sets = feat.FEATURE_SETS["hustle_no_three_pct_self_creation_estimated"]
    assert sets["O"][-1] == feat.CREATION_ESTIMATED[0] and feat.CREATION[0] not in sets["O"]
    assert feat.CREATION_ESTIMATED[0] not in sets["D"]


def test_every_season_panel_column_but_the_keys_is_in_the_catalogue():
    names = {f.name for f in feat.CATALOGUE}
    assert feat.SEASON_PANEL_COLUMNS[:3] == feat.PANEL_KEYS == ["side", "player_id", "season"]
    assert not set(feat.SEASON_PANEL_COLUMNS[3:]) - names
    assert len(feat.SEASON_PANEL_COLUMNS) == len(set(feat.SEASON_PANEL_COLUMNS)) == 191
    assert feat.SEASON_PANEL_COLUMNS[-127:-105] == feat.EVENT_RATES, "the play-by-play parts follow every older column"
    assert feat.SEASON_PANEL_COLUMNS[-105:-101] == feat.CAREER_FROM_DEBUT, "and the career from the debut after them"
    assert feat.SEASON_PANEL_COLUMNS[-101:-60] == feat.DASHBOARD_RATES, "then the dashboard inputs"
    assert feat.SEASON_PANEL_COLUMNS[-60:-59] == feat.ERA_MARKER, "and the era marker"
    assert feat.SEASON_PANEL_COLUMNS[-59:-57] == feat.UNCENTRED_EVENT_RATES, "then the two uncentred parts"
    assert feat.SEASON_PANEL_COLUMNS[-57:-36] == feat.UNCENTRED_CREATION_RATES, "then self-creation's counts"
    assert feat.SEASON_PANEL_COLUMNS[-36:-28] == feat.CREATION_INPUTS, "then experiment 112's candidates"
    assert feat.SEASON_PANEL_COLUMNS[-28:-16] == feat.FOUL_RATES + list(feat.OVER_EXPECTED), "then experiment 119's"
    assert feat.SEASON_PANEL_COLUMNS[-16:-8] == feat.MATCHUP_GAME_INPUTS, "then the per-game matchup inputs"
    assert feat.SEASON_PANEL_COLUMNS[-8:-4] == feat.MATCHUP_DEFENCE_GAME_INPUTS + feat.MATCHUP_DEFENCE_PLACEBO, (
        "then experiment 148's two matchup inputs on the defense end with their shuffled copies")
    assert feat.SEASON_PANEL_COLUMNS[-4:] == feat.BODY_ESTIMATE + feat.BODY_ESTIMATE_PLACEBO, (
        "and experiment 151's height and weight estimated from the counts, with their shuffled copies, last")


def test_experiment_148s_lists_append_box_adjs_two_matchup_inputs_to_the_defensive_list():
    """The box-score prior offered what Box Adj was (2026-12-08): the panel's two names are Box Adj's, the arm's list
    is the one shipped then with them appended on defense, its control the same with each shuffled, and the shipped
    lists read none of the four."""
    from openrapm import second_prior
    from openrapm.settings import PRODUCT
    shipped = feat.FEATURE_SETS[PRODUCT.prior.feature_set]
    then = feat.FEATURE_SETS["hustle_no_three_pct_self_creation"]   # shipped until experiment 151, 2026-12-11
    arm = feat.FEATURE_SETS["hustle_no_three_pct_self_creation_matchup_defence"]
    control = feat.FEATURE_SETS["hustle_no_three_pct_self_creation_matchup_defence_placebo"]
    assert feat.MATCHUP_DEFENCE_GAME_INPUTS == second_prior.MATCHUP_DEFENCE
    assert feat.MATCHUP_DEFENCE_PLACEBO == [f"{name}_shuffled" for name in second_prior.MATCHUP_DEFENCE]
    assert arm == {"O": then["O"], "D": then["D"] + feat.MATCHUP_DEFENCE_GAME_INPUTS}
    assert control == {"O": then["O"], "D": then["D"] + feat.MATCHUP_DEFENCE_PLACEBO}
    four = set(feat.MATCHUP_DEFENCE_GAME_INPUTS + feat.MATCHUP_DEFENCE_PLACEBO)
    assert not four & (set(shipped["O"]) | set(shipped["D"])), "off by default: the shipped prior reads none"
    assert four <= set(feat.MISSING_OK) and four <= set(feat.PANEL_INPUTS) and four <= set(feat.PRIOR_FEATURES)


def test_the_dashboard_arms_append_to_the_incumbents_lists_and_name_real_columns():
    """The tracking and hustle arms (2026-10-14): the incumbent's lists with each side's own inputs appended, every
    incumbent input keeping its position; every name is a panel column that may be missing."""
    incumbent = feat.FEATURE_SETS["no_career_counts"]
    assert len(feat.TRACKING_RATES) == 21 and len(feat.HUSTLE_RATES) == 9 and len(feat.MATCHUP_RATES) == 2
    assert feat.DASHBOARD_RATES == (feat.TRACKING_RATES + feat.HUSTLE_RATES + feat.MATCHUP_RATES
                                    + feat.HUSTLE_PLACEBO)
    # experiment 119's goaltends may be missing too: before 2002 the feed rarely names the goaltender
    assert feat.MISSING_OK == (feat.DASHBOARD_RATES + feat.GOALTEND_INPUTS + feat.MATCHUP_GAME_INPUTS
                               + feat.MATCHUP_DEFENCE_GAME_INPUTS + feat.MATCHUP_DEFENCE_PLACEBO
                               + feat.BODY_ESTIMATE + feat.BODY_ESTIMATE_PLACEBO)
    assert feat.HUSTLE_PLACEBO == [f"{name}_shuffled" for name in feat.HUSTLE_RATES]
    for name, extra in (("tracking", (feat.TRACKING_OFFENCE, feat.TRACKING_DEFENCE)),
                        ("hustle", (feat.HUSTLE_OFFENCE, feat.HUSTLE_DEFENCE)),
                        ("tracking_and_hustle", (feat.TRACKING_OFFENCE + feat.HUSTLE_OFFENCE,
                                                 feat.TRACKING_DEFENCE + feat.HUSTLE_DEFENCE))):
        for side, added in zip(("O", "D"), extra):
            assert feat.FEATURE_SETS[name][side] == incumbent[side] + added
            assert set(added) <= set(feat.DASHBOARD_RATES) and len(added) == len(set(added))
    assert not set(incumbent["O"]) & set(feat.DASHBOARD_RATES)
    assert feat.FEATURE_SETS["hustle_placebo"] == {
        side: incumbent[side] + [f"{name}_shuffled" for name in added]
        for side, added in (("O", feat.HUSTLE_OFFENCE), ("D", feat.HUSTLE_DEFENCE))}
    assert feat.FEATURE_SETS["matchups"] == {"O": incumbent["O"] + feat.MATCHUP_OFFENCE,
                                             "D": incumbent["D"] + feat.MATCHUP_DEFENCE}
    assert feat.MATCHUP_OFFENCE == feat.MATCHUP_RATES[1:] and feat.MATCHUP_DEFENCE == feat.MATCHUP_RATES[:1]


def test_the_career_from_the_debut_replaces_each_shipped_career_count_in_its_place():
    """Experiment 57: the three career counts the shipped lists read, each counted from the debut instead."""
    assert feat.FROM_DEBUT == {"seasons_before": "seasons_before_from_debut",
                               "career_possessions_before_k": "career_possessions_before_from_debut_k",
                               "age_at_first_season": "age_at_debut",
                               "seasons_with_team": "seasons_with_team_from_debut"}
    for side in ("O", "D"):
        changed = [(old, new) for old, new in zip(feat.SHIPPED[side], feat.FEATURE_SETS["career_from_debut"][side])
                   if old != new]
        assert changed and all(feat.FROM_DEBUT[old] == new for old, new in changed)


def test_no_career_counts_drops_the_career_counts_and_keeps_the_rest_in_order():
    """Experiment 59: three career counts off the offensive list, two off the defensive one, nothing else."""
    dropped = {side: [name for name in feat.SHIPPED[side] if name not in feat.FEATURE_SETS["no_career_counts"][side]]
               for side in ("O", "D")}
    assert dropped == {"O": ["career_possessions_before_k", "seasons_before", "seasons_with_team"],
                       "D": ["career_possessions_before_k", "seasons_before"]}
    assert [len(feat.FEATURE_SETS["no_career_counts"][side]) for side in ("O", "D")] == [14, 12]


def test_the_audit_groups_and_the_swap_features_are_catalogue_names():
    from openrapm.swap_adjust import PANEL_FEATURES
    names = {f.name for f in feat.CATALOGUE}
    groups = json.loads((ROOT / "params" / "audit_groups.json").read_text(encoding="utf-8"))
    members = {member for side in groups["sides"].values() for group in side["groups"] for member in group["members"]}
    assert not (set(groups["codes"]) | members) - names
    assert not set(PANEL_FEATURES) - names


def test_the_catalogue_formulas_follow_the_constants():
    by_name = {f.name: f for f in feat.CATALOGUE}
    assert by_name["points_per100"].formula == "2 twos_made_per100 + 3 threes_made_per100 + free_throws_made_per100"
    assert by_name["assists_minus_turnovers_per100"].formula == "assists_per100 - turnovers_per100"
    assert by_name["true_shooting_pct"].formula.startswith(
        "(2 twos_made_per100 + 3 threes_made_per100 + free_throws_made_per100 + 6 x 0.54) / (2 twos_made_per100 + "
        "2 twos_missed_per100")


def test_meaning_reads_the_catalogue_and_returns_an_unknown_name_as_it_is():
    assert feat.meaning("steals_per100") == "steals"
    assert feat.meaning("not_a_column") == "not_a_column"


def test_the_glossary_has_one_row_per_name_and_escapes_bars():
    text = feat.glossary_markdown()
    rows = [line for line in text.splitlines() if line.startswith("| `")]
    assert len(rows) == len(feat.CATALOGUE)
    closeness = next(line for line in rows if line.startswith("| `closeness`"))
    assert "\\|margin\\|" in closeness and closeness.count(" | ") == 5


def test_the_glossary_marks_the_inputs_the_shipped_prior_reads():
    """The "shipped" column is written from settings and features, so the glossary's list of shipped inputs cannot go
    stale: 17 on offense and 16 on defense as of 2026-12-11, plus the two row inputs on both."""
    from openrapm.settings import PRODUCT
    lists = feat.FEATURE_SETS[PRODUCT.prior.feature_set]
    rows = {line.split(" | ")[0][3:-1]: line.split(" | ")[1].strip()
            for line in feat.glossary_markdown().splitlines() if line.startswith("| `")}
    for name in set(lists["O"]) | set(lists["D"]) | set(feat.ROW_FEATURES):
        row = name in feat.ROW_FEATURES
        offense, defense = name in lists["O"] or row, name in lists["D"] or row
        assert rows[name] == ("both" if offense and defense else "offense" if offense else "defense"), name
    marked = {name for name, sides in rows.items() if sides}
    assert marked == set(lists["O"]) | set(lists["D"]) | set(feat.ROW_FEATURES)
    assert rows["self_creation_per100"] == "offense" and rows["three_point_pct"] == ""


def test_the_glossary_file_holds_the_catalogue():
    """GLOSSARY.md's generated block is the catalogue's table: `openrapm glossary` rewrites it after a change here."""
    assert generated_block((ROOT / "GLOSSARY.md").read_text(encoding="utf-8")) == feat.glossary_markdown()


def test_the_glossary_command_rewrites_only_the_block(tmp_path):
    path = tmp_path / "GLOSSARY.md"
    path.write_text(f"# Prose\n\nkept\n\n{START}\n| stale |\n{END}\nafter\n", encoding="utf-8")
    assert run_glossary(check=True, path=path) == 1
    assert "| stale |" in path.read_text(encoding="utf-8"), "--check never writes"
    assert run_glossary(path=path) == 0
    text = path.read_text(encoding="utf-8")
    assert text.startswith(f"# Prose\n\nkept\n\n{START}\n") and text.endswith(f"{END}\nafter\n")
    assert generated_block(text) == feat.glossary_markdown()
    assert run_glossary(check=True, path=path) == 0


def test_a_glossary_without_its_markers_is_refused(tmp_path):
    path = tmp_path / "GLOSSARY.md"
    path.write_text(f"# Prose\n{END}\n{START}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="generated: features"):
        run_glossary(path=path)


def test_the_panel_inputs_are_averaged_columns_only():
    """Nothing derived is averaged: a ratio of averages is wanted, not an average of ratios."""
    derived = set(feat.DERIVED) | set(feat.RATIOS) | set(feat.SHOTQ)
    assert not derived & set(feat.PANEL_INPUTS)
    assert np.all([c in feat.PANEL_INPUTS for c in feat.UNCENTRED_RATES])


def test_the_body_inputs_are_the_data_layers_renamed_and_the_role_inputs_are_built_plain():
    """The data layer builds the body inputs under its own short names (data.bio) and the season panel carries
    them under the catalogue's, the same columns in the same order; data.roles builds the role and career inputs
    under the catalogue's names directly."""
    from openrapm.data import roles
    from openrapm.data.bio import PLAYER_INPUTS
    from openrapm.data.legacy_names import column_name
    assert [column_name(name) for name in PLAYER_INPUTS] == feat.BIO
    counts = pd.DataFrame({"player_id": [1, 1, 2], "season": [2001, 2002, 2002], "games": [10.0, 20.0, 5.0],
                           "starts": [5.0, 20.0, 0.0], "minutes": [100.0, 600.0, 20.0],
                           "poss_on": [400.0, 1600.0, 50.0], "team_poss": [8000.0, 8000.0, 8000.0],
                           "age": [24.0, 25.0, 21.0]})
    inputs = roles.player_season_inputs(counts)
    assert list(inputs.columns[-4:-1]) == feat.ROLE                    # then age_imputed
    assert list(roles.career_inputs(inputs, 2003, [1, 2]).columns) == feat.CAREER


def test_the_prior_can_read_what_a_tree_cannot_build():
    """A tree cannot form a ratio or a sum of two columns; every derived family is among the prior's inputs."""
    assert "season" not in feat.PRIOR_FEATURES, "a row pooled over twelve seasons has no season"
    for family in (feat.DERIVED, feat.RATIOS, feat.VS_LEAGUE, feat.SHOTQ):
        assert set(family) <= set(feat.PRIOR_FEATURES)
