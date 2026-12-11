"""Box Adj early in a season (src/openrapm/early_columns.py): the fade, the missed-games gap, the early weights fitted
beside a line held as fitted, and the switch that leaves a finished season on the shipped path."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from openrapm import early_columns as ec
from openrapm import rating_line as rl
from openrapm import second_prior as sp
from openrapm.settings import EARLY_COLUMN_SETS, PRODUCT, TEST

INPUT_SET = "context_and_types"                  # the smallest list that holds the twos
NAMES = list(sp.INPUT_SETS[INPUT_SET])
K = len(NAMES)
CHOSEN = ec.SETS["twos_and_missed_games"]


def test_the_fade_is_one_at_the_first_game_and_gone_from_three_quarters():
    assert ec.fade(0.0) == 1.0 and ec.fade(0.75) == 0.0 and ec.fade(1.0) == 0.0
    assert ec.fade(0.10) == pytest.approx(0.8667, abs=1e-4) and ec.fade(0.25) == pytest.approx(2 / 3)
    assert ec.fade(0.50) == pytest.approx(1 / 3)


def _stints() -> pd.DataFrame:
    """Team 1 plays 10 games of 100 offensive possessions: in games 0-4 player 9 is on for 60 of them, in games 5-9 he
    does not play; players 1-4 never sit.  Team 2 plays 4 games of 100; player 9 is on for 50 in two of them."""
    rows = []
    for game in range(10):
        fifth = 9 if game < 5 else 5
        rows.append(dict(game_id=f"a{game}", team_off=1, team_def=3, poss=60.0, o=[1, 2, 3, 4, fifth]))
        rows.append(dict(game_id=f"a{game}", team_off=1, team_def=3, poss=40.0, o=[1, 2, 3, 4, 5]))
    for game in range(4):
        rows.append(dict(game_id=f"b{game}", team_off=2, team_def=3, poss=50.0,
                         o=[21, 22, 23, 24, 9 if game < 2 else 25]))
        rows.append(dict(game_id=f"b{game}", team_off=2, team_def=3, poss=50.0, o=[21, 22, 23, 24, 25]))
    frame = pd.DataFrame([{key: value for key, value in row.items() if key != "o"} for row in rows])
    for place in range(5):
        frame[f"o{place + 1}"] = [row["o"][place] for row in rows]
        frame[f"d{place + 1}"] = 101 + place
    return frame


def test_the_gap_is_his_share_in_the_games_he_played_less_his_share_of_all_of_them():
    one_team = _stints()
    one_team = one_team[one_team.team_off == 1]
    gap = ec.missed_games_gap(one_team, "O")
    assert gap[9] == pytest.approx(300 / 500 - 300 / 1000)             # the docstring's example: +0.30
    assert gap[1] == pytest.approx(0.0) and gap[5] == pytest.approx(0.0)   # in every game, however much he played


def test_a_player_of_two_teams_gets_each_teams_gap_by_his_possessions_for_it():
    gap = ec.missed_games_gap(_stints(), "O")
    second = 100 / 200 - 100 / 400
    assert gap[9] == pytest.approx((0.30 * 300 + second * 100) / 400)


def test_the_gap_reads_the_end_it_is_asked_for():
    gap = ec.missed_games_gap(_stints(), "D")
    assert set(gap.index) == {101, 102, 103, 104, 105} and np.allclose(gap, 0.0)


def test_the_gap_goes_after_the_lines_inputs_and_is_zero_for_a_player_who_did_not_play():
    frame = pd.DataFrame({"box_prior": [1.0, 2.0, 3.0]}, index=[9, 1, 77])
    wide = ec.with_gap(frame, _stints()[lambda rows: rows.team_off == 1], "O")
    assert list(wide.columns) == ["box_prior", ec.GAP]
    assert wide.loc[9, ec.GAP] == pytest.approx(0.30) and wide.loc[77, ec.GAP] == 0.0


def _columns(seed: int, n_rows: int = 3000) -> np.ndarray:
    """Random columns in the layout `openrapm early-columns` writes: the two fitted parts, then each end's inputs and
    its gap."""
    return np.random.default_rng(seed).normal(0.0, 1.0, (n_rows, rl.FITTED_PARTS + 2 * (K + 1)))


def _sums(columns: np.ndarray, aim: np.ndarray) -> rl.RatingSums:
    return rl.RatingSums(Q=columns.T @ columns, c=columns.T @ aim, yy=float(aim @ aim), sw=float(len(aim)))


def test_the_faded_sums_are_the_sums_over_the_line_and_the_faded_columns():
    columns = _columns(0)
    aim = np.random.default_rng(1).normal(0.0, 1.0, len(columns))
    base = ec.base_positions(K)
    early = [position for _, _, position in ec.early_positions(NAMES, CHOSEN)]
    got = ec.faded_sums(_sums(columns, aim), 0.25, NAMES, CHOSEN)
    direct = _sums(np.column_stack([columns[:, base], ec.fade(0.25) * columns[:, early]]), aim)
    assert np.allclose(got.Q, direct.Q) and np.allclose(got.c, direct.c) and got.yy == direct.yy
    assert [(side, name) for side, name, _ in ec.early_positions(NAMES, CHOSEN)] == [
        ("O", "twos_made_per100"), ("O", "twos_missed_per100"), ("O", ec.GAP)]


def test_the_lines_own_columns_leave_the_gaps_out():
    base = ec.base_positions(K)
    assert len(base) == rl.FITTED_PARTS + 2 * K
    gaps = {rl.FITTED_PARTS + K, rl.FITTED_PARTS + 2 * K + 1}
    assert not gaps & set(base) and set(base) | gaps == set(range(rl.FITTED_PARTS + 2 * (K + 1)))


def test_columns_are_fitted_beside_a_line_whose_weights_are_held():
    rng = np.random.default_rng(3)
    x1 = rng.normal(0.0, 1.0, 20000)
    x2 = 0.8 * x1 + rng.normal(0.0, 1.0, 20000)
    aim = x1 + 0.5 * x2 + rng.normal(0.0, 0.5, 20000)
    sums = _sums(np.column_stack([x1, x2]), aim)
    assert rl.beside_held([sums], np.array([1.0]), 1e-4)[0] == pytest.approx(0.5, abs=0.02)
    # held at another weight, the added column takes what that leaves; a joint fit would have moved the first instead
    assert rl.beside_held([sums], np.array([0.0]), 1e-4)[0] > 0.9


def test_every_weight_ends_with_the_line_the_seasons_fit_gives():
    columns = _columns(4)[:, :rl.FITTED_PARTS + 2 * 3]
    aim = columns @ np.arange(1.0, columns.shape[1] + 1) + np.random.default_rng(5).normal(0.0, 1.0, len(columns))
    parts = [_sums(columns, aim)]
    line = rl.coefficients(parts, 5, 1e-4)
    every = rl.every_weight(parts, 1e-4)
    assert np.array_equal(every[rl.FITTED_PARTS:], np.concatenate([line["O"][0], line["D"][0]]))


def test_the_extended_line_adds_the_faded_weights_and_puts_the_gap_last():
    line = {side: np.tile(np.arange(float(K)), (6, 1)) for side in ("O", "D")}
    weights = {"O": {"twos_made_per100": -0.3, ec.GAP: 8.0}, "D": {}}
    wide = ec.extended_line(line, weights, 0.25, NAMES)
    at = NAMES.index("twos_made_per100")
    assert wide["O"].shape == (6, K + 1) and wide["D"].shape == (6, K + 1)
    assert np.allclose(wide["O"][:, at], at - 0.3 * 2 / 3) and np.allclose(wide["O"][:, K], 8.0 * 2 / 3)
    untouched = [column for column in range(K) if column != at]
    assert np.array_equal(wide["O"][:, untouched], line["O"][:, untouched])
    assert np.array_equal(wide["D"][:, :K], line["D"]) and np.all(wide["D"][:, K] == 0.0)
    assert np.array_equal(line["O"], np.tile(np.arange(float(K)), (6, 1)))        # the season's line is not changed


def _league(seasons, early=(-0.4, 0.3, 6.0), seed=10):
    """A line's sums and its season-so-far sums for `seasons`: the target is the line's columns at fixed weights, and
    in a season so far also fade(share) x `early` on made twos, missed twos and the offense's gap."""
    rng = np.random.default_rng(seed)
    beta = rng.normal(0.0, 1.0, rl.FITTED_PARTS + 2 * K)
    base = ec.base_positions(K)
    positions = [position for _, _, position in ec.early_positions(NAMES, CHOSEN)]
    grams, so_far = {}, {}
    for season in seasons:
        columns = _columns(1000 + season)
        aim = columns[:, base] @ beta + rng.normal(0.0, 1.0, len(columns))
        grams[season] = _sums(columns[:, base], aim)
        so_far[season] = []
        for share in (0.10, 0.25, 0.50):
            columns = _columns(int(2000 + season + 1000 * share))
            aim = (columns[:, base] @ beta + ec.fade(share) * (columns[:, positions] @ np.array(early))
                   + rng.normal(0.0, 1.0, len(columns)))
            so_far[season].append((share, _sums(columns, aim)))
    return grams, so_far


def test_the_early_weights_are_recovered_beside_the_line():
    seasons = list(range(2001, 2011))
    grams, so_far = _league(seasons)
    weights = sp.season_early_weights(grams, so_far, 2005, set(seasons), 1, 1e-4, 0, INPUT_SET, 8.0)
    assert weights["D"] == {} and list(weights["O"]) == ["twos_made_per100", "twos_missed_per100", ec.GAP]
    assert weights["O"]["twos_made_per100"] == pytest.approx(-0.4, abs=0.05)
    assert weights["O"]["twos_missed_per100"] == pytest.approx(0.3, abs=0.05)
    assert weights["O"][ec.GAP] == pytest.approx(6.0, abs=0.05)
    twos = sp.season_early_weights(grams, so_far, 2005, set(seasons), 1, 1e-4, 0, INPUT_SET, 8.0, "twos")
    assert list(twos["O"]) == ["twos_made_per100", "twos_missed_per100"]
    gap = sp.season_early_weights(grams, so_far, 2005, set(seasons), 1, 1e-4, 0, INPUT_SET, 8.0, "missed_games")
    assert list(gap["O"]) == [ec.GAP] and gap["D"] == {} and gap["O"][ec.GAP] == pytest.approx(6.0, abs=0.05)


def test_the_early_weights_never_read_the_rated_season_or_its_neighbors():
    seasons = list(range(2001, 2011))
    grams, so_far = _league(seasons)
    before = sp.season_early_weights(grams, so_far, 2005, set(seasons), 1, 1e-4, 0, INPUT_SET, 8.0)
    for season in (2004, 2005, 2006):
        so_far[season] = [(share, rl.RatingSums(Q=sums.Q * 9.0, c=-sums.c, yy=sums.yy, sw=sums.sw))
                          for share, sums in so_far[season]]
    assert sp.season_early_weights(grams, so_far, 2005, set(seasons), 1, 1e-4, 0, INPUT_SET, 8.0) == before
    product = sp.season_early_weights(grams, so_far, 2005, set(seasons), 0, 1e-4, 0, INPUT_SET, 8.0)
    assert product != before


def test_a_season_the_line_trains_on_without_season_so_far_sums_stops_the_fit():
    seasons = list(range(2001, 2011))
    grams, so_far = _league(seasons)
    del so_far[2002]
    with pytest.raises(ValueError, match="2002"):
        sp.season_early_weights(grams, so_far, 2005, set(seasons), 1, 1e-4, 0, INPUT_SET, 8.0)


def test_the_box_score_column_carries_the_early_part_and_box_adj_stays():
    frame = pd.DataFrame({sp.BOX: [1.0, -1.0, 2.0, 0.0], "own": [0.5, 0.5, -0.5, -0.5], "other": [1.0, -2.0, 0.5, 0.0]},
                         index=[10, 11, 12, 13])
    names = list(frame.columns)
    line = {"O": np.tile([2.0, 1.0, 0.5], (3, 1)), "D": np.tile([2.0, 1.0, 0.5], (3, 1))}
    first = {"O": np.tile([3.0, 0.5, 0.0], (3, 1)), "D": np.tile([3.0, 0.5, 0.0], (3, 1))}
    team_poss = pd.DataFrame({"player_id": [10, 11, 12, 13], "team": [1, 1, 2, 2],
                              "poss": [100.0, 300.0, 200.0, 200.0]})

    def split(frame, line, first):
        anchor = pd.Series(line["O"][0, 0] * frame[sp.BOX].to_numpy(), index=frame.index)
        values = sp.hold_team_totals(sp.second_priors(frame, line["O"], 2), anchor, team_poss)
        box_adj = pd.Series(sp.adjustments({"O": values.to_dict()}, {"O": frame}, {"O": line["O"]}, 2,
                                           {"O": first["O"]}, {"O": team_poss})["O"])
        return values, box_adj

    values, box_adj = split(frame, line, first)
    early = {"O": {"own": -0.6, ec.GAP: 4.0}, "D": {}}
    wide = frame.assign(**{ec.GAP: [0.3, 0.0, 0.0, 0.1]})
    early_values, early_box_adj = split(wide, ec.extended_line(line, early, 0.25, names),
                                        ec.extended_line(first, early, 0.25, names))
    assert not np.allclose(values, early_values)
    assert np.allclose(box_adj, early_box_adj)
    weight = team_poss.set_index("player_id").poss
    for ids in ([10, 11], [12, 13]):       # each team's total is still the line's box-score part's
        assert (values[ids] * weight[ids]).sum() == pytest.approx((early_values[ids] * weight[ids]).sum())


def _answers(values: dict) -> sp.BoosterAnswers:
    """One booster that answered `values` ({player_id: prior}) for every player."""
    ids = np.array(sorted(values))
    return sp.BoosterAnswers(player_ids=ids, values=np.array([[values[i]] for i in ids], dtype=float),
                             choice=np.zeros((len(ids), 1), dtype=int))


def test_a_season_so_far_is_rated_on_its_line_and_the_gap():
    stints = _stints()[lambda rows: rows.team_off == 1].reset_index(drop=True)
    ids = [1, 2, 3, 4, 5, 9, 101, 102, 103, 104, 105]
    box = {"O": {player: 0.1 * (player % 7) for player in ids}, "D": {player: 0.05 * (player % 5) for player in ids}}
    answers = {side: _answers(box[side]) for side in box}
    line = np.zeros((6, len(sp.INPUTS)))
    line[:, 0] = 2.0
    lines = {"O": line, "D": line}
    plain, _ = sp.season_second_priors(stints, answers, box, lines, 5, "held")
    wide = ec.extended_line(lines, {"O": {ec.GAP: 5.0}, "D": {}}, 0.0, list(sp.INPUTS))
    values, inputs = sp.season_second_priors(stints, answers, box, wide, 5, "held", missed_games_gap=True)
    assert list(inputs["O"].columns) == [*sp.INPUTS, ec.GAP] and list(inputs["D"].columns) == [*sp.INPUTS, ec.GAP]
    assert inputs["O"].loc[9, ec.GAP] == pytest.approx(0.30) and inputs["O"].loc[1, ec.GAP] == pytest.approx(0.0)
    moved = pd.Series(values["O"]) - pd.Series(plain["O"])
    # he gains 5 x 0.30 on a teammate who missed no game, and the team's total is what it was
    assert moved[9] - moved[1] == pytest.approx(1.5) and moved[1] == pytest.approx(moved[5])
    possessions = sp.team_possessions(stints, "O").set_index("player_id").poss
    assert (moved.reindex(possessions.index) * possessions).sum() == pytest.approx(0.0, abs=1e-9)
    assert pd.Series(values["D"]).sort_index().equals(pd.Series(plain["D"]).sort_index())
    with pytest.raises(ValueError, match="gap"):       # the gap without its weight, or the weight without the gap
        sp.season_second_priors(stints, answers, box, lines, 5, "held", missed_games_gap=True)
    with pytest.raises(ValueError, match="gap"):
        sp.season_second_priors(stints, answers, box, wide, 5, "held")


def test_the_shipped_setting_reads_the_missed_games_gap_alone():
    # experiment 146, adopted 2026-12-01: one early column, on the offense end
    assert PRODUCT.prior.early_columns == "est151a_so_far" == TEST.prior.early_columns
    assert PRODUCT.prior.early_columns_set == "missed_games" == TEST.prior.early_columns_set
    assert ec.SETS["missed_games"] == ec.EarlySet({"O": (), "D": ()}, ("O",))
    assert tuple(ec.SETS) == EARLY_COLUMN_SETS
    assert ec.FULL_SHARE == PRODUCT.ridge.held_scale_through      # both end where the line's own folds rate a season


def test_a_finished_season_never_reads_the_early_columns():
    from openrapm.commands import build
    seasons = list(range(2001, 2011))
    grams, so_far = _league(seasons)
    prior = replace(PRODUCT.prior, second_prior_inputs=INPUT_SET, early_columns="some_tag",
                    early_columns_set="twos_and_missed_games")
    settings = replace(PRODUCT, prior=prior)
    on = build.SecondPriorLines(grams, set(seasons), None, so_far)
    off = build.SecondPriorLines(grams, set(seasons), None)
    assert build.early_weights(2011, on, settings, 1.0) is None          # a finished season
    assert build.early_weights(2011, on, settings, 0.75) is None         # a season in progress from three quarters on
    assert build.early_weights(2011, off, settings, 0.10) is None        # no sums loaded, whatever the share
    assert set(build.early_weights(2011, on, settings, 0.10)["O"]) == {"twos_made_per100", "twos_missed_per100", ec.GAP}


def test_an_empty_setting_loads_no_season_so_far_sums():
    from openrapm.commands import build
    assert build.season_so_far_sums({"_root": ".", "paths": {}}, replace(PRODUCT.prior, early_columns="")) is None


def test_the_season_so_far_sums_read_back_and_other_inputs_are_refused(tmp_path):
    from openrapm.data import second_prior_files as files
    cfg = {"_root": str(tmp_path), "paths": {"outputs": str(tmp_path)}}
    with pytest.raises(SystemExit, match="early-columns"):
        files.load_early_sums(cfg, "so_far", NAMES)
    directory = files.early_directory(cfg, "so_far")
    directory.mkdir(parents=True)
    files.write_run(directory, {"inputs": NAMES, "folds": ["cut10", "cut25"], "seasons": [2019, 2020]})
    size = rl.FITTED_PARTS + 2 * (K + 1)
    for folds, share in (("cut10", 0.1), ("cut25", 0.25)):
        for season in (2019, 2020):
            sums = rl.RatingSums(Q=np.eye(size) * season, c=np.arange(float(size)), yy=3.0, sw=2.0)
            files.write_early_sums(files.early_sums_path(directory, folds, season), sums, share)
    loaded = files.load_early_sums(cfg, "so_far", NAMES)
    assert sorted(loaded) == [2019, 2020] and [share for share, _ in loaded[2020]] == [0.1, 0.25]
    assert np.array_equal(loaded[2020][0][1].Q, np.eye(size) * 2020) and loaded[2019][1][1].sw == 2.0
    with pytest.raises(SystemExit, match="inputs"):
        files.load_early_sums(cfg, "so_far", NAMES[:-1])
    files.early_sums_path(directory, "cut25", 2020).unlink()
    with pytest.raises(SystemExit, match="missing"):
        files.load_early_sums(cfg, "so_far", NAMES)
    narrow = rl.RatingSums(Q=np.eye(size - 2), c=np.zeros(size - 2), yy=3.0, sw=2.0)
    files.write_early_sums(files.early_sums_path(directory, "cut25", 2020), narrow, 0.25)
    with pytest.raises(SystemExit, match="columns"):
        files.load_early_sums(cfg, "so_far", NAMES)
