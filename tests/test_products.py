"""Box Adj's products of two inputs and their own penalty (experiment 152)."""
import numpy as np
import pandas as pd
import pytest

from openrapm import early_columns as ec
from openrapm import rating_line as rl
from openrapm import second_prior as sp
from openrapm.data import second_prior_files as files
from openrapm.data.second_prior_files import read_rating_sums, write_rating_sums
from openrapm.settings import PRODUCT, SECOND_PRIOR_INPUTS

PRODUCTS = "context_types_no_age_no_body_estimate_team_zones_defence_only_matchups_products_centred"
BASE = sp.INPUT_SETS[sp.PRODUCT_BASE]


def _sums(matrix: np.ndarray, y: np.ndarray) -> rl.RatingSums:
    return rl.RatingSums(Q=matrix.T @ matrix, c=matrix.T @ y, yy=float(y @ y), sw=float(len(y)))


def test_the_list_is_the_shipped_one_and_every_product_of_two():
    assert sp.INPUT_SETS[PRODUCTS][:len(BASE)] == BASE
    assert len(sp.PRODUCT_NAMES) == len(set(sp.PRODUCT_NAMES)) == len(BASE) * (len(BASE) + 1) // 2
    assert PRODUCTS in sp.CENTRED_SETS and PRODUCTS in SECOND_PRIOR_INPUTS
    assert sp.reads_products(PRODUCTS) and not sp.reads_products(sp.PRODUCT_BASE) and not sp.reads_products(None)
    assert sp.heavy_columns(sp.PRODUCT_BASE) is None
    assert PRODUCT.prior.second_prior_inputs == PRODUCTS                 # adopted 2026-12-25
    # the Box score column reads his own stats alone, not their products
    assert sp.box_score_positions(PRODUCTS) == sp.box_score_positions(sp.PRODUCT_BASE)


def test_products_are_of_the_inputs_at_standard_deviation_one():
    frame = pd.DataFrame(0.0, index=pd.Index([4, 7, 9], name="player_id"), columns=BASE)
    frame["assists_per100"] = [2.0, 4.0, 6.0]
    frame["turnovers_per100"] = [1.0, 1.0, 4.0]
    out = sp.with_products(frame)
    assert list(out.columns) == sp.INPUT_SETS[PRODUCTS]
    pd.testing.assert_frame_equal(out[BASE], frame)
    assert out["assists_per100 x assists_per100"].tolist() == pytest.approx([1.5, 0.0, 1.5])
    assert out["assists_per100 x turnovers_per100"].tolist() == pytest.approx([1.5 ** 0.5 * 0.5 ** 0.5, 0.0, 3 ** 0.5])
    assert (out["steals_per100 x assists_per100"] if "steals_per100 x assists_per100" in out
            else out["assists_per100 x steals_per100"]).eq(0.0).all()


def test_an_extreme_input_is_held_at_three_standard_deviations():
    frame = pd.DataFrame(0.0, index=range(100), columns=BASE)
    frame.loc[0, "blocks_per100"] = 50.0
    assert sp.with_products(frame)["blocks_per100 x blocks_per100"].iloc[0] == pytest.approx(sp.PRODUCT_CAP ** 2)


def test_the_heavy_columns_get_their_own_ridge():
    rng = np.random.default_rng(152)
    matrix = rng.normal(size=(400, 6)) * np.array([1.0, 1.0, 2.0, 0.5, 1.0, 3.0])
    matrix[:, 4] = 0.0                                   # a column with no spread
    y = matrix @ np.array([1.0, 1.0, 0.5, 1.0, 0.0, 0.2]) + rng.normal(size=400)
    sums = [_sums(matrix[:150], y[:150]), _sums(matrix[150:], y[150:])]
    heavy = rl.HeavyColumns(columns=np.array([3, 5]), penalty=500.0)
    got = rl.every_weight(iter(sums), 1e-4, heavy=heavy)
    kept = [0, 1, 2, 3, 5]
    unit = matrix[:, kept] / np.sqrt((matrix[:, kept] ** 2).mean(axis=0))
    ridge = np.diag([1e-4, 1e-4, 1e-4, 1.0, 1.0])        # 500 x 2 columns / 1,000
    by_hand = np.linalg.solve(unit.T @ unit / 400 + ridge, unit.T @ y / 400)
    by_hand = by_hand / np.sqrt((matrix[:, kept] ** 2).mean(axis=0))
    assert got[kept] == pytest.approx(by_hand) and got[4] == 0.0
    # left out, a heavy column gets 0 and the rest are solved without it
    without = rl.every_weight(sums, 1e-4, left_out=[5], heavy=heavy)
    assert without[5] == 0.0 and not np.allclose(without[:4], got[:4])


def test_a_share_multiplies_the_heavy_columns_weights_and_no_other():
    """Experiment 155."""
    rng = np.random.default_rng(155)
    matrix = rng.normal(size=(400, 6))
    sums = [_sums(matrix, matrix @ np.array([1.0, 1.0, 0.5, 1.0, 0.0, 0.2]) + rng.normal(size=400))]
    at = np.array([3, 5])
    whole = rl.every_weight(sums, 1e-4, heavy=rl.HeavyColumns(columns=at, penalty=500.0))
    part = rl.every_weight(sums, 1e-4, heavy=rl.HeavyColumns(columns=at, penalty=500.0, scale=0.8))
    others = np.setdiff1d(np.arange(6), at)
    assert np.array_equal(part[others], whole[others])
    assert part[at] == pytest.approx(0.8 * whole[at]) and (whole[at] != 0.0).all()
    assert np.array_equal(rl.every_weight(sums, 1e-4, heavy=rl.HeavyColumns(at, 500.0, scale=1.0)), whole)


def test_the_products_share_is_the_settings_and_only_for_a_line_that_reads_them():
    whole, part = sp.heavy_columns(PRODUCTS), sp.heavy_columns(PRODUCTS, 0.8)
    assert whole.scale == 1.0 and part.scale == 0.8 and part.penalty == whole.penalty
    assert np.array_equal(whole.columns, part.columns)
    with pytest.raises(ValueError):
        sp.heavy_columns(sp.PRODUCT_BASE, 0.8)


def test_the_share_reaches_a_seasons_line_and_the_line_its_early_weights_stand_beside(monkeypatch):
    size = rl.FITTED_PARTS + 2 * len(sp.INPUT_SETS[PRODUCTS])
    empty = rl.RatingSums(np.zeros((1, 1)), np.zeros(1), 1.0, 1.0)
    grams = {season: empty for season in range(2008, 2016)}
    seen = []

    def solved(parts, *args):
        seen.append(args[-1].scale)
        return np.zeros(size)
    monkeypatch.setattr(sp, "missing_columns", lambda *args: [])
    monkeypatch.setattr(rl, "coefficients", solved)
    monkeypatch.setattr(rl, "every_weight", solved)
    monkeypatch.setattr(rl, "beside_held", lambda parts, held, penalty: np.zeros(1))
    for share in (1.0, 0.8):
        sp.season_coefficients(grams, 2012, set(grams), 1, 5, 1e-4, 0, 8.0, PRODUCTS, share)
        sp.season_early_weights(grams, {season: [(0.25, empty)] for season in grams}, 2012, set(grams), 1, 1e-4, 0,
                                PRODUCTS, 8.0, "missed_games", share)
    assert seen == [1.0, 1.0, 0.8, 0.8]


def test_the_folds_rate_at_the_share_their_boosters_were_saved_with(monkeypatch):
    """`openrapm folds` reads the share off the saved boosters' settings; a file from before the setting has none."""
    from openrapm.commands import within_season as ws
    record = {"nearest": 0, "half_life": 8.0}
    monkeypatch.setattr(ws, "second_prior_lines", lambda cfg, meta: ({}, 5, 1e-4, "held", record))
    monkeypatch.setattr(ws, "trainable", lambda cfg: type("Seasons", (), {"seasons": [2015]})())
    prior = {"second_prior": "poly152_line", "second_prior_inputs": PRODUCTS}
    assert ws.fold_lines({}, {"settings": {"prior": prior}}, False).product_share == 1.0
    assert ws.fold_lines({}, {"settings": {"prior": {**prior, "product_share": 0.8}}}, False).product_share == 0.8


def test_a_season_without_the_matchups_is_solved_without_their_products():
    names = sp.INPUT_SETS[PRODUCTS]
    size = rl.FITTED_PARTS + 2 * len(names)
    diagonal = np.ones(size)
    for name in sp.MATCHUP_DEFENCE:
        diagonal[rl.FITTED_PARTS + len(names) + names.index(name)] = 0.0
    own = rl.RatingSums(Q=np.diag(diagonal), c=np.zeros(size), yy=1.0, sw=1.0)
    out = sp.missing_columns({2015: own}, 2015, PRODUCTS)
    left = {([*names, *names])[at - rl.FITTED_PARTS] for at in out}
    assert left == {name for name in names if set(name.split(" x ")) & set(sp.MATCHUP_DEFENCE)}
    assert max(out) < size
    diagonal[:] = 1.0
    assert sp.missing_columns({2015: rl.RatingSums(np.diag(diagonal), np.zeros(size), 1.0, 1.0)}, 2015, PRODUCTS) == []


def test_large_sums_keep_their_q_in_a_file_of_its_own(tmp_path):
    rng = np.random.default_rng(1)
    for size in (40, 1200):
        matrix = rng.normal(size=(50, size))
        sums = _sums(matrix, rng.normal(size=50))
        path = tmp_path / f"sums_{size}.npz"
        write_rating_sums(path, sums)
        back = read_rating_sums(path)
        assert np.array_equal(back.Q, sums.Q) and np.array_equal(back.c, sums.c) and back.sw == sums.sw
        assert (tmp_path / f"sums_{size}_Q.npy").exists() == (size == 1200)


def test_large_season_so_far_sums_read_back_from_the_disk(tmp_path):
    cfg = {"_root": str(tmp_path), "paths": {"outputs": str(tmp_path)}}
    names = [f"input_{at}" for at in range(600)]
    size = rl.FITTED_PARTS + 2 * (len(names) + 1)
    directory = files.early_directory(cfg, "large")
    directory.mkdir(parents=True)
    files.write_run(directory, {"inputs": names, "folds": ["cut25"], "seasons": [2019]})
    rng = np.random.default_rng(2)
    sums = _sums(rng.normal(size=(40, size)), rng.normal(size=40))
    files.write_early_sums(files.early_sums_path(directory, "cut25", 2019), sums, 0.25)
    (share, back), = files.load_early_sums(cfg, "large", names)[2019]
    assert share == 0.25 and isinstance(back.Q, np.memmap) and np.array_equal(back.Q, sums.Q)
    faded = ec.faded_sums(back, 0.25, names, ec.SETS["missed_games"])
    gap = rl.FITTED_PARTS + len(names)
    assert faded.Q.shape == (size - 1, size - 1)                  # the line's columns and one early column
    assert faded.Q[-1, -1] == pytest.approx(sums.Q[gap, gap] * ec.fade(0.25) ** 2)
    assert faded.c[-1] == pytest.approx(sums.c[gap] * ec.fade(0.25))
