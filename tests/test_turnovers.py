"""TOvX, turnovers over expected (data/turnovers.py; the owner, 2026-12-29: "I want TOvX (turnovers vs expected)")."""
import numpy as np
import pandas as pd
import pytest

from openrapm import features as feat
from openrapm import second_prior as sp
from openrapm.data import turnovers as tv
from openrapm.settings import PRODUCT


def _panel(seasons=range(2001, 2009), players: int = 80, seed: int = 12) -> pd.DataFrame:
    """Made-up offense and defense rows whose turnovers follow assists and missed twos, plus each player's own part."""
    rng = np.random.default_rng(seed)
    own = rng.normal(scale=0.3, size=players)
    parts = []
    for season in seasons:
        counts = rng.normal(size=(players, len(tv.OFFENSE)))
        frame = pd.DataFrame(counts, columns=tv.OFFENSE).assign(
            player_id=np.arange(players) + 1000, season=season, possessions=rng.uniform(200, 5000, size=players))
        frame[tv.TURNOVERS] = 0.8 * frame.assists_per100 + 0.3 * frame.twos_missed_per100 + own
        parts += [frame.assign(side="O"), frame.assign(side="D", **{tv.TURNOVERS: 99.0})]
    return pd.concat(parts, ignore_index=True), own


def test_no_input_is_a_turnover_or_holds_one():
    assert len(tv.OFFENSE) == len(set(tv.OFFENSE)) == 31
    assert set(tv.OFFENSE) <= set(feat.SEASON_PANEL_COLUMNS)
    assert not [name for name in tv.OFFENSE if "turnover" in name or "offensive_foul" in name or "used_poss" in name]
    assert not set(tv.OFFENSE) & set(feat.DASHBOARD_RATES)       # touches less passes less shots are turnovers


def test_no_rating_reads_it():
    shipped = feat.FEATURE_SETS[PRODUCT.prior.feature_set]
    read = shipped["O"] + shipped["D"] + sp.INPUT_SETS[PRODUCT.prior.second_prior_inputs]
    assert not [name for name in read if "tovx" in str(name).lower()]


def test_it_takes_out_what_the_other_stats_say_and_leaves_his_own_part():
    panel, own = _panel()
    got = tv.turnovers_over_expected(panel, range(2001, 2009))
    assert len(got) == 80 * 8 and got.over_expected.notna().all()                    # the offense rows alone
    assert np.allclose(got.turnovers - got.expected, got.over_expected)
    his = got.groupby("player_id").over_expected.mean().to_numpy()
    assert np.corrcoef(his, own)[0, 1] > 0.95
    assert got.over_expected.std() < 0.5 * got.turnovers.std()


def test_his_own_group_his_season_and_its_neighbors_never_reach_his_expected_turnovers():
    """Player 1003 is in group 3.  Turnovers of his group in every season, and of everyone in 2004 to 2006, are changed;
    his 2005 expected turnovers stay, but for the season's average the changed rows move."""
    panel, _ = _panel()
    base = tv.turnovers_over_expected(panel, range(2001, 2009)).set_index(["player_id", "season"])
    moved = panel.copy()
    group = (moved.player_id % tv.GROUPS == 3) & ~moved.season.between(2004, 2006)
    for season, rows in moved[group & (moved.side == "O")].groupby("season"):
        noise = np.random.default_rng(season).normal(scale=5.0, size=len(rows))
        noise -= np.average(noise, weights=rows.possessions)                         # the season's average is as it was
        moved.loc[rows.index, tv.TURNOVERS] += noise
    near = moved.season.between(2004, 2006) & (moved.side == "O")
    moved.loc[near, tv.TURNOVERS] *= -3.0
    after = tv.turnovers_over_expected(moved, range(2001, 2009)).set_index(["player_id", "season"])
    assert after.expected[1003, 2005] == pytest.approx(base.expected[1003, 2005], abs=1e-9)
    assert abs(after.expected[1004, 2008] - base.expected[1004, 2008]) > 1e-3        # another group's model did move


def test_a_season_in_progress_is_rated_and_never_trained_on():
    panel, _ = _panel()
    finished = range(2001, 2008)
    base = tv.turnovers_over_expected(panel, finished).set_index(["player_id", "season"])
    assert base.over_expected.loc[pd.IndexSlice[:, 2008]].notna().all()
    noisy = panel.copy()
    current = noisy.season == 2008
    noisy.loc[current, tv.TURNOVERS] = np.random.default_rng(1).normal(scale=9.0, size=int(current.sum()))
    after = tv.turnovers_over_expected(noisy, finished).set_index(["player_id", "season"])
    for season in finished:
        assert np.array_equal(after.over_expected.loc[pd.IndexSlice[:, season]],
                              base.over_expected.loc[pd.IndexSlice[:, season]])
