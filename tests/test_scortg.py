"""ScoRtg, offense from relative TS% and TS attempts per 100 (data/scortg.py; the owner, 2026-12-31)."""
import pandas as pd
import pytest

from openrapm.data.scortg import scortg


def _game(player_id: int, fg2m=0, fg2_miss=0, fg3m=0, fg3_miss=0, ftm=0, ft_miss=0) -> dict:
    return dict(player_id=player_id, fg2m=fg2m, fg2_miss=fg2_miss, fg3m=fg3m, fg3_miss=fg3_miss, ftm=ftm,
                ft_miss=ft_miss, pts=2 * fg2m + 3 * fg3m + ftm)


def test_it_is_relative_ts_plus_attempts_per_100_minus_20_over_5():
    # player 1 over two games: 6 of 10 on twos, 12 points on 10 attempts, 60% true shooting; player 2: 40%.  League 50%
    box = pd.DataFrame([_game(1, fg2m=4, fg2_miss=1), _game(1, fg2m=2, fg2_miss=3), _game(2, fg2m=4, fg2_miss=6)])
    got = scortg(box, {1: 40.0, 2: 50.0})
    assert got == {1: pytest.approx((10 + 25 - 20) / 5), 2: pytest.approx((-10 + 20 - 20) / 5)}


def test_threes_and_free_throws_count():
    # 5 points on 2.88 attempts, and he is the whole league, so his relative TS% is 0
    box = pd.DataFrame([_game(1, fg3m=1, fg3_miss=1, ftm=2)])
    assert scortg(box, {1: 10.0})[1] == pytest.approx((28.8 - 20) / 5)


def test_a_player_without_an_attempt_or_possessions_has_none():
    box = pd.DataFrame([_game(1, fg2m=1), _game(2), _game(3, fg2m=1)])
    assert set(scortg(box, {1: 10.0, 2: 10.0})) == {1}
