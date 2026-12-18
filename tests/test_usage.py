import numpy as np
import pandas as pd

from openrapm import usage


def test_fit_recovers_scores_on_one_team():
    rng = np.random.default_rng(0)
    true = {1: 1.0, 2: 0.5, 3: 0.0, 4: -0.5, 5: -1.0, 6: 0.2, 7: -0.2}
    ids = np.array(list(true))
    lineups = np.array([np.sort(rng.choice(ids, 5, replace=False)) for _ in range(4000)])
    weight = np.exp(np.vectorize(true.get)(lineups))
    chance = weight / weight.sum(1, keepdims=True)
    used = np.array([rng.multinomial(20, row) for row in chance]).astype(float)
    got = usage.fit(lineups, used, ridge=0.01).set_index("player_id").loc[ids, "score"].to_numpy()
    want = np.array(list(true.values()))
    # one team: only differences between its players are identified, so compare around the mean
    assert np.allclose(got - got.mean(), want - want.mean(), atol=0.05)


def test_average_player_is_twenty_percent():
    shares = usage.usage_with_average(np.array([0.0, 0.0, 0.0]), np.array([100, 200, 300]))
    assert np.allclose(shares, 0.2)


def test_plays_average_zeroes_each_team():
    table = pd.DataFrame({"score": [1.0, 0.0, 2.0, 4.0], "plays_on_floor": [100, 300, 100, 100],
                          "team_id": [1, 1, 2, 2]})
    shifted = usage.plays_average(table)
    assert np.allclose(shifted.to_numpy(), [0.75, -0.25, -1.0, 1.0])
