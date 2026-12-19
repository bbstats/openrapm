import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def creator():
    """(torch, usage_creator): check 170's model runs on torch, which the project's requirements leave out, so these
    tests skip where it is not installed, as on GitHub."""
    torch = pytest.importorskip("torch")
    from openrapm import usage_creator
    return torch, usage_creator


def _simulate(torch, usage_creator, rng, players, rows=3000, plays_per_row=30):
    """Plays from known numbers: lineups of 5 from 10 teammates, each row's 25 endings drawn from the model."""
    ids = players.index.to_numpy()
    lineup = np.array([np.sort(rng.choice(ids, 5, replace=False)) for _ in range(rows)])
    model = dict(players=players, league={"feed": -1.5, "fed": -2.0}, version="both")
    looked = usage_creator._looked_up(model, lineup, "cpu")
    league = {k: torch.tensor(v, dtype=torch.float64) for k, v in model["league"].items()}
    log_alone, log_pair, _ = usage_creator.log_chances(looked, league, "both")
    eye = np.eye(5, dtype=bool)
    pair_chances = np.where(eye, 0.0, np.exp(log_pair.numpy())).reshape(rows, 25)
    chances = np.concatenate([np.exp(log_alone.numpy()), pair_chances], axis=1)
    draws = np.array([rng.multinomial(plays_per_row, row / row.sum()) for row in chances]).astype(float)
    return dict(lineup=lineup, alone=draws[:, :5], pairs=draws[:, 5:].reshape(rows, 5, 5),
                game_id=np.array([str(i // 10) for i in range(rows)]))


def test_the_fit_tells_passer_created_from_shooter_created(creator):
    torch, usage_creator = creator
    rng = np.random.default_rng(1)
    ids = np.arange(1, 11)
    # players 1-3 create by passing, 4-6 create their own makes that still draw an assist, the rest in between
    players = pd.DataFrame({"create": rng.normal(0, 0.5, 10),
                            "feed": [2.0, 2.0, 2.0, -2.0, -2.0, -2.0, 0, 0, 0, 0],
                            "fed": [-2.0, -2.0, -2.0, 2.0, 2.0, 2.0, 0, 0, 0, 0],
                            "catch": rng.normal(0, 0.5, 10), "credit": rng.normal(0, 0.5, 10)},
                           index=pd.Index(ids, name="player_id"))
    data = _simulate(torch, usage_creator, rng, players)
    test = _simulate(torch, usage_creator, rng, players, rows=1000)
    both = usage_creator.fit(data, "both", ridge=0.1)
    shares = usage_creator.passer_shares(both, data)["players"].set_index("player_id")
    # passers' assists are mostly their own creation; self-creators' assisted makes are mostly their own too
    assert shares.loc[[1, 2, 3], "x_as_passer"].mean() > shares.loc[[4, 5, 6], "x_as_passer"].mean() + 0.2
    assert shares.loc[[4, 5, 6], "x_as_shooter"].mean() < shares.loc[[1, 2, 3], "x_as_shooter"].mean()
    # the version that allows both scores better on plays it never saw than either one-story version
    held = {version: usage_creator.score(usage_creator.fit(data, version, ridge=0.1), test)["per_play"]
            for version in usage_creator.VERSIONS}
    assert held["both"] > held["passer"] and held["both"] > held["shooter"]


def test_the_chances_add_to_one(creator):
    torch, usage_creator = creator
    rng = np.random.default_rng(2)
    players = pd.DataFrame({name: rng.normal(0, 1, 7) for name in usage_creator.PLAYER_PARAMETERS},
                           index=pd.Index(np.arange(7), name="player_id"))
    lineup = np.array([np.sort(rng.choice(7, 5, replace=False)) for _ in range(20)])
    for version in usage_creator.VERSIONS:
        model = dict(players=players, league={"feed": -1.0, "fed": -1.0}, version=version)
        league = {k: torch.tensor(v, dtype=torch.float64) for k, v in model["league"].items()}
        log_alone, log_pair, _ = usage_creator.log_chances(usage_creator._looked_up(model, lineup, "cpu"), league,
                                                           version)
        eye = np.eye(5, dtype=bool)
        total = np.exp(log_alone.numpy()).sum(1) + np.where(eye, 0.0, np.exp(log_pair.numpy())).sum((1, 2))
        assert np.allclose(total, 1.0)
