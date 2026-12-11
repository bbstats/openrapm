"""Box Adj's two matchup inputs on the defense end alone (experiment 147; the owner, 2026-12-08: "Test both inputs
(Recommended)"): how much more his own man creates than the average attacker of the fives he defended against, and the
turnovers his attackers committed against him over what their rates against everyone else expect.

Team 10 (players 1, 2, 3, 8, 9) and team 20 (players 4, 5, 6, 11, 12) play game G1; player 11 has no self-creation
value (no offense row), so he is left out of every average.
"""
import numpy as np
import pandas as pd
import pytest

from openrapm import second_prior as sp
from openrapm.data import matchups
from openrapm.data.matchups import (
    guarded_self_creation,
    matchup_defence_inputs,
    matchup_pairs,
    stint_ends,
    turnovers_forced,
)
from openrapm.design import AWAY_SLOTS, HOME_SLOTS
from openrapm.settings import PRODUCT, SECOND_PRIOR_INPUTS
from openrapm.swap_test import DEF, OFF

WITHOUT = "context_types_no_age_team_zones_defence_only_centred"
MATCHUPS = "context_types_no_age_team_zones_defence_only_matchups_centred"
GUARDED, TURNOVERS = sp.MATCHUP_DEFENCE
G1, G2 = "0022300001", "0022300002"
TEN, TWENTY = (1, 2, 3, 8, 9), (4, 5, 6, 11, 12)
CREATION = pd.Series({1: 20.0, 2: 10.0, 3: 5.0, 8: 3.0, 9: 2.0, 4: 18.0, 5: 12.0, 6: 3.0, 12: 7.0})
# (attacking team, attacker, defender, matchup possessions, turnovers) of game G1
PAIRS = [(10, 1, 4, 30.0, 3), (10, 2, 4, 10.0, 0), (10, 2, 5, 20.0, 1), (10, 3, 6, 25.0, 2),
         (20, 4, 1, 40.0, 2), (20, 11, 1, 10.0, 1)]


def _pairs(rows=PAIRS, game=G1) -> pd.DataFrame:
    return pd.DataFrame([(game, *row) for row in rows],
                        columns=["game_id", "attacker_team_id", "attacker_id", "defender_id", "matchup_possessions",
                                 "matchup_turnovers"])


def _stints(rows: list) -> pd.DataFrame:
    """Stint rows from (game, offensive five, defensive five, possessions)."""
    return pd.DataFrame([{"game_id": game, "poss": float(poss), **dict(zip(OFF, five_o)), **dict(zip(DEF, five_d))}
                         for game, five_o, five_d, poss in rows])


def _write_game(folder, game: str, rows) -> None:
    """One game's matchup box score as the league's answer is cached, the columns read here among others."""
    pd.DataFrame({"gameId": game, "teamId": [row[0] for row in rows], "personIdOff": [row[1] for row in rows],
                  "personIdDef": [row[2] for row in rows], "partialPossessions": [row[3] for row in rows],
                  "matchupTurnovers": [row[4] for row in rows],
                  "playerPoints": 0}).to_parquet(folder / f"{game}.parquet")


def _cfg(tmp_path, monkeypatch) -> dict:
    monkeypatch.setattr(matchups, "in_progress", lambda cfg: (2027,))
    return {"_root": str(tmp_path), "paths": {"raw": str(tmp_path / "raw")}}


def test_the_list_is_the_one_before_and_the_two():
    assert sp.INPUT_SETS[MATCHUPS] == [*sp.INPUT_SETS[WITHOUT], "attackers_guarded_self_creation_over_faced_per100",
                                       "matchup_turnovers_forced_per100"]
    assert MATCHUPS in sp.CENTRED_SETS and MATCHUPS in SECOND_PRIOR_INPUTS
    assert sp.reads_matchup_defence(MATCHUPS) and sp.reads_defence_only(MATCHUPS)
    assert not sp.reads_matchup_defence(WITHOUT) and not sp.reads_matchup_defence(None)
    # shipped from experiment 149, adopted 2026-12-09, until experiment 151, 2026-12-11, whose list reads the two too
    assert sp.reads_matchup_defence(PRODUCT.prior.second_prior_inputs)
    # both count as his own stats, as experiment 143's two do: the Detail view's Box score column would carry them
    own = [sp.INPUT_SETS[MATCHUPS][at] for at in sp.box_score_positions(MATCHUPS)]
    assert own[-2:] == sp.MATCHUP_DEFENCE


def test_guarded_is_the_weighted_average_of_his_attackers():
    guarded = guarded_self_creation(_pairs(), CREATION)
    assert guarded[4] == pytest.approx((30 * 20.0 + 10 * 10.0) / 40)       # 17.5
    assert guarded[5] == pytest.approx(10.0) and guarded[6] == pytest.approx(5.0)
    assert guarded[1] == pytest.approx(18.0), "attacker 11 has no value: his 10 possessions are left out"
    only_unknown = _pairs([(20, 11, 1, 10.0, 1)])
    assert 1 not in guarded_self_creation(only_unknown, CREATION).index, "no pair left, no value"
    # the docstring's example
    example = _pairs([(10, 1, 4, 300.0, 0), (10, 2, 4, 100.0, 0)])
    assert guarded_self_creation(example, pd.Series({1: 12.0, 2: 4.0}))[4] == pytest.approx(10.0)


def test_faced_is_the_average_attacker_of_the_fives_he_defended_against():
    # the docstring's example: 60 possessions against a five averaging 9.0 and 40 against one averaging 6.5
    nine = pd.Series({1: 9.0, 2: 9.0, 3: 9.0, 8: 9.0, 9: 9.0, 21: 6.5, 22: 6.5, 23: 6.5, 24: 6.5, 25: 6.5})
    faced = sp.faced_self_creation(_stints([(G1, TEN, TWENTY, 60), (G1, (21, 22, 23, 24, 25), TWENTY, 40)]), nine)
    assert faced[4] == pytest.approx(8.0) and set(faced.index) == set(TWENTY)
    # team 20's five holds 11, who has no value: the mean of the other four, (18 + 12 + 3 + 7) / 4
    both = _stints([(G1, TEN, TWENTY, 50), (G1, TWENTY, TEN, 50)])
    faced = sp.faced_self_creation(both, CREATION)
    assert faced[4] == pytest.approx((20 + 10 + 5 + 3 + 2) / 5) and faced[1] == pytest.approx(10.0)
    # a five with no value at all is left out, and so is a defender with no row left
    unknown = _stints([(G1, (31, 32, 33, 34, 35), TWENTY, 80), (G1, TEN, TWENTY, 20)])
    assert sp.faced_self_creation(unknown, CREATION)[4] == pytest.approx(8.0)
    assert sp.faced_self_creation(unknown.iloc[:1], CREATION).empty


def test_turnovers_forced_are_over_the_attackers_rates_against_everyone_else():
    """The docstring's pair: attacker 1 has 5 turnovers on 40 matchup possessions against defender 4 and 8 on 110
    against defender 5; attacker 2's 57 on 850 against defender 6 put the league at 70 / 1000 = 0.07."""
    pairs = _pairs([(10, 1, 4, 40.0, 5), (10, 1, 5, 110.0, 8), (10, 2, 6, 850.0, 57)])
    over = {4: 5 - 40 * (8 + 50 * 0.07) / (110 + 50),       # +2.125
            5: 8 - 110 * (5 + 50 * 0.07) / (40 + 50),       # his rate against everyone else is the 5 on 40
            6: 57 - 850 * 0.07}                             # no one else guarded him: the league's rate
    assert over[4] == pytest.approx(2.125) and over[6] == pytest.approx(-2.5)
    # one game each, so no defender has two halves: the pad is FALLBACK_PAD (50), toward the three's own average
    season = sum(over.values()) / 1000.0
    forced = turnovers_forced(pairs)
    for defender, weight in ((4, 40.0), (5, 110.0), (6, 850.0)):
        assert forced[defender] == pytest.approx(100.0 * (over[defender] + 50.0 * season) / (weight + 50.0))
    assert list(forced.index) == [4, 5, 6] and forced.index.name == "player_id"
    assert 100 * over[4] / 40 == pytest.approx(5.3125), "the docstring's +5.3 per 100 unpadded"


def test_the_inputs_come_from_the_stints_games_and_read_no_other_game(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path, monkeypatch)
    folder = matchups.matchup_folder(cfg, 2024)
    folder.mkdir(parents=True)
    _write_game(folder, G1, PAIRS)
    # a second game where defender 4 guards the weakest creator and forces six turnovers
    _write_game(folder, G2, [(10, 9, 4, 50.0, 6), (20, 4, 1, 40.0, 0)])
    # a game the league answered with no pairs: the five columns alone, no rows
    pd.DataFrame(columns=["gameId", "teamId", "personIdOff", "personIdDef",
                          "partialPossessions"]).to_parquet(folder / "0022300003.parquet")
    offence = pd.DataFrame({"player_id": CREATION.index, "self_creation_per100": CREATION.to_numpy()})
    one = _stints([(G1, TEN, TWENTY, 50), (G1, TWENTY, TEN, 50)])
    out = matchup_defence_inputs(cfg, 2024, one, offence)
    assert list(out.columns) == sp.MATCHUP_DEFENCE and out.index.name == "player_id"
    # defender 4: his attackers average 17.5, the five he defended against (20 + 10 + 5 + 3 + 2) / 5 = 8.0
    assert out.loc[4, GUARDED] == pytest.approx(17.5 - 8.0)
    assert out.loc[1, GUARDED] == pytest.approx(18.0 - 10.0)
    assert out.loc[4, TURNOVERS] == pytest.approx(turnovers_forced(_pairs())[4])
    pairs, read = matchup_pairs(cfg, 2024, [G1], turnovers=True)
    assert read == {G1} and pairs.matchup_turnovers.tolist() == [3, 0, 1, 2, 2, 1]
    # the second game changes his numbers only when its stints are handed in
    two = pd.concat([one, _stints([(G2, TEN, TWENTY, 50), (G2, TWENTY, TEN, 50)])], ignore_index=True)
    with_second = matchup_defence_inputs(cfg, 2024, two, offence)
    assert with_second.loc[4, GUARDED] == pytest.approx((30 * 20.0 + 10 * 10.0 + 50 * 2.0) / 90 - 8.0)
    assert with_second.loc[4, TURNOVERS] != pytest.approx(out.loc[4, TURNOVERS])
    # the game with no pairs is read and adds no pair; its stints still count among the fives he defended against
    empty = pd.concat([one, _stints([("0022300003", (1, 1, 1, 1, 1), TWENTY, 50)])], ignore_index=True)
    assert matchup_defence_inputs(cfg, 2024, empty, offence).loc[4, GUARDED] == pytest.approx(17.5 - (8.0 + 20.0) / 2)


def test_a_season_before_the_matchup_box_scores_has_no_rows_and_a_missing_folder_stops_the_run(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path, monkeypatch)
    offence = pd.DataFrame({"player_id": CREATION.index, "self_creation_per100": CREATION.to_numpy()})
    stints = _stints([(G1, TEN, TWENTY, 50)])
    before = matchup_defence_inputs(cfg, 2017, stints, offence)
    assert before.empty and list(before.columns) == sp.MATCHUP_DEFENCE
    with pytest.raises(FileNotFoundError, match="openrapm data matchup-games"):
        matchup_defence_inputs(cfg, 2024, stints, offence)
    # a file with pairs and no turnovers is not the league's answer
    folder = matchups.matchup_folder(cfg, 2025)
    folder.mkdir(parents=True)
    pd.DataFrame({"gameId": G1, "teamId": [10], "personIdOff": [1], "personIdDef": [4],
                  "partialPossessions": [12.5]}).to_parquet(folder / f"{G1}.parquet")
    with pytest.raises(ValueError, match="matchupTurnovers"):
        matchup_defence_inputs(cfg, 2025, stints, offence)


def test_self_creation_is_built_from_the_raw_rates_when_the_rows_lack_it(tmp_path, monkeypatch):
    """The season panel holds the raw rates, a fold's players file the number: both give the same inputs."""
    from openrapm.features import CREATION as CREATION_NAME
    from openrapm.features import UNCENTRED_RATES, add_features
    cfg = _cfg(tmp_path, monkeypatch)
    folder = matchups.matchup_folder(cfg, 2024)
    folder.mkdir(parents=True)
    _write_game(folder, G1, PAIRS)
    rng = np.random.default_rng(147)
    ids = [*TEN, *(player for player in TWENTY if player != 11)]
    raw = pd.DataFrame(rng.uniform(1.0, 8.0, size=(len(ids), len(UNCENTRED_RATES))), columns=UNCENTRED_RATES)
    raw.insert(0, "player_id", ids)
    built = add_features(raw.copy(), CREATION_NAME)[["player_id", *CREATION_NAME]]
    stints = _stints([(G1, TEN, TWENTY, 50), (G1, TWENTY, TEN, 50)])
    from_raw = matchup_defence_inputs(cfg, 2024, stints, raw)
    from_built = matchup_defence_inputs(cfg, 2024, stints, built)
    pd.testing.assert_frame_equal(from_raw, from_built)
    assert "self_creation_per100" not in raw.columns, "the rows handed in are left as they were"


def test_offense_end_reads_zero_and_defense_end_the_numbers():
    rng = np.random.default_rng(147)
    index = pd.Index([3, 5, 8, 13], name="player_id")
    context = pd.DataFrame(rng.normal(size=(4, len(sp.CONTEXT))), index=index, columns=sp.CONTEXT)
    types = pd.DataFrame(rng.normal(size=(4, len(sp.TYPES))), index=index, columns=sp.TYPES)
    box = {side: dict(zip(index, rng.normal(size=4))) for side in ("O", "D")}
    names = [*sp.ALL_TEAM_RATES, *sp.ZONE_RATES]
    rates = {side: pd.DataFrame(rng.normal(size=(4, len(names))), index=index, columns=names) for side in ("O", "D")}
    defence_only = pd.DataFrame({"off_rebound_share": [0.10, 0.02, 0.05, 0.07],
                                 "close_game_share_over_share": [0.03, -0.01, 0.0, 0.01]}, index=index)
    numbers = pd.DataFrame({GUARDED: [2.5, -1.0, np.nan], TURNOVERS: [0.4, -0.2, 0.1]},
                           index=pd.Index([3, 5, 8], name="player_id"))
    new = sp.side_inputs(box, context, types, MATCHUPS, rates, defence_only, numbers)
    shipped = sp.side_inputs(box, context, types, WITHOUT, rates, defence_only)
    for side in ("O", "D"):
        assert list(new[side].columns) == sp.INPUT_SETS[MATCHUPS]
        assert new[side][sp.INPUT_SETS[WITHOUT]].equals(shipped[side])      # every other input as without the two
    assert (new["O"][sp.MATCHUP_DEFENCE] == 0.0).all().all()
    assert new["D"].loc[3, GUARDED] == pytest.approx(2.5) and new["D"].loc[5, TURNOVERS] == pytest.approx(-0.2)
    # player 8 has turnovers and no guarded value, player 13 neither: each at the mean of those who have one
    assert new["D"].loc[8, GUARDED] == pytest.approx(0.75) and new["D"].loc[13, GUARDED] == pytest.approx(0.75)
    assert new["D"].loc[13, TURNOVERS] == pytest.approx(0.1)
    with pytest.raises(ValueError, match="none were given"):
        sp.side_inputs(box, context, types, MATCHUPS, rates, defence_only)
    # a season before the matchup box scores: no rows, so everyone reads 0 on both ends
    nobody = pd.DataFrame(columns=sp.MATCHUP_DEFENCE, index=pd.Index([], dtype=np.int64, name="player_id"),
                          dtype=float)
    before = sp.side_inputs(box, context, types, MATCHUPS, rates, defence_only, nobody)
    assert (before["D"][sp.MATCHUP_DEFENCE] == 0.0).all().all()
    assert before["D"][sp.INPUT_SETS[WITHOUT]].equals(shipped["D"])


def test_faced_by_game_is_the_same_average_over_each_game_apart():
    # the docstring's example in two games: 9.0 in the first, 6.5 in the second, 8.0 over both
    nine = pd.Series({1: 9.0, 2: 9.0, 3: 9.0, 8: 9.0, 9: 9.0, 21: 6.5, 22: 6.5, 23: 6.5, 24: 6.5, 25: 6.5})
    stints = _stints([(G1, TEN, TWENTY, 60), (G2, (21, 22, 23, 24, 25), TWENTY, 40)])
    by_game = sp.faced_self_creation(stints, nine, by_game=True)
    assert by_game.index.names == ["player_id", "game_id"] and len(by_game) == 10
    assert by_game[(4, G1)] == pytest.approx(9.0) and by_game[(4, G2)] == pytest.approx(6.5)
    assert sp.faced_self_creation(stints, nine)[4] == pytest.approx(8.0), "over both games, as before"


def _season_of_bins(rng) -> tuple:
    """36 players in six bins of matchup possessions (5 to 5,000), one row a game: the six in the lowest bin hold 60
    possessions between them and 3 counts, a wild 0.05 a possession where everyone else is near 0."""
    weights = np.repeat([10.0, 40.0, 150.0, 500.0, 1500.0, 5000.0], 6) * rng.uniform(0.9, 1.1, 36)
    weights[:6] = 10.0
    counts = rng.normal(0.0, 0.002, 36) * weights
    counts[:6] = 0.5
    return counts, weights


def test_a_bin_of_a_handful_of_plays_is_padded_toward_the_seasons_average():
    """Experiment 149: the lowest bin's average is 3 counts on 60 possessions, 0.05, and with the group pad its target
    is the season's average, all but whole; a bin of thousands of possessions keeps its own."""
    counts, weights = _season_of_bins(np.random.default_rng(149))
    present = weights > 0
    season = counts.sum() / weights.sum()
    as_counted = matchups._bin_targets(counts, weights, present)
    assert as_counted[:6] == pytest.approx(0.05), "experiment 147 as built: the handful of plays is the target"
    # no reading of the noise: every bin is padded with K_MAX (100,000 possessions) of the season's average
    padded = matchups._bin_targets(counts, weights, present, noise=np.nan)
    assert padded[:6] == pytest.approx((60 * 0.05 + 1e5 * season) / (60 + 1e5))
    assert abs(padded[0] - season) < 0.0001
    top = weights >= 4000
    held = weights[top].sum()
    assert padded[top] == pytest.approx((counts[top].sum() + 1e5 * season) / (held + 1e5))
    # with a noise reading the pad is box_rates.group_k's: the lowest bin still lands within a hair of the season's
    noisy = matchups._bin_targets(counts, weights, present, noise=250.0)
    assert abs(noisy[0] - season) < 0.005 and abs(noisy[0] - season) < abs(as_counted[0] - season) / 10
    assert np.isfinite(noisy).all() and len(set(np.round(noisy[:6], 12))) == 1


def test_padded_average_with_the_group_pad_moves_only_through_the_targets():
    counts, weights = _season_of_bins(np.random.default_rng(149))
    player, game = np.arange(36), np.zeros(36, dtype=int)          # one game each: the pad k is FALLBACK_PAD
    present = weights > 0
    first = matchups.padded_average(player, game, counts, weights, 36)
    group = matchups.padded_average(player, game, counts, weights, 36, group=True)
    for out, targets in ((first, matchups._bin_targets(counts, weights, present)),
                         (group, matchups._bin_targets(counts, weights, present, noise=np.nan))):
        assert out == pytest.approx((counts + 50.0 * targets) / (weights + 50.0))
    assert first[0] == pytest.approx(0.05) and abs(group[0]) < 0.01, "a 10-possession player: 0.05 as built, near 0"
    assert np.abs(group[30:] - first[30:]).max() < 1e-4, "a player of thousands of possessions does not move"
    assert matchups.padded_average(player, game, counts, weights, 36, pad=0.0, group=True) == pytest.approx(
        counts / weights), "a pad k of 0 is the number as counted"


def test_harder_cover_is_padded_when_the_config_says_so_and_as_built_otherwise(tmp_path, monkeypatch):
    """Experiment 149.  Game G1: defender 4 guards attackers averaging 17.5 over 40 matchup possessions against fives
    averaging 8.0, 40 x 9.5 = 380; defender 5, 20 x (10 - 8) = 40; defender 6, 25 x (5 - 8) = -75; defender 1,
    40 x (18 - 10) = 320.  The four hold 125 matchup possessions and 665, so the season's average is 5.32; with one
    game each the pad k is FALLBACK_PAD, 50, and with four players there are no bins."""
    cfg = _cfg(tmp_path, monkeypatch)
    folder = matchups.matchup_folder(cfg, 2024)
    folder.mkdir(parents=True)
    _write_game(folder, G1, PAIRS)
    # a second game, read only when its stints are handed in: defender 4 spends 50 matchup possessions on the weakest
    # creator against the same five
    _write_game(folder, G2, [(10, 9, 4, 50.0, 6), (20, 4, 1, 40.0, 0)])
    offence = pd.DataFrame({"player_id": CREATION.index, "self_creation_per100": CREATION.to_numpy()})
    stints = _stints([(G1, TEN, TWENTY, 50), (G1, TWENTY, TEN, 50)])
    as_built = matchup_defence_inputs(cfg, 2024, stints, offence)
    assert as_built.loc[4, GUARDED] == pytest.approx(9.5)
    pd.testing.assert_frame_equal(as_built, matchup_defence_inputs(
        {**cfg, "matchup_defence_few_possessions": "as_counted"}, 2024, stints, offence))
    padded = matchup_defence_inputs({**cfg, "matchup_defence_few_possessions": "padded"}, 2024, stints, offence)
    assert list(padded.columns) == sp.MATCHUP_DEFENCE and padded.index.name == "player_id"
    assert padded.loc[4, GUARDED] == pytest.approx((380 + 50 * 5.32) / (40 + 50))      # 7.18, from 9.5
    assert padded.loc[1, GUARDED] == pytest.approx((320 + 50 * 5.32) / (40 + 50))
    assert padded.loc[6, GUARDED] == pytest.approx((-75 + 50 * 5.32) / (25 + 50))
    # four defenders make no bins, so the turnovers' target is the season's average either way; the padded frame has
    # the defenders with pairs alone, where the first also carries an empty row for a defender the stints name
    assert list(padded.index) == [1, 4, 5, 6]
    pd.testing.assert_series_equal(padded[TURNOVERS], as_built[TURNOVERS].reindex(padded.index))
    pairs, _ = matchup_pairs(cfg, 2024, [G1], turnovers=True)
    counted = matchups.guarded_over_faced(pairs, stints, CREATION, pad=0.0)
    assert counted[4] == pytest.approx(9.5) and counted[1] == pytest.approx(8.0), "a pad k of 0: experiment 147's"
    # with the second game: (380 + 50 x (2 - 8)) / 90 as counted, each game's fives weighted by his matchup
    # possessions in it
    two = pd.concat([stints, _stints([(G2, TEN, TWENTY, 50), (G2, TWENTY, TEN, 50)])], ignore_index=True)
    pairs, _ = matchup_pairs(cfg, 2024, [G1, G2], turnovers=True)
    assert matchups.guarded_over_faced(pairs, two, CREATION, pad=0.0)[4] == pytest.approx((380 + 50 * -6.0) / 90)
    with pytest.raises(ValueError, match="matchup_defence_few_possessions"):
        matchup_defence_inputs({**cfg, "matchup_defence_few_possessions": "yes"}, 2024, stints, offence)


def _stored(rows: list) -> pd.DataFrame:
    """Stints as they are stored, from (game, home five, away five, home possessions, away possessions)."""
    return pd.DataFrame([{"game_id": game, **dict(zip(HOME_SLOTS, home)), **dict(zip(AWAY_SLOTS, away)),
                          "poss_h": float(poss_h), "poss_a": float(poss_a)}
                         for game, home, away, poss_h, poss_a in rows])


def test_stint_ends_are_one_row_per_stint_and_end_that_had_possessions():
    # the docstring's example: 3 and 2 possessions give two rows, 1 and 0 the home end alone
    ends = stint_ends(_stored([(G1, TEN, TWENTY, 3, 2), (G1, TEN, TWENTY, 1, 0)]))
    assert list(ends.columns) == ["game_id", "poss", *OFF, *DEF]
    assert ends.poss.tolist() == [3.0, 1.0, 2.0] and set(ends.game_id) == {G1}
    assert ends[OFF].to_numpy().tolist() == [list(TEN), list(TEN), list(TWENTY)]
    assert ends[DEF].to_numpy().tolist() == [list(TWENTY), list(TWENTY), list(TEN)]
    # the fives he defended against read the same from these rows as from the rows Box Adj hands in
    box_adj = _stints([(G1, TEN, TWENTY, 3), (G1, TEN, TWENTY, 1), (G1, TWENTY, TEN, 2)])
    pd.testing.assert_series_equal(sp.faced_self_creation(ends, CREATION), sp.faced_self_creation(box_adj, CREATION))


def test_the_season_panel_holds_the_two_and_their_shuffled_copies_only_when_the_config_says_so(tmp_path, monkeypatch):
    """Experiment 148, the box-score prior offered what Box Adj was: the panel's two columns are the numbers
    `matchup_defence_inputs` gives for the same games, on both of a player's rows, and the copies the same values moved
    among the players who have one.  Without the config key all four are missing and no file is read."""
    from openrapm.data import panel
    from openrapm.features import MATCHUP_DEFENCE_GAME_INPUTS, MATCHUP_DEFENCE_PLACEBO, UNCENTRED_RATES
    cfg = _cfg(tmp_path, monkeypatch)
    names = MATCHUP_DEFENCE_GAME_INPUTS + MATCHUP_DEFENCE_PLACEBO
    ids = [*TEN, *TWENTY]
    raw = pd.DataFrame(np.random.default_rng(148).uniform(1.0, 8.0, size=(len(ids), len(UNCENTRED_RATES))),
                       columns=UNCENTRED_RATES)
    rows = pd.concat([raw.assign(side=side, player_id=ids, possessions=100.0) for side in ("O", "D")],
                     ignore_index=True)
    rows.loc[(rows.side == "O") & (rows.player_id == 11), "possessions"] = 0.0   # no offense: no self-creation value
    stored = _stored([(G1, TEN, TWENTY, 50, 50), (G1, TEN, TWENTY, 1, 0)])
    off = panel._add_matchup_defence(rows, cfg, 2024, stored)
    assert list(off.columns) == [*rows.columns, *names]
    assert off[names].isna().all().all(), "the key is not set: all four missing, and no folder had to exist"
    on_cfg = {**cfg, "panel_matchup_defence": True}
    with pytest.raises(FileNotFoundError, match="openrapm data matchup-games"):
        panel._add_matchup_defence(rows, on_cfg, 2024, stored)
    folder = matchups.matchup_folder(cfg, 2024)
    folder.mkdir(parents=True)
    _write_game(folder, G1, PAIRS)
    on = panel._add_matchup_defence(rows, on_cfg, 2024, stored)
    want = matchup_defence_inputs(cfg, 2024, stint_ends(stored), rows[(rows.side == "O") & (rows.possessions > 0)])
    want = want.dropna(how="all")                 # a defender of the stints without pairs has a row with no value
    assert sorted(want.index) == [1, 4, 5, 6] and want.notna().all().all()
    for side in ("O", "D"):
        got = on[on.side == side].set_index("player_id")
        assert got.index.tolist() == ids
        np.testing.assert_allclose(got.loc[want.index, MATCHUP_DEFENCE_GAME_INPUTS].to_numpy(), want.to_numpy(),
                                   rtol=0, atol=1e-12)
        assert got[names].drop(index=want.index).isna().all().all(), "a player without pairs has none of the four"
        copies = got.loc[want.index, MATCHUP_DEFENCE_PLACEBO].to_numpy()
        assert sorted(map(tuple, copies)) == sorted(map(tuple, want.to_numpy())), "each pair of values stays together"
    both = on.set_index(["side", "player_id"])[names]
    pd.testing.assert_frame_equal(both.loc["O"], both.loc["D"])
    before = panel._add_matchup_defence(rows, on_cfg, 2017, stored)
    assert before[names].isna().all().all(), "no matchup box scores before 2018"
