"""Height and weight estimated from on-court counts (experiment 151; the owner, 2026-12-10, on his ruling "only 'stuff
on the court' as inputs ... i think both are decently estimable from other variables anyway": "Hold for the estimate
(Recommended)"), and in Box Adj adopted 2026-12-11: "Adopt and publish both (Recommended)".  A panel holds the
columns only under `panel_body_estimate`, which config.yaml turns on."""
import numpy as np
import pandas as pd
import pytest

from openrapm import features as feat
from openrapm import second_prior as sp
from openrapm.data import panel as pn
from openrapm.settings import PRODUCT, SECOND_PRIOR_INPUTS

NO_BODY_SET = "hustle_no_three_pct_self_creation_no_body"
ESTIMATE_SET = "hustle_no_three_pct_self_creation_no_body_estimate"
PLACEBO_SET = "hustle_no_three_pct_self_creation_no_body_estimate_placebo"
NO_BODY_LIST = "context_types_no_age_no_body_team_zones_defence_only_matchups_centred"
ESTIMATE_LIST = "context_types_no_age_no_body_estimate_team_zones_defence_only_matchups_centred"
PLACEBO_LIST = "context_types_no_age_no_body_estimate_placebo_team_zones_defence_only_matchups_centred"


def test_the_box_score_prior_reads_the_estimate_where_it_read_the_listings():
    without, estimate, placebo = (feat.FEATURE_SETS[key] for key in (NO_BODY_SET, ESTIMATE_SET, PLACEBO_SET))
    assert estimate["O"] == without["O"] + ["weight_lb_from_stats"]
    assert estimate["D"] == without["D"] + ["height_in_from_stats", "weight_lb_from_stats"]
    assert placebo["O"] == without["O"] + ["weight_lb_from_stats_shuffled"]
    assert placebo["D"] == without["D"] + ["height_in_from_stats_shuffled", "weight_lb_from_stats_shuffled"]
    for lists in (estimate, placebo):
        assert not set(feat.LISTED_BODY) & set(lists["O"] + lists["D"])
    assert PRODUCT.prior.feature_set == NO_BODY_SET      # the prior reads neither the listings nor the estimate


def test_box_adj_reads_the_estimate_on_both_ends_after_experiment_150s_list():
    names = sp.INPUT_SETS[ESTIMATE_LIST]
    assert names == [*sp.INPUT_SETS[NO_BODY_LIST], "height_in_from_stats", "weight_lb_from_stats"] and len(names) == 60
    assert ESTIMATE_LIST in sp.CENTRED_SETS and ESTIMATE_LIST in SECOND_PRIOR_INPUTS
    assert sp.type_names(ESTIMATE_LIST) == [*sp.TYPES, *feat.BODY_ESTIMATE]
    assert sp.type_names(NO_BODY_LIST) == sp.TYPES and sp.type_names(None) == sp.TYPES
    assert sp.INPUT_SETS[PLACEBO_LIST] == [*sp.INPUT_SETS[NO_BODY_LIST], *feat.BODY_ESTIMATE_PLACEBO]
    assert PLACEBO_LIST in sp.CENTRED_SETS and PLACEBO_LIST in SECOND_PRIOR_INPUTS
    assert sp.type_names(PLACEBO_LIST) == [*sp.TYPES, *feat.BODY_ESTIMATE_PLACEBO]
    assert PRODUCT.prior.second_prior_inputs != PLACEBO_LIST
    assert all(sp.box_score_positions(ESTIMATE_LIST).count(names.index(name)) == 1 for name in feat.BODY_ESTIMATE)
    assert sp.PRODUCT_BASE == ESTIMATE_LIST                         # shipped since 2026-12-11, the products beside it
    assert sp.INPUT_SETS[PRODUCT.prior.second_prior_inputs][:len(sp.INPUT_SETS[ESTIMATE_LIST])] == \
        sp.INPUT_SETS[ESTIMATE_LIST]


def test_the_counts_are_panel_columns_that_no_shipped_list_reads():
    counts = feat.BODY_ESTIMATE_COUNTS
    assert len(counts) == len(set(counts)) == 38
    assert set(counts) <= set(feat.SEASON_PANEL_COLUMNS) and set(counts) <= set(feat.PANEL_INPUTS)
    shipped = feat.FEATURE_SETS[PRODUCT.prior.feature_set]
    assert not set(counts) & set(shipped["O"] + shipped["D"] + sp.INPUT_SETS[PRODUCT.prior.second_prior_inputs])
    assert not set(counts) & set(feat.LISTED_BODY)
    columns = [*feat.BODY_ESTIMATE, *feat.BODY_ESTIMATE_PLACEBO]
    assert feat.SEASON_PANEL_COLUMNS[-4:] == columns and set(columns) <= set(feat.MISSING_OK)
    assert not set(columns) & set(pn.MIGRATED_PANEL_COLUMNS)
    assert all(feat.meaning(name) != name for name in columns)


def _panel(seed: int = 151, seasons=range(2001, 2008), players: int = 60) -> pd.DataFrame:
    """Made-up offense and defense rows: counts, listings that follow two of the counts, possessions."""
    rng = np.random.default_rng(seed)
    parts = []
    for season in seasons:
        ids = np.arange(players) + 1000
        counts = rng.normal(size=(players, len(feat.BODY_ESTIMATE_COUNTS)))
        height = 79 + 2.0 * counts[:, 13] - 1.0 * counts[:, 27] + rng.normal(scale=0.5, size=players)
        weight = 220 + 9.0 * counts[:, 13] + 5.0 * counts[:, 0] + rng.normal(scale=4.0, size=players)
        for side in ("O", "D"):
            frame = pd.DataFrame(counts, columns=feat.BODY_ESTIMATE_COUNTS)
            parts.append(frame.assign(side=side, player_id=ids, season=season, height_in=height, weight_lb=weight,
                                      possessions=rng.uniform(100, 3000, size=players)))
    return pd.concat(parts, ignore_index=True)


def test_a_seasons_lines_leave_out_the_season_its_neighbors_and_the_players_group():
    panel = _panel()
    lines = pn.body_estimate_lines(panel, [2004], through=2007)
    assert lines[2004].shape == (pn.BODY_ESTIMATE_GROUPS, 38, 2)
    for season, moves in ((2003, False), (2004, False), (2005, False), (2002, True), (2006, True)):
        # two players of group 3 change listings with the season's possession-weighted mean held, since the season
        # means read every player
        changed = panel.copy()
        offence = changed[(changed.season == season) & (changed.side == "O")].set_index("player_id")
        shift = 25.0 * offence.possessions[1003] / offence.possessions[1008]
        changed.loc[(changed.season == season) & (changed.player_id == 1003), "height_in"] += 25.0
        changed.loc[(changed.season == season) & (changed.player_id == 1008), "height_in"] -= shift
        again = pn.body_estimate_lines(changed, [2004], through=2007)[2004]
        assert np.allclose(again[3], lines[2004][3], rtol=0, atol=1e-12)   # their own group's line never reads them
        assert (not np.allclose(again[0], lines[2004][0])) == moves
    # a season past `through` is not finished, so no line reads it
    changed = panel.copy()
    changed.loc[changed.season == 2007, "weight_lb"] *= 3.0
    assert np.allclose(pn.body_estimate_lines(changed, [2004], through=2006)[2004],
                       pn.body_estimate_lines(panel, [2004], through=2006)[2004])


def test_the_estimate_reads_the_counts_and_finds_the_listings():
    panel = _panel()
    lines = pn.body_estimate_lines(panel, [2004], through=2007)
    rows = panel[panel.season == 2004]
    values = pn.body_estimate_values(rows, lines)
    offence = rows[rows.side == "O"].set_index("player_id")
    listed = offence[list(feat.LISTED_BODY)] - np.average(offence[list(feat.LISTED_BODY)], axis=0,
                                                         weights=offence.possessions)
    assert list(values.columns) == feat.BODY_ESTIMATE and list(values.index) == list(offence.index)
    for name, listing in zip(feat.BODY_ESTIMATE, feat.LISTED_BODY):
        assert np.corrcoef(values[name], listed[listing])[0, 1] > 0.9
    # by hand for one player: his counts less the possession-weighted mean, through his group's line
    w = offence.possessions.to_numpy()
    x = offence[feat.BODY_ESTIMATE_COUNTS].to_numpy() - np.average(offence[feat.BODY_ESTIMATE_COUNTS], axis=0,
                                                                   weights=w)
    at = list(offence.index).index(1007)
    assert np.allclose(values.loc[1007].to_numpy(), x[at] @ lines[2004][1007 % 5])


def test_both_rows_carry_his_values_and_the_copies_move_them_among_the_players():
    panel = _panel()
    lines = pn.body_estimate_lines(panel, [2004], through=2007)
    rows = panel[panel.season == 2004].reset_index(drop=True)
    out = pn._add_body_estimate(rows, 2004, lines)
    columns = [*feat.BODY_ESTIMATE, *feat.BODY_ESTIMATE_PLACEBO]
    by_side = {side: out[out.side == side].set_index("player_id")[columns] for side in ("O", "D")}
    assert by_side["O"].equals(by_side["D"])
    real = by_side["O"][feat.BODY_ESTIMATE].to_numpy()
    copies = by_side["O"][feat.BODY_ESTIMATE_PLACEBO].to_numpy()
    assert sorted(map(tuple, real.round(9))) == sorted(map(tuple, copies.round(9)))   # the same pairs, moved
    assert not np.allclose(real, copies)
    # without the lines, all four are missing
    assert pn._add_body_estimate(rows, 2004, None)[columns].isna().all().all()


def test_the_panel_fills_every_season_and_writes_the_lines_beside_itself(tmp_path, monkeypatch):
    panel = _panel()
    cfg = {"panel_body_estimate": True}
    monkeypatch.setattr(pn, "trainable_through", lambda _cfg: 2006)
    monkeypatch.setattr(pn, "body_estimate_path", lambda _cfg: tmp_path / "body_estimate.json")
    for name in (*feat.BODY_ESTIMATE, *feat.BODY_ESTIMATE_PLACEBO):
        panel[name] = np.nan
    out = pn.with_body_estimate(cfg, panel.copy())
    stored = pn.read_body_estimate_lines(cfg)
    assert sorted(stored) == list(range(2001, 2008))
    lines = pn.body_estimate_lines(panel, range(2001, 2008), through=2006)
    for season in (2001, 2007):
        assert np.allclose(stored[season], lines[season])
        expected = pn.body_estimate_values(panel[panel.season == season], lines)
        got = out[(out.season == season) & (out.side == "D")].set_index("player_id")[feat.BODY_ESTIMATE]
        assert np.allclose(got.loc[expected.index].to_numpy(), expected.to_numpy())


def test_a_line_on_the_estimate_list_standardizes_the_two_beside_the_other_numbers():
    rng = np.random.default_rng(151)
    names = [*sp.TYPES, *feat.BODY_ESTIMATE]
    rows = pd.DataFrame(rng.normal(size=(30, len(names))), columns=names).assign(player_id=np.arange(30))
    old = sp.type_scale(rows)
    assert list(old) == sp.TYPES                                  # every line before experiment 151
    assert list(sp.standardised_types(rows, old).columns) == sp.TYPES
    new = sp.type_scale(rows, sp.type_names(ESTIMATE_LIST))
    types = sp.standardised_types(rows, new)
    assert list(types.columns) == names
    assert types[sp.TYPES].equals(sp.standardised_types(rows, old))
    index = types.index
    context = pd.DataFrame(rng.normal(size=(30, len(sp.CONTEXT))), index=index, columns=sp.CONTEXT)
    box = {side: dict(zip(index, rng.normal(size=30))) for side in ("O", "D")}
    rate_names = [*sp.ALL_TEAM_RATES, *sp.ZONE_RATES]
    rates = {side: pd.DataFrame(rng.normal(size=(30, len(rate_names))), index=index, columns=rate_names)
             for side in ("O", "D")}
    defence_only = pd.DataFrame(rng.normal(size=(30, 2)), index=index, columns=sp.DEFENCE_ONLY)
    matchups = pd.DataFrame(rng.normal(size=(30, 2)), index=index, columns=sp.MATCHUP_DEFENCE)
    with_them = sp.side_inputs(box, context, types, ESTIMATE_LIST, rates, defence_only, matchups)
    without = sp.side_inputs(box, context, sp.standardised_types(rows, old), NO_BODY_LIST, rates, defence_only,
                             matchups)
    for side in ("O", "D"):
        assert list(with_them[side].columns) == sp.INPUT_SETS[ESTIMATE_LIST]
        assert with_them[side][sp.INPUT_SETS[NO_BODY_LIST]].equals(without[side])
        assert with_them[side][feat.BODY_ESTIMATE].equals(types[feat.BODY_ESTIMATE])


def test_a_line_on_the_estimate_list_refuses_a_scale_without_the_two():
    rng = np.random.default_rng(1)
    rows = pd.DataFrame(rng.normal(size=(5, len(sp.TYPES))), columns=sp.TYPES).assign(player_id=np.arange(5))
    index = pd.RangeIndex(5)
    context = pd.DataFrame(rng.normal(size=(5, len(sp.CONTEXT))), index=index, columns=sp.CONTEXT)
    box = {side: dict(zip(index, rng.normal(size=5))) for side in ("O", "D")}
    rate_names = [*sp.ALL_TEAM_RATES, *sp.ZONE_RATES]
    rates = {side: pd.DataFrame(rng.normal(size=(5, len(rate_names))), index=index, columns=rate_names)
             for side in ("O", "D")}
    defence_only = pd.DataFrame(rng.normal(size=(5, 2)), index=index, columns=sp.DEFENCE_ONLY)
    matchups = pd.DataFrame(rng.normal(size=(5, 2)), index=index, columns=sp.MATCHUP_DEFENCE)
    with pytest.raises(KeyError):
        sp.side_inputs(box, context, sp.standardised_types(rows, sp.type_scale(rows)), ESTIMATE_LIST, rates,
                       defence_only, matchups)
