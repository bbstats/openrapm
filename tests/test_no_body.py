"""Height and weight out of the box-score prior and Box Adj (experiment 150; the owner, 2026-12-10: "we need to remove
height and weight please. only 'stuff on the court' as inputs - minutes/poss played is the only one thats a little
different that I accept").  Shipped since 2026-12-11, with experiment 151's estimate in Box Adj; SHIPPED_SET and
SHIPPED_LIST name the lists shipped until then."""
import numpy as np
import pandas as pd

from openrapm import features as feat
from openrapm import rating_line as rl
from openrapm import second_prior as sp
from openrapm.settings import PRODUCT, SECOND_PRIOR_INPUTS

SHIPPED_SET = "hustle_no_three_pct_self_creation"
NO_BODY_SET = "hustle_no_three_pct_self_creation_no_body"
SHIPPED_LIST = "context_types_no_age_team_zones_defence_only_matchups_centred"
NO_BODY_LIST = "context_types_no_age_no_body_team_zones_defence_only_matchups_centred"
BODY = ("height_in", "weight_lb")


def test_the_box_score_prior_lists_are_the_shipped_ones_without_height_and_weight():
    shipped, without = feat.FEATURE_SETS[SHIPPED_SET], feat.FEATURE_SETS[NO_BODY_SET]
    assert feat.LISTED_BODY == BODY
    assert "weight_lb" in shipped["O"] and set(BODY) <= set(shipped["D"])
    for side in ("O", "D"):
        assert not set(BODY) & set(without[side])
        assert without[side] == [name for name in shipped[side] if name not in BODY]   # the rest in its order
    assert (len(without["O"]), len(without["D"])) == (17, 16)
    # playing time stays (the owner's answer of 2026-12-10), games started among it
    assert "games_started_share" in without["D"] and "team_possession_share" in without["O"]


def test_box_adjs_list_is_the_shipped_one_without_height_and_weight():
    shipped, without = sp.INPUT_SETS[SHIPPED_LIST], sp.INPUT_SETS[NO_BODY_LIST]
    assert set(BODY) <= set(shipped) and not set(BODY) & set(without)
    assert without == [name for name in shipped if name not in BODY] and len(without) == 58
    assert without[0] == sp.BOX                       # the Detail view's split reads the box-score prior first
    assert without[-2:] == sp.MATCHUP_DEFENCE          # a season before 2018 still leaves out the last two
    assert NO_BODY_LIST in sp.CENTRED_SETS and NO_BODY_LIST in SECOND_PRIOR_INPUTS
    assert sp.reads_types(NO_BODY_LIST) and sp.reads_team_rates(NO_BODY_LIST)
    assert sp.reads_defence_only(NO_BODY_LIST) and sp.reads_matchup_defence(NO_BODY_LIST)
    # his own stats: the shipped list's less the two
    assert len(sp.box_score_positions(NO_BODY_LIST)) == len(sp.box_score_positions(SHIPPED_LIST)) - 2


def test_the_shipped_settings_read_neither_listing_since_the_owner_adopted_the_change():
    assert PRODUCT.prior.feature_set == NO_BODY_SET
    shipped = sp.INPUT_SETS[PRODUCT.prior.second_prior_inputs]
    assert not set(BODY) & set(shipped) and shipped[:58] == sp.INPUT_SETS[NO_BODY_LIST]


def _inputs(input_set: str, seed: int = 150) -> dict:
    """`side_inputs` on `input_set` from the same made-up players."""
    rng = np.random.default_rng(seed)
    index = pd.Index([3, 5, 8, 13], name="player_id")
    context = pd.DataFrame(rng.normal(size=(4, len(sp.CONTEXT))), index=index, columns=sp.CONTEXT)
    types = pd.DataFrame(rng.normal(size=(4, len(sp.TYPES))), index=index, columns=sp.TYPES)
    box = {side: dict(zip(index, rng.normal(size=4))) for side in ("O", "D")}
    names = [*sp.ALL_TEAM_RATES, *sp.ZONE_RATES]
    rates = {side: pd.DataFrame(rng.normal(size=(4, len(names))), index=index, columns=names) for side in ("O", "D")}
    defence_only = pd.DataFrame(rng.normal(size=(4, len(sp.DEFENCE_ONLY))), index=index, columns=sp.DEFENCE_ONLY)
    matchups = pd.DataFrame(rng.normal(size=(4, len(sp.MATCHUP_DEFENCE))), index=index, columns=sp.MATCHUP_DEFENCE)
    return sp.side_inputs(box, context, types, input_set, rates, defence_only, matchups)


def test_every_other_input_is_the_number_the_shipped_list_reads():
    # so the line's sums without the two are the shipped line's with their four columns dropped
    shipped, without = _inputs(SHIPPED_LIST), _inputs(NO_BODY_LIST)
    for side in ("O", "D"):
        assert list(without[side].columns) == sp.INPUT_SETS[NO_BODY_LIST]
        assert without[side].equals(shipped[side][sp.INPUT_SETS[NO_BODY_LIST]])


def test_a_season_before_2018_leaves_out_the_matchup_inputs_at_their_new_place():
    names = sp.INPUT_SETS[NO_BODY_LIST]
    k = len(names)
    at = [names.index(name) for name in sp.MATCHUP_DEFENCE]
    assert at == [k - 2, k - 1]
    offence, defence = [rl.FITTED_PARTS + a for a in at], [rl.FITTED_PARTS + k + a for a in at]
    rng = np.random.default_rng(150)
    columns = rng.normal(size=(300, rl.FITTED_PARTS + 2 * k))
    columns[:, offence + defence] = 0.0              # no matchup box scores before 2018, and 0 on offense always
    aim = rng.normal(size=300)
    grams = {2015: rl.RatingSums(Q=columns.T @ columns, c=columns.T @ aim, yy=float(aim @ aim), sw=300.0)}
    assert sorted(sp.missing_columns(grams, 2015, NO_BODY_LIST)) == sorted(offence + defence)
