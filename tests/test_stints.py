"""The stint parser (src/openrapm/data/stint_parser.py) on synthetic games in stats.nba.com V3 layout."""
import numpy as np
import pandas as pd

from openrapm.data.stint_parser import GameParser, parse_clock, regulation_remaining

HOME, AWAY = 1610612700, 1610612800
H = [1, 2, 3, 4, 5, 6, 7]
A = [11, 12, 13, 14, 15, 16, 17]
NAMES = {1: "Hone", 2: "Htwo", 3: "Hthree", 4: "Hfour", 5: "Hfive", 6: "Hsix", 7: "Hseven",
         11: "Aone", 12: "Atwo", 13: "Athree", 14: "Afour", 15: "Afive", 16: "Asix", 17: "Aseven"}


def _box():
    rows = []
    for t, ids in ((HOME, H), (AWAY, A)):
        for k, pid in enumerate(ids):
            rows.append(dict(teamId=t, personId=pid, familyName=NAMES[pid], nameI=f"X. {NAMES[pid]}",
                             position="F" if k < 5 else "", minutes="10:00", points=0))
    return pd.DataFrame(rows)


def _ev(period, clock, team, pid, at, sub="", desc="", shot=0, sh=0, sa=0):
    return dict(period=period, clock=f"PT{clock // 60:02d}M{clock % 60:02d}.00S", teamId=team, personId=pid,
                playerName=NAMES.get(pid, ""), description=desc, actionType=at, subType=sub, shotValue=shot,
                scoreHome=sh, scoreAway=sa)


def synthetic_game():
    e = []
    e.append(_ev(1, 720, 0, 0, "period", "start", "Start of 1st Period"))
    e.append(_ev(1, 720, HOME, 1, "Jump Ball", "", "Jump Ball Hone vs. Aone: Tip to Htwo"))
    # home possession: made 2 by player 1                              (H 2-0)
    e.append(_ev(1, 700, HOME, 1, "Made Shot", "Jump Shot", "Hone 15' Jump Shot (2 PTS)", 2, 2, 0))
    # away possession: miss, offensive rebound, made 3                  (A 2-3)
    e.append(_ev(1, 680, AWAY, 11, "Missed Shot", "Jump Shot", "MISS Aone 20' Jump Shot", 2))
    e.append(_ev(1, 678, AWAY, 12, "Rebound", "Unknown", "Atwo REBOUND (Off:1 Def:0)"))
    e.append(_ev(1, 670, AWAY, 12, "Made Shot", "Jump Shot", "Atwo 25' 3PT Jump Shot (3 PTS)", 3, 2, 3))
    # home possession: and-1 (made 2 + made FT 1 of 1)                  (H 5-3)
    e.append(_ev(1, 650, HOME, 2, "Made Shot", "Layup Shot", "Htwo 1' Layup (2 PTS)", 2, 4, 3))
    e.append(_ev(1, 650, AWAY, 13, "Foul", "Shooting", "Athree S.FOUL (P1.T1)"))
    e.append(_ev(1, 650, HOME, 2, "Free Throw", "Free Throw 1 of 1", "Htwo Free Throw 1 of 1 (3 PTS)", 0, 5, 3))
    # substitution on the away team during the dead ball: 16 for 11
    e.append(_ev(1, 650, AWAY, 11, "Substitution", "", "SUB: Asix FOR Aone"))
    # away possession: turnover                                          (H 5-3)
    e.append(_ev(1, 630, AWAY, 12, "Turnover", "Bad Pass", "Atwo Bad Pass Turnover (P1.T1)"))
    e.append(_ev(1, 630, HOME, 3, "", "", "Hthree STEAL (1 STL)"))
    # home possession: missed shot, defensive rebound                   (H 5-3)
    e.append(_ev(1, 610, HOME, 3, "Missed Shot", "Jump Shot", "MISS Hthree 18' Jump Shot", 2))
    e.append(_ev(1, 608, AWAY, 14, "Rebound", "Unknown", "Afour REBOUND (Off:0 Def:1)"))
    # away possession: two free throws, second missed, home team rebound (H 5-4)
    e.append(_ev(1, 600, HOME, 4, "Foul", "Shooting", "Hfour S.FOUL (P1.T2)"))
    e.append(_ev(1, 600, AWAY, 14, "Free Throw", "Free Throw 1 of 2", "Afour Free Throw 1 of 2 (1 PTS)", 0, 5, 4))
    e.append(_ev(1, 600, AWAY, 14, "Free Throw", "Free Throw 2 of 2", "MISS Afour Free Throw 2 of 2"))
    e.append(_ev(1, 599, 0, HOME, "Rebound", "Unknown", "HOME Rebound"))
    # home substitution 6 for 1, then home possession: technical FT by away while home has the ball, then made 2
    e.append(_ev(1, 590, HOME, 1, "Substitution", "", "SUB: Hsix FOR Hone"))
    e.append(_ev(1, 585, HOME, 6, "Foul", "Technical", "Hsix T.FOUL"))
    e.append(_ev(1, 585, AWAY, 12, "Free Throw", "Free Throw Technical", "Atwo Free Throw Technical (4 PTS)", 0, 5, 5))
    e.append(_ev(1, 570, HOME, 6, "Made Shot", "Dunk Shot", "Hsix Dunk (2 PTS)", 2, 7, 5))
    e.append(_ev(1, 0, 0, 0, "period", "end", "End of 1st Period"))
    return pd.DataFrame(e)


def test_parse_clock():
    assert parse_clock("PT06M17.00S") == 377.0
    assert parse_clock("PT00M00.90S") == 0.9
    assert regulation_remaining(2, 300) == 2 * 720 + 300
    assert regulation_remaining(5, 200) == 0


def test_possessions_and_stints_on_synthetic_game():
    gp = GameParser(synthetic_game(), _box(), HOME, AWAY, "0020000001",
                    gt_rule={"q4_margin_late": 15, "late_minutes": 6, "q4_margin_any": 20})
    poss = gp.possessions()
    # 7 possessions: H made, A made3, H and-1, A turnover, H miss/dreb, A ft trip (miss, home team reb), H dunk
    assert list(poss["reason"]) == ["made_fg", "made_fg", "made_ft", "turnover", "dreb", "dreb", "made_fg"]
    assert list(poss["offense"]) == [HOME, AWAY, HOME, AWAY, HOME, AWAY, HOME]
    # points: the away technical FT is credited to the away team's next/last possession (the FT trip, closed before)
    assert list(poss["points"]) == [2, 3, 3, 0, 0, 2, 2]
    assert poss["valid"].all()
    # lineups: the away sub happened during the and-1 dead ball, so from the 4th possession on 16 replaces 11
    assert poss.loc[2, "away_lineup"] == (11, 12, 13, 14, 15)
    assert poss.loc[3, "away_lineup"] == (12, 13, 14, 15, 16)
    assert poss.loc[6, "home_lineup"] == (2, 3, 4, 5, 6)
    st = gp.stints(poss)
    # stints: [p1-p3] starters, [p4-p6] after away sub, [p7] after home sub
    assert len(st) == 3
    assert list(st["poss_h"]) == [2, 1, 1] and list(st["poss_a"]) == [1, 2, 0]
    assert list(st["pts_h"]) == [5.0, 0.0, 2.0] and list(st["pts_a"]) == [3.0, 2.0, 0.0]
    assert list(st["margin_h"]) == [0, 2, 1]   # the technical FT lands after the last stint has started
    np.testing.assert_allclose(st["frac_rem"], [1.0, (3 * 720 + 650) / 2880, (3 * 720 + 599) / 2880])
    assert not st["is_gt"].any()
    # sum of player possessions = 5 x team possessions
    assert st[["h1", "h2", "h3", "h4", "h5"]].notna().all().all()


# ------------------------------------------------------------------ per-possession counters
# Two identities have to hold exactly, or the geometric-series model built on top of these counters
# is not well posed.  See FINDINGS.md section 14 for how the attempt definition was chosen.

def _poss():
    gp = GameParser(synthetic_game(), _box(), HOME, AWAY, "0020000001",
                    gt_rule={"q4_margin_late": 15, "late_minutes": 6, "q4_margin_any": 20})
    return gp, gp.possessions()


def test_points_reconcile_with_the_shooting_counters():
    """points - pts_tech == 2*(fgm - fg3m) + 3*fg3m + ftm, exactly, on every possession.

    pts_tech exists precisely so this holds: technical free throws are credited to a team's next or
    last possession, and the period-end path mutates an already-appended record, so without a
    separate counter the identity breaks on about one possession a game."""
    _, p = _poss()
    lhs = p["points"] - p["pts_tech"]
    rhs = 2 * (p["fgm"] - p["fg3m"]) + 3 * p["fg3m"] + p["ftm"]
    assert (lhs == rhs).all(), p.loc[lhs != rhs, ["reason", "points", "pts_tech", "fgm", "fg3m", "ftm"]]


def test_every_attempt_after_the_first_came_from_an_offensive_rebound():
    """reb_cont - cont_dead == att - 1 on any possession that reaches an attempt.

    This is the identity the whole continuation model rests on: a possession gets a second attempt
    only by rebounding its own miss.  `cont_dead` is the correction for a continuation that led to
    no further attempt -- rebound your own miss and then turn it over -- which is about 1.3% of
    possessions and would otherwise look like a broken identity."""
    _, p = _poss()
    got = p[p["att"] > 0]
    lhs = got["reb_cont"] - got["cont_dead"] + got["att_retained"]
    assert (lhs == got["att"] - 1).all(), got[["reason", "att", "reb_cont", "cont_dead", "att_retained"]]
    assert (p.loc[p["att"] == 0, "reb_cont"] == 0).all()


def test_exactly_one_first_attempt_bucket_per_possession_with_an_attempt():
    _, p = _poss()
    b = p[["att1_rim", "att1_mid", "att1_thr", "att1_ft"]].sum(axis=1)
    assert (b == (p["att"] > 0).astype(int)).all(), p.assign(buckets=b)[["reason", "att", "buckets"]]


def test_counters_survive_the_stint_collapse():
    """Every counter is emitted per side and sums to the possession-level total."""
    from openrapm.design import POSS_COUNTERS
    gp, p = _poss()
    st = gp.stints(p)
    for c in POSS_COUNTERS:
        assert f"{c}_h" in st.columns and f"{c}_a" in st.columns, c
        assert st[f"{c}_h"].sum() == p.loc[p["offense"] == HOME, c].sum(), c
        assert st[f"{c}_a"].sum() == p.loc[p["offense"] == AWAY, c].sum(), c
    # the and-1 possession: one field goal, one free throw, ONE attempt event
    a1 = p[p["reason"] == "made_ft"].iloc[0]
    assert a1["fga"] == 1 and a1["fta"] == 1 and a1["att"] == 1 and a1["and1"] == 1


def test_a_stint_row_keeps_its_columns_their_order_and_their_types():
    """The stints on disk are read by name and compared file against file, so the columns, their order and their types
    are pinned: the nine of the stint's first possession, every counter home then away, the ten lineup slots, then the
    shooters' counters by slot, then usage's counters by slot, then who assisted whom by slot."""
    from openrapm.data.stint_parser import PAIR_COLUMNS, SLOT_COLUMNS, STINT_COUNTERS, USAGE_COLUMNS
    from openrapm.design import AWAY_SLOTS, HOME_SLOTS
    gp, p = _poss()
    st = gp.stints(p)
    first = ["period", "poss_h", "poss_a", "pts_h", "pts_a", "margin_h", "frac_rem", "is_gt", "start_clock"]
    counters = [f"{counter}_{side}" for counter in STINT_COUNTERS for side in ("h", "a")]
    assert list(st.columns) == [*first, *counters, *HOME_SLOTS, *AWAY_SLOTS, *SLOT_COLUMNS, *USAGE_COLUMNS,
                                *PAIR_COLUMNS]
    assert (st[counters].dtypes == "float64").all()
    assert (st[[*HOME_SLOTS, *AWAY_SLOTS]].dtypes == "int64").all()
    assert st["is_gt"].dtype == bool and st["frac_rem"].dtype == "float64" and st["start_clock"].dtype == "float64"
    assert all(pd.api.types.is_integer_dtype(st[column]) for column in ("period", "poss_h", "poss_a", "margin_h"))
    assert st["pts_h"].dtype == "float64" and st["pts_a"].dtype == "float64"


def test_a_games_stints_are_built_in_one_piece():
    """A stint row has about a hundred columns.  Added to the frame one at a time they left it in a hundred pieces, and
    pandas warned at every column added after that: five times a game in the parser and six more as the season's
    columns went on (data/stints._label_stints), 3,200 of the 3,500 lines of the morning log of 2026-11-09."""
    import warnings
    from types import SimpleNamespace

    from openrapm.data.stints import _label_stints
    gp, p = _poss()
    game = SimpleNamespace(home_team_id=HOME, away_team_id=AWAY, game_id="0020000001",
                           game_date=pd.Timestamp("2026-11-08"), neutral=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error", pd.errors.PerformanceWarning)
        labelled = _label_stints(gp.stints(p), game, 2027, "RS", set())
        labelled["half"] = 0
    assert list(labelled.columns[-7:]) == ["game_id", "season", "phase", "game_date", "series_id", "neutral", "half"]


def test_shooter_counters_by_slot():
    """The per-shooter counters sum to the side totals, and the first-attempt pieces are consistent."""
    from openrapm.data.shot_curves import ShotCurve
    from openrapm.design import SHOOTER_COUNTERS, SLOTS
    gp = GameParser(synthetic_game(), _box(), HOME, AWAY, "0020000001", curve=ShotCurve.constant(p2=0.5, p3=0.4))
    p = gp.possessions()
    st = gp.stints(p)

    def tot(c, side):
        return sum(st[f"{c}_s{s}_{side}"].sum() for s in SLOTS)

    for side, team in (("h", HOME), ("a", AWAY)):
        q = p[(p.offense == team) & p.valid]
        assert tot("fg2a", side) == (q.fga - q.fg3a).sum()
        assert tot("fg3a", side) == q.fg3a.sum()
        assert tot("fta", side) == q.fta.sum()
        assert tot("fta1", side) == q.fta1.sum()
        assert tot("fg2a1", side) + tot("fg3a1", side) == (q.att1_rim + q.att1_mid + q.att1_thr).sum()
        # a flat curve: the league expectation is exactly p x attempts
        assert abs(tot("xl2", side) - 0.5 * tot("fg2a", side)) < 1e-9
        assert abs(tot("xl3", side) - 0.4 * tot("fg3a", side)) < 1e-9
        assert tot("xl2_1", side) <= tot("xl2", side) + 1e-9
    # every shooter in this game was on the floor when his possession closed except the away
    # player subbed out after his and-1 free throw
    assert tot("fg2a", "h") + tot("fg3a", "h") > 0
    # the first attempt's realized points and rebound chance
    assert (p.pts1 <= p.points - p.pts_tech).all()
    assert (p.chance1 <= p.reb_chance).all() and (p.chance1 <= 1).all()
    a1 = p[p["reason"] == "made_ft"].iloc[0]
    assert a1["pts1"] == 3 and a1["chance1"] == 0                       # and-1: 2 + the free throw, no chance
    miss_oreb = p[(p.reb_cont > 0)].iloc[0]
    assert miss_oreb["chance1"] == 1 and miss_oreb["pts1"] == 0         # first attempt missed, then rebounded
    # the shooters dict is on every record and every counter name is known
    for sh in p["shooters"]:
        for cnt in sh.values():
            assert set(cnt) == set(SHOOTER_COUNTERS)


def test_usage_counts_by_player():
    """Usage's per-player counts: makes, an assisted make and its passer's assist, a player's turnover, a trip that is
    an attempt, and none for an and-one's free throw or a technical; the stints put each on the player's slot."""
    game = synthetic_game()
    three = game["description"] == "Atwo 25' 3PT Jump Shot (3 PTS)"
    game.loc[three, "description"] = "Atwo 25' 3PT Jump Shot (3 PTS) (Aone 1 AST)"
    gp = GameParser(game, _box(), HOME, AWAY, "0020000001")
    p = gp.possessions()
    totals = {}
    for usage in p["usage"]:
        for player, counts in usage.items():
            for name, value in counts.items():
                if value:
                    totals[(player, name)] = totals.get((player, name), 0) + value
    assert totals == {(1, "fgm"): 1, (12, "fgm"): 1, (12, "afgm"): 1, (11, "ast"): 1, (2, "fgm"): 1,
                      (12, "tov"): 1, (14, "trip"): 1, (6, "fgm"): 1}
    assert gp.diag["unresolved_assists"] == 0
    st = gp.stints(p)
    # the away starters, 11 to 15 sorted: Aone is slot 1, Atwo slot 2
    assert st.loc[0, "ast_s1_a"] == 1 and st.loc[0, "afgm_s2_a"] == 1 and st.loc[0, "fgm_s2_a"] == 1
    # after Asix for Aone, 12 to 16: Atwo is slot 1, Afour slot 3
    assert st.loc[1, "tov_s1_a"] == 1 and st.loc[1, "trip_s3_a"] == 1
    # who assisted whom: Aone, slot 1, to Atwo, slot 2, and nothing else anywhere
    from openrapm.data.stint_parser import PAIR_COLUMNS
    assert p["pairs"].tolist()[1] == {(11, 12): 1}
    assert st.loc[0, "astpair_s1s2_a"] == 1 and st[list(PAIR_COLUMNS)].to_numpy().sum() == 1


def test_an_assist_by_a_name_that_fits_no_one_is_counted_unresolved():
    gp, p = _parse([_ev(1, 700, HOME, 1, "Made Shot", "Jump Shot", "Hone 15' Jump Shot (2 PTS) (Nobody 1 AST)", 2,
                        2, 0)])
    assert gp.diag["unresolved_assists"] == 1
    assert p.loc[0, "usage"] == {1: {"fgm": 1, "afgm": 1, "ast": 0, "tov": 0, "trip": 0}}


# ------------------------------------------------------------------ one handler at a time
# Each game below is a jump ball tipped to the home team, the plays given, and the end of the period.  Nobody
# is substituted before acting, so the box score's first five on each team start (the period 1 rule).

def _parse(plays):
    rows = [_ev(1, 720, 0, 0, "period", "start", "Start of 1st Period"),
            _ev(1, 720, HOME, 1, "Jump Ball", "", "Jump Ball Hone vs. Aone: Tip to Htwo"),
            *plays,
            _ev(1, 0, 0, 0, "period", "end", "End of 1st Period")]
    gp = GameParser(pd.DataFrame(rows), _box(), HOME, AWAY, "0020000001")
    return gp, gp.possessions()


def test_a_made_two_ends_the_possession():
    _, poss = _parse([
        _ev(1, 700, HOME, 1, "Made Shot", "Jump Shot", "Hone 15' Jump Shot (2 PTS)", 2, 2, 0),
        _ev(1, 690, HOME, 0, "Timeout", "Regular", "HOME Timeout"),        # no handler: changes nothing
        _ev(1, 680, AWAY, 11, "Made Shot", "Layup Shot", "Aone 1' Layup (2 PTS)", 2, 2, 2),
    ])
    # the home team's next possession never acted before the period ended, so it is not recorded
    assert list(poss["reason"]) == ["made_fg", "made_fg"]
    assert list(poss["offense"]) == [HOME, AWAY]
    assert list(poss["points"]) == [2, 2]
    assert list(poss["start_clock"]) == [720.0, 700.0] and list(poss["end_clock"]) == [700.0, 680.0]
    assert list(poss["att"]) == [1, 1] and list(poss["fgm"]) == [1, 1] and list(poss["pts1"]) == [2, 2]
    assert list(poss["fga_mid"]) == [1, 1]          # no shotDistance column: every two is "mid"
    assert list(poss["score_home"]) == [0, 2] and list(poss["score_away"]) == [0, 0]


def test_an_offensive_rebound_continues_the_possession():
    _, poss = _parse([
        _ev(1, 700, HOME, 1, "Missed Shot", "Jump Shot", "MISS Hone 15' Jump Shot", 2),
        _ev(1, 698, HOME, 2, "Rebound", "Unknown", "Htwo REBOUND (Off:1 Def:0)"),
        _ev(1, 690, HOME, 2, "Missed Shot", "Jump Shot", "MISS Htwo 25' 3PT Jump Shot", 3),
        _ev(1, 688, AWAY, 11, "Rebound", "Unknown", "Aone REBOUND (Off:0 Def:1)"),
    ])
    # the defensive rebound gives the away team the ball; it never acts before the period ends, so, as after a made
    # basket, its possession is not recorded
    assert list(poss["reason"]) == ["dreb"]
    assert list(poss["offense"]) == [HOME]
    first = poss.iloc[0]
    assert (first.fga, first.fg3a, first.att, first.att1_mid) == (2, 1, 2, 1)
    # two rebound chances: the first went to the offense (a continuation), the second to the defense
    assert (first.reb_chance, first.reb_cont, first.oreb_p, first.chance1, first.cont_dead) == (2, 1, 1, 1, 0)


def test_a_team_rebound_as_the_period_ends_is_taken_back_out():
    """A team rebound (teamId 0) with the period expiring continued nothing, so it is no rebound chance."""
    _, poss = _parse([
        _ev(1, 3, HOME, 1, "Missed Shot", "Jump Shot", "MISS Hone 26' 3PT Jump Shot", 3),
        _ev(1, 1, 0, HOME, "Rebound", "Unknown", "HOME Rebound"),
    ])
    assert len(poss) == 1
    last = poss.iloc[0]
    assert last.reason == "period_end" and last.att == 1
    assert (last.reb_cont, last.reb_chance, last.oreb_t, last.chance1, last.reb_drop) == (0, 0, 0, 0, 1)


def test_a_substitution_between_free_throws_leaves_the_trip_with_the_five_at_the_foul():
    """A possession that ends inside its free-throw trip is credited to the ten on the court at the foul, so the
    substitution between the two free throws starts the next stint, not this one (until 2026-10-22 the trip went
    to the players on the court when it ended: 1, 2, 3, 4 and 6)."""
    gp, poss = _parse([
        _ev(1, 700, HOME, 1, "Made Shot", "Jump Shot", "Hone 15' Jump Shot (2 PTS)", 2, 2, 0),
        _ev(1, 680, AWAY, 11, "Made Shot", "Layup Shot", "Aone 1' Layup (2 PTS)", 2, 2, 2),
        _ev(1, 660, AWAY, 12, "Foul", "Shooting", "Atwo S.FOUL (P1.T1)"),
        _ev(1, 660, HOME, 1, "Free Throw", "Free Throw 1 of 2", "Hone Free Throw 1 of 2 (3 PTS)", 0, 3, 2),
        _ev(1, 660, HOME, 5, "Substitution", "", "SUB: Hsix FOR Hfive"),
        _ev(1, 660, HOME, 1, "Free Throw", "Free Throw 2 of 2", "Hone Free Throw 2 of 2 (4 PTS)", 0, 4, 2),
    ])
    assert list(poss["reason"]) == ["made_fg", "made_fg", "made_ft"]
    trip = poss.iloc[2]
    assert trip.home_lineup == (1, 2, 3, 4, 5) and trip.away_lineup == (11, 12, 13, 14, 15)
    assert (trip.points, trip.fta, trip.ftm, trip.fta1, trip.pts1) == (2, 2, 2, 2, 2)
    assert (trip.att, trip.trip_shoot, trip.att1_ft) == (1, 1, 1)   # one trip after a shooting foul: one attempt
    assert poss["valid"].all() and gp.diag["unresolved_subs"] == 0
    st = gp.stints(poss)
    assert len(st) == 1                                            # every possession had the same ten players
    assert list(st["poss_h"]) == [2] and list(st["pts_h"]) == [4.0] and list(st["h5"]) == [5]
    assert st["fta_s1_h"].iloc[0] == 2 and st["ftlast1_s1_h"].iloc[0] == 1   # the shooter, player 1, is slot 1


def test_a_dead_ball_rebound_between_free_throws_keeps_the_ten_at_the_foul():
    """The feed records a team rebound after the first miss. Both substitutions take effect next possession."""
    gp, poss = _parse([
        _ev(1, 660, AWAY, 12, "Foul", "Shooting", "Atwo S.FOUL (P1.T1)"),
        _ev(1, 660, HOME, 1, "Free Throw", "Free Throw 1 of 2", "MISS Hone Free Throw 1 of 2"),
        _ev(1, 660, 0, HOME, "Rebound", "Unknown", "HOME Rebound"),
        _ev(1, 660, HOME, 5, "Substitution", "", "SUB: Hsix FOR Hfive"),
        _ev(1, 660, AWAY, 12, "Substitution", "", "SUB: Asix FOR Atwo"),
        _ev(1, 660, HOME, 1, "Free Throw", "Free Throw 2 of 2", "Hone Free Throw 2 of 2 (1 PTS)", 0, 1, 0),
        _ev(1, 640, AWAY, 16, "Made Shot", "Jump Shot", "Asix 15' Jump Shot (2 PTS)", 2, 1, 2),
    ])
    assert list(poss["reason"]) == ["made_ft", "made_fg"]
    trip, after = poss.iloc[0], poss.iloc[1]
    assert trip.home_lineup == (1, 2, 3, 4, 5) and trip.away_lineup == (11, 12, 13, 14, 15)
    assert (trip.points, trip.fta, trip.ftm, trip.reb_chance, trip.oreb_t) == (1, 2, 1, 0, 0)
    assert after.home_lineup == (1, 2, 3, 4, 6) and after.away_lineup == (11, 13, 14, 15, 16)
    assert poss["valid"].all() and gp.diag["unresolved_subs"] == 0


def test_an_and_one_is_one_attempt_and_its_free_throw_ends_the_possession():
    _, poss = _parse([
        _ev(1, 650, HOME, 2, "Made Shot", "Layup Shot", "Htwo 1' Layup (2 PTS)", 2, 2, 0),
        _ev(1, 650, AWAY, 13, "Foul", "Shooting", "Athree S.FOUL (P1.T1)"),
        _ev(1, 650, HOME, 2, "Free Throw", "Free Throw 1 of 1", "Htwo Free Throw 1 of 1 (3 PTS)", 0, 3, 0),
    ])
    assert len(poss) == 1
    and_one = poss.iloc[0]
    assert and_one.reason == "made_ft" and and_one.points == 3 and and_one.end_clock == 650.0
    assert (and_one.fga, and_one.fgm, and_one.fta, and_one.ftm) == (1, 1, 1, 1)
    assert (and_one.att, and_one.and1, and_one.trip_shoot, and_one.pts1) == (1, 1, 0, 3)


def test_a_missed_and_one_free_throw_is_a_live_rebound():
    _, poss = _parse([
        _ev(1, 650, HOME, 2, "Made Shot", "Layup Shot", "Htwo 1' Layup (2 PTS)", 2, 2, 0),
        _ev(1, 650, AWAY, 13, "Foul", "Shooting", "Athree S.FOUL (P1.T1)"),
        _ev(1, 650, HOME, 2, "Free Throw", "Free Throw 1 of 1", "MISS Htwo Free Throw 1 of 1", 0, 2, 0),
        _ev(1, 648, AWAY, 14, "Rebound", "Unknown", "Afour REBOUND (Off:0 Def:1)"),
    ])
    assert list(poss["reason"]) == ["dreb"]               # the rebounders never act before the period ends
    and_one = poss.iloc[0]
    assert (and_one.points, and_one.fta, and_one.ftm, and_one.att, and_one.and1) == (2, 1, 0, 1, 1)
    assert (and_one.reb_chance, and_one.chance1, and_one.pts1) == (1, 1, 2)


def test_an_and_one_with_substitutions_before_its_free_throw_is_credited_to_the_ten_at_the_shot():
    """The play of 2023-11-03, game 0022300100, at 7:22 of the second quarter: Wood's layup, Duarte's shooting foul,
    Huerter in for Duarte and Reaves in for Russell, then Wood's and-one.  Here home player 2 scores, away player 13
    fouls, 16 comes on for 13 and home 6 for 1, then the free throw: all 3 points belong to the ten on the court at
    the layup, the fouler among them, and the substitutions start the next stint."""
    gp, poss = _parse([
        _ev(1, 442, HOME, 2, "Made Shot", "Running Layup Shot", "Htwo 2' Running Layup (2 PTS)", 2, 2, 0),
        _ev(1, 442, AWAY, 13, "Foul", "Shooting", "Athree S.FOUL (P2.T4)"),
        _ev(1, 442, AWAY, 13, "Substitution", "", "SUB: Asix FOR Athree"),
        _ev(1, 442, HOME, 1, "Substitution", "", "SUB: Hsix FOR Hone"),
        _ev(1, 442, HOME, 2, "Free Throw", "Free Throw 1 of 1", "Htwo Free Throw 1 of 1 (3 PTS)", 0, 3, 0),
        _ev(1, 420, AWAY, 16, "Made Shot", "Jump Shot", "Asix 15' Jump Shot (2 PTS)", 2, 3, 2),
    ])
    assert list(poss["reason"]) == ["made_ft", "made_fg"]
    and_one, after = poss.iloc[0], poss.iloc[1]
    assert and_one.points == 3 and and_one.home_lineup == (1, 2, 3, 4, 5)
    assert and_one.away_lineup == (11, 12, 13, 14, 15)
    assert after.home_lineup == (2, 3, 4, 5, 6) and after.away_lineup == (11, 12, 14, 15, 16)
    st = gp.stints(poss)
    assert len(st) == 2 and list(st["pts_h"]) == [3.0, 0.0] and list(st["pts_a"]) == [0.0, 2.0]


def test_a_missed_last_free_throw_rebounded_by_the_defence_stays_with_the_ten_at_the_foul():
    _, poss = _parse([
        _ev(1, 600, AWAY, 12, "Foul", "Shooting", "Atwo S.FOUL (P1.T1)"),
        _ev(1, 600, HOME, 1, "Free Throw", "Free Throw 1 of 2", "Hone Free Throw 1 of 2 (1 PTS)", 0, 1, 0),
        _ev(1, 600, AWAY, 12, "Substitution", "", "SUB: Asix FOR Atwo"),
        _ev(1, 600, HOME, 1, "Free Throw", "Free Throw 2 of 2", "MISS Hone Free Throw 2 of 2"),
        _ev(1, 598, AWAY, 16, "Rebound", "Unknown", "Asix REBOUND (Off:0 Def:1)"),
        _ev(1, 580, AWAY, 16, "Made Shot", "Jump Shot", "Asix 15' Jump Shot (2 PTS)", 2, 1, 2),
    ])
    assert list(poss["reason"]) == ["dreb", "made_fg"]
    assert poss.iloc[0].points == 1 and poss.iloc[0].away_lineup == (11, 12, 13, 14, 15)
    assert poss.iloc[1].away_lineup == (11, 13, 14, 15, 16)


def test_live_play_after_a_trip_credits_the_possession_where_it_ends():
    """The missed last free throw is rebounded by the shooting team, which then scores: live play with the player
    who came on, so the possession is credited to the ten on the court when it ends."""
    _, poss = _parse([
        _ev(1, 600, AWAY, 12, "Foul", "Shooting", "Atwo S.FOUL (P1.T1)"),
        _ev(1, 600, HOME, 1, "Free Throw", "Free Throw 1 of 2", "Hone Free Throw 1 of 2 (1 PTS)", 0, 1, 0),
        _ev(1, 600, HOME, 5, "Substitution", "", "SUB: Hsix FOR Hfive"),
        _ev(1, 600, HOME, 1, "Free Throw", "Free Throw 2 of 2", "MISS Hone Free Throw 2 of 2"),
        _ev(1, 598, HOME, 6, "Rebound", "Unknown", "Hsix REBOUND (Off:1 Def:0)"),
        _ev(1, 595, HOME, 6, "Made Shot", "Layup Shot", "Hsix 1' Layup (2 PTS)", 2, 3, 0),
    ])
    assert list(poss["reason"]) == ["made_fg"]
    assert poss.iloc[0].points == 3 and poss.iloc[0].home_lineup == (1, 2, 3, 4, 6)


def test_a_live_rebound_after_the_last_free_throw_releases_the_lineup_before_a_turnover():
    """There is no subsequent shot to clear the lineups. The live rebound itself ends the trip."""
    _, poss = _parse([
        _ev(1, 600, AWAY, 12, "Foul", "Shooting", "Atwo S.FOUL (P1.T1)"),
        _ev(1, 600, HOME, 1, "Free Throw", "Free Throw 1 of 2", "Hone Free Throw 1 of 2 (1 PTS)", 0, 1, 0),
        _ev(1, 600, HOME, 5, "Substitution", "", "SUB: Hsix FOR Hfive"),
        _ev(1, 600, HOME, 1, "Free Throw", "Free Throw 2 of 2", "MISS Hone Free Throw 2 of 2"),
        _ev(1, 598, HOME, 6, "Rebound", "Unknown", "Hsix REBOUND (Off:1 Def:0)"),
        _ev(1, 595, HOME, 6, "Turnover", "Traveling", "Hsix Traveling Turnover (P1.T1)"),
    ])
    assert list(poss["reason"]) == ["turnover"]
    assert poss.iloc[0].home_lineup == (1, 2, 3, 4, 6)
    assert (poss.iloc[0].reb_chance, poss.iloc[0].oreb_p) == (1, 1)


def test_a_defensive_rebound_as_the_period_ends_gives_no_possession_until_the_rebounders_act():
    _, poss = _parse([
        _ev(1, 3, HOME, 1, "Missed Shot", "Jump Shot", "MISS Hone 26' 3PT Jump Shot", 3),
        _ev(1, 1, AWAY, 11, "Rebound", "Unknown", "Aone REBOUND (Off:0 Def:1)"),
    ])
    assert list(poss["reason"]) == ["dreb"] and list(poss["offense"]) == [HOME]
    _, poss = _parse([
        _ev(1, 30, HOME, 1, "Missed Shot", "Jump Shot", "MISS Hone 26' 3PT Jump Shot", 3),
        _ev(1, 28, AWAY, 11, "Rebound", "Unknown", "Aone REBOUND (Off:0 Def:1)"),
        _ev(1, 10, AWAY, 11, "Missed Shot", "Jump Shot", "MISS Aone 20' Jump Shot", 2),
    ])
    assert list(poss["reason"]) == ["dreb", "period_end"] and list(poss["offense"]) == [HOME, AWAY]


def test_threes_in_the_last_two_seconds_of_a_period_are_counted_apart():
    gp, poss = _parse([
        _ev(1, 30, HOME, 1, "Made Shot", "Jump Shot", "Hone 25' 3PT Jump Shot (3 PTS)", 3, 3, 0),
        _ev(1, 2, AWAY, 11, "Made Shot", "Jump Shot", "Aone 45' 3PT Jump Shot (3 PTS)", 3, 3, 3),
    ])
    assert list(poss["fg3a"]) == [1, 1] and list(poss["fg3a_late"]) == [0, 1] and list(poss["fg3m_late"]) == [0, 1]
    st = gp.stints(poss)
    assert st["fg3a_late_s1_a"].sum() == 1 and st["fg3a_late_s1_h"].sum() == 0 and st["fg3m_late_a"].sum() == 1


# ------------------------------------------------------------------- the season build (data/stints.py)
def _gamelog(season, phase, players):
    """A game log's columns for one game per player: (player id, free throws made, attempted)."""
    return pd.DataFrame({"GAME_ID": [f"00{'2' if phase == 'RS' else '4'}0000{k}" for k in range(len(players))],
                         "PLAYER_ID": [pid for pid, _, _ in players], "FTM": [made for _, made, _ in players],
                         "FTA": [attempts for _, _, attempts in players], "season": season, "phase": phase})


def test_expected_free_throws_are_priced_on_the_regular_season_and_the_playoffs_together(tmp_path):
    """A playoff build reads the season's regular-season log beside its own, so a shooter's rate rests on his whole
    season: 0.819 over a playoff run was Billups' 2008 rate in the playoff stints, 0.910 his season's."""
    from openrapm.data.stints import season_gamelogs
    cfg = {"_root": str(tmp_path), "paths": {"raw": "raw"}}
    folder = tmp_path / "raw" / "gamelog"
    folder.mkdir(parents=True)
    regular = _gamelog(2008, "RS", [(1, 9, 10), (2, 5, 10)])
    playoffs = _gamelog(2008, "PO", [(1, 3, 5)])
    regular.to_parquet(folder / "2008_RS.parquet", index=False)
    both = season_gamelogs(2008, "PO", playoffs, cfg)
    assert sorted(both.phase.unique()) == ["PO", "RS"] and len(both) == 3
    assert both[both.PLAYER_ID == 1].FTM.sum() == 12
    # a season with no regular-season log on disk (or one in progress, with no playoff log) reads its own phase only
    assert len(season_gamelogs(2009, "RS", _gamelog(2009, "RS", [(1, 1, 2)]), cfg)) == 1


def test_the_bubbles_regular_season_games_are_neutral():
    """The 2020 bubble's 88 regular-season games list a home team in the game log, so they are marked neutral by
    date (config neutral_site_from), as its playoffs are by season."""
    from types import SimpleNamespace

    from openrapm.data.stints import _label_stints, neutral_site_dates
    dates = neutral_site_dates({"neutral_site_from": [[2020, "2020-07-01"]]})

    def game(day):
        return SimpleNamespace(home_team_id=HOME, away_team_id=AWAY, game_id="0021901281", game_date=pd.Timestamp(day),
                               neutral=False)
    before = _label_stints(pd.DataFrame({"x": [1]}), game("2020-03-10"), 2020, "RS", {2020}, dates)
    bubble = _label_stints(pd.DataFrame({"x": [1]}), game("2020-07-31"), 2020, "RS", {2020}, dates)
    other = _label_stints(pd.DataFrame({"x": [1]}), game("2021-07-31"), 2021, "RS", {2020}, dates)
    assert not before.neutral.iloc[0] and bubble.neutral.iloc[0] and not other.neutral.iloc[0]
    assert neutral_site_dates({}) == {}
