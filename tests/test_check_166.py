"""Check 166 (scripts/checks/166_power_forecast_refit.py): the registered rule as code, and the published weights read
back as the line between knots the Power page applies."""
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def check():
    path = ROOT / "scripts" / "checks" / "166_power_forecast_refit.py"
    spec = importlib.util.spec_from_file_location("check166", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _table(direct_z: float, power_change: float) -> pd.DataFrame:
    return pd.DataFrame({"era": ["all seasons", "all seasons", "1997-2006"],
                         "line_against": ["direct fit", "Power alone at its own scale", "direct fit"],
                         "z": [direct_z, -1.0, 9.0], "change": [0.1, power_change, 9.0]})


def test_the_line_is_accepted_when_it_is_no_worse_than_a_direct_fit_and_beats_power_alone(check):
    """Check 165's rule: not worse than a direct fit at the day by a paired z of +1, and lower than Power alone at its
    own scale on the mean.  An era's reading does not rule."""
    assert check.accepted("17.5%", _table(direct_z=0.9, power_change=-0.2))
    assert not check.accepted("17.5%", _table(direct_z=1.1, power_change=-0.2))
    assert not check.accepted("17.5%", _table(direct_z=0.9, power_change=+0.2))


def test_a_day_without_the_stats_is_ruled_on_the_direct_fit_alone(check):
    """At 56.25% of a season the fit is Power alone, so "Power alone at its own scale" is the direct fit itself."""
    assert check.accepted("56.25%", _table(direct_z=0.9, power_change=+0.2))
    assert not check.accepted("56.25%", _table(direct_z=1.1, power_change=-0.2))


def test_each_knot_is_written_on_the_test_days_beside_it_alone(check):
    """Experiment 152's refit: a day that fails keeps the published weights at the knots beside it and nowhere else."""
    passed = dict.fromkeys(check.TESTS, True)
    assert all(check.knots_written(passed, list(check.KNOTS)).values())
    late = check.knots_written({**passed, "68.75%": False}, list(check.KNOTS))
    assert [cut for cut, ok in late.items() if not ok] == ["62.5%", "75%"]
    early = check.knots_written({**passed, "17.5%": False}, list(check.KNOTS))
    assert [cut for cut, ok in early.items() if not ok] == ["7%", "10%", "25%"]
    five = [cut for cut in check.KNOTS if cut != check.SIXTH]
    middle = check.knots_written({**passed, "62.5%": False}, five)       # no knot there: its day rules both sides
    assert [cut for cut, ok in middle.items() if not ok] == ["50%", "75%"]
    assert set(check.RULED_BY) == set(check.KNOTS) and {d for days in check.RULED_BY.values() for d in days} == \
        set(check.TESTS)


def test_the_sixth_knot_goes_in_only_if_it_lowers_the_error_beside_it(check):
    def tables(first: float, second: float) -> dict:
        return {day: pd.DataFrame({"line": ["line", "line"], "line_against": [check.WITHOUT_SIXTH] * 2,
                                   "era": ["all seasons", "2017-2026"], "change": [change, 9.0]})
                for day, change in zip(check.BESIDE_SIXTH, (first, second))}
    assert check.sixth_knot_kept(tables(-0.3, +0.1)) and not check.sixth_knot_kept(tables(-0.1, +0.3))


def test_the_published_weights_are_read_back_knot_by_knot_and_on_the_line_between(check):
    document = json.loads((ROOT / check.WEIGHTS_FILE).read_text(encoding="utf-8"))
    frames, shares = check.published_knots()
    assert list(frames) == [knot["day"] for knot in document["knots"]]
    first, last = document["knots"][0], document["knots"][-1]
    assert frames[first["day"]].power_o == first["offense_multiplier"] and shares[first["day"]] == first["share"]
    assert frames[first["day"]][list(first["stats"])].tolist() == list(first["stats"].values())
    assert list(frames[first["day"]].index) == check.NAMES
    # past the last knot its weights hold, as power_forecast.weights_at holds them
    held = check.C165.line(frames, shares, 0.99)
    assert held.power_o == last["offense_multiplier"] and held.power_d == last["defense_multiplier"]
    halfway = (document["knots"][0]["share"] + document["knots"][1]["share"]) / 2
    between = check.C165.line(frames, shares, halfway)
    second = document["knots"][1]
    assert between.power_o == pytest.approx((first["offense_multiplier"] + second["offense_multiplier"]) / 2)


def test_a_player_the_game_log_leaves_out_gets_the_team_of_his_side_of_the_floor(check):
    """Two player-games of the finished seasons are on the floor in the stints and in no game log, one possession
    each; the site's Power step stops on such a row, and the check gives him his side's team."""
    slots = [f"{side}{i}" for side in "ha" for i in range(1, 6)]
    stints = pd.DataFrame([["0029600896", *range(1, 6), *range(11, 16)],
                           ["0029600896", 1, 2, 3, 4, 99, *range(11, 16)]], columns=["game_id", *slots])
    teams = pd.DataFrame({"game_id": "0029600896", "player_id": [*range(1, 6), *range(11, 16)],
                          "tm": ["CHI"] * 5 + ["UTA"] * 5, "name": ["Bulls"] * 5 + ["Jazz"] * 5})
    out = check.with_unlogged_players(teams, stints)
    assert len(out) == 11 and out.iloc[:10].equals(teams)
    assert out.iloc[10].to_dict() == {"game_id": "0029600896", "player_id": 99, "tm": "CHI", "name": "Bulls"}
    assert check.with_unlogged_players(out, stints) is out                     # nobody left out: the table as it came


def test_the_knots_from_a_quarter_of_the_season_on_read_the_blended_folders(check):
    """Through a quarter of its season the published season in progress holds the prior's weight in full; from there
    it is on the line to its fitted one, and so are the folders the knots from a quarter on are fitted on."""
    assert [folder.rsplit("_", 1)[1] for folder in check.KNOTS.values()] == ["held", "held", "line", "line", "line",
                                                                            "line"]
    assert check.NO_STATS == ("50%", "62.5%", "75%") and list(check.KNOTS)[-3:] == ["50%", "62.5%", "75%"]
    # each test day's folder, whether it is fitted with the stats, and the shares the page uses on that day: every one
    # of the last 10 games once before a quarter of the season, the latest 5 counted double after it
    assert check.TESTS == {"17.5%": ("poly152_power_cut175_held", True, check.FLAT),
                           "37.5%": ("poly152_power_cut375_line", True, check.DOUBLED),
                           "56.25%": ("poly152_power_cut5625_line", False, check.DOUBLED),
                           "68.75%": ("poly152_power_cut6875_line", False, check.DOUBLED)}
