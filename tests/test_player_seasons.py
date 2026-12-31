"""The player-season page: its files (commands/player_seasons.py) add up as printed and never carry another build's
stats, the command that splits the ratings (commands/stat_credits.py) keeps the seasons it was not asked for, and the
page (docs/player-season.html) reads what is written."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from openrapm import second_prior
from openrapm.commands import player_seasons, stat_credits
from openrapm.stat_credit import APART

DOCS = Path(__file__).resolve().parents[1] / "docs"
ON_COURT, MATES = second_prior.TEAM_ZONE_RATES[:2], second_prior.CONTEXT[:1]
STATS = ["assists_per100", "steals_per100", "true_shooting_pct", "row_possessions", *ON_COURT, *MATES, APART]
CONSTANT = {"offense": -0.0225, "defense": 0.0009}


def _season(season=2003, players=8, seed=5):
    """(the stats' rows of one made-up season, its rows of the ratings table), the ratings the stats, a games' part and
    one constant an end."""
    rng = np.random.default_rng(seed)
    ids = np.arange(101, 101 + players)
    credits = pd.DataFrame({"player_id": np.repeat(ids, len(STATS)), "season": season,
                            "stat": np.tile(STATS, players), "value": rng.normal(size=players * len(STATS)),
                            "offense": rng.normal(0, 0.3, players * len(STATS)),
                            "defense": rng.normal(0, 0.3, players * len(STATS))})
    sums = credits.groupby("player_id")[["offense", "defense"]].sum()
    prior = {name: sums[name].to_numpy() + CONSTANT[name] for name in CONSTANT}
    games = {name: rng.normal(0, 0.5, players) for name in CONSTANT}
    off, defense = prior["offense"] + games["offense"], prior["defense"] + games["defense"]
    ratings = pd.DataFrame({"player_id": ids, "season": season, "poss_season": [2000.0] * (players - 1) + [12.0],
                            "prior_off": prior["offense"], "prior_def": prior["defense"],
                            "rating_off": off, "rating_def": defense, "rating_total": off + defense})
    return credits, ratings


# ------------------------------------------------------------------ the files
def test_numbers_rounded_together_add_up_and_none_moves_a_whole_hundredth():
    assert player_seasons.rounded_together(np.array([[0.014, 0.024, 0.034]])).tolist() == [[2, 2, 3]]
    values = np.random.default_rng(0).normal(0, 0.4, (500, 40))
    rounded = player_seasons.rounded_together(values)
    assert (rounded.sum(axis=1) == np.round(values.sum(axis=1) * 100)).all()
    assert np.abs(rounded - values * 100).max() < 1.0
    # a whole number of hundredths stays, though 0.29 * 100 is 28.999999999999996
    assert player_seasons.rounded_together(np.array([[0.29, -0.57, 0.0]])).tolist() == [[29, -57, 0]]


def test_a_season_shows_each_stat_once_and_the_team_inputs_as_two_rows():
    credits, ratings = _season()
    document = player_seasons.season_document(credits, ratings, minimum=60)
    labels = [label for label, *_ in document["meta"]["stats"]]
    assert labels == ["True shooting %", "Assists per 100", "Steals per 100", "Possessions played",
                      *player_seasons.TEAM_ROWS]
    assert document["meta"]["groups"] == ["Scoring", "Assists and turnovers", "Steals, blocks and fouls",
                                          "Playing time"]
    assert [group for _, group, *_ in document["meta"]["stats"]] == [0, 1, 2, 3, -1, -1]      # the team's: no group
    assert sorted(document["rows"]) == [str(player) for player in range(101, 108)]       # 12 possessions: not shown
    rating, values, offense, defense = document["rows"]["101"]
    row = ratings.iloc[0]
    assert rating == [round(row.rating_off, 2), round(row.rating_def, 2), round(row.rating_total, 2)]
    his = credits[credits.player_id == 101].set_index("stat")
    assert values[labels.index("Assists per 100")] == round(his.value["assists_per100"], 1)
    assert values[-2:] == [None, None]
    assert values[labels.index("True shooting %")] == pytest.approx(his.value["true_shooting_pct"] * 100, abs=0.051)
    # the columns add up to the stats' sum, what two different boosters left kept out of it for the adjustment
    for shown, end in ((offense, "offense"), (defense, "defense")):
        assert sum(shown) == round(his[end].drop(APART).sum() * 100)
        assert abs(shown[-2] - his[end][ON_COURT].sum() * 100) < 1.0


def test_detail_adds_up_to_the_rating_and_a_group_the_season_lacks_is_empty():
    credits, ratings = _season()
    document = player_seasons.season_document(credits, ratings, minimum=60)
    totals = player_seasons.season_totals(document)
    assert set(totals) == set(document["rows"])
    for player, his in totals.items():
        rating = [round(number * 100) for number in document["rows"][player][0]]
        n = len(player_seasons.TOTALS) + 1
        assert [sum(value or 0 for value in his[:n]), sum(his[n:n + 3]), sum(his[n + 3:])] == [rating[2], *rating[:2]]
        at = dict(zip(player_seasons.TOTALS, his))
        assert at["Hustle"] is None and at["Matchups"] is None and at["Rebounds"] is None
        _, _, offense, defense = document["rows"][player]
        assert at["Scoring"] == offense[0] + defense[0] and at["Luck-adjusted on/off"] == offense[-2] + defense[-2]
        assert his[n] == sum(offense[:-2]) and his[n + 1] == offense[-1] and his[n + 4] == defense[-1]


def test_every_group_and_team_row_has_a_column_in_detail():
    assert sorted(player_seasons.TOTALS) == sorted([*player_seasons.GROUPS, *player_seasons.TEAM_ROWS])
    page = (DOCS / "index.html").read_text(encoding="utf-8")
    assert len(re.findall(r'\["g\d+", ', page)) == len(player_seasons.TOTALS) + 1             # and the adjustment


def test_an_input_without_a_row_is_refused():
    credits, ratings = _season()
    credits["stat"] = credits.stat.replace("steals_per100", "a_new_input")
    with pytest.raises(SystemExit, match="a_new_input: no row on the player-season page"):
        player_seasons.season_document(credits, ratings, minimum=60)


def test_every_input_of_the_shipped_lists_has_a_row_and_no_two_rows_share_a_label():
    from openrapm import features
    from openrapm.early_columns import GAP
    from openrapm.settings import PRODUCT
    read = {*second_prior.INPUT_SETS[second_prior.PRODUCT_BASE], GAP} - {second_prior.BOX, second_prior.OTHER_BOX}
    for side in ("O", "D"):
        read |= set(features.FEATURE_SETS[PRODUCT.prior.feature_set][side])
    columns = player_seasons.season_columns(read)                      # refuses an input it cannot name
    assert sum(len(inputs) for *_, inputs in columns) == len(read)
    assert len({label for label, *_ in columns}) == len(columns)


def test_a_season_whose_stats_are_another_builds_is_left_as_it_was(tmp_path, capsys):
    worlds = {season: _season(season, seed=season) for season in (2001, 2002, 2003)}
    ratings = pd.concat([table for _, table in worlds.values()], ignore_index=True)
    ratings.loc[(ratings.season == 2002) & (ratings.player_id == 103), "prior_off"] += 0.001
    credits = pd.concat([worlds[season][0] for season in (2002, 2003)], ignore_index=True)
    ratings.to_parquet(tmp_path / "season_ratings_product.parquet")
    credits.to_parquet(tmp_path / "stat_credits_product.parquet")
    folder = tmp_path / "docs" / "player_seasons"
    folder.mkdir(parents=True)
    (folder / "2002.json").write_text("yesterday's", encoding="utf-8")
    assert player_seasons.write_player_seasons(tmp_path / "season_ratings_product.parquet", folder, 60) == 2
    said = capsys.readouterr().out
    assert "2001: no stats yet; not written" in said and "2002: its stats are not the published ratings'" in said
    assert (folder / "2002.json").read_text(encoding="utf-8") == "yesterday's" and not (folder / "2001.json").exists()
    first = (folder / "2003.json").read_bytes()
    player_seasons.write_player_seasons(tmp_path / "season_ratings_product.parquet", folder, 60)
    assert (folder / "2003.json").read_bytes() == first                                  # no date in it
    with pytest.raises(SystemExit, match="stat-credits"):
        player_seasons.write_player_seasons(tmp_path / "season_ratings_other.parquet", folder, 60)


def test_a_player_missing_from_either_table_is_a_miss():
    credits, ratings = _season()
    assert player_seasons.largest_miss(credits, ratings) < 1e-12
    assert player_seasons.largest_miss(credits, ratings.iloc[1:]) == np.inf
    assert player_seasons.largest_miss(credits[credits.player_id != 101], ratings) == np.inf
    # but one listed without a possession has no stats to miss
    ratings.loc[ratings.player_id == 101, "poss_season"] = 0.0
    assert player_seasons.largest_miss(credits[credits.player_id != 101], ratings) < 1e-12


# ------------------------------------------------------------------ the command
class _World:
    """A season's world whose stats are handed in (stat_credits.SeasonWorld)."""

    def __init__(self, credits, ids):
        self.season, self._credits, self._ids = 2003, credits, ids

    def credits(self):
        return self._credits

    def values(self, stats):
        return pd.DataFrame(1.0, index=self._ids, columns=list(stats))


class _Tables:
    def __init__(self, ratings, step3):
        self.multipliers, self._season = None, (ratings, step3)

    def season(self, season):
        return self._season

    def team_of(self, season, player_ids):
        return np.zeros(len(player_ids))


@pytest.fixture()
def one_season(monkeypatch):
    """(world, tables) of a season of three players whose shrink and prior scale are 1."""
    ids = pd.Index([7, 8, 9], name="player_id")
    raw = {"O": pd.DataFrame({"points_per100": [1.0, 0.0, -1.0], "charges": 0.0, APART: [0.0, 0.1, -0.1]}, index=ids),
           "D": pd.DataFrame({"steals_per100": [-0.5, 0.5, 0.0], APART: 0.0}, index=ids)}
    monkeypatch.setattr(stat_credits.prior_shrink, "season_factors", lambda multipliers, season: (1.0,) * 8)
    step3 = pd.DataFrame({"player_id": ids, "prior_scale_off": 1.0, "prior_scale_def": 1.0, "poss_off": 1500.0,
                          "poss_def": 1500.0})
    prior_off, prior_def = raw["O"].sum(axis=1) + 0.02, -raw["D"].sum(axis=1)
    ratings = pd.DataFrame({"poss_season": 1500.0, "prior_off": prior_off, "prior_def": prior_def, "u_off": 0.3,
                            "u_def": -0.2, "rating_off": prior_off + 0.3, "rating_def": prior_def - 0.2})
    return _World(raw, ids), _Tables(ratings, step3)


def test_a_seasons_rows_hold_both_ends_of_every_stat_that_adds_something(one_season):
    rows = stat_credits.season_stat_credits(*one_season)
    assert list(rows) == stat_credits.COLUMNS and set(rows.stat) == {"points_per100", "steals_per100", APART}
    his = rows[rows.player_id == 7].set_index("stat")
    assert his.offense["points_per100"] == pytest.approx(1.0) and his.defense["points_per100"] == 0.0
    assert his.defense["steals_per100"] == pytest.approx(0.5)         # points allowed fall: good, so positive


def test_a_stats_own_number_is_against_the_average_possession_and_an_empty_column_is_passed_over():
    """The panel has the two matchup inputs' columns without a number in them; Box Adj's defense inputs have theirs."""
    world = object.__new__(stat_credits.SeasonWorld)
    panel = pd.DataFrame({"player_id": [7, 8], "possessions": [3000.0, 1000.0], "steals_per100": [2.0, 1.0],
                          second_prior.TURNOVERS_FORCED: np.nan})
    world.rows = {"O": panel, "D": panel}
    world.inputs = {"D": pd.DataFrame({second_prior.TURNOVERS_FORCED: [0.4, 0.8]}, index=[7, 8])}
    values = world.values(["steals_per100", second_prior.TURNOVERS_FORCED, APART])
    assert values["steals_per100"].tolist() == pytest.approx([0.25, -0.75])              # the average is 1.75
    assert values[second_prior.TURNOVERS_FORCED].tolist() == pytest.approx([-0.1, 0.3])
    assert APART not in values


def test_a_player_listed_without_a_possession_has_no_rows_and_stops_nothing(one_season):
    """JamesOn Curry's 2010: no possession on either end, so no team and no stats, and his rating is the re-centering's
    constant times another multiplier than everyone's."""
    world, tables = one_season
    ratings, step3 = tables.season(2003)
    step3.loc[2, ["poss_off", "poss_def"]] = 0.0
    ratings.loc[9, "prior_off"] += 0.0014
    ratings.loc[9, "rating_off"] += 0.0014
    assert set(stat_credits.season_stat_credits(world, tables).player_id) == {7, 8}


@pytest.mark.parametrize("column, what", [("prior_off", "the stats do not add up to the published offense"),
                                          ("u_def", "the published defense is not its two parts")])
def test_nothing_is_written_for_ratings_the_stats_do_not_make(one_season, column, what):
    world, tables = one_season
    tables.season(2003)[0].loc[8, column] += 1e-6
    with pytest.raises(SystemExit, match=what):
        stat_credits.season_stat_credits(world, tables)


def test_the_seasons_asked_for_replace_their_rows_and_the_others_stay(tmp_path, monkeypatch):
    def rows(season, offense):
        return pd.DataFrame({"player_id": [1], "season": [season], "stat": ["points_per100"], "value": [0.0],
                             "offense": [offense], "defense": [0.0]})

    class World:
        def __init__(self, cfg, season, panel, saved, meta):
            self.season, self.rows = season, {"O": [1]}
    monkeypatch.setattr(stat_credits, "resolve", lambda cfg, kind: tmp_path)
    monkeypatch.setattr(stat_credits, "refuse_published_name", lambda cfg, name: None)
    monkeypatch.setattr(stat_credits, "load_models", lambda folder, name, seasons: {
        "meta": {"exclude_neighbours": 0}, 2002: {}, 2003: {}})
    monkeypatch.setattr(stat_credits, "check_models", lambda meta, neighbours: None)
    monkeypatch.setattr(stat_credits, "season_models", lambda saved, season, neighbours: saved[season])
    monkeypatch.setattr(stat_credits, "PublishedTables", lambda cfg, name: None)
    monkeypatch.setattr(stat_credits, "trainable_panel", lambda cfg: pd.DataFrame({"season": [2002]}))
    monkeypatch.setattr(stat_credits, "in_progress_panel", lambda cfg: pd.DataFrame({"season": [2027]}))
    monkeypatch.setattr(stat_credits, "SeasonWorld", World)
    monkeypatch.setattr(stat_credits, "season_stat_credits", lambda world, tables: rows(world.season, 9.0))
    out = tmp_path / "stat_credits_product.parquet"
    pd.concat([rows(2001, 1.0), rows(2003, 1.0)]).to_parquet(out)
    assert stat_credits.run_stat_credits({}, "saved", "product") == 0
    table = pd.read_parquet(out)
    assert dict(zip(table.season, table.offense)) == {2001: 1.0, 2002: 9.0, 2003: 9.0}
    assert [path.name for path in tmp_path.iterdir()] == [out.name]


# ------------------------------------------------------------------ the page
def test_a_season_on_a_players_page_opens_its_own():
    page = (DOCS / "index.html").read_text(encoding="utf-8")
    assert '`<a href="player-season.html#player=${p.id}&amp;season=${s}">${text}</a>`' in page
    assert '<td class="season">${open(p.s, p.s)}</td>' in page
    assert "open(one ? p.s : state.season, cell(p, key))" in page                       # and any Total


def test_the_page_asks_for_one_seasons_file_and_shows_nothing_from_another_build():
    page = (DOCS / "player-season.html").read_text(encoding="utf-8").replace("\r\n", "\n")
    assert 'fetch("data/ratings_list.json")' in page
    assert page.count(f"fetch(`data/{player_seasons.FOLDER}/${{s}}.json`)") == 1
    guard = page.index("if (!row || row[0].some((v, j) => hundredths(v) !== hundredths(rating[j])))")
    assert guard < page.index("drawTable(doc.meta, row, rating);")
    assert "const [, values, off, def] = row;" in page and "([label, group, decimals, percent], j)" in page
    for arrow in ("older", "newer"):
        assert re.search(rf'<button type="button" id="{arrow}" [^>]*\bdisabled>', page), arrow


def test_the_page_opens_on_the_groups_totals_alone():
    page = (DOCS / "player-season.html").read_text(encoding="utf-8")
    assert '<table id="table">' in page and "let wide = false;" in page and "const open = new Set();" in page
    for header in ("rows", "columns"):
        assert f'<th id="{header}" tabindex="0" aria-expanded="false"' in page, header
    assert 'data-of="${esc(g.label)}" hidden' in page


def test_the_groups_stand_in_one_order_and_every_group_has_its_place():
    page = (DOCS / "player-season.html").read_text(encoding="utf-8")
    order = json.loads(re.search(r"const ORDER = (\[.*?\]);", page, re.S).group(1))
    assert ".sort((a, b) => placeOf(a) - placeOf(b))" in page
    for path in (DOCS / "data" / player_seasons.FOLDER).glob("[12]*.json"):
        assert set(json.loads(path.read_text(encoding="utf-8"))["meta"]["groups"]) <= set(order), path.stem


def test_the_committed_files_split_the_ratings_the_list_shows():
    """docs/data/player_seasons/: every player-season of a finished season on the ratings list has its row, with the
    list's ratings, and every row a number per stat."""
    listed, folder = DOCS / "data" / "ratings_list.json", DOCS / "data" / player_seasons.FOLDER
    files = sorted(folder.glob("[12]*.json")) if folder.exists() else []
    if not files or not listed.exists():
        pytest.skip("the player-season page's files are not built")
    listed = json.loads(listed.read_text(encoding="utf-8"))
    at = [listed["meta"]["fields"].index(name) for name in ("id", "o", "d", "t")]
    totals = json.loads((folder / player_seasons.TOTALS_FILE).read_text(encoding="utf-8"))["rows"]
    for path in files:
        document = json.loads(path.read_text(encoding="utf-8"))
        season, stats = document["meta"]["season"], len(document["meta"]["stats"])
        assert path.stem == str(season)
        assert all(len(column) == stats for row in document["rows"].values() for column in row[1:]), season
        if str(season) in listed["meta"]["through"]:                # yesterday's file stays when a morning's fails
            continue
        ratings = {str(row[at[0]]): [row[j] for j in at[1:]] for row in listed["rows"][str(season)]}
        assert {player: row[0] for player, row in document["rows"].items()} == ratings, season
        assert totals[str(season)] == player_seasons.season_totals(document), season
