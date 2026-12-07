"""The similar seasons' committed data (docs/data/similarity/, written by `openrapm site --similarity`): the pool and
the players' lists hang together, no list holds the player's own seasons, and the pool's ratings are the published
ones, so a ratings rebuild without a similarity rebuild fails here instead of showing stale numbers."""
import json
from pathlib import Path

import pytest

from openrapm.commands.site import SIMILARITY_FIELDS, SIMILARITY_NEAREST_FIELDS

DATA = Path(__file__).resolve().parents[1] / "docs" / "data"
FOLDER = DATA / "similarity"


@pytest.fixture(scope="module")
def pool():
    path = FOLDER / "player_seasons.json"
    if not path.exists():
        pytest.skip("the similarity files are not built")
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def nearest():
    return json.loads((FOLDER / "nearest.json").read_text(encoding="utf-8"))


def test_the_pool_is_in_season_then_id_order(pool):
    assert pool["meta"]["fields"] == SIMILARITY_FIELDS
    keys = [(row[2], row[0]) for row in pool["rows"]]
    assert keys == sorted(keys) and len(set(keys)) == len(keys)
    assert sorted({row[2] for row in pool["rows"]}) == pool["meta"]["seasons"]
    assert not list(FOLDER.glob("[0-9][0-9][0-9][0-9].json"))       # the Similarity page's season files are gone


def test_the_pool_carries_the_published_ratings(pool):
    path = DATA / "ratings.json"
    if not path.exists():
        pytest.skip("ratings.json is not built")
    published = {(r["id"], r["s"]): r for r in json.loads(path.read_text(encoding="utf-8"))["rows"]}
    stale = [row[:3] for row in pool["rows"]
             if (row[0], row[2]) not in published
             or [published[(row[0], row[2])][key] for key in "odt"] != row[4:7]
             or abs(published[(row[0], row[2])]["p"] - row[3]) > 1]
    assert not stale, f"{len(stale)} pool rows differ from ratings.json, e.g. {stale[:3]}: run `openrapm site " \
                      f"--similarity` after a ratings build"


def test_every_pooled_player_has_a_whole_sorted_list_of_other_players_seasons(pool, nearest):
    """Each player in the pool, his matches nearest first, none of them his own, each named from one of his seasons."""
    assert nearest["meta"]["fields"] == SIMILARITY_NEAREST_FIELDS
    matches, rows = nearest["meta"]["matches"], pool["rows"]
    own = {}
    for row in rows:
        own.setdefault(row[0], set()).add(row[2])
    assert sorted(map(int, nearest["rows"])) == sorted(own)
    for player, found in nearest["rows"].items():
        assert len(found) == matches, player
        assert [near for _, _, near in found] == sorted(near for _, _, near in found), player
        assert all(season in own[int(player)] and 0 <= match < len(rows) and rows[match][0] != int(player)
                   for season, match, _ in found), player
