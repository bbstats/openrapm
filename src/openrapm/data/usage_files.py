"""The files usage.py's fits read: a season's stints and each player's team (usage.py, the owner's usage RAPM).

    season_stints   paths.stints/<season>_<phase>.parquet as it is
    player_teams    each player's regular-season team by most games, from the box scores, cached in paths.cache
"""
from __future__ import annotations

import glob
from pathlib import Path

import pandas as pd


def season_stints(season: int, phase: str = "RS", stints_dir: str = "data/stints") -> pd.DataFrame:
    """One season and phase's stints."""
    return pd.read_parquet(Path(stints_dir) / f"{season}_{phase}.parquet")


def player_teams(season: int, box_dir: str = "data/raw/box", cache_dir: str = "data/cache") -> pd.DataFrame:
    """Each player's regular-season team by most games (team id, stable through a relocation), his number of teams,
    and his name, from the season's box scores; cached as usage_teams_<season>.parquet."""
    cache = Path(cache_dir) / f"usage_teams_{season}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    box = pd.concat([pd.read_parquet(f, columns=["gameId", "teamId", "personId", "firstName", "familyName"])
                     for f in sorted(glob.glob(f"{box_dir}/{season}/002*.parquet"))])
    games = box.groupby(["personId", "teamId"]).size().rename("games").reset_index()
    main = games.sort_values("games", ascending=False).drop_duplicates("personId")
    teams = main.set_index("personId")[["teamId"]].rename(columns={"teamId": "team_id"})
    teams["n_teams"] = games.groupby("personId").size()
    names = box.groupby("personId")[["firstName", "familyName"]].last()
    teams = teams.join(names).rename_axis("player_id").reset_index()
    cache.parent.mkdir(parents=True, exist_ok=True)
    teams.to_parquet(cache, index=False)
    return teams
