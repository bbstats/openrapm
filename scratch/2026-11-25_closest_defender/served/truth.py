"""Box-score and play-by-play counts from disk, to check the stats site's numbers against (no requests)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

DATES = {2014: "2013-11-20", 2015: "2015-01-07", 2017: "2016-11-25", 2019: "2018-11-21", 2026: "2025-12-23",
         2027: "2026-11-18"}
BANDS = ["0-2 Feet - Very Tight", "2-4 Feet - Tight", "4-6 Feet - Open", "6+ Feet - Wide Open"]


def season_str(season: int) -> str:
    return f"{season - 1}-{str(season)[2:]}"


def us_date(iso: str) -> str:
    y, m, d = iso.split("-")
    return f"{m}/{d}/{y}"


def box(season: int, date: str) -> pd.DataFrame:
    """One row per player who played on `date`: game, team, opponent, FGA, FGM, FG3A, FG3M."""
    g = pd.read_parquet(ROOT / "data/raw/gamelog" / f"{season}_RS.parquet")
    g = g[g["GAME_DATE"].astype(str).str[:10] == date].copy()
    teams = g.groupby("GAME_ID")["TEAM_ID"].unique()
    g["OPP_ID"] = [next(t for t in teams[gid] if t != tid) for gid, tid in zip(g["GAME_ID"], g["TEAM_ID"])]
    return g[["GAME_ID", "TEAM_ID", "OPP_ID", "PLAYER_ID", "PLAYER_NAME", "MATCHUP", "WL", "FGA", "FGM", "FG3A",
              "FG3M", "MIN"]].reset_index(drop=True)


def pbp_shots(season: int, date: str) -> pd.DataFrame:
    """Every field-goal attempt in the play-by-play of the games on `date`."""
    games = box(season, date)["GAME_ID"].unique()
    rows = []
    for gid in games:
        f = ROOT / "data/raw/pbp" / str(season) / f"{gid}.parquet"
        if not f.exists():          # 0022600265: the game the morning job waits on (no play-by-play)
            print(f"  (no play-by-play on disk for {gid}; its players are left out)")
            continue
        p = pd.read_parquet(f)
        p = p[p["actionType"].isin(["Made Shot", "Missed Shot"])]
        rows.append(p.assign(GAME_ID=gid))
    s = pd.concat(rows, ignore_index=True)
    s["made"] = (s["actionType"] == "Made Shot").astype(int)
    s["three"] = (s["shotValue"] == 3).astype(int)
    return s


def pbp_by_period(season: int, date: str) -> pd.DataFrame:
    s = pbp_shots(season, date)
    return (s.groupby(["GAME_ID", "personId", "period"])
             .agg(FGA=("made", "size"), FGM=("made", "sum"), FG3A=("three", "sum"))
             .reset_index().rename(columns={"personId": "PLAYER_ID"}))
