"""Shared readers for the matchups slice: per-game matchup pairs, box scores, hustle, and the play-by-play's
blocks, shooting fouls and field-goal attempts with the ten on the floor (2026-27)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

R = Path("A:/code/spmm/data/raw")
S = Path("A:/code/spmm/scratch/2026-11-25_closest_defender/shared")
ME = Path("A:/code/spmm/scratch/2026-11-25_closest_defender/matchups")
DL = Path("A:/code/spmm/data/tracking/closest_defender_matchups")
OUT = ME / "out"
OUT.mkdir(exist_ok=True)
HOME = [f"h{i}" for i in range(1, 6)]
AWAY = [f"a{i}" for i in range(1, 6)]


@lru_cache(None)
def floor() -> pd.DataFrame:
    return pd.read_parquet(S / "floor_2027_RS.parquet")


@lru_cache(None)
def games() -> tuple:
    """Games with a floor table, a matchup file and a hustle file."""
    fl = set(floor().game_id.unique())
    mg = {p.stem for p in (R / "dashboards/matchups/games/2027").glob("*.parquet")}
    hg = {p.stem for p in (R / "dashboards/hustle/games/2027").glob("*.parquet")}
    bx = {p.stem for p in (R / "box/2027").glob("*.parquet")}
    return tuple(sorted(fl & mg & hg & bx))


@lru_cache(None)
def pairs() -> pd.DataFrame:
    parts = [pd.read_parquet(R / f"dashboards/matchups/games/2027/{g}.parquet") for g in games()]
    m = pd.concat(parts, ignore_index=True)
    m = m.rename(columns={"gameId": "game_id", "personIdOff": "off", "personIdDef": "dfn", "teamId": "off_team"})
    m["fg2m"] = m.matchupFieldGoalsMade - m.matchupThreePointersMade
    m["fg2a"] = m.matchupFieldGoalsAttempted - m.matchupThreePointersAttempted
    m["fg3m"] = m.matchupThreePointersMade
    m["fg3a"] = m.matchupThreePointersAttempted
    m["sec"] = m.matchupMinutesSort
    return m


@lru_cache(None)
def box() -> pd.DataFrame:
    parts = [pd.read_parquet(R / f"box/2027/{g}.parquet") for g in games()]
    b = pd.concat(parts, ignore_index=True).rename(columns={"gameId": "game_id", "personId": "pid", "teamId": "team"})
    return b


@lru_cache(None)
def hustle() -> pd.DataFrame:
    parts = [pd.read_parquet(R / f"dashboards/hustle/games/2027/{g}.parquet") for g in games()]
    return pd.concat(parts, ignore_index=True).rename(columns={"gameId": "game_id", "personId": "pid",
                                                               "teamId": "team"})


def _defenders(row_frame: pd.DataFrame, shooter_team: pd.Series) -> np.ndarray:
    """The five defenders on the floor at each row (the team other than `shooter_team`)."""
    home = row_frame[HOME].to_numpy()
    away = row_frame[AWAY].to_numpy()
    is_home = (shooter_team.to_numpy() == row_frame.home_id.to_numpy())[:, None]
    return np.where(is_home, away, home)


@lru_cache(None)
def fg_attempts() -> pd.DataFrame:
    """Every field-goal attempt of the kept games: shooter, made, value, distance, blocker if any, and the five
    defenders on the floor (d1..d5)."""
    f = floor()
    f = f[f.game_id.isin(games())]
    shots = f[f.action_type.isin(["Made Shot", "Missed Shot"])].copy()
    shots["made"] = (shots.action_type == "Made Shot").astype(int)
    blk = f[(f.action_type == "") & f.description.str.contains("BLOCK", na=False)][
        ["game_id", "action_number", "person_id"]].rename(columns={"person_id": "blocker"})
    blk = blk.drop_duplicates(["game_id", "action_number"])
    shots = shots.merge(blk, on=["game_id", "action_number"], how="left")
    shots["blocker"] = shots.blocker.fillna(0).astype(np.int64)
    d = _defenders(shots, shots.team_id)
    for i in range(5):
        shots[f"d{i + 1}"] = d[:, i]
    keep = ["game_id", "action_number", "action_id", "period", "clock_s", "team_id", "person_id", "made",
            "shot_value", "shot_dist", "x", "y", "sub_type", "blocker", "valid"] + [f"d{i}" for i in range(1, 6)]
    return shots[keep].rename(columns={"person_id": "shooter"}).reset_index(drop=True)


@lru_cache(None)
def shooting_fouls() -> pd.DataFrame:
    """Every shooting foul with its fouler and the fouled shooter (the player who takes the free throws that
    follow, X of N, not technical), whether it came on a made shot (and-one: '1 of 1' after a make at the same
    clock), and the five defenders on the floor at the foul."""
    f = floor()
    f = f[f.game_id.isin(games())].sort_values(["game_id", "action_id"]).reset_index(drop=True)
    out = []
    for gid, g in f.groupby("game_id", sort=False):
        g = g.reset_index(drop=True)
        foul_rows = np.flatnonzero(((g.action_type == "Foul") & g.sub_type.str.contains("Shooting", na=False))
                                   .to_numpy())
        ft_mask = ((g.action_type == "Free Throw") & g.sub_type.str.match(r"Free Throw \d of \d", na=False)
                   ).to_numpy()
        for r in foul_rows:
            row = g.iloc[r]
            # the next proper free throw of the other team in the same period and at the same clock
            shooter, n_of = 0, ""
            for k in range(r + 1, min(r + 15, len(g))):
                q = g.iloc[k]
                if q.period != row.period or q.clock_s != row.clock_s:
                    break
                if ft_mask[k] and q.team_id != row.team_id:
                    shooter, n_of = int(q.person_id), q.sub_type
                    break
            # a made shot by that shooter at the same clock just before the foul makes it an and-one
            and_one = False
            for k in range(r - 1, max(r - 6, -1), -1):
                q = g.iloc[k]
                if q.period != row.period or q.clock_s != row.clock_s:
                    break
                if q.action_type == "Made Shot" and int(q.person_id) == shooter:
                    and_one = True
                    break
            out.append(dict(game_id=gid, action_number=int(row.action_number), action_id=int(row.action_id),
                            period=int(row.period), clock_s=float(row.clock_s), fouler=int(row.person_id),
                            foul_team=int(row.team_id), shooter=shooter, ft_type=n_of, and_one=and_one,
                            **{c: int(row[c]) for c in HOME + AWAY}, home_id=int(row.home_id),
                            valid=bool(row.valid)))
    sf = pd.DataFrame(out)
    # defenders are the fouler's team
    home = sf[HOME].to_numpy()
    away = sf[AWAY].to_numpy()
    fh = (sf.foul_team.to_numpy() == sf.home_id.to_numpy())[:, None]
    d = np.where(fh, home, away)
    for i in range(5):
        sf[f"d{i + 1}"] = d[:, i]
    return sf.drop(columns=HOME + AWAY)


@lru_cache(None)
def bio() -> pd.DataFrame:
    import sys
    sys.path.insert(0, "A:/code/spmm/src")
    from openrapm.data.bio import player_bio
    from openrapm.data.config import load_config
    return player_bio(load_config())


def se_prop(p, n):
    return np.sqrt(p * (1 - p) / n)
