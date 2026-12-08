"""Shared loaders for the wing-defense study (the owner, 2026-12-08: "discover and solve (if applicable) the 'wing
defense' problem").  Read-only: nothing here writes a rating.

Words used below
    attacker, defender   the two players of a matchup pair (data/matchups.py)
    matchup possessions  the pair's partial possessions
    self-creation        the owner's formula (features.CREATION), per 100 of the attacker's offensive possessions
    top creator          the attacker with the most self-created shots per game on his team
    height guarded       a defender's matchup-possession-weighted mean height of the attackers he guarded: the owner's
                         proxy for defensive position (2026-10-28)
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("A:/code/spmm")
SIDE_RAW = ROOT / "data/matchups_refetch"          # the per-game matchup files of 2018-2026, fetched again 2026-12-08
OUT = ROOT / "outputs/wing_defense"
MATCHUP_SEASONS = tuple(range(2018, 2027))
SEASON_COLUMNS = {"OFF_PLAYER_ID": "attacker_id", "DEF_PLAYER_ID": "defender_id", "PARTIAL_POSS": "poss",
                  "PLAYER_PTS": "points", "TEAM_PTS": "team_points", "MATCHUP_AST": "assists",
                  "MATCHUP_TOV": "turnovers", "MATCHUP_BLK": "blocks", "MATCHUP_FGM": "fgm", "MATCHUP_FGA": "fga",
                  "MATCHUP_FG3M": "fg3m", "MATCHUP_FG3A": "fg3a", "MATCHUP_FTA": "fta", "SFL": "shooting_fouls",
                  "MATCHUP_TIME_SEC": "seconds"}
GAME_COLUMNS = {"teamId": "attacker_team_id", "personIdOff": "attacker_id", "personIdDef": "defender_id",
                "partialPossessions": "poss", "matchupMinutesSort": "seconds", "playerPoints": "points",
                "teamPoints": "team_points", "matchupAssists": "assists", "matchupTurnovers": "turnovers",
                "matchupBlocks": "blocks", "matchupFieldGoalsMade": "fgm", "matchupFieldGoalsAttempted": "fga",
                "matchupThreePointersMade": "fg3m", "matchupThreePointersAttempted": "fg3a",
                "matchupFreeThrowsAttempted": "fta", "shootingFouls": "shooting_fouls",
                "percentageTotalTimeBothOn": "share_both_on"}


@lru_cache(maxsize=1)
def config() -> dict:
    from openrapm.data.config import load_config
    return load_config()


@lru_cache(maxsize=1)
def panel() -> pd.DataFrame:
    return pd.read_parquet(ROOT / "outputs/season_panel.parquet")


@lru_cache(maxsize=1)
def ratings() -> pd.DataFrame:
    return pd.read_parquet(ROOT / "outputs/season_ratings_product.parquet")


def season_matchups(season: int) -> pd.DataFrame:
    """The league's season-total matchup table, regular season: one row per attacker and defender."""
    raw = pd.read_parquet(ROOT / f"data/raw/dashboards/matchups/season/{season}_RS.parquet")
    out = raw.rename(columns=SEASON_COLUMNS)[list(SEASON_COLUMNS.values())].apply(pd.to_numeric, errors="coerce")
    out = out[(out.poss > 0) & out.attacker_id.notna() & out.defender_id.notna()]
    return out.astype({"attacker_id": np.int64, "defender_id": np.int64}).reset_index(drop=True)


def game_folder(season: int) -> Path:
    base = ROOT / "data/raw" if season >= 2027 else SIDE_RAW
    return base / "dashboards/matchups/games" / str(season)


@lru_cache(maxsize=12)
def game_matchups(season: int) -> pd.DataFrame:
    """Every per-game matchup pair of a season on disk, regular season and playoffs: game_id and `GAME_COLUMNS`."""
    frames = []
    for path in sorted(game_folder(season).glob("*.parquet")):
        frame = pd.read_parquet(path)
        if len(frame) and "matchupMinutesSort" in frame.columns:
            frames.append(frame[list(GAME_COLUMNS)].assign(game_id=path.stem))
    raw = pd.concat(frames, ignore_index=True).rename(columns=GAME_COLUMNS)
    numeric = [c for c in raw.columns if c != "game_id"]
    raw[numeric] = raw[numeric].apply(pd.to_numeric, errors="coerce")
    raw = raw[(raw.poss > 0) & raw.attacker_id.notna() & raw.defender_id.notna()]
    return raw.astype({"attacker_id": np.int64, "defender_id": np.int64,
                       "attacker_team_id": np.int64}).reset_index(drop=True)


@lru_cache(maxsize=40)
def box(season: int) -> pd.DataFrame:
    from openrapm.data.box_scores import season_box
    from openrapm.data.ingest import played_phases
    frame = season_box([season], played_phases(season, config()), config())
    return frame.assign(game_id=frame.game_id.astype(str))


def player_teams(season: int, phase: str = "RS") -> pd.Series:
    """player_id -> the team he played the most minutes for in the phase."""
    frame = box(season)
    frame = frame[frame.phase == phase]
    minutes = frame.groupby(["player_id", "team_id"]).minutes.sum().reset_index()
    return minutes.sort_values("minutes").drop_duplicates("player_id", keep="last").set_index("player_id").team_id


def self_creation(rows: pd.DataFrame) -> np.ndarray:
    """The owner's self-created shots per 100 from a panel's offense rows (features.CREATION)."""
    from openrapm.features import CREATION, UNCENTRED_RATES, add_features
    return add_features(rows[UNCENTRED_RATES].reset_index(drop=True).copy(), CREATION)[CREATION[0]].to_numpy(float)


def player_seasons(season: int) -> pd.DataFrame:
    """One row per player of a season, indexed by player id: body, possessions on each end, his defensive box rates
    per 100 at their level, the hustle rates against the league average (2017 on), his own self-creation, his team,
    games and minutes, and the published rating with its parts (positive is good on both ends)."""
    rows = panel()
    rows = rows[rows.season == season]
    off = rows[rows.side == "O"].set_index("player_id")
    dfn = rows[rows.side == "D"].set_index("player_id")
    out = pd.DataFrame({
        "poss_off": off.possessions, "poss_def": dfn.possessions.reindex(off.index),
        "height_in": off.height_in, "weight_lb": off.weight_lb,
        "self_creation": self_creation(off),
        "team_possession_share": dfn.team_possession_share.reindex(off.index),
        "games_started_share": dfn.games_started_share.reindex(off.index),
    })
    for name in ("steals", "blocks", "def_rebounds", "off_rebounds", "fouls", "assists", "turnovers"):
        out[f"{name}_per100"] = dfn[f"{name}_per100_uncentred"].reindex(off.index)
    centre = {}
    for name in ("bad_pass_steals_per100", "lost_ball_steals_per100", "rim_blocks_per100", "shooting_fouls_per100",
                 "deflections_vs_league_avg", "contested_twos_vs_league_avg", "contested_threes_vs_league_avg",
                 "charges_drawn_vs_league_avg", "loose_balls_recovered_vs_league_avg", "def_box_outs_vs_league_avg"):
        if name in dfn.columns:
            centre[name] = dfn[name].reindex(off.index)
    out = out.assign(**centre)
    rated = ratings()
    rated = rated[rated.season == season].set_index("player_id")
    for name in ("player_name", "rating_off", "rating_def", "rating_total", "prior_off", "prior_def", "u_off",
                 "u_def", "box_adj_off", "box_adj_def", "minutes_rs", "starts_rs"):
        out[name] = rated[name].reindex(out.index)
    out["team_id"] = player_teams(season).reindex(out.index)
    games = box(season)
    games = games[(games.phase == "RS") & (games.minutes > 0)].groupby("player_id").game_id.nunique()
    out["games"] = games.reindex(out.index)
    out.insert(0, "season", season)
    return out


def assignment_from_season_totals(season: int, players: pd.DataFrame) -> pd.DataFrame:
    """Each defender's assignment from the season-total matchup table, indexed by player id:

    matchup_poss        his matchup possessions as the defender
    height_guarded      matchup-possession-weighted mean height of the attackers he guarded
    creation_guarded    the same of their self-creation per 100
    top_share           the share of his matchup possessions spent on a team's top creator, the attacker with the most
                        self-created shots per game on his team over the season
    top2_share          the same on a team's top two
    forced turnovers, blocks, shooting fouls, field-goal attempts and points allowed per 100 matchup possessions
    """
    pairs = season_matchups(season)
    per_game = players.self_creation * players.poss_off / players.games.clip(lower=1) / 100.0
    rank = (pd.DataFrame({"team_id": players.team_id, "volume": per_game}).dropna()
            .assign(rank=lambda f: f.groupby("team_id").volume.rank(ascending=False, method="first")))
    pairs = pairs.assign(height=pairs.attacker_id.map(players.height_in),
                         creation=pairs.attacker_id.map(players.self_creation),
                         rank=pairs.attacker_id.map(rank["rank"]))
    def wmean(frame, column):
        keep = frame[column].notna()
        return (frame.poss[keep] * frame[column][keep]).sum() / frame.poss[keep].sum() if keep.any() else np.nan
    rows = {}
    for defender, group in pairs.groupby("defender_id"):
        poss = group.poss.sum()
        ranked = group[group["rank"].notna()]
        rows[defender] = dict(
            matchup_poss=poss, height_guarded=wmean(group, "height"), creation_guarded=wmean(group, "creation"),
            top_share=ranked.poss[ranked["rank"] == 1].sum() / ranked.poss.sum() if len(ranked) else np.nan,
            top2_share=ranked.poss[ranked["rank"] <= 2].sum() / ranked.poss.sum() if len(ranked) else np.nan,
            forced_turnovers_per100=100 * group.turnovers.sum() / poss, matchup_blocks_per100=100 * group.blocks.sum() / poss,
            matchup_shooting_fouls_per100=100 * group.shooting_fouls.sum() / poss,
            matchup_fga_per100=100 * group.fga.sum() / poss, matchup_points_per100=100 * group.points.sum() / poss)
    return pd.DataFrame.from_dict(rows, orient="index")


def weighted_corr(x, y, w) -> float:
    x, y, w = (np.asarray(v, dtype=float) for v in (x, y, w))
    keep = np.isfinite(x) & np.isfinite(y) & np.isfinite(w) & (w > 0)
    x, y, w = x[keep], y[keep], w[keep]
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    cov = np.average((x - mx) * (y - my), weights=w)
    return float(cov / np.sqrt(np.average((x - mx) ** 2, weights=w) * np.average((y - my) ** 2, weights=w)))


def residual(y, controls, w) -> np.ndarray:
    """y with a weighted least-squares fit on `controls` (and a constant) taken out; NaN where anything is missing."""
    y = np.asarray(y, dtype=float)
    x = np.column_stack([np.ones(len(y)), *[np.asarray(c, dtype=float) for c in controls]])
    w = np.asarray(w, dtype=float)
    keep = np.isfinite(y) & np.isfinite(x).all(axis=1) & (w > 0)
    root = np.sqrt(w[keep])
    coef, *_ = np.linalg.lstsq(x[keep] * root[:, None], y[keep] * root, rcond=None)
    out = np.full(len(y), np.nan)
    out[keep] = y[keep] - x[keep] @ coef
    return out


def low_priority() -> None:
    """Put this process below normal priority, so a daytime run stays out of the owner's way (Windows only)."""
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        # the handle is pointer-sized: with ctypes' default 32-bit return the call fails without a word
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x00004000)
    except Exception:
        pass
