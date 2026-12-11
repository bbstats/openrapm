"""The season panel: what the box-score prior reads, one row per player, season and side.

Words used below
    season panel  one row per player, season and side (offense "O", defense "D"): his possessions on that side, his
                  padded box-score rates, role, score state, shot totals, career, body and team, and his team's record
                  with him on and off the court.  `features.SEASON_PANEL_COLUMNS` lists the columns in order and
                  features.py says what each one means
    design        one season's stints as the rows of a regression (design.py): the ten players on the court, the
                  points per 100 possessions they explain, the possessions as the weight; one design per target
    target        what a design's rows explain: points with expected free throws (`OFFENCE`), points with every
                  opponent three repriced at the shooter's padded three-point percentage (`DEFENCE_ALL`), plain points
    fit games     the games a row may be built from: every game of the season, or, for `openrapm folds`, three
                  quarters of them

`build_panel` writes paths.panel (outputs/season_panel.parquet): `season_panel` for every season, from all of its
games.  `season_panel(..., fit_game_ids)` builds the same rows from part of a season, every input from those games
alone (commands/within_season.py); handed every game it gives the rows `build_panel` writes.

Where each column comes from:
    possessions, the 13 rates and their `_uncentred` twins     box_rates.box_rates on the offense design
    team_possession_share, games_started_share, age            the roles table (data/roles.py), per player-season
    garbage_time_share, closeness, mean_abs_margin             `score_state`, from the stints
    the shot totals and the league levels beside them          data/shots.py, player_shot_frame
    seasons_before, career_possessions_before_k, age_at_first_season    data/roles.py, career_inputs
    height_in, weight_lb, draft_pick, seasons_with_team, teams_this_season    data/bio.py, player_inputs
    the same career counts from the debut (features.CAREER_FROM_DEBUT)  career_inputs and bio.tenure_inputs on the
                                                               roles table with the seasons before 1997 added
                                                               (data/careers.py, careers_before)
    on court, off court, on minus off                          on_court.py, on the offense design (scored) and the
                                                               DEFENCE_ALL design (allowed)
    playoff_share                                              `playoff_share`, from the stints
    the play-by-play parts (features.EVENT_RATES)              data/event_counts.py's counts, padded by
                                                               box_rates.box_rates on the offense design's games
    unassisted points and threes made with the level kept      the same, uncentered (features.UNCENTRED_EVENT_RATES)
    self-creation's counts with the level kept                 data/creation_counts.py's counts, padded the same way
                                                               (features.UNCENTRED_CREATION_RATES)
    the dashboard inputs (features.DASHBOARD_RATES)            data/dashboard_rates.py, from the cached tracking and
                                                               hustle dashboards (NaN before they start)
    fouls, goaltends, shots blocked, three-shot trips          data/foul_counts.py's counts, padded like the
                                                               play-by-play parts (features.FOUL_RATES)
    the counts over expected (features.OVER_EXPECTED)          `add_over_expected`, on each side's rows of the season
    who he guarded and who guarded him (features.MATCHUP_GAME_INPUTS)   data/matchups.py, from the per-game matchup
                                                               box scores (NaN before 2018), each partner's height,
                                                               self-creation and total creation from these rows

Example: Stephen Curry's 2016 offense row reads possessions 6,994 (his team's offensive possessions with him on the
court), assists_per100 4.25 above the average player (8.84 uncentered), team_possession_share 0.66 and playoff_share
0.18.  2026 has 582 players, so 1,164 rows.

Every fit reads the panel through `trainable_panel`, which first drops every row of a season whose Finals are not over
(`seasons.drop_untrainable`), so no prior trains on a season still being played; step 5 reads it through
`panel_and_trainable_seasons`.  `build_panel` itself reads and writes every season, the one in progress included.

`migrate_panel` wrote the panel once, on 2026-10-11, from the one the retired scripts/49_role_panel.py (with 65, 69
and 86; at the tag archive/research-2026-10) wrote under the names used before then,
outputs/role_panel_season.parquet: every column renamed
(data/legacy_names.py), the columns no reader uses dropped, the rest in `SEASON_PANEL_COLUMNS` order, the rows in
theirs (`openrapm data panel --migrate-from outputs/role_panel_season.parquet`).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from ..box_rates import box_rates, player_possessions, rate_table
from ..design import AWAY_SLOTS, HOME_SLOTS, Design
from ..features import (
    BIO,
    BODY_ESTIMATE,
    BODY_ESTIMATE_COUNTS,
    BODY_ESTIMATE_PLACEBO,
    BOX_RATES,
    CAREER,
    CAREER_FROM_DEBUT,
    CLOSENESS,
    CREATION,
    CREATION_INPUTS,
    CREATION_RATES,
    DASHBOARD_RATES,
    DERIVED,
    ERA_MARKER,
    EVENT_RATES,
    FOUL_RATES,
    GOALTEND_INPUTS,
    GOALTENDS_FROM,
    LISTED_BODY,
    MATCHUP_DEFENCE_GAME_INPUTS,
    MATCHUP_DEFENCE_PLACEBO,
    MATCHUP_GAME_INPUTS,
    OFF_COURT,
    ON_COURT,
    ON_MINUS_OFF,
    OVER_EXPECTED,
    PLAYOFF_SHARE,
    ROLE,
    SEASON_PANEL_COLUMNS,
    SHOT_LEAGUE,
    SHOT_TOTALS,
    UNCENTRED_CREATION_RATES,
    UNCENTRED_EVENT_RATES,
    UNCENTRED_RATES,
    add_features,
)
from ..on_court import offcourt_rates, oncourt_rates
from .bio import PLAYER_INPUTS, bio_inputs, player_bio, player_inputs, refresh_bio, tenure_inputs
from .careers import ROLE_COLUMNS, careers_before
from .config import resolve
from .creation_counts import CREATION_COUNTS, load_creation_counts
from .dashboard_rates import dashboard_rates, shuffled_rows
from .designs import DesignCache
from .event_counts import event_design, load_event_counts
from .foul_counts import FOUL_COUNTS, load_foul_counts
from .ingest import GAME_PREFIX, game_table, load_gamelog, raw_dir
from .legacy_names import is_deleted, translate_frame
from .matchups import matchup_defence_inputs, matchup_inputs, matchup_pairs, stint_ends
from .roles import (
    ROLE_PHASES,
    build_roles,
    career_inputs,
    player_season_inputs,
    role_inputs_by_column,
    roles_from_boxes,
    season_ages,
    shares_from_stints,
)
from .seasons import drop_untrainable, in_progress, trainable_through
from .shots import DEFENSE_TARGETS, SHOT_LEAGUE_COLS, SHOT_TOTAL_COLS, player_shot_frame

__all__ = ["OFFENCE", "DEFENCE_ALL", "PANEL_TARGETS", "SeasonTables", "roles_from_games", "score_state",
           "playoff_share", "cut_design", "fit_designs", "season_to_date", "SeasonSources", "SeasonPanel",
           "season_panel",
           "add_over_expected", "fill_missing_score_state", "build_panel", "write_panel", "build_panel_so_far",
           "write_panel_so_far", "panel_sources", "regular_season_cut",
           "trainable_panel", "trainable_panel_so_far", "in_progress_panel", "panel_and_trainable_seasons",
           "panel_from_old_names", "migrate_panel"]

OFFENCE = "points_with_expected_free_throws"
DEFENCE_ALL = "points_with_expected_opponent_threes_all"
PANEL_TARGETS = (OFFENCE, DEFENCE_ALL)            # the designs one season's rows are built from
SIDES = ("O", "D")
OLD_PANEL = "role_panel_season.parquet"          # the old-named panel's file name, beside the new one
# the columns the old-named panel carried: every column but the play-by-play parts (added 2026-10-12), the career
# counted from the debut (added 2026-10-13), the dashboard inputs (added 2026-10-14), the uncentered parts (added
# 2026-10-25), experiment 119's counts and the per-game matchup inputs (added 2026-10-28) and experiment 148's four
# columns (added 2026-12-08) and experiment 151's four (added 2026-12-10)
MIGRATED_PANEL_COLUMNS = [column for column in SEASON_PANEL_COLUMNS
                          if column not in EVENT_RATES and column not in CAREER_FROM_DEBUT
                          and column not in DASHBOARD_RATES and column not in ERA_MARKER
                          and column not in UNCENTRED_EVENT_RATES and column not in UNCENTRED_CREATION_RATES
                          and column not in CREATION_INPUTS and column not in FOUL_RATES
                          and column not in OVER_EXPECTED and column not in MATCHUP_GAME_INPUTS
                          and column not in MATCHUP_DEFENCE_GAME_INPUTS and column not in MATCHUP_DEFENCE_PLACEBO
                          and column not in BODY_ESTIMATE and column not in BODY_ESTIMATE_PLACEBO]
STINT_COLUMNS = ["game_id", "period", *HOME_SLOTS, *AWAY_SLOTS, "poss_h", "poss_a", "margin_h", "is_gt"]
# The data layer's names for the body and shot columns, against the panel's (the pairs are pinned in
# tests/test_features.py and tests/test_panel.py); data/roles.py builds the role and career columns under the panel's
# own names.
BIO_NAMES = dict(zip(PLAYER_INPUTS, BIO))
SHOT_NAMES = dict(zip([*SHOT_TOTAL_COLS, *SHOT_LEAGUE_COLS], [*SHOT_TOTALS, *SHOT_LEAGUE]))
# what total creation adds to self-creation (data/matchups.py): the owner's estimated potential assists, experiment 112
POTENTIAL_ASSISTS = "potential_assists_estimated_per100"
# lineup slot -> (his team's possessions, the opponent's possessions)
SCORE_SLOTS = ([(f"h{i}", "poss_h", "poss_a") for i in range(1, 6)]
               + [(f"a{i}", "poss_a", "poss_h") for i in range(1, 6)])


def share_cap(cfg: dict) -> float:
    """config.yaml's roles.share_cap: team_possession_share stops at one full team-season of possessions (0.9)."""
    return float(cfg.get("roles", {}).get("share_cap", 0.9))


# ------------------------------------------------------------------------------------------ one season's games
class SeasonTables:
    """One season's per-game tables (regular season and playoffs): the stints and each game's two teams, read at once;
    the box scores and the ages, read when first asked for (only rebuilding the role rows from part of the season,
    `roles_from_games`, needs them)."""

    def __init__(self, season: int, cfg: dict):
        self.season, self.cfg = int(season), cfg
        stints, games = [], []
        for phase in ROLE_PHASES:
            path = resolve(cfg, "stints") / f"{season}_{phase}.parquet"
            if path.exists():
                stints.append(pd.read_parquet(path, columns=STINT_COLUMNS).assign(phase=phase))
                games.append(game_table(load_gamelog(season, phase, cfg)))
        self.stints = pd.concat(stints, ignore_index=True)
        self.stints["game_id"] = self.stints["game_id"].astype(str)
        self.games = pd.concat(games, ignore_index=True)
        self.games["game_id"] = self.games["game_id"].astype(str)

    @cached_property
    def boxes(self) -> dict:
        """{game_id: the game's box score (teamId, personId, minutes)}, regular season then playoffs."""
        box_dir = raw_dir(self.cfg) / "box" / str(self.season)
        return {path.stem: pd.read_parquet(path, columns=["teamId", "personId", "minutes"])
                for phase in ROLE_PHASES for path in sorted(box_dir.glob(f"{GAME_PREFIX[phase]}*.parquet"))}

    @cached_property
    def ages(self) -> pd.DataFrame:
        """player_id, season, age from the bio feed (data/roles.py, season_ages)."""
        return season_ages(self.season, self.cfg)

    @cached_property
    def event_counts(self) -> pd.DataFrame:
        """The season's play-by-play counts per game, phase and player (data/event_counts.py), as cached by
        `openrapm data events`."""
        return load_event_counts(self.season, self.cfg)

    @cached_property
    def creation_counts(self) -> pd.DataFrame:
        """The season's self-creation counts per game, phase and player (data/creation_counts.py), as cached by
        `openrapm data events`."""
        return load_creation_counts(self.season, self.cfg)

    @cached_property
    def foul_counts(self) -> pd.DataFrame:
        """The season's fouls, goaltends, shots blocked and three-shot trips per game, phase and player
        (data/foul_counts.py), as cached by `openrapm data events`."""
        return load_foul_counts(self.season, self.cfg)


def roles_from_games(tables: SeasonTables, keep_ids: set) -> tuple:
    """The season's role rows (`roles.season_roles` and `build_roles`' age join) from the games `keep_ids` only: the
    same arithmetic on fewer games, so the team's possessions behind team_possession_share are its possessions in
    those games.  Returns (role rows, the box-score games read, the stint games read)."""
    boxes = {game: box for game, box in tables.boxes.items() if game in keep_ids}
    roles = roles_from_boxes(boxes)
    stints = tables.stints[tables.stints["game_id"].isin(keep_ids)]
    shares = shares_from_stints(stints, tables.games)
    out = roles.merge(shares, on=["player_id", "team_id"], how="outer")
    out[["games", "starts", "minutes", "poss_on"]] = out[["games", "starts", "minutes", "poss_on"]].fillna(0.0)
    team_poss = shares.drop_duplicates("team_id").set_index("team_id")["team_poss"]
    out["team_poss"] = out["team_poss"].fillna(out["team_id"].map(team_poss))
    out.insert(1, "season", tables.season)
    out = out.merge(tables.ages, on=["player_id", "season"], how="left")
    return out, set(boxes), set(stints["game_id"].unique())


def score_state(stints: pd.DataFrame, season: int) -> pd.DataFrame:
    """Per player and side, the score state his possessions came in (notes/DECISIONS.md, experiment 14):

        garbage_time_share  share of his possessions in garbage time (config.yaml garbage_time)
        closeness           possession-weighted mean of 1 / max(|margin|, 1)
        mean_abs_margin     possession-weighted mean |margin|

    weighted on offense by his team's possessions, on defense by the opponent's.

    Example: 600 possessions with 120 in garbage time give garbage_time_share 0.2.
    """
    st = stints.copy()
    st["abs_margin_"] = st["margin_h"].abs()
    st["closeness_"] = 1.0 / np.maximum(st["abs_margin_"], 1.0)
    st["is_gt_"] = st["is_gt"].astype(float)
    rows = []
    for slot, own, opponent in SCORE_SLOTS:
        for side, poss_col in (("O", own), ("D", opponent)):
            part = st[[slot, poss_col, "abs_margin_", "closeness_", "is_gt_"]].copy()
            part.columns = ["player_id", "poss", "abs_margin_", "closeness_", "is_gt_"]
            part["side"] = side
            rows.append(part)
    d = pd.concat(rows, ignore_index=True)
    d = d[(d["player_id"] > 0) & (d["poss"] > 0)]
    for column in ("abs_margin_", "closeness_", "is_gt_"):
        d[f"w_{column}"] = d["poss"] * d[column]
    g = d.groupby(["player_id", "side"], as_index=False).agg(
        poss=("poss", "sum"), w_gt=("w_is_gt_", "sum"), w_margin=("w_abs_margin_", "sum"),
        w_close=("w_closeness_", "sum"))
    g["season"] = season
    g["garbage_time_share"] = g["w_gt"] / g["poss"]
    g["mean_abs_margin"] = g["w_margin"] / g["poss"]
    g["closeness"] = g["w_close"] / g["poss"]
    return g[["player_id", "season", "side", *CLOSENESS]]


def playoff_share(stints: pd.DataFrame, games: pd.DataFrame) -> pd.Series:
    """player_id -> the share of his possessions on the court that came in the playoffs: 1 - regular-season
    possessions / all possessions, summed over his teams.

    Example: 2,400 possessions with 2,100 in the regular season give 1 - 2100 / 2400 = 0.125.
    """
    both = shares_from_stints(stints, games)
    regular = shares_from_stints(stints[stints["phase"] == "RS"], games)
    both = both[both.poss_on > 0].groupby("player_id").poss_on.sum()
    regular = regular[regular.poss_on > 0].groupby("player_id").poss_on.sum()
    return (1.0 - regular.reindex(both.index).fillna(0.0) / both).clip(0.0, 1.0).rename(PLAYOFF_SHARE[0])


# ---------------------------------------------------------------------------------- the designs of the fit games
def cut_design(design: Design, keep_idx: np.ndarray) -> Design:
    """The design restricted to the games `keep_idx` (game_idx values): its rows AND its per-game box-score and
    possession tables.

    `Design.subset` keeps the whole season's box and possession tables, and those are what the padded rates and
    the possessions are built from, so a fit on part of the season would still read every game's box score (the leak
    FINDINGS 31 found, closed the same way: the tables are cut with the rows).  `games` (ids, dates, phases: no
    outcomes) is kept whole so game_idx still indexes it."""
    keep = np.isin(design.rows["game_idx"].to_numpy(), keep_idx)
    sub = design.subset(keep)
    return Design(sub.X_src, sub.y, sub.w, sub.groups, sub.spec,
                  design.game_box[design.game_box["game_idx"].isin(keep_idx)].reset_index(drop=True),
                  design.game_poss[design.game_poss["game_idx"].isin(keep_idx)].reset_index(drop=True),
                  sub.rows, design.games, sub.counters)


def fit_designs(season: int, cfg: dict, whole: dict, fit_game_ids) -> dict:
    """{target: the design of the fit games}, one per target of `whole` (the season's designs, "pts" among them).

    "pts" and the other point targets are cut to the fit games (`cut_design`); a defensive target is rebuilt on the cut
    points design, the shooters' three-point percentages that reprice the opponents' threes counted from the fit games
    too (FINDINGS 31's x3def row)."""
    games = whole["pts"].games
    fit_ids = {str(game) for game in fit_game_ids}
    fit_idx = np.sort(games.loc[games["game_id"].astype(str).isin(fit_ids), "game_idx"].to_numpy())
    points = cut_design(whole["pts"], fit_idx)
    keep = {int(season): sorted(fit_ids)}
    out = {}
    for target, design in whole.items():
        if target in DEFENSE_TARGETS:
            out[target] = DEFENSE_TARGETS[target]([int(season)], cfg, points, keep=keep)[0]
        else:
            out[target] = points if target == "pts" else cut_design(design, fit_idx)
    return out


def season_to_date(games: pd.DataFrame, share: float) -> tuple[set, float]:
    """(the game ids of the season so far, the share of the regular season they hold) on the day the first `share` of
    the season's regular-season games had been played: every regular-season game of that day or before it, in date
    order (`game_idx`), and no playoff game.

    A rating built from these games is the rating as it stood that evening; the games after it, the rest of the regular
    season and the playoffs, are the ones it can be scored on (`openrapm folds --cut`).  The share returned counts the
    regular-season games kept over all of the season's regular-season games, a little above `share` when that day
    held more games.

    Example: 2024 has 1,230 regular-season games.  A quarter of them, 307.5, is reached with the 308th, played on
    2023-12-07, the last game of that day, so the season so far is 308 games and its share 308 / 1,230 = 0.2504.
    """
    if not 0.0 < float(share) < 1.0:
        raise ValueError(f"the season so far is a share between 0 and 1 of the regular season, not {share}")
    regular = games[games["phase"] == "RS"].sort_values("game_idx", kind="stable")
    reached = int(np.ceil(float(share) * len(regular)))
    last_day = regular["game_date"].iloc[max(reached, 1) - 1]
    kept = regular[regular["game_date"] <= last_day]
    return set(kept["game_id"].astype(str)), len(kept) / len(regular)


# ----------------------------------------------------------------------------------------- one season's rows
@dataclass
class SeasonSources:
    """What a season's rows are read from besides its designs."""
    tables: SeasonTables          # the season's stints, games and (on first use) box scores
    roles: pd.DataFrame           # the roles table, every season (data/roles.py, build_roles)
    inputs: pd.DataFrame          # player_season_inputs of the roles table
    # the seasons before the roles table starts, as its rows (data/careers.py, careers_before); empty, the columns
    # counted from the debut equal the ones counted from 1997
    debut: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=ROLE_COLUMNS))


@dataclass
class SeasonPanel:
    """One season's panel rows and what they were built from."""
    season: int
    rows: pd.DataFrame            # SEASON_PANEL_COLUMNS
    roles: pd.DataFrame           # the season's role rows, one per player and team (from the fit games)
    games_read: dict = field(default_factory=dict)     # {what: the game ids it read}, for the folds' leak checks


@dataclass
class _RoleHistory:
    roles: pd.DataFrame           # the roles table with the season's rows from the fit games
    inputs: pd.DataFrame          # player_season_inputs of it
    season_roles: pd.DataFrame
    games_read: dict


def _role_history(season: int, sources: SeasonSources, fit: set | None, cap: float) -> _RoleHistory:
    """The roles table and its per-season inputs as the season's rows see them: as stored for every game, or with the
    season's rows rebuilt from the fit games (every other season as stored)."""
    if fit is None:
        return _RoleHistory(sources.roles, sources.inputs, sources.roles[sources.roles.season == season], {})
    rebuilt, box_games, stint_games = roles_from_games(sources.tables, fit)
    own = rebuilt[list(sources.roles.columns)]
    roles = pd.concat([sources.roles[sources.roles.season != season], own], ignore_index=True)
    inputs = pd.concat([sources.inputs[sources.inputs.season != season], player_season_inputs(own, cap=cap)],
                       ignore_index=True)
    return _RoleHistory(roles, inputs, rebuilt, {"role box scores": box_games, "role stints": stint_games})


def _from_debut(season: int, history: _RoleHistory, debut: pd.DataFrame, players, age, cap: float) -> pd.DataFrame:
    """features.CAREER_FROM_DEBUT, one row per player in `players`: `career_inputs` and the tenure of data/bio.py on the
    history with the seasons before the roles table (`debut`) added in front.

    Example: A.C. Green's 1997 row counts his eleven seasons since 1985-86, where the history alone counts none.
    """
    roles, inputs = history.roles, history.inputs
    if len(debut):
        roles = pd.concat([debut[list(roles.columns)], roles], ignore_index=True)
        inputs = pd.concat([player_season_inputs(debut, cap=cap)[list(inputs.columns)], inputs], ignore_index=True)
    career = career_inputs(inputs, season, players, age=age)
    out = pd.DataFrame({name: career[old].to_numpy(dtype=float) for old, name in zip(CAREER, CAREER_FROM_DEBUT)})
    out[CAREER_FROM_DEBUT[3]] = tenure_inputs(roles, [season], players)["tenure"].to_numpy(dtype=float)
    return out


def _player_columns(season: int, cfg: dict, designs: dict, history: _RoleHistory, fit: set | None,
                    debut: pd.DataFrame) -> pd.DataFrame:
    """The columns that are the same on both of a player's rows, one row per player column: role, shot totals, on and
    off court, career, body and team, and the career counted from the debut."""
    offence, defence = designs[OFFENCE], designs[DEFENCE_ALL]
    players = offence.spec.players["player_id"].to_numpy()
    role = role_inputs_by_column(offence, history.inputs, cap=share_cap(cfg))
    shots = player_shot_frame([season], cfg, players, keep=None if fit is None else {season: sorted(fit)})
    frame = pd.DataFrame({"player_id": players})
    for name in ROLE:
        frame[name] = role[name].to_numpy()
    for old, name in SHOT_NAMES.items():
        frame[name] = shots[old].to_numpy(dtype=float)
    frame = pd.concat([frame, oncourt_rates(offence, defence), offcourt_rates(offence, defence)], axis=1)
    frame[ON_MINUS_OFF[0]] = frame[ON_COURT[0]] - frame[OFF_COURT[0]]
    frame[ON_MINUS_OFF[1]] = frame[ON_COURT[1]] - frame[OFF_COURT[1]]
    career = career_inputs(history.inputs, season, players, age=frame["age"].to_numpy())
    body = player_inputs(cfg, history.roles, [season], players)
    for name in CAREER:
        frame[name] = career[name].to_numpy(dtype=float)
    for old, name in BIO_NAMES.items():
        frame[name] = body[old].to_numpy(dtype=float)
    from_debut = _from_debut(season, history, debut, players, frame["age"].to_numpy(), share_cap(cfg))
    for name in CAREER_FROM_DEBUT:
        frame[name] = from_debut[name].to_numpy(dtype=float)
    return frame


def _side_rows(side: str, season: int, rates, parts, creation, fouls, players: pd.DataFrame,
               dashboards: dict) -> pd.DataFrame:
    """A side's rows: the keys, his possessions and padded rates on that side, the columns both sides share, then
    the play-by-play parts on that side (centered), the dashboard inputs (data/dashboard_rates.py), the two parts
    self-creation reads with the league level kept (features.UNCENTRED_EVENT_RATES), its own counts, padded,
    level kept (features.UNCENTRED_CREATION_RATES), and the fouls, goaltends, shots blocked and three-shot trips
    (features.FOUL_RATES, centered)."""
    possessions = (rates.offence if side == "O" else rates.defence).possessions
    keys = pd.DataFrame({"side": side, "player_id": players["player_id"].to_numpy(), "season": season,
                         "possessions": possessions})
    chosen = parts.offence if side == "O" else parts.defence
    events = pd.DataFrame(chosen.centred, columns=EVENT_RATES)
    uncentred = pd.DataFrame(chosen.rates[:, [EVENT_RATES.index(name.removesuffix("_uncentred"))
                                              for name in UNCENTRED_EVENT_RATES]], columns=UNCENTRED_EVENT_RATES)
    made = creation.offence if side == "O" else creation.defence
    own = pd.DataFrame(made.rates, columns=UNCENTRED_CREATION_RATES)
    measured = pd.DataFrame(made.centred[:, [CREATION_RATES.index(name) for name in CREATION_INPUTS]],
                            columns=CREATION_INPUTS)
    called = pd.DataFrame((fouls.offence if side == "O" else fouls.defence).centred, columns=FOUL_RATES)
    return pd.concat([keys, rate_table(rates, side, BOX_RATES), players.drop(columns="player_id"), events,
                      dashboards[side], uncentred, own, measured, called], axis=1)


def _weighted_sum(rows: pd.DataFrame, weights: dict) -> np.ndarray:
    return sum(weight * rows[name].to_numpy(float) for name, weight in weights.items())


def add_over_expected(rows: pd.DataFrame) -> pd.DataFrame:
    """One season's rows with features.OVER_EXPECTED joined on: on each side, each count minus the count a straight
    line through that side's players expects from the others, the line fitted by least squares weighted by
    possessions on the rows with possessions.  Every rate is centered, so the intercept takes the league levels.  The
    columns are built apart and joined once, so the frame stays in one block.

    Example, 2025 defense, players with 2,500+ possessions: blocks over those expected from fouls reads Wembanyama
    +4.52 and Kessler +2.77 at the top, Niang -1.02 at the bottom."""
    over = pd.DataFrame(np.nan, index=rows.index, columns=list(OVER_EXPECTED))
    for _, at in rows.groupby("side").groups.items():
        part = rows.loc[at]
        weight = np.sqrt(part["possessions"].to_numpy(float))
        for name, (count, givens) in OVER_EXPECTED.items():
            target = _weighted_sum(part, count)
            given = np.column_stack([np.ones(len(part)), *(_weighted_sum(part, one) for one in givens)])
            fit = (weight > 0) & np.isfinite(target) & np.isfinite(given).all(axis=1)
            if not fit.any():                  # the goaltends before 2002: missing, and so is what is over them
                continue
            line = np.linalg.lstsq(given[fit] * weight[fit, None], target[fit] * weight[fit], rcond=None)[0]
            over.loc[at, name] = target - given @ line
    return pd.concat([rows, over], axis=1)


def _matchup_partners(rows: pd.DataFrame, parts) -> pd.DataFrame:
    """Each player's height, self-creation, total creation and offensive possessions in the fit games, indexed by
    player id, for data/matchups.py: self-creation from his offense row's uncentered rates (features.CREATION); total
    creation adds the owner's estimated potential assists at their level, from the uncentered play-by-play parts
    (features.DERIVED).  The offense rows and `parts` share the offense design's player order.

    Example: Shai Gilgeous-Alexander 2026, the whole season: 23.57 self-created shots and about 13 estimated potential
    assists per 100."""
    offence = rows[rows["side"] == "O"]
    creation = add_features(offence[UNCENTRED_RATES].copy(), CREATION)[CREATION[0]].to_numpy(dtype=float)
    passes = sum(weight * parts.offence.rates[:, EVENT_RATES.index(name)]
                 for name, weight in DERIVED[POTENTIAL_ASSISTS].items())
    return pd.DataFrame({"height_in": offence["height_in"].to_numpy(dtype=float), "self_creation_per100": creation,
                         "total_creation_per100": creation + passes,
                         "possessions": offence["possessions"].to_numpy(dtype=float)},
                        index=offence["player_id"].to_numpy())


def _add_matchups(rows: pd.DataFrame, pairs: pd.DataFrame | None, parts, stints: pd.DataFrame,
                  games: pd.DataFrame) -> pd.DataFrame:
    """The rows with features.MATCHUP_GAME_INPUTS joined on, a player's values on both of his rows (data/matchups.py);
    missing for a season without per-game matchups and for a player without pairs.  Copied once joined, so the
    columns added after it do not meet a frame in too many pieces (pandas' fragmentation warning)."""
    values = pd.DataFrame(np.nan, index=rows.index, columns=MATCHUP_GAME_INPUTS)
    if pairs is not None:
        inputs = matchup_inputs(pairs, _matchup_partners(rows, parts), stints, games)
        values = inputs.reindex(rows["player_id"].to_numpy()).set_axis(rows.index)
    return pd.concat([rows, values], axis=1).copy()


def _add_matchup_defence(rows: pd.DataFrame, cfg: dict, season: int, stints: pd.DataFrame) -> pd.DataFrame:
    """The rows with features.MATCHUP_DEFENCE_GAME_INPUTS and their shuffled copies (MATCHUP_DEFENCE_PLACEBO) joined
    on, a player's values on both of his rows: Box Adj's two matchup inputs on the defense end from the fit games, by
    the function Box Adj reads them from (data/matchups.matchup_defence_inputs, handed the offense rows with
    possessions and the stints as `stint_ends`), so the box-score prior can be offered the same numbers (experiment
    148).

    All four are missing unless the config sets `panel_matchup_defence`, which config.yaml does not: the shipped panel
    and the morning job read no pair's turnovers.  With it they are missing for a season before the matchup box scores
    and for a player without pairs, and a season from 2018 on without its files stops the build.  The copies: the
    players who have a value trade their two among themselves by one permutation (dashboard_rates.shuffled_rows).
    """
    values = pd.DataFrame(np.nan, index=rows.index, columns=[*MATCHUP_DEFENCE_GAME_INPUTS, *MATCHUP_DEFENCE_PLACEBO])
    if cfg.get("panel_matchup_defence", False):
        offence = rows.loc[(rows["side"] == "O") & (rows["possessions"] > 0), ["player_id", *UNCENTRED_RATES]]
        players = pd.unique(rows["player_id"])
        read = matchup_defence_inputs(cfg, season, stint_ends(stints), offence)[MATCHUP_DEFENCE_GAME_INPUTS]
        read = read.reindex(players)
        copies = pd.DataFrame(shuffled_rows(read.to_numpy(dtype=float), season), index=players,
                              columns=MATCHUP_DEFENCE_PLACEBO)
        values = pd.concat([read, copies], axis=1).reindex(rows["player_id"].to_numpy()).set_axis(rows.index)
    return pd.concat([rows, values], axis=1).copy()


# ------------------------------------------------------------------- height and weight estimated from the counts
# Experiment 151 (features.BODY_ESTIMATE): the line from the counts to the listings, one per rated season and player
# group, written beside the panel by `build_panel` and read back by every other build of a season's rows (a fold's,
# a season so far's), so each applies the lines fitted on the same finished seasons to the counts of its own games.
BODY_ESTIMATE_FILE = "body_estimate.json"
BODY_ESTIMATE_GROUPS = 5            # a player's group: player_id % 5; his estimate reads the line fitted without it
BODY_ESTIMATE_PENALTY = 1e-4        # the ridge penalty, times the mean diagonal of the standardized columns
BODY_ESTIMATE_NEAR = 1              # a rated season's line never trains on it or the seasons within 1 of it
_BODY_LINES: dict = {}              # (path, modified) -> the lines read from it


def _season_centred(frame: pd.DataFrame, seasons, weights) -> pd.DataFrame:
    """`frame` less each column's possession-weighted mean within its season, over the rows that have the column; a
    missing value stays missing.

    Example: one season, two players of 300 and 100 possessions at 1.0 and 5.0: the mean is 2.0, so -1.0 and +3.0."""
    w = pd.Series(np.asarray(weights, dtype=float), index=frame.index)
    keys = np.asarray(seasons)
    top = frame.fillna(0.0).mul(w, axis=0).groupby(keys).transform("sum")
    bottom = frame.notna().astype(float).mul(w, axis=0).groupby(keys).transform("sum")
    return frame - top / bottom.where(bottom > 0)


def _ridge_line(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """(columns x targets): the least squares of `y` on `x` weighted by `w`, both centered so no intercept, each column
    scaled to one standard deviation and a ridge penalty of `BODY_ESTIMATE_PENALTY` x the mean diagonal; a column with
    no spread gets 0."""
    weighted = x * w[:, None]
    gram = weighted.T @ x
    spread = np.diag(gram) / w.sum()
    scale = np.where(spread > 0, 1.0 / np.sqrt(np.where(spread > 0, spread, 1.0)), 0.0)
    gram = gram * np.outer(scale, scale)
    ridge = BODY_ESTIMATE_PENALTY * float(np.mean(np.diag(gram)))
    return np.linalg.solve(gram + ridge * np.eye(len(scale)), (weighted.T @ y) * scale[:, None]) * scale[:, None]


def body_estimate_lines(panel: pd.DataFrame, seasons, through: int) -> dict:
    """{season: player groups x counts x 2}: for each of `seasons`, the straight line from features.BODY_ESTIMATE_COUNTS
    to height_in and weight_lb fitted without each player group and without the season and the seasons within
    `BODY_ESTIMATE_NEAR` of it.  Fitted by least squares weighted by possessions on `panel`'s offense rows with
    possessions of the finished seasons, `through` the last, counts and listings centered within season; a missing
    count (goaltends before 2002) reads 0 once centered.  The season means read every player of the season, his own
    group too, as the screen's did, so a player's own rows reach the line that estimates him only through his
    seasons' means.

    Example: rating 2019, a player of group 3 reads the line fitted on groups 0, 1, 2 and 4 of every finished season
    but 2018 to 2020."""
    rows = panel[(panel["side"] == "O") & (panel["possessions"] > 0)
                 & (panel["season"].astype(int) <= int(through))].reset_index(drop=True)
    w = rows["possessions"].to_numpy(float)
    years = rows["season"].to_numpy(dtype=int)
    x = _season_centred(rows[BODY_ESTIMATE_COUNTS].astype(float), years, w).fillna(0.0).to_numpy()
    y = _season_centred(rows[list(LISTED_BODY)].astype(float), years, w).to_numpy()
    known = np.isfinite(y).all(axis=1)
    group = rows["player_id"].to_numpy(dtype=np.int64) % BODY_ESTIMATE_GROUPS
    lines = {}
    for season in seasons:
        far = known & (np.abs(years - int(season)) > BODY_ESTIMATE_NEAR)
        lines[int(season)] = np.stack([_ridge_line(x[far & (group != g)], y[far & (group != g)], w[far & (group != g)])
                                       for g in range(BODY_ESTIMATE_GROUPS)])
    return lines


def body_estimate_values(rows: pd.DataFrame, lines: dict) -> pd.DataFrame:
    """player_id -> features.BODY_ESTIMATE for one season's rows, every game of it or a fold's fit games: his offense
    row's counts, less their possession-weighted mean over those rows, through the line of his player group
    (`body_estimate_lines`)."""
    offence = rows[rows["side"] == "O"].drop_duplicates("player_id")
    season = int(offence["season"].iloc[0])
    w = offence["possessions"].to_numpy(float)
    x = _season_centred(offence[BODY_ESTIMATE_COUNTS].astype(float), np.zeros(len(offence)), w).fillna(0.0)
    group = offence["player_id"].to_numpy(dtype=np.int64) % BODY_ESTIMATE_GROUPS
    values = np.einsum("ij,ijk->ik", x.to_numpy(), lines[season][group])
    return pd.DataFrame(values, index=offence["player_id"].to_numpy(), columns=BODY_ESTIMATE)


def _body_estimate_columns(rows: pd.DataFrame, lines: dict, season: int) -> pd.DataFrame:
    """`rows`' index -> features.BODY_ESTIMATE and BODY_ESTIMATE_PLACEBO, a player's values on both of his rows; the
    copies: the players trade their two among themselves by one permutation (dashboard_rates.shuffled_rows)."""
    values = body_estimate_values(rows, lines)
    copies = pd.DataFrame(shuffled_rows(values.to_numpy(float), season), index=values.index,
                          columns=BODY_ESTIMATE_PLACEBO)
    return pd.concat([values, copies], axis=1).reindex(rows["player_id"].to_numpy()).set_axis(rows.index)


def body_estimate_path(cfg: dict) -> Path:
    """Where `build_panel` writes the estimate's lines: beside paths.panel."""
    return resolve(cfg, "panel").with_name(BODY_ESTIMATE_FILE)


def read_body_estimate_lines(cfg: dict) -> dict:
    """The lines `build_panel` wrote (`body_estimate_lines`), {season: groups x counts x 2}."""
    path = body_estimate_path(cfg)
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist: build the season panel under panel_body_estimate first "
                                "(`openrapm data panel`), which fits the lines every other build applies")
    key = (str(path), path.stat().st_mtime_ns)
    if key not in _BODY_LINES:
        stored = json.loads(path.read_text(encoding="utf-8"))
        if stored["counts"] != BODY_ESTIMATE_COUNTS:
            raise ValueError(f"{path} was fitted on other counts than features.BODY_ESTIMATE_COUNTS")
        _BODY_LINES[key] = {int(season): np.asarray(value, dtype=float) for season, value in stored["lines"].items()}
    return _BODY_LINES[key]


def _add_body_estimate(rows: pd.DataFrame, season: int, lines: dict | None) -> pd.DataFrame:
    """The rows with features.BODY_ESTIMATE and BODY_ESTIMATE_PLACEBO joined on, from `lines`; all four missing
    without them."""
    values = pd.DataFrame(np.nan, index=rows.index, columns=[*BODY_ESTIMATE, *BODY_ESTIMATE_PLACEBO])
    if lines is not None:
        values = _body_estimate_columns(rows, lines, season)
    return pd.concat([rows, values], axis=1).copy()


def with_body_estimate(cfg: dict, panel: pd.DataFrame) -> pd.DataFrame:
    """`panel`, every season of it, with the estimate's four columns filled: the lines fitted on its finished seasons
    (`body_estimate_lines`) for every season it holds, written to `body_estimate_path` first."""
    through = trainable_through(cfg)
    seasons = sorted(int(season) for season in panel["season"].unique())
    lines = body_estimate_lines(panel, seasons, through)
    path = body_estimate_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(counts=BODY_ESTIMATE_COUNTS, listings=list(LISTED_BODY),
                                    groups=BODY_ESTIMATE_GROUPS, penalty=BODY_ESTIMATE_PENALTY,
                                    exclude_near=BODY_ESTIMATE_NEAR, trained_through=int(through),
                                    lines={str(season): value.tolist() for season, value in lines.items()})),
                    encoding="utf-8")
    columns = [*BODY_ESTIMATE, *BODY_ESTIMATE_PLACEBO]
    filled = pd.concat([_body_estimate_columns(part, lines, int(season))
                        for season, part in panel.groupby("season", sort=True)])
    panel[columns] = filled.reindex(panel.index)[columns]
    return panel


def body_table(cfg: dict) -> pd.DataFrame:
    """player_id -> height_in, weight_lb: the body target's inputs (box_rates.body_targets), from the bio feed, a
    player the feed never listed at its medians, as the panel's own body columns (data/bio.py)."""
    bio = player_bio(cfg)
    aligned = bio_inputs(bio, bio.player_id.to_numpy())
    return pd.DataFrame({"height_in": aligned.height.to_numpy(float), "weight_lb": aligned.weight.to_numpy(float)},
                        index=bio.player_id.to_numpy())


def season_panel(season: int, cfg: dict, designs: dict, sources: SeasonSources, fit_game_ids=None,
                 body_estimate: bool = True) -> SeasonPanel:
    """One season's panel rows, every input from the fit games: all of the season's games when `fit_game_ids` is None.

    `designs` holds the season's `OFFENCE` and `DEFENCE_ALL` designs of the same games (`fit_designs` cuts them to
    part of a season).  The rows: offense then defense, each in the design's player order; `SEASON_PANEL_COLUMNS`.
    Under the config key `panel_body_estimate` the estimate's four columns are filled from the lines `build_panel`
    wrote (`read_body_estimate_lines`); `body_estimate` False leaves them missing, for `build_panel`, which fits the
    lines once every season is built.
    """
    season = int(season)
    fit = None if fit_game_ids is None else {str(game) for game in fit_game_ids}
    history = _role_history(season, sources, fit, share_cap(cfg))
    body = body_table(cfg) if cfg["pad_target"] == "body_and_possessions" else None
    # the one padding for the box rates and every play-by-play, self-creation and foul rate (box_rates.py)
    padding = dict(pad_target=cfg["pad_target"], body=body, pad_k_around=cfg.get("pad_k_around", "league"),
                   pad_bin_target=cfg.get("pad_bin_target", "none"))
    rates = box_rates(designs[OFFENCE], **padding)
    # after the 13 rates, so the event design shares the matrix box_rates built (data/event_counts.py)
    event_counts, event_games = event_design(designs[OFFENCE], sources.tables.event_counts)
    parts = box_rates(event_counts, **padding)
    creation_counts, creation_games = event_design(designs[OFFENCE], sources.tables.creation_counts, CREATION_COUNTS)
    creation = box_rates(creation_counts, **padding)
    foul_counts, foul_games = event_design(designs[OFFENCE], sources.tables.foul_counts, FOUL_COUNTS)
    fouls = box_rates(foul_counts, **padding)
    players = _player_columns(season, cfg, designs, history, fit, sources.debut)
    # the tracking dashboards are season totals: a fold scales them to the share of the season it fits on; the hustle
    # counts are summed over the games themselves, over the possessions of the games read (dashboard_rates.py).  The
    # season in progress reads the league's season-to-date dashboards instead: it fills each game's hustle box score
    # in over the days after it (2026-10-30: last night's box-outs 0, a game of the week before 8 deflections against
    # 42 asked again; the 71 games' box scores held 393 defensive box-outs, the dashboard 741).  No fold is cut from a
    # season in progress, and a finished season's per-game sums equal its dashboard (2026: within 0.2%).
    fit_share = None if fit is None else len(fit) / len(sources.tables.games)
    games = set(sources.tables.games["game_id"].astype(str)) if fit is None else fit
    current = fit is None and season in in_progress(cfg)
    dashboards = dashboard_rates(cfg, season, players["player_id"].to_numpy(),
                                 {"O": rates.offence.possessions, "D": rates.defence.possessions}, fit_share,
                                 None if current else games,
                                 possessions_in=lambda read: player_possessions(designs[OFFENCE], read))
    rows = pd.concat([_side_rows(side, season, rates, parts, creation, fouls, players, dashboards)
                      for side in SIDES], ignore_index=True)
    if season < GOALTENDS_FROM:                # most goaltends name only the team before 2002 (features.py)
        rows[GOALTEND_INPUTS[0]] = np.nan
    rows = add_over_expected(rows)
    stints = sources.tables.stints
    if fit is not None:
        stints = stints[stints["game_id"].isin(fit)]
    pairs, matchup_games = matchup_pairs(cfg, season, games)
    rows = _add_matchups(rows, pairs, parts, stints, sources.tables.games)
    rows = _add_matchup_defence(rows, cfg, season, stints)
    estimate = cfg.get("panel_body_estimate", False) and body_estimate
    rows = _add_body_estimate(rows, season, read_body_estimate_lines(cfg) if estimate else None)
    rows = rows.merge(score_state(stints, season), on=["player_id", "season", "side"], how="left")
    rows[PLAYOFF_SHARE[0]] = rows["player_id"].map(playoff_share(stints, sources.tables.games)).fillna(0.0)
    rows[ERA_MARKER[0]] = float(season >= 2017)
    read = {**history.games_read, "score-state stints": set(stints["game_id"].unique()), "event counts": event_games,
            "self-creation counts": creation_games, "foul counts": foul_games,
            "hustle games": dashboards["hustle_games"], "matchup games": matchup_games}
    return SeasonPanel(season, rows[SEASON_PANEL_COLUMNS], history.season_roles, read)


# -------------------------------------------------------------------------------------------- every season's rows
def fill_missing_score_state(panel: pd.DataFrame, through: int | None = None) -> pd.DataFrame:
    """A row with no possessions on its side has no score state; it takes the whole panel's mean, as the published
    panel did (scripts/69_closeness_panel.py, retired).  Such a row weighs nothing in any fit.  With `through`, the
    mean of the seasons up to it only, so the season in progress, whose rows change every morning, moves no row of a
    finished season.

    Example: in the published panel one row, a 2010 offense row with no offensive possessions, reads the means
    0.140, 0.309 and 9.54."""
    source = panel if through is None else panel[panel.season.astype(int) <= int(through)]
    for column in CLOSENESS:
        panel[column] = panel[column].fillna(source[column].mean())
    return panel


def refresh_season_in_progress(cfg: dict) -> pd.DataFrame:
    """The roles table (data/roles.py) with the season in progress built again, its bio feed fetched again, and the bio
    cache rebuilt from the feed (data/bio.py), so a player's first game reaches his team share, age, height and draft
    pick the next morning.  With no season in progress, the stored table as it is.  Returns the roles table."""
    refresh = in_progress(cfg)
    roles = build_roles(cfg, refresh=refresh)
    if refresh:
        refresh_bio(cfg)
    return roles


def build_panel(cfg: dict, seasons=None) -> pd.DataFrame:
    """Every season's rows from all of its games (`season_panel`), in season order, the score state filled
    (`fill_missing_score_state`).  The roles table is read from paths.cache, or built there first (data/roles.py);
    the season in progress has its roles rows and its bio feed built again (`refresh_season_in_progress`).  Under
    `panel_body_estimate`, the estimate's lines are fitted on the finished seasons built here and written beside the
    panel, and every season's four columns filled from them (`with_body_estimate`)."""
    seasons = (range(int(cfg["first_season"]), int(cfg["last_season"]) + 1) if seasons is None else seasons)
    roles = refresh_season_in_progress(cfg)
    inputs = player_season_inputs(roles, cap=share_cap(cfg))
    debut = careers_before(cfg, roles)
    designs = DesignCache(cfg)
    parts = []
    for season in seasons:
        started = time.time()
        whole = {target: designs.season(int(season), target) for target in PANEL_TARGETS}
        parts.append(season_panel(int(season), cfg, whole, SeasonSources(SeasonTables(season, cfg), roles,
                                                                           inputs, debut), body_estimate=False).rows)
        designs.clear()
        print(f"  {season}: {len(parts[-1])} rows ({time.time() - started:.1f}s)", flush=True)
    panel = fill_missing_score_state(pd.concat(parts, ignore_index=True), through=trainable_through(cfg))
    return with_body_estimate(cfg, panel) if cfg.get("panel_body_estimate", False) else panel


def panel_sources(cfg: dict) -> tuple:
    """(the roles table, the role inputs, each player's debut): what `SeasonSources` adds to one season's tables."""
    roles = build_roles(cfg)
    return roles, player_season_inputs(roles, cap=share_cap(cfg)), careers_before(cfg, roles)


def regular_season_cut(season: int, cfg: dict, designs: DesignCache, targets,
                       sources: tuple) -> tuple[dict, pd.DataFrame]:
    """({target: the design of the season's regular-season games}, the season panel's rows from those games alone), each
    input rebuilt from them as `openrapm folds --cut` rebuilds a season so far, so no playoff game reaches a rating
    built from these.  `sources` is `panel_sources`'s."""
    wanted = dict.fromkeys(("pts", *PANEL_TARGETS, *targets))
    whole = {target: designs.season(int(season), target) for target in wanted}
    games = whole["pts"].games
    regular = set(games.loc[games["phase"] == "RS", "game_id"].astype(str))
    cut = fit_designs(int(season), cfg, whole, regular)
    rows = season_panel(int(season), cfg, cut, SeasonSources(SeasonTables(season, cfg), *sources), regular).rows
    return cut, fill_missing_score_state(rows.copy())


def build_panel_so_far(cfg: dict, shares, seasons=None) -> pd.DataFrame:
    """Every season's rows of each season so far, at each share of `shares`, in season order: the rows `season_panel`
    builds from the games of `season_to_date` alone, as `openrapm folds --cut` rates them, with two more columns,
    `share` (the share asked for) and `season_share` (the share of the regular season those games hold).  The score
    state is filled share by share (`fill_missing_score_state`).  The box-score prior's part-season rows read it
    (box_prior.training_rows, experiment 107).

    Example: at 0.25, 2024's rows come from its first 308 games, through 2023-12-07, and say season_share 0.2504.
    """
    seasons = (range(int(cfg["first_season"]), int(cfg["last_season"]) + 1) if seasons is None else seasons)
    roles = build_roles(cfg)
    inputs = player_season_inputs(roles, cap=share_cap(cfg))
    debut = careers_before(cfg, roles)
    designs = DesignCache(cfg)
    parts = []
    for season in seasons:
        started = time.time()
        whole = {target: designs.season(int(season), target) for target in ("pts", *PANEL_TARGETS)}
        sources = SeasonSources(SeasonTables(season, cfg), roles, inputs, debut)
        for share in shares:
            fit, season_share = season_to_date(whole["pts"].games, share)
            rows = season_panel(int(season), cfg, fit_designs(int(season), cfg, whole, fit), sources, fit).rows
            parts.append(rows.assign(share=float(share), season_share=season_share))
        designs.clear()
        print(f"  {season}: {sum(len(part) for part in parts[-len(shares):])} rows over {len(shares)} shares "
              f"({time.time() - started:.1f}s)", flush=True)
    panel = pd.concat(parts, ignore_index=True)
    return pd.concat([fill_missing_score_state(group.copy()) for _, group in panel.groupby("share", sort=True)],
                     ignore_index=True)


def write_panel_so_far(cfg: dict, shares, force: bool = False, seasons=None) -> tuple[Path, pd.DataFrame]:
    """Build the season-so-far panel (`build_panel_so_far`) and write it to paths.panel_so_far: (where, the panel).
    An existing file is kept unless `force`."""
    target = resolve(cfg, "panel_so_far")
    if target.exists() and not force:
        raise FileExistsError(f"{target} exists; pass --force to rebuild it")
    panel = build_panel_so_far(cfg, shares, seasons)
    target.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(target, index=False)
    return target, panel


def write_panel(cfg: dict, force: bool = False, seasons=None) -> tuple[Path, pd.DataFrame]:
    """Build the panel (`build_panel`) and write it to paths.panel: (where, the panel).  An existing panel is kept
    unless `force`, and the check comes before the build, which takes minutes."""
    target = resolve(cfg, "panel")
    if target.exists() and not force:
        raise FileExistsError(f"{target} exists; pass --force to rebuild it, or point paths.panel at a new file")
    panel = build_panel(cfg, seasons)
    target.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(target, index=False)
    return target, panel


# ---------------------------------------------------------------------------------------------- reading the panel
def _read(cfg: dict) -> pd.DataFrame:
    """The season panel as written, refused with the command to run when only the old-named one exists."""
    path = resolve(cfg, "panel")
    old = path.with_name(OLD_PANEL)
    if not path.exists() and old.exists():
        raise FileNotFoundError(f"{path} does not exist; the panel on disk is {old}, under the names used before "
                                f"2026-10-11.  Run `openrapm data panel --migrate-from {old}` once.")
    panel = pd.read_parquet(path)
    if "poss" in panel.columns and "possessions" not in panel.columns:
        raise ValueError(f"{path} carries the names used before 2026-10-11; point paths.panel at a new file and "
                         f"run `openrapm data panel --migrate-from {path}`")
    return panel


def panel_keys(cfg: dict) -> pd.DataFrame:
    """The season panel's player, season, side and possessions for every season, the one in progress included: what
    a count of who a data source covers (`openrapm data dashboards`) needs.  Nothing is fitted on it.  On a first
    build, before any panel is built from the dashboards, no rows."""
    if not resolve(cfg, "panel").exists():
        return pd.DataFrame({"player_id": pd.Series(dtype="int64"), "season": pd.Series(dtype="int64"),
                             "side": pd.Series(dtype="object"), "possessions": pd.Series(dtype="float64")})
    return _read(cfg)[["player_id", "season", "side", "possessions"]]


def trainable_panel(cfg: dict) -> pd.DataFrame:
    """The season panel without the seasons nothing may be fitted on (none while no season is in progress)."""
    panel, _ = drop_untrainable(_read(cfg), cfg, what="the season panel")
    return panel


def trainable_panel_so_far(cfg: dict) -> pd.DataFrame:
    """The season-so-far panel (`build_panel_so_far`) without the seasons nothing may be fitted on: a season in
    progress trains on none of its days."""
    path = resolve(cfg, "panel_so_far")
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist; build it with `openrapm data panel --so-far 0.25,0.5,0.75`")
    panel, _ = drop_untrainable(pd.read_parquet(path), cfg, what="the season-so-far panel")
    return panel


def rookies(cfg: dict) -> dict:
    """{season: player ids, ascending} of each season's rookies, for the ratings page's filter: the players with no
    season played before it, counted from the debut, so a veteran of 1997 is not one (seasons_before_from_debut,
    features.py).  Nothing is fitted on this.  A configuration that names no data folder has none.

    Example: LeBron James is a rookie of 2004 and of no other season; A.C. Green, eleven seasons in by 1997, of none."""
    if "_root" not in cfg or "paths" not in cfg:
        return {}
    panel = _read(cfg)
    first = panel[panel.seasons_before_from_debut == 0]
    return {int(season): sorted(int(player) for player in players.unique())
            for season, players in first.groupby("season").player_id}


def in_progress_panel(cfg: dict) -> pd.DataFrame:
    """The season panel's rows of the seasons in progress (data/seasons.py `in_progress`): what a build rates such a
    season from, its prior answering for them, while nothing trains on them.  Empty when no season is in progress."""
    panel = _read(cfg)
    return panel[panel.season.astype(int).isin(in_progress(cfg))].reset_index(drop=True)


def panel_of_season(cfg: dict, season: int) -> pd.DataFrame:
    """The season panel's rows of one season, finished or in progress, for a page that describes that season: the
    Bias page reads its players' box rates and plus-minus here (commands/site.py).  Nothing is fitted on them."""
    panel = _read(cfg)
    return panel[panel.season.astype(int) == int(season)].reset_index(drop=True)


def panel_and_trainable_seasons(cfg: dict) -> tuple[pd.DataFrame, set]:
    """(the whole season panel, the seasons a fit may train on): every season is read, only finished ones train."""
    panel = _read(cfg)
    trainable, _ = drop_untrainable(panel, cfg, what="the season panel (the swap type model's training)")
    return panel, set(trainable.season.astype(int))


# ------------------------------------------------------------------------------------ the one-off migration
def panel_from_old_names(old: pd.DataFrame) -> pd.DataFrame:
    """A panel built under the old names, under the plain ones: renamed, the unread columns dropped, the columns in
    `MIGRATED_PANEL_COLUMNS` order (the season panel before the play-by-play parts), the rows and every value as
    they were.

    Raises if a column of `MIGRATED_PANEL_COLUMNS` is missing or a column is left that the table does not know, so
    a migrated panel never silently lacks an input or carries one under an old name.
    """
    renamed = translate_frame(old)
    missing = [column for column in MIGRATED_PANEL_COLUMNS if column not in renamed.columns]
    unknown = [column for column in renamed.columns if column not in MIGRATED_PANEL_COLUMNS]
    if missing or unknown:
        raise ValueError(f"the old panel does not map onto the season panel: missing {missing}, unknown {unknown}")
    return renamed[MIGRATED_PANEL_COLUMNS]


def migrate_panel(source: Path, cfg: dict) -> tuple[Path, pd.DataFrame, list]:
    """Write `paths.panel` from the old-named panel at `source`: (where, the panel, the old columns dropped).

    Written once: an existing season panel is never overwritten (delete it to migrate again).
    """
    target = resolve(cfg, "panel")
    if target.exists():
        raise FileExistsError(f"{target} exists already; the migration writes it once (delete it to migrate again)")
    old = pd.read_parquet(source)
    panel = panel_from_old_names(old)
    target.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(target, index=False)
    return target, panel, [column for column in old.columns if is_deleted(column)]
