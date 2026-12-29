"""`openrapm stat-credits`: how many points per 100 each stat adds to every published rating (stat_credit.py).

Reads, for each season asked for:
    outputs/prior_models_<MODELS>.pkl      the boosters and Box Adj's line the season was rated with
                                           (`openrapm build --save-models`, or `openrapm rate --save-models` with the
                                           same settings, whose step-3 rows are the build's to the last digit)
    outputs/season_ratings_<NAME>.parquet  the published ratings, their step-3 table and step 4's multipliers
    the season's panel, stints, matchups and main teams, as `openrapm build` reads them
Writes outputs/stat_credits_<NAME>.parquet, a row per player, season and stat; the seasons asked for go in place of
their rows there, every other season's rows stay:
    stat               the input's name (features.py, second_prior.INPUT_SETS), or stat_credit.APART
    value              his number less the season's possession-weighted average, missing where he has none
    offense, defense   what the stat adds to rating_off and rating_def, points per 100, positive good on both ends

A rating is then his stats, his games' part (u_off, u_def) and one constant per season and end, the re-centering that
puts the average rating at 0.  Nothing is written unless all of these hold for every player of the season:
    the saved boosters and line give back their own box-score priors and second priors on today's data
    the published prior part less the stats is the same constant for everyone
A player listed without one possession on either end has no stats and no rows; JamesOn Curry's 2010 is the only one
since 1997.

    openrapm stat-credits --models product152 --seasons 2003     one season, about a minute
    openrapm stat-credits --models daily --seasons 2027          the season in progress, each morning
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from .. import box_prior, prior_shrink, second_prior, stat_credit
from ..data.config import resolve
from ..data.matchups import matchup_defence_inputs
from ..data.panel import in_progress_panel, trainable_panel
from ..data.roles import main_teams
from ..data.seasons import share_played
from ..data.second_prior_files import line_setup
from .build import season_lineup_rows
from .published import refuse_published_name
from .within_season import check_models, least_share_of, load_models, saved_booster, season_models

SIDES = ("O", "D")
COLUMNS = ["player_id", "season", "stat", "value", "offense", "defense"]
TOLERANCE = 1e-8        # points per 100: every identity of the module docstring holds to this for every player


def credits_path(cfg: dict, name: str) -> Path:
    """outputs/stat_credits_<name>.parquet, beside the ratings table of the same name."""
    return resolve(cfg, "outputs") / f"stat_credits_{name}.parquet"


def _hold(miss: float, season: int, what: str) -> None:
    if not miss <= TOLERANCE:
        raise SystemExit(f"{season}: {what} (largest miss {miss:.2e} points per 100); nothing was written")


class PublishedTables:
    """One build's ratings table, step-3 table and multipliers, and every player's main team."""

    def __init__(self, cfg: dict, name: str):
        outputs = resolve(cfg, "outputs")
        paths = [outputs / f"season_ratings_{name}.parquet", outputs / f"season_ratings_{name}_step3.parquet",
                 outputs / "csv" / f"season_ratings_{name}_step4_multipliers.csv"]
        missing = [str(path) for path in paths if not path.exists()]
        if missing:
            raise SystemExit(f"{', '.join(missing)} missing; `openrapm build --name {name}` writes them")
        self.ratings, self.step3 = pd.read_parquet(paths[0]), pd.read_parquet(paths[1])
        self.multipliers = pd.read_csv(paths[2])
        self.teams = main_teams(cfg).set_index(["player_id", "season"]).team_id

    def season(self, season: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        """(the season's ratings, its step-3 rows), both by player_id and in one order."""
        step3 = self.step3[self.step3.season == season].reset_index(drop=True)
        ratings = self.ratings[self.ratings.season == season].set_index("player_id")
        if not len(step3) or set(step3.player_id) != set(ratings.index):
            raise SystemExit(f"{season}: the ratings table and its step-3 table hold different players")
        return ratings.loc[step3.player_id.to_numpy()], step3

    def team_of(self, season: int, player_ids: np.ndarray) -> np.ndarray:
        """Each player's main team as step 4 reads it; a player without one is a team of his own
        (prior_shrink.shrink)."""
        key = pd.MultiIndex.from_arrays([player_ids, np.full(len(player_ids), season)])
        team = np.array(self.teams.reindex(key).to_numpy(float), dtype=float)
        alone = np.isnan(team)
        team[alone] = -1.0 - np.arange(int(alone.sum()))
        return team


class SeasonWorld:
    """One season as the build that rated it saw it: the panel rows its boosters answer for and Box Adj's inputs."""

    def __init__(self, cfg: dict, season: int, panel: pd.DataFrame, saved: dict, meta: dict):
        setting = meta["settings"]["prior"]
        inputs = setting["second_prior_inputs"]
        self.season, self.saved = season, saved
        share, least = share_played(season, cfg), least_share_of(meta)
        sides = {side: panel[(panel.season == season) & (panel.side == side) & (panel.possessions > 0)]
                 for side in SIDES}
        self.rows = {side: box_prior.rated_rows(sides[side], saved[side]["feats"], share, least).reset_index(drop=True)
                     for side in SIDES}
        self.priors = {side: saved_booster(saved[side]) for side in SIDES}
        self.answers = {side: second_prior.booster_answers(self.priors[side], self.rows[side]) for side in SIDES}
        self.line = {side: np.asarray(saved[side]["line"], dtype=float) for side in SIDES}
        scale = line_setup(cfg, setting["second_prior"], second_prior.INPUT_SETS[inputs]).get("type_scale")
        self.stints = season_lineup_rows(cfg, season)
        box = {side: second_prior.own_priors(self.answers[side]).to_dict() for side in SIDES}
        # one more weight than the list has inputs: the season in progress's missed-games gap (early_columns.py)
        gap = self.line["O"].shape[1] == len(second_prior.INPUT_SETS[inputs]) + 1
        values, self.inputs = second_prior.season_second_priors(
            self.stints, self.answers, box, self.line, setting["second_prior_folds"],
            setting["second_prior_team_totals"], second_prior.standardised_types(sides["O"], scale), inputs, sides["D"],
            missed_games_gap=gap, matchup_defence=matchup_defence_inputs(cfg, season, self.stints, sides["O"]))
        self._as_saved("prior", box, "the saved boosters do not give back their own box-score priors")
        self._as_saved("second_prior", values, "the saved line does not give back its own second priors")

    def _as_saved(self, key: str, values: dict, what: str) -> None:
        for side in SIDES:
            theirs = pd.Series(self.saved[side][key], dtype=float)
            mine = pd.Series(values[side], dtype=float)
            same = set(mine.index) == set(theirs.index)
            _hold(float((mine - theirs).abs().max()) if same else np.inf, self.season,
                  f"{what} on {side}: the panel or the stints changed since they were saved")

    def credits(self) -> dict:
        """{"O", "D"}: stat_credit.second_prior_credits."""
        box = {side: stat_credit.booster_credits(self.priors[side], self.answers[side], self.rows[side])
               for side in SIDES}
        return {side: stat_credit.second_prior_credits(self.inputs[side], self.line[side],
                                                       second_prior.team_possessions(self.stints, side), side, box)
                for side in SIDES}

    def values(self, stats) -> pd.DataFrame:
        """player_id x stat: his number less the average of the players who have it, each counted by his offensive
        possessions; from the panel rows, the offense's first, or from Box Adj's defense inputs where only it reads the
        stat.  The panel has the two matchup inputs' columns too, empty (features.MATCHUP_DEFENCE_GAME_INPUTS), so a
        column without a number is passed over."""
        rows = {side: self.rows[side].set_index("player_id") for side in SIDES}
        possessions = rows["O"].possessions
        out = {}
        for stat in stats:
            frame = next((frame for frame in (rows["O"], rows["D"], self.inputs["D"])
                          if stat in frame and frame[stat].notna().any()), None)
            if frame is None:
                continue
            column = frame[stat].astype(float).dropna()
            weight = possessions.reindex(column.index).fillna(0.0)
            out[stat] = column - (column * weight).sum() / weight.sum() if weight.sum() > 0 else column
        return pd.DataFrame(out)


def season_stat_credits(world: SeasonWorld, tables: PublishedTables) -> pd.DataFrame:
    """One season's rows of `COLUMNS`, after the checks of the module docstring.  A stat that adds nothing to anybody,
    as hustle before 2017, has no rows."""
    ratings, step3 = tables.season(world.season)
    team = tables.team_of(world.season, step3.player_id.to_numpy(np.int64))
    factors = prior_shrink.season_factors(tables.multipliers, world.season)
    credits = world.credits()
    played = (step3.poss_off + step3.poss_def).to_numpy(float) > 0.0
    regular = ratings.poss_season.to_numpy(float)[played] >= 1000
    ends = {}
    for side, end, name in (("O", "off", "offense"), ("D", "def", "defense")):
        ends[name] = stat_credit.rating_credits(credits[side], step3, team, side, factors)[played]
        left = ratings[f"prior_{end}"].to_numpy(float)[played] - ends[name].sum(axis=1).to_numpy(float)
        _hold(float(np.ptp(left)), world.season, f"the stats do not add up to the published {name}")
        whole = ratings[f"prior_{end}"] + ratings[f"u_{end}"] - ratings[f"rating_{end}"]
        _hold(float(whole.abs().max()), world.season, f"the published {name} is not its two parts")
        print(f"    {name}: {ends[name].shape[1]} inputs add up to every prior part, the constant {left.mean():+.4f}, "
              f"largest miss {np.abs(left - left.mean()).max():.1e}; different boosters leave "
              f"{ends[name][stat_credit.APART][regular].abs().max():.3f} at most past 1,000 possessions", flush=True)
    stats = sorted({*ends["offense"], *ends["defense"]})
    ids = pd.Index(step3.player_id.to_numpy(np.int64)[played], name="player_id")
    wide = {name: frame.reindex(index=ids, columns=stats, fill_value=0.0) for name, frame in ends.items()}
    kept = [stat for stat in stats if max(np.abs(wide[name][stat]).max() for name in wide) > 1e-12]
    values = world.values(kept).reindex(index=ids, columns=kept)
    ends = {name: frame[kept].to_numpy(float).ravel() for name, frame in wide.items()}
    return pd.DataFrame({"player_id": np.repeat(ids.to_numpy(), len(kept)), "season": np.int64(world.season),
                         "stat": np.tile(kept, len(ids)), "value": values.to_numpy(float).ravel(), **ends})[COLUMNS]


def run_stat_credits(cfg: dict, models: str, name: str, seasons=None) -> int:
    """`openrapm stat-credits`: the module docstring.  `seasons` defaults to every season of the saved boosters."""
    refuse_published_name(cfg, name)
    started = time.time()
    saved = load_models(resolve(cfg, "outputs"), models, seasons)
    meta = saved["meta"]
    neighbours = int(meta["exclude_neighbours"])
    check_models(meta, neighbours)
    seasons = sorted(key for key in saved if key != "meta") if seasons is None else [int(season) for season in seasons]
    tables = PublishedTables(cfg, name)
    panel = pd.concat([trainable_panel(cfg), in_progress_panel(cfg)], ignore_index=True)
    fresh = []
    for season in seasons:
        world = SeasonWorld(cfg, season, panel, season_models(saved, season, neighbours), meta)
        print(f"  {season}: {len(world.rows['O'])} players ({time.time() - started:.0f}s)", flush=True)
        fresh.append(season_stat_credits(world, tables))
        del saved[season]
    fresh = pd.concat(fresh, ignore_index=True)
    out = credits_path(cfg, name)
    if out.exists():
        kept = pd.read_parquet(out)
        fresh = pd.concat([kept[~kept.season.isin(seasons)], fresh], ignore_index=True)
    fresh = fresh.sort_values(["season", "player_id", "stat"]).reset_index(drop=True)
    part = out.with_name(out.name + ".part")         # written whole, then moved: a stop never leaves half a table
    fresh.to_parquet(part, index=False)
    part.replace(out)
    print(f"wrote {out} ({len(fresh)} rows, {fresh.season.nunique()} seasons, {time.time() - started:.0f}s)",
          flush=True)
    return 0
