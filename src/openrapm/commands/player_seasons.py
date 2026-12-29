"""The player-season page's files, docs/data/player_seasons/<season>.json (`openrapm site --player-seasons`): what each
stat adds to a player's rating, and one number for everything his team's games add on top.

The owner, 2026-12-28: "a player level breakdown of any season they played ... HYPER-CLEAR about what stats contributed
to their total", every stat on a row of its own, "then at the end a single number for 'Total RAPM adjustment'"; the
stats grouped under subtotals, his team's shooting with him on and off the court one row, his teammates and opponents
another.

Read from outputs/stat_credits_<name>.parquet (`openrapm stat-credits`), beside the ratings table.

    Total RAPM adjustment = rating - the sum of his stats

It is the games' part of the rating against the average player, as every stat is: the re-centering's constant, the same
for every player of a season and end, is in it, and so is the little that comes from two players' box-score priors being
answered by different boosters (stat_credit.APART).

The page writes hundredths of a point and its columns must add up as printed, so the stats of each end are rounded
together (`rounded_together`): their sum to the nearest hundredth, then each stat down or up to make it, the stats
nearest the next hundredth going up.  No number moves by a whole hundredth.

    {"meta": {"season": 2003, "groups": ["Scoring", ...], "stats": [[label, group, decimals, percent sign], ...]},
     "rows": {"2203": [[offense, defense, total], [the stats vs the league], [their offense], [their defense]]}}

A stat in no group has -1.

The ratings are the ratings pages' two decimals; a stat's offense and defense are whole hundredths, 51 for +0.51.  The
file carries no date: a season whose ratings did not change is the same file, byte for byte.  The page shows a
player-season only when its ratings here are the ratings list's, so a file left from an earlier build shows nothing
rather than a breakdown of another number.

Beside them, docs/data/player_seasons/totals.json is the Ratings page's Detail view: every player-season's total for
each group, the two team rows and the adjustment, and its Summary view's three
numbers an end (`season_totals`).

Example: Shane Battier's 2003, 0.78 on offense: his stats add up to 1.40, the adjustment is 0.78 - 1.40 = -0.62.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import second_prior
from ..early_columns import GAP
from ..stat_credit import APART

FOLDER = "player_seasons"
TOLERANCE = 1e-8          # points per 100: a season whose stats are not this ratings table's is not written

# Each group's stats, in the ratings pages' words: (input, label, what its number is multiplied by, decimals, percent
# sign).  The labels are the About page's; the inputs that page leaves out are named as the Bias page
# and features.py name them.
RATE, SHARE = (1.0, 1, False), (100.0, 1, True)
PERCENT = (100.0, 1, False)       # the label has the sign
RELATIVE = (100.0, 0, True)       # already his rate over the league's, less 1
GROUPS = {
    "Scoring": [
        ("points_per100", "Points per 100", *RATE),
        ("shots_per100", "Field-goal attempts per 100", *RATE),
        ("free_throw_attempts_per100", "Free-throw attempts per 100", *RATE),
        ("used_possessions_per100", "Possessions used per 100", *RATE),
        ("self_creation_per100", "Self-created shots per 100", *RATE),
        ("true_shooting_pct", "True shooting %", *PERCENT),
        ("effective_fg_pct", "Effective field-goal %", *PERCENT),
        ("three_point_attempt_share", "Three-point attempt rate", *SHARE),
        ("twos_made_per100", "Made twos per 100", *RATE),
        ("twos_missed_per100", "Missed twos per 100", *RATE),
        ("threes_made_per100", "Made threes per 100", *RATE),
        ("threes_missed_per100", "Missed threes per 100", *RATE),
        ("free_throws_made_per100", "Made free throws per 100", *RATE),
        ("free_throws_missed_per100", "Missed free throws per 100", *RATE)],
    "Assists and turnovers": [
        ("assists_per100", "Assists per 100", *RATE),
        ("turnovers_per100", "Turnovers per 100", *RATE),
        ("assists_minus_turnovers_per100", "Assists minus turnovers per 100", *RATE)],
    "Rebounds": [
        ("off_rebounds_per100", "Offensive rebounds per 100", *RATE),
        ("def_rebounds_per100", "Defensive rebounds per 100", *RATE),
        ("off_rebound_share", "OREB / (OREB + DREB)", *SHARE)],
    "Steals, blocks and fouls": [
        ("steals_per100", "Steals per 100", *RATE),
        ("blocks_per100", "Blocks per 100", *RATE),
        ("steals_plus_blocks_per100", "Steals plus blocks per 100", *RATE),
        ("fouls_per100", "Personal fouls per 100", *RATE)],
    "Hustle": [
        ("screen_assists_vs_league_avg", "Screen assists per 100", *RELATIVE),
        ("screen_assist_points_vs_league_avg", "Points from screen assists per 100", *RELATIVE),
        ("off_box_outs_vs_league_avg", "Offensive box-outs per 100", *RELATIVE),
        ("def_box_outs_vs_league_avg", "Defensive box-outs per 100", *RELATIVE),
        ("deflections_vs_league_avg", "Deflections per 100", *RELATIVE),
        ("contested_twos_vs_league_avg", "Contested twos per 100", *RELATIVE),
        ("contested_threes_vs_league_avg", "Contested threes per 100", *RELATIVE),
        ("charges_drawn_vs_league_avg", "Charges drawn per 100", *RELATIVE),
        ("loose_balls_recovered_vs_league_avg", "Loose balls recovered per 100", *RELATIVE)],
    "Matchups": [
        (second_prior.GUARDED_OVER_FACED, "Self-created shots per 100 of players guarded, vs. lineups faced", *RATE),
        (second_prior.TURNOVERS_FORCED, "Turnovers forced per 100, vs. expected", *RATE)],
    "Playing time": [
        ("team_possession_share", "Share of team possessions", *SHARE),
        ("games_started_share", "Share of games started", *SHARE),
        (second_prior.CLOSE_GAME_SHARE, "Close-game share minus overall share of possessions", *SHARE),
        ("garbage_time_share", "Share of possessions in garbage time", *SHARE),
        ("row_possessions", "Possessions played", 1.0, 0, False),
        ("row_seasons", "Share of league games played", *SHARE),
        (GAP, "Missed games", *SHARE)],
    "Est Size from stats": [
        ("height_in_from_stats", "Box height, inches", *RATE),
        ("weight_lb_from_stats", "Box weight, pounds", *RATE)],
}
# the inputs shown as one row each, without a number of their own and in no group: the page keeps them in this order at
# the bottom, over the adjustment (the owner's names and place, 2026-12-29)
TEAM_ROWS = {"Luck-adjusted on/off": second_prior.TEAM_ZONE_RATES,
             "Prior for teammates and opponents": second_prior.CONTEXT}

# the Ratings page's Detail view, one total each and no split by end (the owner, 2026-12-29); the adjustment comes last
TOTALS_FILE = "totals.json"
TOTALS = ["Scoring", "Assists and turnovers", "Rebounds", "Est Size from stats", "Steals, blocks and fouls",
          "Playing time", "Matchups", "Hustle", *TEAM_ROWS]
# the Summary view's three numbers an end: every group of his own stats; his teammates and opponents; and the
# luck-adjusted on/off with the adjustment
SUMMARY = ["Stats", "Tm/Opp", "On/Off"]


def credits_file(ratings_path: Path) -> Path:
    """The stats' table `openrapm stat-credits` writes beside a ratings table: season_ratings_product.parquet's is
    stat_credits_product.parquet."""
    return ratings_path.with_name(f"stat_credits_{ratings_path.stem.removeprefix('season_ratings_')}.parquet")


def rounded_together(values: np.ndarray) -> np.ndarray:
    """`values` (rows x stats, points) in whole hundredths, each row's adding up to its sum rounded to a hundredth:
    every number down to the hundredth below, then the ones nearest the next hundredth up until the sum is made.

    Example: 0.014, 0.024 and 0.034 add up to 0.072, 7 hundredths; down they are 1, 2 and 3, one short, and the three
    are equally near the next, so the first goes up: 2, 2, 3."""
    hundredths = np.round(np.asarray(values, dtype=float) * 100.0, 9)
    down = np.floor(hundredths)
    short = (np.round(hundredths.sum(axis=1)) - down.sum(axis=1)).astype(int)
    order = np.argsort(-(hundredths - down), axis=1, kind="stable")
    place = np.argsort(order, axis=1, kind="stable")
    return (down + (place < short[:, None])).astype(int)


def season_columns(stats) -> list:
    """The page's rows for a season whose inputs are `stats`: [(label, group, scale, decimals, percent sign, [the
    inputs in it])], a stat the season does not have left out.  An input with no row here is refused, so a new one
    cannot disappear into the adjustment."""
    have = set(stats) - {APART}
    out = [(label, group, scale, decimals, percent, [stat]) for group, rows in GROUPS.items()
           for stat, label, scale, decimals, percent in rows if stat in have]
    out += [(label, None, None, 0, False, [stat for stat in inputs if stat in have])
            for label, inputs in TEAM_ROWS.items() if have & set(inputs)]
    unnamed = have - {stat for *_, inputs in out for stat in inputs}
    if unnamed:
        raise SystemExit(f"{', '.join(sorted(unnamed))}: no row on the player-season page "
                         f"(commands/player_seasons.py, GROUPS)")
    return out


def _shown_value(value: float, scale: float | None, decimals: int):
    if scale is None or not np.isfinite(value):
        return None
    shown = round(float(value) * scale, decimals)
    return int(shown) if decimals == 0 else shown + 0.0


def season_document(credits: pd.DataFrame, ratings: pd.DataFrame, minimum: int) -> dict:
    """One season's file (the module docstring): `credits` its rows of the stats' table, `ratings` its rows of the
    ratings table; the players with `minimum` offensive possessions or more."""
    shown = ratings[ratings.poss_season >= minimum].sort_values("player_id")
    ids = shown.player_id.to_numpy(np.int64)
    columns = season_columns(credits.stat.unique())
    wide = {name: credits.pivot(index="player_id", columns="stat", values=name).reindex(ids)
            for name in ("value", "offense", "defense")}
    ends = {name: rounded_together(np.column_stack([wide[name][inputs].sum(axis=1) for *_, inputs in columns]))
            for name in ("offense", "defense")}
    rows = {}
    for at, player in enumerate(shown.itertuples(index=False)):
        values = [_shown_value(np.nan if scale is None else wide["value"][inputs[0]].iloc[at], scale, decimals)
                  for _, _, scale, decimals, _, inputs in columns]
        rating = [round(float(number), 2) for number in (player.rating_off, player.rating_def, player.rating_total)]
        rows[str(int(player.player_id))] = [
            rating, values, ends["offense"][at].tolist(), ends["defense"][at].tolist()]
    groups = list(dict.fromkeys(group for _, group, *_ in columns if group))
    stats = [[label, groups.index(group) if group else -1, decimals, int(percent)]
             for label, group, _, decimals, percent, _ in columns]
    return dict(meta=dict(season=int(ratings.season.iloc[0]), groups=groups, stats=stats), rows=rows)


def season_totals(document: dict) -> dict:
    """{player id: his total for each of `TOTALS`, then the Total RAPM adjustment, then `SUMMARY` on offense and on
    defense}, whole hundredths of a point: the first part adds up to his rating, each three to that end's.  From
    `season_document`'s file, so these views and the player-season page hold the same numbers.  None for a group the
    season does not have, hustle before 2017."""
    groups = document["meta"]["groups"]
    names = [label if group < 0 else groups[group] for label, group, *_ in document["meta"]["stats"]]
    out = {}
    for player, (rating, _, offense, defense) in document["rows"].items():
        sums = dict.fromkeys(names, 0)
        for name, off, end in zip(names, offense, defense):
            sums[name] += off + end
        ends = [*_summary(names, offense, rating[0]), *_summary(names, defense, rating[1])]
        out[player] = [*(sums.get(name) for name in TOTALS), round(rating[2] * 100) - sum(sums.values()), *ends]
    return out


def _summary(names: list, column: list, rating: float) -> list:
    """`SUMMARY` on one end, from its stats' hundredths; the last is what the other two leave of the rating."""
    mates = sum(number for name, number in zip(names, column) if name == "Prior for teammates and opponents")
    stats = sum(number for name, number in zip(names, column) if name not in TEAM_ROWS)
    return [stats, mates, round(rating * 100) - stats - mates]


def largest_miss(credits: pd.DataFrame, ratings: pd.DataFrame) -> float:
    """How far the season's stats are from being this ratings table's: the spread, over its players and on the worse
    end, of the published prior part less the stats, which is one constant when they are.  Infinite when a player who
    had a possession is missing from the stats, or one of theirs from the ratings."""
    sums = credits.groupby("player_id")[["offense", "defense"]].sum()
    if not set(ratings.player_id[ratings.poss_season > 0]) <= set(sums.index) <= set(ratings.player_id):
        return np.inf
    table = ratings.set_index("player_id").loc[sums.index]
    return max(float(np.ptp((table[f"prior_{end}"] - sums[name]).to_numpy(float)))
               for name, end in (("offense", "off"), ("defense", "def")))


def write_player_seasons(ratings_path: Path, folder: Path, minimum: int) -> int:
    """Every season's file in `folder`; the number of seasons left out because their stats are not the ratings table's,
    each named, its file as it was."""
    path = credits_file(ratings_path)
    if not path.exists():
        raise SystemExit(f"{path} does not exist; `openrapm stat-credits` writes it")
    table, credits = pd.read_parquet(ratings_path), pd.read_parquet(path)
    folder.mkdir(parents=True, exist_ok=True)
    by_season, size, players, stale = dict(iter(credits.groupby("season"))), 0, 0, []
    before = json.loads((folder / TOTALS_FILE).read_text(encoding="utf-8")) if (folder / TOTALS_FILE).exists() else {}
    totals = {}
    for season, ratings in table.groupby("season"):
        mine = by_season.get(season)
        miss = np.inf if mine is None else largest_miss(mine, ratings)
        if not miss <= TOLERANCE:
            stale.append(int(season))
            what = "no stats yet" if mine is None else f"its stats are not the published ratings' (miss {miss:.2e})"
            print(f"  {season}: {what}; not written", flush=True)
            totals[str(season)] = before.get("rows", {}).get(str(season), {})
            continue
        document = season_document(mine, ratings, minimum)
        file = folder / f"{int(season)}.json"
        file.write_text(json.dumps(document, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        totals[str(season)] = season_totals(document)
        size, players = size + file.stat().st_size, players + len(document["rows"])
    detail = dict(meta=dict(columns=[*TOTALS, "Total RAPM adjustment", *SUMMARY, *SUMMARY]), rows=totals)
    (folder / TOTALS_FILE).write_text(json.dumps(detail, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {folder}: {players} player-seasons over {table.season.nunique() - len(stale)} seasons, "
          f"{size / 1e6:.1f} MB", flush=True)
    return len(stale)
