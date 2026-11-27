"""The complete 2013-14 and 2014-15 shot logs matched to the play-by-play: one row per logged attempt with the true
closest defender, his distance, and the five defenders on the floor.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/shared/shotlog_join_full.py 2014
    .venv/Scripts/python scratch/2026-11-25_closest_defender/shared/shotlog_join_full.py 2015

reads   data/tracking/shotlog_github_hwchase17/all_shots_<2013|2014>.csv   (github.com/hwchase17/sportvu, every
            shooter of the season, scraped from stats.nba.com in 2015; no license; the owner approved the download
            on 2026-11-26 through the question tool: "Yes, download both")
        scratch/2026-11-25_closest_defender/shared/floor_<season>_RS.parquet
        the pipeline's per-shot table (openrapm.data.creation_counts.season_shots)
writes  scratch/2026-11-25_closest_defender/shared/shotlog_<season>_full_joined.parquet, the columns of
        shotlog_2015_joined.parquet (see shotlog_join.py)

Matched by ORDER, as there: within a game, a shooter's n-th attempt in the log is his n-th field-goal attempt in the
play-by-play, kept only where the period, the shot value and the result all agree.

Season 2015 is then checked against the two other copies of 2014-15: the OpenML file (281 shooters, to 2015-03-04)
and tdy/NBAstat's shot.csv (a second scrape of every shooter): on the attempts they share, the closest defender and
his distance must be the same.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from openrapm.data.config import load_config
from openrapm.data.creation_counts import season_shots

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
TRACKING = ROOT / "data" / "tracking"
HOME = ["h1", "h2", "h3", "h4", "h5"]
AWAY = ["a1", "a2", "a3", "a4", "a5"]
KEEP = ["game_id", "action_number", "period", "clock_s", "shooter", "shooter_team", "made", "value", "x", "y",
        "shot_dist", "spot", "context", "assisted", "and_one", "def_id", "def_dist", "log_dist", "shot_clock",
        "dribbles", "touch_time", "log_clock", "log_order", "o1", "o2", "o3", "o4", "o5", "d1", "d2", "d3", "d4", "d5",
        "valid", "def_on_floor", "blocker_id", "fouler_id"]


def game_clock(text) -> float:
    minutes, _, seconds = str(text).partition(":")
    try:
        return int(minutes) * 60 + float(seconds)
    except ValueError:
        return np.nan


def game_ids(column: pd.Series) -> pd.Series:
    """Game ids as the play-by-play writes them: ten characters, 0021400001."""
    return pd.to_numeric(column, errors="coerce").astype("int64").astype(str).str.zfill(10)


def tidy(raw: pd.DataFrame, shooter_column: str) -> pd.DataFrame:
    return pd.DataFrame({
        "game_id": game_ids(raw["GAME_ID"]),
        "shooter": pd.to_numeric(raw[shooter_column], errors="coerce").astype("int64"),
        "log_period": pd.to_numeric(raw["PERIOD"], errors="coerce").astype(int),
        "log_order": pd.to_numeric(raw["SHOT_NUMBER"], errors="coerce").astype(int),
        "log_value": pd.to_numeric(raw["PTS_TYPE"], errors="coerce").astype(int),
        "log_made": pd.to_numeric(raw["FGM"], errors="coerce").astype(int),
        "log_clock": raw["GAME_CLOCK"].astype(str).map(game_clock),
        "shot_clock": pd.to_numeric(raw["SHOT_CLOCK"], errors="coerce"),
        "dribbles": pd.to_numeric(raw["DRIBBLES"], errors="coerce"),
        "touch_time": pd.to_numeric(raw["TOUCH_TIME"], errors="coerce"),
        "log_dist": pd.to_numeric(raw["SHOT_DIST"], errors="coerce"),
        "def_dist": pd.to_numeric(raw["CLOSE_DEF_DIST"], errors="coerce"),
        "def_id": pd.to_numeric(raw["CLOSEST_DEFENDER_PLAYER_ID"], errors="coerce").fillna(0).astype("int64"),
    })


def shooting_foulers(floor: pd.DataFrame, rows: np.ndarray, shooter_team: np.ndarray, made: np.ndarray) -> np.ndarray:
    """For each made shot: the shooting fouler of the defending team at the same clock within the next 12 rows."""
    action, sub = floor.action_type.to_numpy(), floor.sub_type.to_numpy()
    team, person = floor.team_id.to_numpy(), floor.person_id.to_numpy()
    clock, period, game = floor.clock_s.to_numpy(), floor.period.to_numpy(), floor.game_id.to_numpy()
    fouler = np.zeros(len(rows), dtype="int64")
    for position, row in enumerate(rows):
        if not made[position]:
            continue
        for later in range(row + 1, min(row + 13, len(floor))):
            if game[later] != game[row] or period[later] != period[row] or clock[later] != clock[row]:
                break
            if action[later] in ("Made Shot", "Missed Shot", "Turnover"):
                break
            if action[later] == "Foul" and "Shooting" in sub[later] and team[later] != shooter_team[position]:
                fouler[position] = person[later]
                break
    return fouler


def join(log: pd.DataFrame, season: int) -> pd.DataFrame:
    floor = pd.read_parquet(HERE / f"floor_{season}_RS.parquet")
    floor["row"] = np.arange(len(floor))
    log = log[log.game_id.isin(set(floor.game_id))]
    attempts = floor[floor.action_type.isin(["Made Shot", "Missed Shot"])].copy()
    attempts = attempts.sort_values(["game_id", "period", "clock_s", "action_number"],
                                    ascending=[True, True, False, True])
    attempts["log_order"] = attempts.groupby(["game_id", "person_id"]).cumcount() + 1
    attempts["made"] = (attempts.action_type == "Made Shot").astype(int)
    attempts = attempts.rename(columns={"person_id": "shooter", "team_id": "shooter_team", "shot_value": "value"})

    duplicated = log.duplicated(["game_id", "shooter", "log_order"]).sum()
    log = log.drop_duplicates(["game_id", "shooter", "log_order"])
    joined = log.merge(attempts, on=["game_id", "shooter", "log_order"], how="left", indicator=True)
    found = joined["_merge"] == "both"
    agree = found & (joined.log_period == joined.period) & (joined.log_value == joined.value) \
        & (joined.log_made == joined.made)
    print(f"regular-season log rows {len(log) + duplicated} ({duplicated} repeated rows dropped); matched by order "
          f"{found.sum()}; period, value and result all agree {agree.sum()} ({agree.mean():.4f}); "
          f"the play-by-play holds {len(attempts)} attempts, so {agree.sum() / len(attempts):.4f} of them have truth")
    joined = joined[agree].drop(columns=["_merge", "log_period", "log_value", "log_made"]).copy()

    is_home = (joined.shooter_team == joined.home_id).to_numpy()
    home, away = joined[HOME].to_numpy(), joined[AWAY].to_numpy()
    offense = np.where(is_home[:, None], home, away)
    defense = np.where(is_home[:, None], away, home)
    for slot in range(5):
        joined[f"o{slot + 1}"] = offense[:, slot]
        joined[f"d{slot + 1}"] = defense[:, slot]
    joined["def_on_floor"] = (defense == joined.def_id.to_numpy()[:, None]).any(axis=1)

    blocks = floor[(floor.action_type == "") & floor.description.str.contains("BLOCK")]
    blocks = blocks.drop_duplicates(["game_id", "action_number"]).set_index(["game_id", "action_number"]).person_id
    keys = pd.MultiIndex.from_frame(joined[["game_id", "action_number"]])
    joined["blocker_id"] = blocks.reindex(keys).fillna(0).astype("int64").to_numpy()
    joined["fouler_id"] = shooting_foulers(floor, joined.row.to_numpy().astype(int), joined.shooter_team.to_numpy(),
                                           joined.made.to_numpy())

    shots, _ = season_shots(season, load_config())
    joined = joined.merge(shots[["game_id", "action_number", "spot", "context", "assisted", "and_one"]],
                          on=["game_id", "action_number"], how="left")
    return joined[KEEP].reset_index(drop=True)


def report(joined: pd.DataFrame) -> None:
    ok = joined[joined.valid]
    print(f"written {len(joined)} rows, {joined.game_id.nunique()} games, {joined.shooter.nunique()} shooters, "
          f"{joined.def_id.nunique()} defenders; both fives known {joined.valid.mean():.4f}; the log's closest "
          f"defender is on the floor {ok.def_on_floor.mean():.4f}")
    blocked, fouled = ok[ok.blocker_id > 0], ok[ok.fouler_id > 0]
    print(f"blocked shots {len(blocked)}: the blocker is the closest defender "
          f"{(blocked.blocker_id == blocked.def_id).mean():.4f}; made shots with a shooting foul {len(fouled)}: the "
          f"fouler is {(fouled.fouler_id == fouled.def_id).mean():.4f}")
    cut = pd.cut(ok.def_dist, [-np.inf, 2, 4, 6, np.inf], right=False, labels=["0-2", "2-4", "4-6", "6+"])
    print("share of attempts by range:", cut.value_counts(normalize=True).sort_index().round(3).to_dict())


def check_2015(full: pd.DataFrame) -> None:
    """The complete 2014-15 log against the OpenML copy and against tdy/NBAstat's scrape."""
    openml = pd.read_parquet(HERE / "shotlog_2015_joined.parquet")
    both = openml.merge(full, on=["game_id", "action_number"], suffixes=("_openml", "_full"))
    print(f"\nagainst the OpenML copy: {len(both)} of its {len(openml)} matched attempts are in the complete log; "
          f"same closest defender {(both.def_id_openml == both.def_id_full).mean():.4f}; "
          f"same distance {(both.def_dist_openml == both.def_dist_full).mean():.4f}")

    other = pd.read_csv(TRACKING / "shotlog_github_tdy" / "shot.csv", low_memory=False)
    other = pd.DataFrame({
        "game_id": game_ids(other["GAME_ID"]),
        "log_order": pd.to_numeric(other["SHOT_NUMBER"], errors="coerce"),
        "period": pd.to_numeric(other["PERIOD"], errors="coerce"),
        "log_clock": other["GAME_CLOCK"].astype(str).map(game_clock),
        "log_dist": pd.to_numeric(other["SHOT_DIST"], errors="coerce"),
        "made": pd.to_numeric(other["FGM"], errors="coerce"),
        "def_id_other": pd.to_numeric(other["CLOSEST_DEFENDER_PLAYER_ID"], errors="coerce"),
        "def_dist_other": pd.to_numeric(other["CLOSE_DEF_DIST"], errors="coerce"),
    })
    keys = ["game_id", "log_order", "period", "log_clock", "log_dist", "made"]
    other = other.drop_duplicates(keys, keep=False)        # the file has no shooter id: keep only unambiguous rows
    mine = full.drop_duplicates(keys, keep=False)
    both = mine.merge(other, on=keys)
    print(f"against tdy/NBAstat's scrape ({len(other)} unambiguous rows): {len(both)} attempts in both; "
          f"same closest defender {(both.def_id == both.def_id_other).mean():.4f}; "
          f"same distance {(both.def_dist == both.def_dist_other).mean():.4f}")


def main() -> None:
    season = int(sys.argv[1])
    raw = pd.read_csv(TRACKING / "shotlog_github_hwchase17" / f"all_shots_{season - 1}.csv", low_memory=False)
    print(f"season {season}: {len(raw)} rows in the file; columns {list(raw.columns)[1:]}")
    joined = join(tidy(raw, "PLAYER_ID"), season)
    joined.to_parquet(HERE / f"shotlog_{season}_full_joined.parquet", index=False)
    report(joined)
    if season == 2015:
        check_2015(joined)


if __name__ == "__main__":
    main()
