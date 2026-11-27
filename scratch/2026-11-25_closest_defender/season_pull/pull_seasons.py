"""Per-quarter and per-game tracking counts from stats.nba.com for every regular season since 2013-14.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/season_pull/pull_seasons.py [plan]

The owner, through the question tool: 2026-11-26 "Two seasons first" (2014-15 and 2025-26, pulled that night), then
2026-11-27 "Distance, defender, dribbles, touch (Recommended)" for the other twelve seasons, over three nights.

For every game date of a season:
    the shooter's side   leaguedashplayerptshot, one date, each quarter 1 to 4, each closest-defender range
                         (0-2, 2-4, 4-6, 6+ ft): every shooter's attempts and makes, twos and threes
    the defender's side  leaguedashptdefend, one date, each quarter, Overall, 3 Pointers, Less Than 6Ft,
                         Less Than 10Ft, Greater Than 15Ft: the shots on which each player was the closest defender.
                         Only in the seasons of `CLEAN_DEFENDER`: from 2017-18 to 2023-24 this table is the matchup
                         table's charge, not the closest defender (notes/DECISIONS.md)
    overtime             on a date with an overtime game, the same counts for the whole game (overtime is the game
                         less its quarters)
    dribbles and touch   leaguedashplayerptshot, one date, the whole game, each of the five dribble ranges and the
                         three touch-time ranges
That is 24 requests a date, 44 where the defender's side is asked, and 4 or 9 more on a date with overtime.

A season is asked in full before the next begins, in the order of `SEASONS`, so each morning's finished seasons can
be checked.  Every answer is saved once: the range and defender counts under
data/tracking/pinning_counts/<season>/<date>/<kind>.json, the layout the `pinning` and `season` agents' solvers read,
and the dribble and touch counts under data/tracking/fields_counts/<season>/<date>/.  The pull resumes where it
stopped and nothing is asked twice.

House rules kept here:
    requests only at night, from 9:30 PM to 9:30 AM local time; through the day the process sleeps;
    one request at a time, starts at least SPACING seconds apart;
    a hard deadline of 120 seconds on every request; on a timeout the process exits with code 3, because a process
        whose connection has gone dead stalls for good and a fresh one works;
    at most PER_PROCESS requests a process (exit code 2: more to do), for the same reason;
    five answers in a row that are not a 200 stop the process with code 4 (the site may be refusing);
    no request between 5:55 AM and 6:25 AM local time, when the morning job pulls and publishes (its logs in
        outputs/daily show 6:00:02 to about 6:16 AM);
    a file named STOP in this folder ends the pull before the next request (exit code 5).
Exit code 0 means every planned answer is on disk.  `plan` prints the counts and asks nothing.
"""
from __future__ import annotations

import csv
import datetime
import functools
import json
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RAW = ROOT / "data" / "tracking" / "pinning_counts"
LOG = HERE / "requests.csv"
HEARTBEAT = HERE / "heartbeat.txt"
STOP = HERE / "STOP"
SHARED = HERE.parent / "shared"
sys.path.insert(0, str(HERE.parent / "pinning"))

from pull import BANDS, CATS, defend_params, shot_params  # noqa: E402  (the pinning agent's request parameters)

FIELD_RAW = ROOT / "data" / "tracking" / "fields_counts"
# 2014-15 and 2025-26 are on disk.  Then one season of each later tracking provider and the second season with a
# complete shot log come first, so the method is checked in every era after the first night:
#   night 1  2018-19 (Second Spectrum), 2013-14 (a complete log to score against), 2024-25
#   night 2  2015-16 (the movement files' season), 2016-17, 2023-24
#   night 3  2017-18, 2019-20, 2020-21, 2021-22, 2022-23, and 2026-27 so far
SEASONS = (2015, 2026, 2019, 2014, 2025, 2016, 2017, 2024, 2018, 2020, 2021, 2022, 2023, 2027)
CLEAN_DEFENDER = frozenset({2014, 2015, 2016, 2017, 2025, 2026, 2027})
IN_PROGRESS = 2027            # its last two days are left out: the league's tracking counts fill in after a game
NIGHT = (datetime.time(21, 30), datetime.time(9, 30))    # requests from 9:30 PM to 9:30 AM only
DRIBBLES = {"d0": "0 Dribbles", "d1": "1 Dribble", "d2": "2 Dribbles", "d3_6": "3-6 Dribbles", "d7p": "7+ Dribbles"}
TOUCHES = {"t_lt2": "Touch < 2 Seconds", "t2_6": "Touch 2-6 Seconds", "t6p": "Touch 6+ Seconds"}
QUARTERS = ("1", "2", "3", "4")
BAND_KEYS = ("b0_2", "b2_4", "b4_6", "b6p")
CATEGORY_KEYS = ("overall", "three", "lt6", "lt10", "gt15")
SPACING = 2.0
PER_PROCESS = 400
QUIET = (datetime.time(5, 55), datetime.time(6, 25))    # the morning job runs 6:00 to about 6:20 AM (outputs/daily)


@functools.lru_cache(maxsize=None)
def season_dates(season: int) -> tuple[list[str], set[str]]:
    """The season's regular-season game dates, and those with an overtime game."""
    from openrapm.data.config import load_config
    from openrapm.data.ingest import load_gamelog
    games = load_gamelog(season, "RS", load_config())[["GAME_ID", "GAME_DATE"]].drop_duplicates("GAME_ID")
    games["GAME_DATE"] = pd.to_datetime(games.GAME_DATE).dt.strftime("%Y-%m-%d")
    if season == IN_PROGRESS:
        newest = (datetime.date.today() - datetime.timedelta(days=2)).strftime("%Y-%m-%d")
        games = games[games.GAME_DATE <= newest]
    floor = pd.read_parquet(SHARED / f"floor_{season}_RS.parquet", columns=["game_id", "period"])
    overtime_games = set(floor.loc[floor.period > 4, "game_id"])
    overtime_dates = set(games.loc[games.GAME_ID.astype(str).str.zfill(10).isin(overtime_games), "GAME_DATE"])
    return sorted(games.GAME_DATE.unique()), overtime_dates


def field_params(season: int, date: str, **field) -> dict:
    """leaguedashplayerptshot for one date, whole game, one dribble range or one touch-time range."""
    from nba_api.stats.endpoints import leaguedashplayerptshot as endpoint
    day = pd.to_datetime(date).strftime("%m/%d/%Y")
    call = endpoint.LeagueDashPlayerPtShot(get_request=False, season=f"{season - 1}-{str(season)[-2:]}",
                                           per_mode_simple="Totals", season_type_all_star="Regular Season",
                                           date_from_nullable=day, date_to_nullable=day, **field)
    return {key: ("" if value is None else value) for key, value in call.parameters.items()}


def path_of(name: str) -> Path:
    """Where an answer is saved: the range and defender counts beside the pinning agent's, the dribble and
    touch-time counts (names that start "fields:") beside the fields agent's."""
    if name.startswith("fields:"):
        return FIELD_RAW / f"{name[len('fields:'):]}.json"
    return RAW / f"{name}.json"


def planned() -> list[tuple[str, str, dict]]:
    """Every (name, endpoint, parameters) of the pull, in order: season by season in the order of `SEASONS`, a
    season's per-quarter range counts (and defender counts where they are the closest defender) date by date, then
    its per-game dribble and touch-time counts."""
    requests = []
    for season in SEASONS:
        dates, overtime_dates = season_dates(season)
        for date in dates:
            windows = list(QUARTERS) + ([""] if date in overtime_dates else [])
            for quarter in windows:
                tag = f"_q{quarter}" if quarter else ""
                for key in BAND_KEYS:
                    requests.append((f"{season}/{date}/shot__{key}{tag}", "leaguedashplayerptshot",
                                     shot_params(season, date, BANDS[key], quarter)))
                if season not in CLEAN_DEFENDER:
                    continue
                for key in CATEGORY_KEYS:
                    requests.append((f"{season}/{date}/defend__{key}{tag}", "leaguedashptdefend",
                                     defend_params(season, date, CATS[key], quarter)))
        for date in dates:
            for key, value in DRIBBLES.items():
                requests.append((f"fields:{season}/{date}/dribble__{key}", "leaguedashplayerptshot",
                                 field_params(season, date, dribble_range_nullable=value)))
            for key, value in TOUCHES.items():
                requests.append((f"fields:{season}/{date}/touch__{key}", "leaguedashplayerptshot",
                                 field_params(season, date, touch_time_range_nullable=value)))
    return requests


def asking_allowed(now: datetime.time) -> bool:
    """At night (9:30 PM to 9:30 AM) and outside the morning job's window."""
    at_night = now >= NIGHT[0] or now < NIGHT[1]
    return at_night and not (QUIET[0] <= now < QUIET[1])


def wait_out_quiet_hours() -> None:
    """Sleep through the day and the morning job's window, touching the heartbeat so a watcher knows the pull is
    alive."""
    while not asking_allowed(datetime.datetime.now().time()):
        HEARTBEAT.write_text(f"{time.time()} quiet hours", encoding="utf-8")
        if STOP.exists():
            raise SystemExit(5)
        time.sleep(60)


def log_row(name: str, status, size: int, seconds: float) -> None:
    new = not LOG.exists()
    with open(LOG, "a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        if new:
            writer.writerow(["time", "name", "status", "bytes", "seconds"])
        writer.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), name, status, size, f"{seconds:.1f}"])


def ask(endpoint: str, parameters: dict):
    from nba_api.stats.library.http import NBAStatsHTTP
    answer = NBAStatsHTTP().send_api_request(endpoint=endpoint, parameters=dict(parameters), timeout=60)
    return answer.get_url(), answer._status_code, answer.get_response()


def main() -> None:
    from openrapm.data.dashboards import answer_within
    todo = [(name, endpoint, parameters) for name, endpoint, parameters in planned() if not path_of(name).exists()]
    total = len(planned())
    print(f"planned {total} answers, {total - len(todo)} on disk, {len(todo)} to ask", flush=True)
    if len(sys.argv) > 1 and sys.argv[1] == "plan":
        for season in SEASONS:
            dates, overtime_dates = season_dates(season)
            left = sum(1 for name, _, _ in todo if name.startswith(f"{season}/"))
            fields_left = sum(1 for name, _, _ in todo if name.startswith(f"fields:{season}/"))
            print(f"  {season}: {len(dates)} dates, {len(overtime_dates)} with overtime, {left} range and defender "
                  f"answers to ask, {fields_left} dribble and touch answers to ask")
        return
    asked, errors_in_a_row, last_start = 0, 0, 0.0
    for name, endpoint, parameters in todo:
        if STOP.exists():
            print("STOP file found: ending before the next request", flush=True)
            raise SystemExit(5)
        if asked >= PER_PROCESS:
            print(f"{asked} requests in this process: a fresh process takes over", flush=True)
            raise SystemExit(2)
        wait_out_quiet_hours()
        pause = last_start + SPACING - time.time()
        if pause > 0:
            time.sleep(pause)
        last_start = time.time()
        try:
            url, status, text = answer_within(120, lambda: ask(endpoint, parameters))
        except TimeoutError:
            log_row(name, "TIMEOUT", 0, time.time() - last_start)
            print(f"{name}: no answer in 120 s; this process stops and a fresh one takes over", flush=True)
            raise SystemExit(3)
        except Exception as error:
            url, status, text = None, "EXC", f"{type(error).__name__}: {error}"
        asked += 1
        seconds = time.time() - last_start
        HEARTBEAT.write_text(f"{time.time()} {name}", encoding="utf-8")
        if str(status) != "200":
            errors_in_a_row += 1
            log_row(name, status, len(text or ""), seconds)
            print(f"{name}: not saved, status {status}: {str(text)[:200]}", flush=True)
            if errors_in_a_row >= 5:
                print("five answers in a row were not a 200: stopping", flush=True)
                raise SystemExit(4)
            continue
        errors_in_a_row = 0
        path = path_of(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"name": name, "endpoint": endpoint, "params": parameters, "url": url, "status": status,
                       "asked_at": time.strftime("%Y-%m-%d %H:%M:%S"), "text": text}, handle)
        log_row(name, status, len(text or ""), seconds)
        if asked % 36 == 0:
            print(f"{time.strftime('%I:%M %p')}  {asked} asked in this process, last {name}", flush=True)
    remaining = [name for name, _, _ in planned() if not path_of(name).exists()]
    if remaining:
        print(f"{len(remaining)} answers still missing after this pass (errors above): another pass is needed",
              flush=True)
        raise SystemExit(2)
    print("every planned answer is on disk", flush=True)


if __name__ == "__main__":
    main()
