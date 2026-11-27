"""Per-quarter counts from stats.nba.com for two whole regular seasons, 2014-15 and 2025-26 (the owner, 2026-11-26,
through the question tool: "Two seasons first").

    .venv/Scripts/python scratch/2026-11-25_closest_defender/season_pull/pull_seasons.py [plan]

For every game date of a season and every quarter 1 to 4:
    the shooter's side   leaguedashplayerptshot, one date, one quarter, each closest-defender range
                         (0-2, 2-4, 4-6, 6+ ft): every shooter's attempts and makes, twos and threes
    the defender's side  leaguedashptdefend, one date, one quarter, Overall, 3 Pointers, Less Than 6Ft,
                         Less Than 10Ft, Greater Than 15Ft: the shots on which each player was the closest defender
and, on a date with an overtime game, the same nine counts for the whole game (overtime is the game less its quarters).
That is 36 requests a date, 45 with overtime.

Every answer is saved once under data/tracking/pinning_counts/<season>/<date>/<kind>.json, the layout the `pinning`
agent's solver already reads, so the pull resumes where it stopped and nothing is asked twice.

House rules kept here:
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
SEASONS = (2015, 2026)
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
    """Every (name, endpoint, parameters) of the pull, in order.

    First the per-quarter range and defender counts, 2014-15 then 2025-26, date by date.  Then, added 2026-11-27
    after the `fields` agent's read, the per-GAME counts of dribbles and touch time for the same two seasons, 8
    requests a date: per game is the tier with the most make-model gain per request."""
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
                for key in CATEGORY_KEYS:
                    requests.append((f"{season}/{date}/defend__{key}{tag}", "leaguedashptdefend",
                                     defend_params(season, date, CATS[key], quarter)))
    for season in SEASONS:
        dates, _ = season_dates(season)
        for date in dates:
            for key, value in DRIBBLES.items():
                requests.append((f"fields:{season}/{date}/dribble__{key}", "leaguedashplayerptshot",
                                 field_params(season, date, dribble_range_nullable=value)))
            for key, value in TOUCHES.items():
                requests.append((f"fields:{season}/{date}/touch__{key}", "leaguedashplayerptshot",
                                 field_params(season, date, touch_time_range_nullable=value)))
    return requests


def wait_out_quiet_hours() -> None:
    """Sleep through the morning job's window, touching the heartbeat so a watcher knows the pull is alive."""
    while QUIET[0] <= datetime.datetime.now().time() < QUIET[1]:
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
