"""Do the per-game tracking, matchup, hustle and defensive box scores honor a time window?

    .venv/Scripts/python scratch/2026-11-25_closest_defender/lead_probe/range_probe.py

The plain box score does (the repository's period box scores use RangeType=2 with StartRange and EndRange in tenths
of a second from the start of the game).  If the tracking and matchup box scores do too, a game can be cut into
short windows that hold one shot per shooter, and each shot's contested or uncontested label and its matchup
defender can be read off directly.  Every answer is saved in raw/ beside this script; nothing is asked twice.
"""
import json
import sys
import time
from pathlib import Path

from nba_api.stats.library.http import NBAStatsHTTP

from openrapm.data.dashboards import answer_within

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
RAW.mkdir(exist_ok=True)
PAUSE = 2.5

WINDOWS = {
    "full": {},
    "q1": {"StartPeriod": 1, "EndPeriod": 1, "RangeType": 2, "StartRange": 0, "EndRange": 7200},
    "first3min": {"StartPeriod": 1, "EndPeriod": 1, "RangeType": 2, "StartRange": 0, "EndRange": 1800},
}
ENDPOINTS = ["boxscoreplayertrackv3", "boxscorematchupsv3", "boxscorehustlev2", "boxscoredefensivev2"]


def ask(endpoint: str, game_id: str, window: str) -> dict:
    path = RAW / f"{endpoint}__{game_id}__{window}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    parameters = {"GameID": game_id, **WINDOWS[window]}
    try:
        answer = answer_within(90, lambda: NBAStatsHTTP().send_api_request(
            endpoint=endpoint, parameters=parameters, timeout=60).get_dict())
    except Exception as error:
        answer = {"error": repr(error)[:300]}
    path.write_text(json.dumps(answer), encoding="utf-8")
    time.sleep(PAUSE)
    return answer


def players(answer: dict) -> list:
    """Every player row of a V2/V3 box-score answer: (person id, statistics dict or the row itself)."""
    rows = []
    for body in answer.values():
        if not isinstance(body, dict):
            continue
        for side in ("homeTeam", "awayTeam"):
            for player in (body.get(side) or {}).get("players") or []:
                rows.append(player)
    return rows


def total(rows: list, *names) -> float:
    """The sum over players (and over matchup rows inside a player) of the first statistic found among `names`."""
    value = 0.0
    for player in rows:
        groups = [player.get("statistics") or {}]
        groups += [(pair.get("statistics") or {}) for pair in player.get("matchups") or []]
        for stats in groups:
            for name in names:
                if name in stats and stats[name] is not None:
                    value += float(stats[name])
                    break
    return value


def main() -> None:
    game_ids = sys.argv[1:] or ["0022600026"]
    for game_id in game_ids:
        print("=" * 90)
        print("game", game_id)
        for endpoint in ENDPOINTS:
            for window in WINDOWS:
                answer = ask(endpoint, game_id, window)
                if "error" in answer:
                    print(f"  {endpoint:24s} {window:10s} error {answer['error'][:120]}")
                    continue
                rows = players(answer)
                keys = sorted((rows[0].get("statistics") or {}).keys()) if rows else []
                summary = dict(
                    players=len(rows),
                    contested=total(rows, "contestedFieldGoalsAttempted"),
                    uncontested=total(rows, "uncontestedFieldGoalsAttempted"),
                    rim_defended=total(rows, "defendedAtRimFieldGoalsAttempted"),
                    matchup_fga=total(rows, "matchupFieldGoalsAttempted"),
                    contested_shots=total(rows, "contestedShots"),
                    touches=total(rows, "touches"),
                )
                print(f"  {endpoint:24s} {window:10s} {summary}")
                if window == "full":
                    print(f"      statistics fields: {keys[:40]}")


if __name__ == "__main__":
    main()
