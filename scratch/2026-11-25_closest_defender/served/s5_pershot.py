"""Stage 5: the other per-shot routes: playerdashptshotlog, shotchartdetail, playbyplayv3, cdn.nba.com live play-by-play.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/served/s5_pershot.py [--ask]
"""
import json
import sys

from ask import defaults, get, load, table
from truth import season_str

sys.stdout.reconfigure(encoding="utf-8")
ASK = "--ask" in sys.argv
B0 = "0-2 Feet - Very Tight"


def shotlog(season, player, team):
    p = defaults("playerdashptshots.PlayerDashPtShots", team_id=team, player_id=player, season=season_str(season),
                 season_type_all_star="Regular Season", per_mode_simple="Totals")
    return p


def chart(season, player, team, game, **extra):
    p = defaults("shotchartdetail.ShotChartDetail", team_id=team, player_id=player, context_measure_simple="FGA",
                 season_nullable=season_str(season), season_type_all_star="Regular Season", game_id_nullable=game)
    p.update(extra)
    return p


SPECS = [
    ("shotlog_2015_202691", "playerdashptshotlog", shotlog(2015, 202691, 1610612744), None),
    ("shotlog_2017_201566", "playerdashptshotlog", shotlog(2017, 201566, 1610612760), None),
    ("shotlog_2026_1630162", "playerdashptshotlog", shotlog(2026, 1630162, 1610612750), None),
    ("chart_2015_202691_all", "shotchartdetail", chart(2015, 202691, 1610612744, "0021400533"), None),
    ("chart_2015_202691_band_0-2", "shotchartdetail",
     chart(2015, 202691, 1610612744, "0021400533", CloseDefDistRange=B0), None),
    ("pbpv3_0022600268", "playbyplayv3", {"GameID": "0022600268", "StartPeriod": 0, "EndPeriod": 0}, None),
    ("livepbp_0022600268", "cdn", {}, "https://cdn.nba.com/static/json/liveData/playbyplay/playbyplay_0022600268.json"),
    ("livepbp2_0022600268", "cdn", {}, "live:playbyplay/playbyplay_0022600268.json"),
]


def main():
    for name, endpoint, params, url in SPECS:
        body = (get(name, endpoint, params, cdn_url=url) if ASK else load(name))
        if body is None:
            print(name, "not asked")
            continue
        if "_error" in body:
            print(name, "ERROR", body.get("_status"), str(body["_error"])[:300])
            continue
        if name.startswith("livepbp"):
            acts = body["game"]["actions"]
            shots = [a for a in acts if a.get("isFieldGoal") == 1]
            keys = sorted({k for a in shots for k in a})
            print(name, len(acts), "actions,", len(shots), "field-goal attempts; fields on a shot:", keys)
            pid = sorted({k for a in acts for k in a if "person" in k.lower() or "player" in k.lower()})
            print("   person/player fields on any action:", pid)
            print("   a shot:", json.dumps(shots[0])[:900])
            continue
        if name.startswith("pbpv3"):
            acts = body["game"]["actions"]
            print(name, len(acts), "actions; fields:", sorted({k for a in acts for k in a}))
            continue
        sets = body.get("resultSets", [])
        sets = sets if isinstance(sets, list) else [sets]
        print(name, "tables:", [(s.get("name"), len(s.get("rowSet", []))) for s in sets])
        if sets and sets[0].get("headers"):
            print("   columns:", sets[0]["headers"])
        if "parameters" in body:
            print("   echoed:", {k: v for k, v in body["parameters"].items() if v not in (None, "", 0)}
                  if isinstance(body["parameters"], dict) else body["parameters"])


if __name__ == "__main__":
    main()
