"""Stage 7: leaguedashteamptshot and leaguedashoppptshot by band for one date; playerdashptshots for one player-date.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/served/s7_team_opp.py [--ask]

Checks: a team's band counts equal the sum of its players' band counts (stage 1); the opponent table's band counts
for team X equal the band counts of X's opponent; playerdashptshots' closest-defender table equals the player's
stage-1 bands, and its 10 ft and out table equals the >=10 ft crossing of stage 2.
"""
import sys

import pandas as pd

from ask import defaults, get, load, table
from truth import BANDS, DATES, box, season_str, us_date

sys.stdout.reconfigure(encoding="utf-8")
ASK = "--ask" in sys.argv


def short(b):
    return b.split(" ")[0]


def safe(s):
    return "".join(ch if ch.isalnum() else "_" for ch in s)


def tparams(cls, season, band):
    p = defaults(cls, season=season_str(season), season_type_all_star="Regular Season", per_mode_simple="Totals")
    d = us_date(DATES[season])
    p.update(DateFrom=d, DateTo=d, CloseDefDistRange=band)
    return p


def specs():
    s = []
    for season in (2015, 2026):
        for b in BANDS:
            if season == 2015:
                s.append((f"team_{season}_band_{short(b)}", "leaguedashteamptshot",
                          tparams("leaguedashteamptshot.LeagueDashTeamPtShot", season, b)))
            s.append((f"opp_{season}_band_{short(b)}", "leaguedashoppptshot",
                      tparams("leaguedashoppptshot.LeagueDashOppPtShot", season, b)))
    for season, player, team in [(2015, 202691, 1610612744), (2026, 1630162, 1610612750)]:
        p = defaults("playerdashptshots.PlayerDashPtShots", team_id=team, player_id=player, season=season_str(season),
                     season_type_all_star="Regular Season", per_mode_simple="Totals")
        p.update(DateFrom=us_date(DATES[season]), DateTo=us_date(DATES[season]))
        s.append((f"ptshots_{season}_{player}", "playerdashptshots", p))
    return s


def main():
    bodies = {n: (get(n, e, p) if ASK else load(n)) for n, e, p in specs()}
    rows = []
    for season in (2015, 2026):
        bx = box(season, DATES[season])
        team_of = bx.set_index("PLAYER_ID")["TEAM_ID"]
        opp_of = bx.drop_duplicates("TEAM_ID").set_index("TEAM_ID")["OPP_ID"]
        for b in BANDS:
            pl = table(load(f"shooter_{season}_band_{short(b)}"))
            by_team = pl.assign(team=pl.PLAYER_ID.map(team_of)).groupby("team")["FGA"].sum()
            if season == 2015:
                t = table(bodies[f"team_{season}_band_{short(b)}"]).set_index("TEAM_ID")["FGA"]
                j = pd.concat([t.rename("team"), by_team.rename("players")], axis=1).fillna(0)
                rows.append(dict(season=season, table="leaguedashteamptshot", band=b, teams=len(j),
                                 teams_equal=int((j.team == j.players).sum()), total=int(j.team.sum()),
                                 expected=int(j.players.sum())))
            o = table(bodies[f"opp_{season}_band_{short(b)}"])
            if season == 2015 and b == BANDS[0]:
                print("opp columns:", list(o.columns))
            o = o.set_index("TEAM_ID")["FGA"]
            exp = by_team.reindex(opp_of.reindex(o.index).values)
            exp.index = o.index
            rows.append(dict(season=season, table="leaguedashoppptshot", band=b, teams=len(o),
                             teams_equal=int((o.values == exp.fillna(0).values).sum()), total=int(o.sum()),
                             expected=int(exp.sum())))
    print(pd.DataFrame(rows).to_string())
    pd.DataFrame(rows).to_csv("A:/code/spmm/scratch/2026-11-25_closest_defender/served/s7_team_opp.csv", index=False)
    for season, player in [(2015, 202691), (2026, 1630162)]:
        body = bodies[f"ptshots_{season}_{player}"]
        print(f"\nplayerdashptshots {season} {player}: tables", [(s["name"], len(s["rowSet"])) for s in body["resultSets"]])
        for s in body["resultSets"]:
            if "ClosestDefender" in s["name"]:
                d = pd.DataFrame(s["rowSet"], columns=s["headers"])
                print(s["name"], d[["CLOSE_DEF_DIST_RANGE", "FGA", "FGM", "FG3A"]].to_string(index=False))
        site = {short(b): table(load(f"shooter_{season}_band_{short(b)}")).set_index("PLAYER_ID")["FGA"].get(player, 0)
                for b in BANDS}
        far = {short(b): table(load(f"shooter_{season}_dist10_{safe(b)}")).set_index("PLAYER_ID")["FGA"].get(player, 0)
               for b in BANDS}
        print("   stage 1 bands:", site, "  stage 2 >=10 ft by band:", far)


if __name__ == "__main__":
    main()
