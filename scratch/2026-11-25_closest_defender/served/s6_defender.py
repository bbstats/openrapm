"""Stage 6: the defender's side.  leaguedashptdefend for one date per season and each DefenseCategory; Period=1;
playerdashptshotdefend and leaguedashptteamdefend for one defender / date.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/served/s6_defender.py [--ask]

Sum checks: a team's defenders' attempts that date against the opponent's box-score attempts (all, threes, twos),
and Period=1 against the opponent's first-quarter attempts in the play-by-play.  For 2014-15, each defender's count
against the shot log's closest defender, game by game.
"""
import sys

import numpy as np
import pandas as pd

from ask import defaults, get, load, table
from truth import DATES, box, pbp_by_period, season_str, us_date

sys.stdout.reconfigure(encoding="utf-8")
ASK = "--ask" in sys.argv
CATS = ["Overall", "3 Pointers", "2 Pointers", "Less Than 6Ft", "Less Than 10Ft", "Greater Than 15Ft"]


def safe(s):
    return "".join(ch if ch.isalnum() else "_" for ch in s)


def dparams(season, cat, **extra):
    p = defaults("leaguedashptdefend.LeagueDashPtDefend", defense_category=cat, season=season_str(season),
                 season_type_all_star="Regular Season", per_mode_simple="Totals")
    d = us_date(DATES[season])
    p.update(DateFrom=d, DateTo=d)
    p.update(extra)
    return p


def specs():
    s = [(f"defend_{season}_Overall", "leaguedashptdefend", dparams(season, "Overall")) for season in DATES]
    for season in (2015, 2026):
        s += [(f"defend_{season}_{safe(c)}", "leaguedashptdefend", dparams(season, c)) for c in CATS[1:]]
        s.append((f"defend_{season}_Overall_p1", "leaguedashptdefend", dparams(season, "Overall", Period=1)))
        t = defaults("leaguedashptteamdefend.LeagueDashPtTeamDefend", defense_category="Overall",
                     season=season_str(season), season_type_all_star="Regular Season", per_mode_simple="Totals")
        t.update(DateFrom=us_date(DATES[season]), DateTo=us_date(DATES[season]))
        s.append((f"teamdefend_{season}_Overall", "leaguedashptteamdefend", t))
    for season, player, team in [(2015, 203524, 1610612754), (2026, 1626157, 1610612752)]:
        p = defaults("playerdashptshotdefend.PlayerDashPtShotDefend", team_id=team, player_id=player,
                     season=season_str(season), season_type_all_star="Regular Season", per_mode_simple="Totals")
        p.update(DateFrom=us_date(DATES[season]), DateTo=us_date(DATES[season]))
        s.append((f"shotdefend_{season}_{player}", "playerdashptshotdefend", p))
    return s


def made_att(t):
    cols = list(t.columns)
    i = cols.index("FREQ")
    return cols[i + 1], cols[i + 2]


def main():
    bodies = {}
    for name, ep, params in specs():
        bodies[name] = get(name, ep, params) if ASK else load(name)
    rows = []
    for season in DATES:
        t = table(bodies[f"defend_{season}_Overall"])
        if t is None:
            print(season, "no answer:", str(bodies[f"defend_{season}_Overall"])[:300])
            continue
        if season == 2015:
            print("defend columns:", list(t.columns))
        bx = box(season, DATES[season])
        team_of = bx.set_index("PLAYER_ID")["TEAM_ID"]
        opp_att = bx.groupby("TEAM_ID")[["FGA", "FG3A"]].sum()      # shots BY each team
        opp_of_team = bx.drop_duplicates("TEAM_ID").set_index("TEAM_ID")["OPP_ID"]
        mcol, acol = made_att(t)
        whole = bool(np.all(np.mod(t[acol].astype(float), 1) == 0))
        t = t.assign(team=t.CLOSE_DEF_PERSON_ID.map(team_of))
        unknown = int(t.team.isna().sum())
        per_team = t.groupby("team")[[mcol, acol]].sum()
        faced = opp_att.reindex(opp_of_team.reindex(per_team.index).values)
        faced.index = per_team.index
        fgm_faced = bx.groupby("TEAM_ID")["FGM"].sum().reindex(opp_of_team.reindex(per_team.index).values).values
        rows.append(dict(season=season, category="Overall", defenders=len(t), defenders_not_in_box=unknown,
                         whole_numbers=whole, defended_FGA=int(per_team[acol].sum()), opp_box_FGA=int(faced.FGA.sum()),
                         share_with_defender=round(per_team[acol].sum() / faced.FGA.sum(), 4),
                         defended_FGM=int(per_team[mcol].sum()), opp_box_FGM=int(fgm_faced.sum()),
                         teams_exact=int((per_team[acol].values == faced.FGA.values).sum()), teams=len(per_team)))
        if season in (2015, 2026):
            for c in CATS[1:] + ["Overall_p1"]:
                tc = table(bodies[f"defend_{season}_{safe(c)}"])
                if tc is None:
                    print(season, c, "no answer")
                    continue
                m2, a2 = made_att(tc)
                tc = tc.assign(team=tc.CLOSE_DEF_PERSON_ID.map(team_of))
                tot = tc[a2].sum()
                if c == "3 Pointers":
                    exp = bx.FG3A.sum()
                elif c == "2 Pointers":
                    exp = (bx.FGA - bx.FG3A).sum()
                elif c == "Overall_p1":
                    per = pbp_by_period(season, DATES[season])
                    exp = per[per.period == 1].FGA.sum()
                else:
                    exp = np.nan
                rows.append(dict(season=season, category=c, defenders=len(tc), columns=f"{m2},{a2}",
                                 whole_numbers=bool(np.all(np.mod(tc[a2].astype(float), 1) == 0)),
                                 defended_FGA=int(tot), opp_box_FGA=exp,
                                 share_with_defender=round(tot / exp, 4) if exp == exp else np.nan))
    res = pd.DataFrame(rows)
    print(res.to_string())
    res.to_csv("A:/code/spmm/scratch/2026-11-25_closest_defender/served/s6_defender.csv", index=False)
    for name in [n for n, _, _ in specs() if n.startswith(("teamdefend", "shotdefend"))]:
        b = bodies[name]
        if b is None or "_error" in b:
            print(name, "ERROR", str(b)[:300])
            continue
        for s in b["resultSets"]:
            print(name, s["name"], len(s["rowSet"]), s["headers"][:14])
            for r in s["rowSet"][:8]:
                print("    ", r[:14])
    # 2014-15: each defender's count against the shot log's closest defender, for games fully in the log
    t = table(bodies["defend_2015_Overall"])
    log = pd.read_parquet("A:/code/spmm/scratch/2026-11-25_closest_defender/shared/shotlog_2015_joined.parquet")
    bx = box(2015, DATES[2015])
    log = log[log.game_id.isin(bx.GAME_ID.unique())]
    mcol, acol = made_att(t)
    lg = log.groupby("def_id").size()
    j = pd.concat([t.set_index("CLOSE_DEF_PERSON_ID")[acol].rename("site"), lg.rename("log")], axis=1).fillna(0)
    print("\n2014-15 defenders: site total", int(j.site.sum()), "log total", int(j.log.sum()),
          "; defenders equal", int((j.site == j.log).sum()), "of", len(j), "; corr", round(j.site.corr(j.log), 3),
          "; mean |site-log|", round((j.site - j.log).abs().mean(), 2))
    print("   log share of box FGA on the date:", round(len(log) / bx.FGA.sum(), 3),
          "-> site minus log expected about", int(bx.FGA.sum() - len(log)))


if __name__ == "__main__":
    main()
