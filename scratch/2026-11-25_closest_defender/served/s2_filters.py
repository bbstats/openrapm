"""Stage 2: do the other filters apply together with the defender-distance band on leaguedashplayerptshot?

    .venv/Scripts/python scratch/2026-11-25_closest_defender/served/s2_filters.py [--ask]

The proof of a crossing: fix one filter and sweep the other through a full partition; the sweep must add up, player
by player, to the fixed filter alone.  If the band were silently ignored the sweep would add to the no-band count;
if the other filter were ignored, each cell would equal the band count and the sweep would add to a multiple of it.
Period and GameSegment are checked against the play-by-play on disk.
"""
import sys

import pandas as pd

from ask import get, load, table
from s1_shooter_bands import shooter_params
from truth import BANDS, DATES, box, pbp_by_period, pbp_shots

sys.stdout.reconfigure(encoding="utf-8")
ASK = "--ask" in sys.argv
B0 = BANDS[0]
CLOCK = ["24-22", "22-18 Very Early", "18-15 Early", "15-7 Average", "7-4 Late", "4-0 Very Late", "ShotClock Off"]
DRIBBLE = ["0 Dribbles", "1 Dribble", "2 Dribbles", "3-6 Dribbles", "7+ Dribbles"]
TOUCH = ["Touch < 2 Seconds", "Touch 2-6 Seconds", "Touch 6+ Seconds"]
GENERAL = ["Catch and Shoot", "Pullups", "Less Than 10 ft"]


def safe(s):
    return "".join(ch if ch.isalnum() else "_" for ch in s)


def specs(season):
    """(name, extra params) for one season's tests."""
    bx = box(season, DATES[season])
    g0 = bx["GAME_ID"].min()
    home_team = bx[(bx.GAME_ID == g0) & bx.MATCHUP.str.contains("vs.")]["TEAM_ID"].iloc[0]
    s = []
    for b in BANDS:
        s.append((f"p1_{safe(b)}", dict(CloseDefDistRange=b, Period=1)))
    s.append(("seg_second_half", dict(GameSegment="Second Half")))
    for c in CLOCK:
        s.append((f"b0_clock_{safe(c)}", dict(CloseDefDistRange=B0, ShotClockRange=c)))
    for d in DRIBBLE:
        s.append((f"b0_dribble_{safe(d)}", dict(CloseDefDistRange=B0, DribbleRange=d)))
    for t in TOUCH:
        s.append((f"b0_touch_{safe(t)}", dict(CloseDefDistRange=B0, TouchTimeRange=t)))
    s.append(("gen_cns", dict(GeneralRange="Catch and Shoot")))
    for b in BANDS:
        s.append((f"gen_cns_{safe(b)}", dict(CloseDefDistRange=b, GeneralRange="Catch and Shoot")))
    for b in BANDS:
        s.append((f"dist10_{safe(b)}", dict(CloseDefDistRange=b, ShotDistRange=">=10.0")))
    s.append(("dist10", dict(ShotDistRange=">=10.0")))
    for d in DRIBBLE:
        s.append((f"b0_touch2_dribble_{safe(d)}", dict(CloseDefDistRange=B0, TouchTimeRange=TOUCH[0], DribbleRange=d)))
    if season == 2015:
        s.append(("gen_lt10", dict(GeneralRange="Less Than 10 ft")))
        for b in BANDS:
            s.append((f"gen_lt10_{safe(b)}", dict(CloseDefDistRange=b, GeneralRange="Less Than 10 ft")))
        s.append(("gen_pullups", dict(GeneralRange="Pullups")))
        s.append(("b0_gen_pullups", dict(CloseDefDistRange=B0, GeneralRange="Pullups")))
        s.append(("b0_home", dict(CloseDefDistRange=B0, Location="Home")))
        s.append(("b0_win", dict(CloseDefDistRange=B0, Outcome="W")))
        s.append((f"b0_opp_{home_team}", dict(CloseDefDistRange=B0, OpponentTeamID=int(home_team))))
    return s


def fetch(season, tag, extra):
    name = f"shooter_{season}_{tag}"
    if ASK:
        return get(name, "leaguedashplayerptshot", shooter_params(season, DATES[season], **extra))
    return load(name)


def fga(body):
    t = table(body)
    if t is None:
        return None
    return t.set_index("PLAYER_ID")["FGA"].astype(float)


def add(series_list):
    return pd.concat(series_list, axis=1).fillna(0).sum(axis=1)


def same(a, b):
    """players, players equal, total a, total b"""
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1).fillna(0)
    return len(j), int((j.a == j.b).sum()), int(j.a.sum()), int(j.b.sum())


def main():
    rows = []
    for season in [2015, 2026]:
        got = {}
        for tag, extra in specs(season):
            got[tag] = fga(fetch(season, tag, extra))
        if any(v is None for v in got.values()):
            print(season, "missing:", [k for k, v in got.items() if v is None])
            continue
        band = {b: fga(load(f"shooter_{season}_band_{b.split(' ')[0]}")) for b in BANDS}
        allshots = fga(load(f"shooter_{season}_all"))
        per = pbp_by_period(season, DATES[season])
        q1 = per[per.period == 1].groupby("PLAYER_ID")["FGA"].sum().astype(float)
        h2 = per[per.period.isin([3, 4])].groupby("PLAYER_ID")["FGA"].sum().astype(float)

        def rec(test, a, b, what):
            n, eq, ta, tb = same(a, b)
            rows.append(dict(season=season, test=test, compared_with=what, players=n, players_equal=eq,
                             total=ta, total_expected=tb))

        rec("4 bands with Period=1, added", add([got[f"p1_{safe(b)}"] for b in BANDS]), q1, "play-by-play Q1 FGA")
        rec("Period=1 band 0-2 alone", got[f"p1_{safe(B0)}"], band[B0], "band 0-2, all periods (must differ)")
        rec("GameSegment=Second Half", got["seg_second_half"], h2, "play-by-play Q3+Q4 FGA")
        rec("band 0-2 by 7 shot-clock ranges, added", add([got[f"b0_clock_{safe(c)}"] for c in CLOCK]), band[B0], "band 0-2")
        rec("band 0-2 by 5 dribble ranges, added", add([got[f"b0_dribble_{safe(d)}"] for d in DRIBBLE]), band[B0], "band 0-2")
        rec("band 0-2 by 3 touch ranges, added", add([got[f"b0_touch_{safe(t)}"] for t in TOUCH]), band[B0], "band 0-2")
        rec("Catch and Shoot by 4 bands, added", add([got[f"gen_cns_{safe(b)}"] for b in BANDS]), got["gen_cns"], "Catch and Shoot alone")
        rec("Catch and Shoot alone", got["gen_cns"], allshots, "all shots (must differ)")
        rec(">=10 ft by 4 bands, added", add([got[f"dist10_{safe(b)}"] for b in BANDS]), got["dist10"], ">=10 ft alone")
        sh = pbp_shots(season, DATES[season])
        far = sh[sh.shotDistance >= 10].groupby("personId").size().astype(float)
        rec(">=10 ft alone", got["dist10"], far, "play-by-play shots logged at 10 ft or more")
        rec("band 0-2, touch<2 by 5 dribble ranges, added", add([got[f"b0_touch2_dribble_{safe(d)}"] for d in DRIBBLE]),
            got[f"b0_touch_{safe(TOUCH[0])}"], "band 0-2 with touch<2")
        if season == 2015:
            rec("Less Than 10 ft by 4 bands, added", add([got[f"gen_lt10_{safe(b)}"] for b in BANDS]), got["gen_lt10"], "Less Than 10 ft alone")
            near = sh[sh.shotDistance < 10].groupby("personId").size().astype(float)
            rec("Less Than 10 ft alone", got["gen_lt10"], near, "play-by-play shots logged under 10 ft")
            rec("Less Than 10 ft + >=10 ft", add([got["gen_lt10"], got["dist10"]]), allshots, "all shots")
            pu = got["b0_gen_pullups"]
            rows.append(dict(season=season, test="band 0-2 with Pullups: cells above either filter alone",
                             compared_with="min(Pullups, band 0-2)", players=len(pu),
                             players_equal=int((pu <= pd.concat([got["gen_pullups"], band[B0]], axis=1).min(axis=1).reindex(pu.index)).sum()),
                             total=int(pu.sum()), total_expected=int(got["gen_pullups"].sum())))
            bx = box(season, DATES[season]).set_index("PLAYER_ID")
            for tag, test, keep in [("b0_home", "band 0-2 with Location=Home", bx.MATCHUP.str.contains("vs.")),
                                    ("b0_win", "band 0-2 with Outcome=W", bx.WL == "W")]:
                a = got[tag]
                exp = band[B0][band[B0].index.isin(bx.index[keep])]
                rec(test, a, exp, "band 0-2 for the home / winning players only")
            tag = [k for k in got if k.startswith("b0_opp_")][0]
            opp = int(tag.split("_")[-1])
            exp = band[B0][band[B0].index.isin(bx.index[bx.OPP_ID == opp])]
            rec("band 0-2 with OpponentTeamID", got[tag], exp, "band 0-2 for that opponent's players only")
    res = pd.DataFrame(rows)
    print(res.to_string())
    res.to_csv("A:/code/spmm/scratch/2026-11-25_closest_defender/served/s2_filters.csv", index=False)


if __name__ == "__main__":
    main()
