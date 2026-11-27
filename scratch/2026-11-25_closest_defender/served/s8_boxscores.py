"""Stage 8: per-game box scores with tracking fields; first season each answers; what "contested" means.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/served/s8_boxscores.py [--ask]

"Contested" is read by comparing, player by player in the same game, boxscoreplayertrackv3's contested attempts with
the stage-1 defender-distance bands (0-2 alone, 0-4, 0-6), and hustle's contested shots per DEFENDER with the
defender table's closest-defender attempts (stage 6).
"""
import sys

import numpy as np
import pandas as pd

from ask import get, load, table
from truth import BANDS, DATES, box

sys.stdout.reconfigure(encoding="utf-8")
ASK = "--ask" in sys.argv
GAME = {2014: "0021300163", 2015: "0021400533", 2016: "0021500500", 2017: "0021600235", 2018: "0021700600",
        2019: "0021800253", 2026: "0022500416", 2027: "0022600268"}
SPECS = ([("boxscoreplayertrackv3", s) for s in (2014, 2015, 2017, 2019, 2026, 2027)]
         + [("boxscoredefensivev2", s) for s in (2015, 2017, 2019, 2026)]
         + [("boxscorematchupsv3", s) for s in (2017, 2018, 2019, 2026)]
         + [("boxscorehustlev2", s) for s in (2015, 2016)])


def flatten(body):
    """One row per player (and per matchup for boxscorematchupsv3) from a v3-style nested answer."""
    if body is None or "_error" in body:
        return None
    key = next((k for k in body if k.lower().startswith("boxscore")), None)
    if key is None:
        return None
    rows = []
    for side in ("homeTeam", "awayTeam"):
        team = body[key].get(side) or {}
        for p in team.get("players", []) or []:
            base = {k: v for k, v in p.items() if not isinstance(v, (dict, list))}
            base["teamId"] = team.get("teamId")
            stats = p.get("statistics") or {}
            if "matchups" in p:
                for m in p["matchups"] or []:
                    r = dict(base)
                    r.update({k + "Def" if not k.endswith("Def") else k: v for k, v in m.items() if not isinstance(v, (dict, list))})
                    r.update(m.get("statistics") or {})
                    rows.append(r)
            else:
                r = dict(base)
                r.update(stats)
                rows.append(r)
    return pd.DataFrame(rows)


def main():
    got = {}
    for ep, season in SPECS:
        name = f"{ep}_{GAME[season]}"
        body = get(name, ep, {"GameID": GAME[season]}) if ASK else load(name)
        df = flatten(body)
        got[(ep, season)] = df
        if df is None or df.empty:
            print(f"{ep} {season} {GAME[season]}: NO PLAYER ROWS;", str(body)[:250])
        else:
            num = df.select_dtypes("number")
            print(f"{ep} {season} {GAME[season]}: {len(df)} rows; nonzero numeric columns:",
                  [c for c in num.columns if num[c].abs().sum() > 0][:40])
    # contested vs bands, player by player
    rows = []
    for season in (2014, 2015, 2017, 2019, 2026, 2027):
        df = got[("boxscoreplayertrackv3", season)]
        if df is None or df.empty or "contestedFieldGoalsAttempted" not in df:
            continue
        bands = pd.DataFrame({b.split(" ")[0]: table(load(f"shooter_{season}_band_{b.split(' ')[0]}")).set_index("PLAYER_ID")["FGA"]
                              for b in BANDS}).fillna(0)
        d = df.set_index("personId")[["contestedFieldGoalsAttempted", "uncontestedFieldGoalsAttempted",
                                      "defendedAtRimFieldGoalsAttempted"]].join(bands, how="inner").fillna(0)
        d = d[(d.contestedFieldGoalsAttempted + d.uncontestedFieldGoalsAttempted) > 0]
        c = d.contestedFieldGoalsAttempted
        for label, v in [("0-2", d["0-2"]), ("0-4", d["0-2"] + d["2-4"]), ("0-6", d["0-2"] + d["2-4"] + d["4-6"])]:
            rows.append(dict(season=season, game=GAME[season], players=len(d), contested=int(c.sum()),
                             bands=label, band_total=int(v.sum()), players_equal=int((c == v).sum()),
                             corr=round(np.corrcoef(c, v)[0, 1], 3)))
        rows.append(dict(season=season, game=GAME[season], players=len(d), contested=int(c.sum()),
                         bands="contested+uncontested vs all bands", band_total=int(d[["0-2", "2-4", "4-6", "6+"]].sum().sum()),
                         players_equal=int(((c + d.uncontestedFieldGoalsAttempted) == d[["0-2", "2-4", "4-6", "6+"]].sum(axis=1)).sum()),
                         corr=np.nan))
    res = pd.DataFrame(rows)
    print(res.to_string())
    res.to_csv("A:/code/spmm/scratch/2026-11-25_closest_defender/served/s8_contested.csv", index=False)
    for key, df in got.items():
        if df is not None and not df.empty:
            df.to_csv(f"A:/code/spmm/scratch/2026-11-25_closest_defender/served/flat_{key[0]}_{key[1]}.csv", index=False)


if __name__ == "__main__":
    main()
