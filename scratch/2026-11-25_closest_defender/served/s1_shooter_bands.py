"""Stage 1: leaguedashplayerptshot for one game date in each test season, every defender-distance band and the
no-band total.  Sum check: the four bands add to each player's box-score FGA that date.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/served/s1_shooter_bands.py [--ask]
Without --ask only saved answers are read (no requests).
"""
import sys

import pandas as pd

from ask import defaults, get, table
from truth import BANDS, DATES, box, season_str, us_date

sys.stdout.reconfigure(encoding="utf-8")
ASK = "--ask" in sys.argv


def shooter_params(season, date, **extra):
    p = defaults("leaguedashplayerptshot.LeagueDashPlayerPtShot", season=season_str(season),
                 season_type_all_star="Regular Season", per_mode_simple="Totals")
    p.update(DateFrom=us_date(date), DateTo=us_date(date))
    p.update(extra)
    return p


def short(band):
    return band.split(" ")[0]


def fetch(season, tag, **extra):
    name = f"shooter_{season}_{tag}"
    if ASK:
        return get(name, "leaguedashplayerptshot", shooter_params(season, DATES[season], **extra))
    from ask import load
    return load(name)


def main():
    out = []
    for season, date in DATES.items():
        tot = table(fetch(season, "all"))
        bands = {}
        for b in BANDS:
            bands[b] = table(fetch(season, f"band_{short(b)}", CloseDefDistRange=b))
        if tot is None or any(v is None for v in bands.values()):
            print(season, "missing answers")
            continue
        bx = box(season, date)
        bx = bx[bx["MIN"].fillna(0) > 0]
        m = bx[["PLAYER_ID", "FGA", "FGM", "FG3A", "FG3M"]].rename(columns=lambda c: c if c == "PLAYER_ID" else "box_" + c)
        t = tot[["PLAYER_ID", "FGA", "FGM", "FG3A", "FG3M"]].rename(columns=lambda c: c if c == "PLAYER_ID" else "all_" + c)
        m = m.merge(t, on="PLAYER_ID", how="outer")
        for b, df in bands.items():
            d = df[["PLAYER_ID", "FGA", "FGM", "FG3A"]].rename(columns=lambda c, s=short(b): c if c == "PLAYER_ID" else f"{s}_{c}")
            m = m.merge(d, on="PLAYER_ID", how="outer")
        m = m.fillna(0)
        bsum = sum(m[f"{short(b)}_FGA"] for b in BANDS)
        bsum_m = sum(m[f"{short(b)}_FGM"] for b in BANDS)
        whole = all(float(v).is_integer() for b in BANDS for v in m[f"{short(b)}_FGA"])
        r = dict(season=season, date=date, players_box_fga=int((m.box_FGA > 0).sum()),
                 players_returned=len(tot), box_FGA=int(m.box_FGA.sum()), all_FGA=int(m.all_FGA.sum()),
                 bands_FGA=int(bsum.sum()), bands_FGM=int(bsum_m.sum()), box_FGM=int(m.box_FGM.sum()),
                 players_bands_eq_box=int((bsum == m.box_FGA).sum()), players=len(m),
                 players_all_eq_box=int((m.all_FGA == m.box_FGA).sum()), whole_numbers=whole,
                 **{f"share_{short(b)}": round(m[f"{short(b)}_FGA"].sum() / max(bsum.sum(), 1), 3) for b in BANDS})
        out.append(r)
        bad = m[bsum != m.box_FGA]
        if len(bad):
            print(season, "players whose bands do not add to box FGA:")
            print(bad[["PLAYER_ID", "box_FGA", "all_FGA"] + [f"{short(b)}_FGA" for b in BANDS]].head(10).to_string())
        print("columns:", list(tot.columns))
    res = pd.DataFrame(out)
    print(res.to_string())
    res.to_csv("A:/code/spmm/scratch/2026-11-25_closest_defender/served/s1_shooter_bands.csv", index=False)


if __name__ == "__main__":
    main()
