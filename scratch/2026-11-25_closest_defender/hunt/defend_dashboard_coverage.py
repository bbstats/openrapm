"""Coverage of the NBA's closest-defender dashboards by season: their summed attempts against the league's.

defend_overall (and the 2s, 3s and under-6-ft splits) count, per defender and season, the shots on which he was the
closest defender. If every attempt has one closest defender, the summed D_FGA equals the league's attempts; the ratio
by season shows where the measurement or its coverage changes (SportVU to 2016-17, Second Spectrum 2017-18 to 2022-23,
Hawk-Eye from 2023-24).

    .venv/Scripts/python scratch/2026-11-25_closest_defender/hunt/defend_dashboard_coverage.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TRACK = ROOT / "data/raw/dashboards/tracking"

rows = []
for season in range(2014, 2028):
    g = ROOT / f"data/raw/gamelog/{season}_RS.parquet"
    if not g.exists():
        continue
    league = pd.read_parquet(g, columns=["FGA", "FGM", "FG3A", "FG3M"]).sum()
    row = {"season": season, "league_FGA": int(league["FGA"]), "league_FG3A": int(league["FG3A"]),
           "league_FG_PCT": league["FGM"] / league["FGA"]}
    for name in ["defend_overall", "defend_2_pointers", "defend_3_pointers", "defend_less_than_6ft"]:
        f = TRACK / name / f"{season}_RS.parquet"
        if not f.exists():
            continue
        d = pd.read_parquet(f)
        fga = [c for c in d.columns if c in ("D_FGA", "FG2A", "FG3A", "FGA_LT_06")]
        fgm = [c for c in d.columns if c in ("D_FGM", "FG2M", "FG3M", "FGM_LT_06")]
        if not fga:
            continue
        a = pd.to_numeric(d[fga[0]], errors="coerce").sum()
        m = pd.to_numeric(d[fgm[0]], errors="coerce").sum() if fgm else float("nan")
        row[f"{name}_FGA"] = a
        row[f"{name}_FG_PCT"] = m / a if a else float("nan")
    h = ROOT / f"data/raw/dashboards/hustle/players/{season}_RS.parquet"
    if h.exists():
        hd = pd.read_parquet(h)
        if "CONTESTED_SHOTS" in hd and len(hd):
            for c in ["CONTESTED_SHOTS", "CONTESTED_SHOTS_2PT", "CONTESTED_SHOTS_3PT"]:
                row[f"hustle_{c}"] = pd.to_numeric(hd[c], errors="coerce").sum()
    rows.append(row)

out = pd.DataFrame(rows)
out["league_FG2A"] = out["league_FGA"] - out["league_FG3A"]
for name, denom in [("defend_overall", "league_FGA"), ("defend_2_pointers", "league_FG2A"),
                    ("defend_3_pointers", "league_FG3A")]:
    if f"{name}_FGA" in out:
        out[f"{name}_per_league"] = out[f"{name}_FGA"] / out[denom]
if "defend_less_than_6ft_FGA" in out:
    out["lt6ft_share_of_defended"] = out["defend_less_than_6ft_FGA"] / out["defend_overall_FGA"]
if "hustle_CONTESTED_SHOTS" in out:
    out["hustle_contests_per_fga"] = out["hustle_CONTESTED_SHOTS"] / out["league_FGA"]
    out["hustle_contests_per_fg2a"] = out["hustle_CONTESTED_SHOTS_2PT"] / out["league_FG2A"]
    out["hustle_contests_per_fg3a"] = out["hustle_CONTESTED_SHOTS_3PT"] / out["league_FG3A"]
out.to_csv(HERE / "defend_dashboard_coverage.csv", index=False)
pd.set_option("display.width", 250)
show = ["season", "league_FGA", "defend_overall_per_league", "defend_2_pointers_per_league",
        "defend_3_pointers_per_league", "lt6ft_share_of_defended", "defend_overall_FG_PCT", "league_FG_PCT",
        "hustle_contests_per_fga", "hustle_contests_per_fg2a", "hustle_contests_per_fg3a"]
print(out[[c for c in show if c in out]].round(4).to_string(index=False))
