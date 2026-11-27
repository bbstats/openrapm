"""League totals of the NBA matchup data's own split of blocks and shots into matchup and help, by season.

MATCHUP_BLK / HELP_BLK: blocks the defender made on his matchup / on another attacker (the glossary: "Helped Blocks:
blocks a defensive player recorded on a different defensive player than the one they were matched up with").
Compared with the league's blocks and field-goal attempts from the pipeline's per-shot table where it is cached.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/hunt/matchup_help_shares.py
"""
import glob
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

rows = []
for f in sorted(glob.glob(str(ROOT / "data/raw/dashboards/matchups/season/*_RS.parquet"))):
    season = int(Path(f).stem.split("_")[0])
    d = pd.read_parquet(f)
    if d.empty or "HELP_BLK" not in d:
        continue
    t = d[["MATCHUP_BLK", "HELP_BLK", "MATCHUP_FGA", "HELP_FGA", "MATCHUP_FGM", "HELP_FGM", "MATCHUP_FG3A",
           "PARTIAL_POSS", "SFL", "MATCHUP_FTA"]].apply(pd.to_numeric, errors="coerce").sum()
    if t["MATCHUP_FGA"] == 0:
        continue
    g = pd.read_parquet(ROOT / f"data/raw/gamelog/{season}_RS.parquet", columns=["FGA", "FG3A", "BLK", "FTA"])
    league = g.sum()
    rows.append({"season": season, "pairs": len(d), **t.to_dict(),
                 "league_FGA": league["FGA"], "league_BLK": league["BLK"],
                 "matchup_fga_per_league_fga": t["MATCHUP_FGA"] / league["FGA"],
                 "matchup_fg3a_per_league_fg3a": t["MATCHUP_FG3A"] / league["FG3A"],
                 "matchup_blk_per_league_blk": t["MATCHUP_BLK"] / league["BLK"],
                 "help_share_of_blocks": t["HELP_BLK"] / (t["HELP_BLK"] + t["MATCHUP_BLK"]),
                 "help_fga_per_matchup_fga": t["HELP_FGA"] / t["MATCHUP_FGA"],
                 "matchup_fg_pct": t["MATCHUP_FGM"] / t["MATCHUP_FGA"],
                 "help_fg_pct": t["HELP_FGM"] / t["HELP_FGA"] if t["HELP_FGA"] else float("nan")})

out = pd.DataFrame(rows)
out.to_csv(HERE / "matchup_help_shares.csv", index=False)
pd.set_option("display.width", 250)
print(out[["season", "pairs", "MATCHUP_FGA", "league_FGA", "matchup_fga_per_league_fga",
           "matchup_fg3a_per_league_fg3a", "MATCHUP_BLK", "league_BLK", "matchup_blk_per_league_blk", "HELP_BLK",
           "HELP_FGA", "PARTIAL_POSS"]].round(4).to_string(index=False))
