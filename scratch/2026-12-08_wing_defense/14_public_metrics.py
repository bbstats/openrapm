"""Claim 1 on the public metrics: how do nine defensive ratings treat wing stoppers in 2025-26?

The owner's file of public metrics for 2025-26 (data/external/impact_metrics_2526.csv) carries, beside each metric,
BBall Index's defensive role of every player (Wing Stopper, Point of Attack, Chaser, Helper, Mobile Big, Anchor Big,
Low Activity) and its matchup difficulty.  Players with 1,000 or more defensive possessions; every metric put in
standard deviations of those players, weighted by defensive possessions, so the roles can be compared across metrics.

Description only; one season; no rating is scored, and no outside metric is a target of anything.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/14_public_metrics.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wd  # noqa: E402

from openrapm.commands.console import use_utf8  # noqa: E402

use_utf8()
pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 40)
METRICS = {"OpenRAPM defense": "rating_def", "OpenRAPM prior": "prior_def", "OpenRAPM games' part": "u_def",
           "D-EPM": "season_depm", "D-LEBRON": "DLEBRON", "DARKO D-DPM": "DDPM", "D-DRIP": "DDRIP", "DBPM": "DBPM",
           "D-RAPTOR est.": "estimated_draptor", "xRAPM defense": "xDRAPM", "luck-adj RAPM defense": "LA_DRAPM",
           "RAPM defense": "DRAPM"}
PERIMETER = ["Wing Stopper", "Point of Attack", "Chaser", "Helper"]

public = pd.read_csv(wd.ROOT / "data/external/impact_metrics_2526.csv", low_memory=False)
mine = pd.read_parquet(wd.OUT / "player_seasons.parquet").query("season == 2026")
reg = public.merge(mine, on="player_id", how="inner", suffixes=("_public", ""))
reg = reg[reg.poss_def >= 1000].reset_index(drop=True)
w = reg.poss_def.to_numpy(float)
print(f"regulars: {len(reg)}; BBall Index matchup difficulty against the top-creator share: correlation "
      f"{reg.Matchup_Difficulty.corr(reg.top_share):.3f}; against the self-creation of the attackers guarded: "
      f"{reg.Matchup_Difficulty.corr(reg.creation_guarded):.3f}")
standing = {}
for label, column in METRICS.items():
    value = pd.to_numeric(reg[column], errors="coerce")
    ok = value.notna().to_numpy()
    mean = np.average(value[ok], weights=w[ok])
    spread = np.sqrt(np.average((value[ok] - mean) ** 2, weights=w[ok]))
    standing[label] = (value - mean) / spread
    print(f"  {label:24s} players {int(ok.sum())}, mean {mean:+.2f}, standard deviation {spread:.2f}")
z = pd.DataFrame(standing).assign(role=reg.defensive_role.to_numpy(), w=w, name=reg.player_name.to_numpy(),
                                  difficulty=reg.Matchup_Difficulty.to_numpy(), share=reg.top_share.to_numpy())

print("\n== Mean standing by defensive role, in standard deviations of the regulars")
rows = {role: {"players": len(g), **{m: np.average(g[m].fillna(0), weights=g.w) for m in METRICS}}
        for role, g in z.groupby("role")}
print(pd.DataFrame(rows).T.round(2).to_string())
rows = {role: {"players": len(g), **{m: g[m].std(ddof=1) / np.sqrt(len(g)) for m in METRICS}}
        for role, g in z.groupby("role")}
print("their standard errors (the role's spread over the root of its count):")
print(pd.DataFrame(rows).T.round(2).to_string())

print("\n== Each role's count in each metric's top 30 defenders; by chance a role's share of the 391 times 30")
tops = pd.DataFrame({m: z.sort_values(m, ascending=False).head(30).role.value_counts() for m in METRICS}).fillna(0)
tops["by chance"] = z.role.value_counts() * 30 / len(z)
print(tops.round(1).T.to_string())

print("\n== Perimeter roles only: each metric's correlation with matchup difficulty, the top-creator share, steals "
      "and blocks")
inside = z.role.isin(PERIMETER).to_numpy()
out = []
for label, column in METRICS.items():
    value = pd.to_numeric(reg[column], errors="coerce")
    ok = inside & value.notna().to_numpy()
    out.append(dict(metric=label, matchup_difficulty=wd.weighted_corr(value[ok], reg.Matchup_Difficulty[ok], w[ok]),
                    top_creator_share=wd.weighted_corr(value[ok], reg.top_share[ok], w[ok]),
                    steals=wd.weighted_corr(value[ok], reg.steals_per100[ok], w[ok]),
                    blocks=wd.weighted_corr(value[ok], reg.blocks_per100[ok], w[ok]), players=int(ok.sum())))
print(pd.DataFrame(out).round(3).to_string(index=False))

print("\n== The 25 Wing Stoppers with the hardest matchups, standings in standard deviations")
shown = ["name", "difficulty", "share", "OpenRAPM defense", "D-EPM", "D-LEBRON", "DARKO D-DPM", "D-DRIP", "DBPM",
         "xRAPM defense"]
print(z[z.role == "Wing Stopper"].sort_values("difficulty", ascending=False).head(25)[shown].round(2)
      .to_string(index=False))
z.to_csv(wd.OUT / "public_metrics_2026_standings.csv", index=False)
