"""Usage RAPM, one season's table: usage with four average teammates next to raw share.

The model is in src/openrapm/usage.py.  A player's plays (usage.credit_counts): x assists + (1 - x) assisted makes +
unassisted field-goal attempts, misses included, + play-ending free-throw trips + turnovers, x the passer's share of an
assisted make, 0.33 by default (check 171: 0.326 from box rates against offense RAPM on the other half of the games).
No box-score prior: log loss plus a small ridge toward 0.  Until 2026-12-18 this table counted a field-goal attempt or
0.44 of a free throw and no turnovers (usage.lineup_counts).

Output columns
    raw_share     his plays over his team's plays while he is on the floor
    usage_avg     usage with four average teammates, the team level set by the ridge (roster average)
    usage_plays   the same with each team's plays-weighted average player set to league average

    python scripts/checks/168_usage_rapm.py [season] [x]
"""
import sys

from openrapm import usage
from openrapm.data import usage_files

sys.stdout.reconfigure(encoding="utf-8")
SEASON = int(sys.argv[1]) if len(sys.argv) > 1 else 2027
X = float(sys.argv[2]) if len(sys.argv) > 2 else 0.33
MIN_PLAYS = 600

lineup, used = usage.credit_counts(usage_files.season_stints(SEASON), X)
table = usage.fit(lineup, used).merge(usage_files.player_teams(SEASON), on="player_id", how="left")
table["usage_avg"] = usage.usage_with_average(table["score"], table["plays_on_floor"])
table["usage_plays"] = usage.usage_with_average(usage.plays_average(table).fillna(table["score"]),
                                                table["plays_on_floor"])
table["player"] = table["firstName"].str[0] + ". " + table["familyName"]

print(f"{SEASON}, x = {X:g}: {len(used):,} lineup rows, {used.sum():,.0f} plays, {len(table)} players")
regular = table[table["plays_on_floor"] >= MIN_PLAYS].copy()
regular["change"] = regular["usage_avg"] - regular["raw_share"]
show = ["player", "plays_on_floor", "raw_share", "usage_avg", "usage_plays", "change"]
pct = "{:.1%}".format
fmt = {"raw_share": pct, "usage_avg": pct, "usage_plays": pct, "change": "{:+.1%}".format,
       "plays_on_floor": "{:,.0f}".format}
print(f"\nTop 25 by usage with four average teammates, {len(regular)} players with {MIN_PLAYS}+ plays on the floor")
print(regular.sort_values("usage_avg", ascending=False)[show].head(25).to_string(index=False, formatters=fmt))
print("\nBiggest rise over raw share")
print(regular.sort_values("change", ascending=False)[show].head(12).to_string(index=False, formatters=fmt))
print("\nBiggest drop from raw share")
print(regular.sort_values("change")[show].head(12).to_string(index=False, formatters=fmt))
table.sort_values("usage_avg", ascending=False).to_csv(f"outputs/usage_rapm_{SEASON}.csv", index=False)
