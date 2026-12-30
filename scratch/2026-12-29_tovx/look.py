"""TOvX's names, its season in progress and its leans, on the trees that start from the straight line."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from study import GROUPS, NEAR, OFFENSE, TARGET, _season_centred
from tune import ARMS

FIT = ARMS["line then 50 trees"]


def values(panel, through):
    rows = panel[(panel.side == "O") & (panel.possessions > 0)].reset_index(drop=True)
    w, years = rows.possessions.to_numpy(float), rows.season.to_numpy(int)
    group = rows.player_id.to_numpy(np.int64) % GROUPS
    y = _season_centred(rows[[TARGET]].astype(float), years, w)[TARGET].to_numpy()
    x = _season_centred(rows[OFFENSE].astype(float), years, w).to_numpy()
    e = np.full(len(y), np.nan)
    for season in np.unique(years):
        far = (np.abs(years - season) > NEAR) & (years <= through)
        for g in range(GROUPS):
            read, train = (years == season) & (group == g), far & (group != g)
            e[read] = FIT(x[train], y[train], w[train])(x[read])
    return rows.assign(tov=y, expected=e, tovx=y - e, season=years)


def main():
    out = values(pd.read_parquet("outputs/season_panel.parquet"), 2026)
    out.to_parquet("outputs/tovx/values.parquet")
    names = pd.read_parquet("outputs/season_ratings_product.parquet")[["player_id", "season", "player_name"]].astype({"season": int})
    out = out.merge(names, on=["player_id", "season"], how="left")
    mean = out.groupby("season").apply(lambda d: np.average(d.tovx, weights=d.possessions), include_groups=False)
    print("season means of TOvX:", mean.abs().max().round(3), "largest;", mean.loc[2027].round(3), "in 2027")
    regular = out[out.possessions >= 1000]
    sd = regular.groupby("season").tovx.std()
    print("spread of regulars by season:", sd.round(2).to_dict())
    for lo, hi in ((0, 100), (100, 300), (300, 1000), (1000, 2500), (2500, 1e9)):
        part = out[(out.possessions >= lo) & (out.possessions < hi)]
        print(f"  {lo:>5}-{hi:<12.0f} n {len(part):5d}  mean {part.tovx.mean():+.2f}  sd {part.tovx.std():.2f}  max |x| {part.tovx.abs().max():.2f}")
    print("leans, regulars, correlation of TOvX with:")
    for c in ["height_in", "assists_per100", "twos_missed_per100", "threes_missed_per100", "off_rebounds_per100", "possessions",
              "offensive_fouls_per100", "stolen_turnovers_per100", "tov"]:
        print(f"  {c:28s} {regular.tovx.corr(regular[c]):+.2f}")
    show = ["player_name", "possessions", "turnovers_per100_uncentred", "expected", "tov", "tovx"]
    for season, least in ((2026, 3000), (2027, 1000)):
        part = out[(out.season == season) & (out.possessions >= least)].sort_values("tovx")
        print(f"\n{season}, {least}+ possessions, {len(part)} players: fewest over expected\n", part[show].head(10).round(2).to_string(index=False))
        print("most over expected\n", part[show].tail(10)[::-1].round(2).to_string(index=False))
    print("\nstars, 2026\n", out[(out.season == 2026)].nlargest(12, "assists_per100")[show].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
