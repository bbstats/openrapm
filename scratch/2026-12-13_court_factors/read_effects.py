"""Tables from court_factors.py's out/arena_effects.csv: spread by era, season-to-season carry, home team against
visitors, the make test, and the largest arena-seasons.

    python scratch/2026-12-13_court_factors/read_effects.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
E = pd.read_csv(HERE / "out" / "arena_effects.csv")
E = E[E.season <= 2026]
ERAS = [("1997-2006", 1997, 2006), ("2007-2016", 2007, 2016), ("2017-2023", 2017, 2023), ("2024-2026", 2024, 2026)]
ZONES = ["rim", "short_mid", "long_mid", "long_three", "three_rate", "rim_pct", "short_mid_pct", "long_mid_pct",
         "zone_three_pct", "long_three_pct", "two_pct"]
pd.set_option("display.width", 220)


def era_of(season):
    return next(name for name, a, b in ERAS if a <= season <= b)


E["era"] = E.season.map(era_of)
# spread as a percent of the zone's share: d share / share = d logit * (1 - share)
E["spread_pct"] = 100 * E.tau * (1 - E.rate)

main = E[(E.model == "main")]
placebo = E[(E.model == "placebo")]
per_season = lambda f: f.groupby(["zone", "era", "season"]).spread_pct.first().groupby(["zone", "era"]).mean().unstack()
print("true spread of arena effects, percent of the zone's share, mean over the era's seasons")
print(per_season(main).reindex(ZONES).round(1).to_string())
print("\nplacebo, arenas reassigned at random")
print(per_season(placebo).reindex(ZONES).round(1).to_string())

# season-to-season: same arena (home team id), raw estimates; correlation of truths = cov / var of truth
rows = []
for zone, g in main.groupby("zone"):
    w = g.pivot_table(index="arena", columns="season", values="effect")
    for (name, a, b) in ERAS:
        pairs = [(w[s], w[s + 1]) for s in range(a, b) if s in w and s + 1 in w]
        x = pd.concat([p[0] for p in pairs]); y = pd.concat([p[1] for p in pairs])
        ok = x.notna() & y.notna()
        tau2 = g[(g.season >= a) & (g.season <= b)].groupby("season").tau.first().pow(2).mean()
        rows.append(dict(zone=zone, era=name, carry=np.cov(x[ok], y[ok])[0, 1] / tau2 if tau2 > 0 else np.nan))
print("\nseason-to-season carry of an arena's true effect, same home team")
print(pd.DataFrame(rows).pivot(index="zone", columns="era", values="carry").reindex(ZONES).round(2).to_string())

# home team's shots against visitors' shots at the same arena
split = E[E.model == "split"]
rows = []
for (zone, season), g in split.groupby(["zone", "season"]):
    h = g[g.term == "arena_home"].set_index("arena")
    a = g[g.term == "arena_away"].set_index("arena")
    th2 = max(np.mean(h.effect ** 2) - np.mean(h.se ** 2), 1e-12)
    ta2 = max(np.mean(a.effect ** 2) - np.mean(a.se ** 2), 1e-12)
    cov = np.mean(h.effect * a.effect.reindex(h.index))
    rows.append(dict(zone=zone, era=era_of(season), corr_truth=cov / np.sqrt(th2 * ta2),
                     corr_raw=np.corrcoef(h.effect, a.effect.reindex(h.index))[0, 1]))
print("\nhome team's shots vs visitors' shots at the same arena: correlation of true effects (raw in brackets avoided)")
t = pd.DataFrame(rows).groupby(["zone", "era"])[["corr_truth", "corr_raw"]].median().unstack()
print(t.round(2).to_string())

# make test: arenas logging fewer rim shots should show higher short-mid and rim make rates if shots are moved
rows = []
for season, g in main.groupby("season"):
    p = g.pivot_table(index="arena", columns="zone", values="effect")
    rows.append(dict(season=season, era=era_of(season),
                     rim_vs_smid_pct=p["rim"].corr(p["short_mid_pct"]), rim_vs_rim_pct=p["rim"].corr(p["rim_pct"]),
                     rim_vs_two_pct=p["rim"].corr(p["two_pct"]), lthr_vs_lthr_pct=p["long_three"].corr(p["long_three_pct"]),
                     lthr_vs_zthr_pct=p["long_three"].corr(p["zone_three_pct"])))
print("\nmake test: correlation across arenas, per season, era median")
print(pd.DataFrame(rows).groupby("era").median(numeric_only=True).drop(columns="season").round(2).to_string())

# largest arena-seasons on the rim share, and the article's season
abbr = {1610612744: "GSW", 1610612760: "OKC", 1610612741: "CHI", 1610612765: "DET", 1610612739: "CLE", 1610612754: "IND",
        1610612749: "MIL"}
rim = main[main.zone == "rim"].copy()
rim["share_change_pct"] = 100 * rim.posterior * (1 - rim.rate)
print("\n2022 rim share, posterior, percent change in the share logged as rim")
print(rim[rim.season == 2022].sort_values("posterior")[["arena", "posterior", "share_change_pct"]]
      .assign(team=lambda d: d.arena.map(abbr)).head(6).round(3).to_string(index=False))
print("\n10 largest rim arena-seasons by size")
print(rim.reindex(rim.share_change_pct.abs().sort_values(ascending=False).index)
      [["season", "arena", "share_change_pct"]].head(10).round(1).to_string(index=False))
