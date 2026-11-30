"""Step 4 of "Do the looks make shot stats settle faster?": the registered rule, the errors, games saved, the checks.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/stabilize/summarize.py

Reads out/preds.parquet and out/params.csv (read.py).  Errors are root mean squared error in points per 100 attempts
against the unit's raw rate over the games it is scored on, weighted by those attempts; "noise" is the part of it no
estimate can remove (the coin flips of the target: the sum over its shots of p(1 - p), p from the fullest price).

The rule, registered 2026-11-30 before any result: the looks make a stat settle faster if estimate 3 or 4 beats estimate
2 at 10 games and at 20 games in at least 7 of the 8 seasons, and the padded raw rate needs at least a fifth more
games to match it.  Read here as: one estimate (3, or 4) must clear every part, the fifth more games at 10 AND at 20.

Writes out/summary_*.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
SEASONS = [2014, 2015, 2016, 2017, 2019, 2024, 2025, 2026]
PROVIDER = {2014: "STATS", 2015: "STATS", 2016: "STATS", 2017: "STATS", 2019: "Second Spectrum",
            2024: "Hawk-Eye", 2025: "Hawk-Eye", 2026: "Hawk-Eye"}
NAMES = {("shooter", 2): "shooter's own twos", ("shooter", 3): "shooter's own threes",
         ("team_off", 2): "team's own twos", ("team_off", 3): "team's own threes",
         ("team_def", 2): "team's opponents' twos", ("team_def", 3): "team's opponents' threes",
         ("floor_def", 2): "opponents' twos, player on the floor", ("floor_def", 3): "opponents' threes, player on the floor",
         ("floor_off", 2): "teammates' twos, player on the floor", ("floor_off", 3): "teammates' threes, player on the floor"}
EST = ["e1", "e2", "e3", "e4", "e3_prior", "e3_placebo", "e4_prior", "e2_vol", "e3_vol", "e4_vol", "e4_dtplacebo", "e1_vol"]


def season_errors(p: pd.DataFrame, names) -> pd.DataFrame:
    """Mean squared error per season, stat, value, target and n, in (points per 100 attempts) squared."""
    rows = []
    for key, t in p.groupby(["season", "stat", "value", "mode", "n"]):
        scale = (100.0 * key[2]) ** 2
        B, y = t.B.to_numpy(), t.Y.to_numpy() / t.B.to_numpy()
        r = dict(zip(["season", "stat", "value", "mode", "n"], key))
        r["units"], r["attempts"] = len(t), B.sum()
        r["noise"] = scale * (t.V.to_numpy() / B).sum() / B.sum()
        for e in names:
            if e in t and t[e].notna().all():
                r[e] = scale * (B * (t[e].to_numpy() - y) ** 2).sum() / B.sum()
        rows.append(r)
    return pd.DataFrame(rows)


def clustered_diff(p: pd.DataFrame, a: str, b: str) -> tuple[float, float]:
    """The mean over seasons of MSE(a) - MSE(b), and its standard error over team-season clusters."""
    scale = (100.0 * p.value.iloc[0]) ** 2
    y = p.Y / p.B
    d = scale * p.B * ((p[a] - y) ** 2 - (p[b] - y) ** 2)
    tot = p.groupby("season").B.transform("sum")
    x = (d / tot / p.season.nunique())
    c = x.groupby([p.season, p.cluster]).sum()
    G = len(c)
    return float(c.sum()), float(np.sqrt(G / (G - 1) * ((c - c.mean()) ** 2).sum()))


def games_needed(curve: pd.Series, target: float) -> float:
    """The n at which the raw rate's error curve (indexed by n) comes down to `target`, by straight lines between
    grid points; inf if it never does inside the grid, the first n if it already does there."""
    ns, v = curve.index.to_numpy(float), curve.to_numpy()
    if v[0] <= target:
        return ns[0]
    for i in range(1, len(ns)):
        if v[i] <= target:
            return ns[i - 1] + (v[i - 1] - target) / (v[i - 1] - v[i]) * (ns[i] - ns[i - 1])
    return np.inf


def main():
    p = pd.read_parquet(OUT / "preds.parquet")
    err = season_errors(p, EST)
    err.to_csv(OUT / "summary_season_errors.csv", index=False)
    rest = err[err["mode"] == "rest"]
    fixed = err[err["mode"] == "fixed"]

    verdict, table, saved_rows, check_rows = [], [], [], []
    for (stat, value), r in rest.groupby(["stat", "value"]):
        name = NAMES[(stat, value)]
        fx = fixed[(fixed.stat == stat) & (fixed.value == value)]
        line = dict(stat=name)
        for n in (10, 20):
            rn = r[r.n == n].set_index("season")
            for e in ("e3", "e4"):
                line[f"{e} wins over e2 at {n}"] = int((rn[e] < rn.e2).sum())
            line[f"e2 wins over e1 at {n}"] = int((rn.e2 < rn.e1).sum())
            m = rn.mean(numeric_only=True)
            table.append(dict(stat=name, n=n, units_per_season=round(m.units), noise=np.sqrt(m.noise),
                              **{e: np.sqrt(m[e]) for e in ("e1", "e2", "e3", "e4")},
                              **{f"removable {e}": m[e] - m.noise for e in ("e1", "e2", "e3", "e4")}))
            sub = p[(p.stat == stat) & (p.value == value) & (p["mode"] == "rest") & (p.n == n)]
            for a, b in (("e3", "e2"), ("e4", "e2"), ("e2", "e1"), ("e3", "e3_prior"), ("e4", "e4_prior"),
                         ("e3_placebo", "e2"), ("e3_prior", "e2"), ("e3_vol", "e3"),
                         ("e4", "e4_dtplacebo"), ("e4_dtplacebo", "e3"), ("e4", "e3_placebo"),
                         ("e2_vol", "e1_vol"), ("e3_vol", "e2_vol"), ("e4_vol", "e2_vol"), ("e4_vol", "e3_vol")):
                diff, se = clustered_diff(sub, a, b)
                wins = int((rn[a] < rn[b]).sum())
                check_rows.append(dict(stat=name, n=n, a=a, b=b, mse_diff=diff, se=se, seasons_a_better=wins,
                                       removable_b=m[b] - m.noise))
        # games saved, on the fixed target, the eight seasons' mean error (and each provider's seasons)
        for group, seasons in (("all", SEASONS), ("STATS", [2014, 2015, 2016, 2017]), ("Second Spectrum", [2019]),
                               ("Hawk-Eye", [2024, 2025, 2026])):
            f = fx[fx.season.isin(seasons)].groupby("n")[["e1", "e2", "e3", "e4", "noise"]].mean()
            for n in (10, 20):
                for e in ("e2", "e3", "e4"):
                    need = games_needed(f.e1, f.loc[n, e])
                    saved_rows.append(dict(stat=name, seasons=group, n=n, estimate=e, raw_games_needed=need,
                                           ratio=need / n))
        sv = pd.DataFrame([s for s in saved_rows if s["stat"] == name and s["seasons"] == "all"])
        for e in ("e3", "e4"):
            ok_wins = line[f"{e} wins over e2 at 10"] >= 7 and line[f"{e} wins over e2 at 20"] >= 7
            ratios = sv[sv.estimate == e].set_index("n").ratio
            ok_games = bool((ratios >= 1.2).all())
            line[f"{e} games ratio at 10"], line[f"{e} games ratio at 20"] = ratios[10], ratios[20]
            line[f"{e} passes"] = ok_wins and ok_games
        line["passes"] = line["e3 passes"] or line["e4 passes"]
        # the same rule with the unit's attempts per game on every side (a check added after the first result)
        f = fx.groupby("n")[["e1_vol", "e2_vol", "e3_vol", "e4_vol"]].mean()
        for e in ("e3_vol", "e4_vol"):
            wins = [int((r[r.n == n].set_index("season")[e] < r[r.n == n].set_index("season").e2_vol).sum())
                    for n in (10, 20)]
            ratios = [games_needed(f.e1_vol, f.loc[n, e]) / n for n in (10, 20)]
            line[f"{e} wins over e2_vol at 10"], line[f"{e} wins over e2_vol at 20"] = wins
            line[f"{e} games ratio at 10"], line[f"{e} games ratio at 20"] = ratios
            line[f"{e} passes"] = min(wins) >= 7 and min(ratios) >= 1.2
        verdict.append(line)

    verdict, table = pd.DataFrame(verdict), pd.DataFrame(table)
    saved, checks = pd.DataFrame(saved_rows), pd.DataFrame(check_rows)
    verdict.to_csv(OUT / "summary_verdict.csv", index=False)
    table.to_csv(OUT / "summary_errors.csv", index=False)
    saved.to_csv(OUT / "summary_games_saved.csv", index=False)
    checks.to_csv(OUT / "summary_checks.csv", index=False)

    # provider split of the wins
    prov = []
    for (stat, value, n), r in rest[rest.n.isin([10, 20])].groupby(["stat", "value", "n"]):
        r = r.assign(provider=r.season.map(PROVIDER))
        for g, rr in r.groupby("provider"):
            prov.append(dict(stat=NAMES[(stat, value)], n=n, provider=g, seasons=len(rr),
                             e3_wins=int((rr.e3 < rr.e2).sum()), e4_wins=int((rr.e4 < rr.e2).sum())))
    pd.DataFrame(prov).to_csv(OUT / "summary_providers.csv", index=False)

    # weights on the looks, with and without attempts per game
    par = pd.read_csv(OUT / "params.csv")
    par = par[(par["mode"] == "rest") & par.estimate.isin(["e3", "e3_vol", "e4", "e4_vol"]) & par.n.isin([10, 20])]
    wrows = []
    for _, q in par.iterrows():
        th = np.array([float(v) for v in q.theta.split()])
        A = q.median_A
        eff = [th[2 * j] * A / (A + np.exp(th[2 * j + 1])) for j in range(3 if q.estimate.startswith("e4") else 2)]
        wrows.append(dict(stat=NAMES[(q.stat, q.value)], n=q.n, estimate=q.estimate, held_out=q.held_out,
                          location_weight=eff[0], range_weight=eff[1],
                          dribble_touch_weight=eff[2] if len(eff) > 2 else np.nan,
                          surprise_weight=A / (A + np.exp(th[2 * len(eff)])),
                          volume_weight=th[-1] if q.estimate.endswith("_vol") else np.nan))
    w = pd.DataFrame(wrows).groupby(["stat", "n", "estimate"]).mean(numeric_only=True).drop(columns="held_out")
    w.to_csv(OUT / "summary_weights.csv")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.float_format", lambda x: f"{x:.3f}")
    print("VERDICT\n", verdict.to_string(index=False))
    print("\nERRORS (root mean squared, points per 100 attempts; removable in squared points)\n", table.to_string(index=False))
    print("\nGAMES NEEDED BY THE RAW RATE\n", saved[saved.seasons == "all"].pivot_table(
        index="stat", columns=["n", "estimate"], values="raw_games_needed").to_string())
    print("\nGAMES NEEDED, BY PROVIDER (e3, e4)\n", saved[saved.estimate.isin(["e3", "e4"])].pivot_table(
        index=["stat", "seasons"], columns=["n", "estimate"], values="raw_games_needed").to_string())
    print("\nCHECKS (mse_diff: a less b, squared points per 100, mean over seasons; negative = a better)\n",
          checks.to_string(index=False))
    print("\nPROVIDERS\n", pd.DataFrame(prov).to_string(index=False))
    print("\nWEIGHTS (effective weight at the median attempts)\n", w.to_string())


if __name__ == "__main__":
    main()
