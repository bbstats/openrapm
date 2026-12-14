"""Arena effects on where shots are logged, in the five zones Box Adj reads (the owner, 2026-12-13, on Ferrigan's
"NBA Court Factors", nbacouchside.net, 2022-08-01).

Read-only.  The home scorekeeper logs each shot's distance, so an arena can move shots between zones.  Per season,
regular season, team-game counts from the stint files, one quasi-binomial fit per zone:

    logit P(zone | attempt) = attack team + defending team + home + arena (both teams in that arena)

Shares: rim, short mid and long mid out of two-point attempts; long threes out of threes; threes out of all attempts
(the referee's call, a control).  Makes: each zone's makes out of its attempts, and all twos.  Arena effects sum to
zero within a season and are shrunk by empirical Bayes, the same way as the assist check of 2026-10-15.

Who it is: a second fit splits the arena term into the home team's shots and the visitors' shots.  The scorer moves
both; a home team's own style moves only its own.  A placebo fit reassigns arenas at random within a season.

    python scratch/2026-12-13_court_factors/court_factors.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[2]
STINTS, GAMELOG = ROOT / "data" / "stints", ROOT / "data" / "raw" / "gamelog"
OUT = Path(__file__).resolve().parent / "out"
SEASONS = range(1997, 2028)
COUNTS = ["fga", "fgm", "fg3a", "fg3m", "fga_rim", "fgm_rim", "fga_smid", "fgm_smid", "fga_lmid", "fgm_lmid",
          "fga_lthr", "fgm_lthr"]
# (name, successes, trials) on each team-game row
SHARES = [("rim", "fga_rim", "fg2a"), ("short_mid", "fga_smid", "fg2a"), ("long_mid", "fga_lmid", "fg2a"),
          ("long_three", "fga_lthr", "fg3a"), ("three_rate", "fg3a", "fga")]
MAKES = [("rim_pct", "fgm_rim", "fga_rim"), ("short_mid_pct", "fgm_smid", "fga_smid"),
         ("long_mid_pct", "fgm_lmid", "fga_lmid"), ("zone_three_pct", "fgm_zthr", "fga_zthr"),
         ("long_three_pct", "fgm_lthr", "fga_lthr"), ("two_pct", "fg2m", "fg2a")]


def team_games(season: int) -> pd.DataFrame:
    """One row per team-game: the shooting team, its opponent, the arena, home or not, and its zone counts."""
    stints = pd.read_parquet(STINTS / f"{season}_RS.parquet",
                             columns=["game_id", "neutral"] + [f"{c}_{s}" for c in COUNTS for s in "ha"])
    games = stints.groupby("game_id").agg({**{f"{c}_{s}": "sum" for c in COUNTS for s in "ha"}, "neutral": "max"})
    games = games[games.neutral == 0]
    log = pd.read_parquet(GAMELOG / f"{season}_RS.parquet", columns=["GAME_ID", "TEAM_ID", "MATCHUP"])
    log["home"] = log.MATCHUP.str.contains(" vs. ")
    teams = log.drop_duplicates(["GAME_ID", "TEAM_ID"])
    home = teams[teams.home].set_index("GAME_ID").TEAM_ID
    away = teams[~teams.home].set_index("GAME_ID").TEAM_ID
    games = games.join(home.rename("home_team"), how="inner").join(away.rename("away_team"), how="inner")
    rows = []
    for side, team, opp, is_home in (("h", "home_team", "away_team", 1), ("a", "away_team", "home_team", 0)):
        part = pd.DataFrame({c: games[f"{c}_{side}"].to_numpy() for c in COUNTS})
        part["team"], part["opp"] = games[team].to_numpy(), games[opp].to_numpy()
        part["arena"], part["home"], part["game_id"] = games["home_team"].to_numpy(), is_home, games.index.to_numpy()
        rows.append(part)
    out = pd.concat(rows, ignore_index=True)
    out["fg2a"], out["fg2m"] = out.fga - out.fg3a, out.fgm - out.fg3m
    out["fga_zthr"], out["fgm_zthr"] = out.fg3a - out.fga_lthr, out.fg3m - out.fgm_lthr
    out["season"] = season
    return out


def design(games: pd.DataFrame, split: bool) -> tuple[np.ndarray, list[str], list[str]]:
    teams = sorted(set(games.team) | set(games.opp))
    n = len(games)
    cols, names = [np.ones(n), games.home.to_numpy(float)], ["const", "home"]
    for prefix, column in (("off", "team"), ("def", "opp")):
        for t in teams[1:]:
            cols.append((games[column] == t).to_numpy(float))
            names.append(f"{prefix}_{t}")
    last = teams[-1]
    groups = [("arena", np.ones(n, bool))] if not split else [("arena_home", games.home.to_numpy() == 1),
                                                              ("arena_away", games.home.to_numpy() == 0)]
    for label, mask in groups:
        for t in teams[:-1]:
            cols.append(((games.arena == t).to_numpy() & mask).astype(float)
                        - ((games.arena == last).to_numpy() & mask).astype(float))
            names.append(f"{label}_{t}")
    return np.column_stack(cols), names, teams


def fit(games: pd.DataFrame, succ: str, trials: str, split: bool = False) -> pd.DataFrame:
    keep = games[trials] > 0
    g = games[keep]
    X, names, teams = design(g, split)
    y = np.column_stack([g[succ].to_numpy(float), (g[trials] - g[succ]).to_numpy(float)])
    if y[:, 0].sum() < 50:
        return pd.DataFrame()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sm.GLM(y, X, family=sm.families.Binomial()).fit()
    scale = max(res.pearson_chi2 / res.df_resid, 1.0)        # quasi-binomial: fit(scale="X2") is wrong on two columns
    params = pd.Series(res.params, index=names)
    cov = pd.DataFrame(res.cov_params() * scale, index=names, columns=names)
    rows = []
    for label in (["arena"] if not split else ["arena_home", "arena_away"]):
        keys = [f"{label}_{t}" for t in teams[:-1]]
        est = params[keys].to_numpy()
        var = np.diag(cov.loc[keys, keys].to_numpy())
        ones = np.ones(len(keys))
        for t, e, v in zip(teams, np.r_[est, -est.sum()], np.r_[var, ones @ cov.loc[keys, keys].to_numpy() @ ones]):
            rows.append(dict(arena=t, term=label, effect=e, se=np.sqrt(v)))
    out = pd.DataFrame(rows)
    out["home_term"] = params["home"]
    out["rate"] = g[succ].sum() / g[trials].sum()
    out["overdispersion"] = scale
    return out


def shrink(group: pd.DataFrame) -> pd.DataFrame:
    est, se = group.effect.to_numpy(), group.se.to_numpy()
    tau2 = max(float(np.mean(est ** 2) - np.mean(se ** 2)), 0.0)
    w = tau2 / (tau2 + se ** 2) if tau2 > 0 else np.zeros_like(est)
    return group.assign(tau=np.sqrt(tau2), posterior=w * est, posterior_sd=np.sqrt(w * se ** 2))


def main() -> int:
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(20261213)
    results = []
    for season in SEASONS:
        games = team_games(season)
        placebo = games.copy()
        arenas = placebo.arena.unique()
        mapping = dict(zip(placebo.game_id.unique(), rng.choice(arenas, placebo.game_id.nunique())))
        placebo["arena"] = placebo.game_id.map(mapping)
        for kind, specs in (("share", SHARES), ("make", MAKES)):
            for name, succ, trials in specs:
                for model, frame, split in (("main", games, False), ("split", games, True),
                                            ("placebo", placebo, False)):
                    if model == "split" and kind == "make" and name not in ("rim_pct", "short_mid_pct"):
                        continue
                    r = fit(frame, succ, trials, split)
                    if len(r):
                        results.append(r.assign(season=season, kind=kind, zone=name, model=model))
        print(f"  {season}: {games.game_id.nunique()} games", flush=True)
    effects = pd.concat(results, ignore_index=True)
    effects = pd.concat([shrink(g) for _, g in effects.groupby(["season", "zone", "model", "term"])],
                        ignore_index=True)
    effects.to_csv(OUT / "arena_effects.csv", index=False)
    print(f"wrote {OUT / 'arena_effects.csv'}: {len(effects)} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
