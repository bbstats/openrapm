"""Read 5, the mechanism: does guarding the opposing top creator cost a defender steals, blocks or deflections?

One row per player and game, 2018-2026, regular season and playoffs, from the per-game matchup files, the box score,
the hustle box score and the stints.

Words
    top creator       of the attackers a team used in a game, the one with the most self-created shots per game over
                      the season (the package's rule, data/matchups.top_creators)
    share             the share of a defender's matchup possessions in the game spent on the opposing top creator
    floor share       the share of his defensive possessions in the game with that top creator on the floor
    usual top         a team's top creator in the most games of the season; "sat out": a game he did not play, for
                      teams whose usual top played at least half their games
    stopper           a defender in the top fifth of the season's share among players with 1,000 or more defensive
                      possessions

Three readings
  A. the same defender, the same game's teammates: each rate per 100 defensive possessions on the share, with a level
     for every player-season and for every team-game (so the opponent, the night and who was available are held), the
     floor share beside it; standard errors by player-season
  B. the usual top sat out: stoppers against their teammates, the same levels
  C. inside the matchups: the same defender's matchup turnovers, blocks, shooting fouls, shots and points per 100
     matchup possessions on top creators against on everyone else, a level for every defender-season

    .venv/Scripts/python scratch/2026-12-08_wing_defense/11_mechanism.py [--first=2018 --last=2026]

Writes outputs/wing_defense/player_games/<season>.parquet and pair_games/<season>.parquet (a season on disk is
skipped; a season whose matchup files are not all on disk is skipped and named), then prints the three readings.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wd  # noqa: E402

from openrapm.commands.console import use_utf8  # noqa: E402
from openrapm.data.box_scores import season_box  # noqa: E402
from openrapm.data.ingest import game_table, load_gamelog, played_phases  # noqa: E402
from openrapm.data.matchups import top_creators  # noqa: E402

SLOTS_H, SLOTS_A = [f"h{k}" for k in range(1, 6)], [f"a{k}" for k in range(1, 6)]
GAMES, PAIRS, TOPS = wd.OUT / "player_games", wd.OUT / "pair_games", wd.OUT / "top_pairs"
ATTACKERS = wd.OUT / "pair_seasons"
RATES = ("steals", "blocks", "fouls", "deflections", "contested_shots", "charges")


def minutes_of(text) -> float:
    try:
        whole, seconds = str(text).split(":")
        return float(whole) + float(seconds) / 60.0
    except ValueError:
        return 0.0


def hustle(season: int) -> pd.DataFrame:
    frames = []
    for path in sorted((wd.ROOT / f"data/raw/dashboards/hustle/games/{season}").glob("*.parquet")):
        d = pd.read_parquet(path, columns=["gameId", "personId", "deflections", "contestedShots", "chargesDrawn"])
        frames.append(d)
    out = pd.concat(frames, ignore_index=True)
    return pd.DataFrame({"game_id": out.gameId.astype(str), "player_id": out.personId.to_numpy(np.int64),
                         "deflections": out.deflections.to_numpy(float),
                         "contested_shots": out.contestedShots.to_numpy(float),
                         "charges": out.chargesDrawn.to_numpy(float)})


def build(season: int, cfg: dict) -> tuple:
    phases = played_phases(season, cfg)
    games = pd.concat([game_table(load_gamelog(season, phase, cfg)) for phase in phases], ignore_index=True)
    games["game_id"] = games.game_id.astype(str)
    stints = pd.concat([pd.read_parquet(wd.ROOT / f"data/stints/{season}_{phase}.parquet",
                                        columns=["game_id", "poss_h", "poss_a", *SLOTS_H, *SLOTS_A])
                        for phase in phases], ignore_index=True)
    stints["game_id"] = stints.game_id.astype(str)
    stints = stints.merge(games[["game_id", "home_team_id", "away_team_id"]], on="game_id")
    pairs = wd.game_matchups(season)
    pairs["game_id"] = pairs.game_id.astype(str)

    # the top creator of each team in each game, by the package's rule
    seasons = pd.read_parquet(wd.OUT / "player_seasons.parquet")
    seasons = seasons[seasons.season == season].set_index("player_id")
    offence = pd.concat([stints.melt(id_vars=["poss_h"], value_vars=SLOTS_H, value_name="player_id")
                         .rename(columns={"poss_h": "poss"})[["player_id", "poss"]],
                         stints.melt(id_vars=["poss_a"], value_vars=SLOTS_A, value_name="player_id")
                         .rename(columns={"poss_a": "poss"})[["player_id", "poss"]]]).groupby("player_id").poss.sum()
    played = pairs.groupby("attacker_id").game_id.nunique()
    volume = (seasons.self_creation * offence.reindex(seasons.index) / played.reindex(seasons.index) / 100.0).dropna()
    tops = top_creators(pairs.rename(columns={"poss": "matchup_possessions"}), volume)
    top_of = tops.set_index(["game_id", "attacker_team_id"]).top_id

    # defensive possessions and the floor shared with the opposing top creator, from the stints
    parts = []
    for defend, attack, poss, own, other in ((SLOTS_H, SLOTS_A, "poss_a", "home_team_id", "away_team_id"),
                                             (SLOTS_A, SLOTS_H, "poss_h", "away_team_id", "home_team_id")):
        key = pd.MultiIndex.from_arrays([stints.game_id, stints[other]])
        top = top_of.reindex(key).to_numpy()
        on = (stints[attack].to_numpy() == top[:, None]).any(axis=1)
        for slot in defend:
            parts.append(pd.DataFrame({"game_id": stints.game_id.to_numpy(), "player_id": stints[slot].to_numpy(),
                                       "team_id": stints[own].to_numpy(), "opponent_id": stints[other].to_numpy(),
                                       "def_poss": stints[poss].to_numpy(float),
                                       "shared": stints[poss].to_numpy(float) * on}))
    floor = pd.concat(parts, ignore_index=True).groupby(["game_id", "player_id", "team_id", "opponent_id"],
                                                        as_index=False)[["def_poss", "shared"]].sum()

    # the matchups: each pair marked on the top creator or not
    pairs = pairs.merge(tops, on=["game_id", "attacker_team_id"], how="left")
    pairs["on_top"] = (pairs.attacker_id == pairs.top_id).astype(float)
    pairs["attacker_creation"] = pairs.attacker_id.map(seasons.self_creation)
    events = ["poss", "turnovers", "blocks", "shooting_fouls", "fga", "points"]
    by_pair = pairs.groupby(["game_id", "defender_id", "on_top"], as_index=False)[events].sum()
    weighted = pairs.assign(creation_x=pairs.attacker_creation.fillna(pairs.attacker_creation.mean()) * pairs.poss)
    mine = weighted.groupby(["game_id", "defender_id"]).agg(matchup_poss=("poss", "sum"),
                                                              creation_x=("creation_x", "sum"))
    mine["on_top_poss"] = pairs[pairs.on_top == 1].groupby(["game_id", "defender_id"]).poss.sum() \
        .reindex(mine.index).fillna(0.0)
    mine = mine.reset_index().rename(columns={"defender_id": "player_id"})

    box = season_box([season], phases, cfg)[["game_id", "player_id", "phase", "minutes", "stl", "blk", "pf"]]
    box = box.assign(game_id=box.game_id.astype(str))
    table = floor.merge(box, on=["game_id", "player_id"], how="inner").merge(mine, on=["game_id", "player_id"],
                                                                             how="left")
    table = table.merge(hustle(season), on=["game_id", "player_id"], how="left")
    table["season"] = season
    table["share"] = table.on_top_poss / table.matchup_poss
    table["creation_guarded"] = table.creation_x / table.matchup_poss
    table["floor_share"] = table.shared / table.def_poss
    table = table.rename(columns={"stl": "steals", "blk": "blocks", "pf": "fouls"})

    # the usual top creator of each team, and the games he sat out
    counts = tops.groupby(["attacker_team_id", "top_id"]).size().rename("n").reset_index()
    usual = counts.sort_values("n", ascending=False).drop_duplicates("attacker_team_id").set_index("attacker_team_id")
    team_games = tops.groupby("attacker_team_id").game_id.nunique()
    appeared = pairs[["game_id", "attacker_team_id", "attacker_id"]].drop_duplicates()
    appeared = appeared.merge(usual.top_id.rename("usual").reset_index(), on="attacker_team_id")
    there = appeared[appeared.attacker_id == appeared.usual].groupby("attacker_team_id").game_id.nunique()
    steady = (there / team_games).reindex(team_games.index).fillna(0.0) >= 0.5
    played_usual = set(zip(appeared[appeared.attacker_id == appeared.usual].game_id,
                           appeared[appeared.attacker_id == appeared.usual].attacker_team_id))
    table["usual_top_steady"] = table.opponent_id.map(steady).fillna(False).to_numpy()
    table["usual_top_out"] = [(g, t) not in played_usual for g, t in zip(table.game_id, table.opponent_id)]
    by_pair["season"] = season
    on_top = pairs[pairs.on_top == 1][["game_id", "attacker_id", "defender_id", "poss", "points", "team_points", "fga",
                                       "fgm", "fg3a", "fta", "turnovers", "assists", "blocks", "shooting_fouls"]]
    by_attacker = pairs.groupby(["defender_id", "attacker_id"], as_index=False)[events].sum()
    by_attacker["attacker_creation"] = by_attacker.attacker_id.map(seasons.self_creation)
    return table, by_pair, on_top.assign(season=season), by_attacker.assign(season=season)


def absorb(columns: np.ndarray, groups: list, w: np.ndarray, rounds: int = 500, tol: float = 1e-9) -> np.ndarray:
    """Each column with a weighted level for every group of every grouping fitted out, by alternating projections."""
    x = columns.astype(float).copy()
    sums = [np.bincount(g, weights=w) for g in groups]
    for _ in range(rounds):
        largest = 0.0
        for g, total in zip(groups, sums):
            for j in range(x.shape[1]):
                level = np.bincount(g, weights=x[:, j] * w) / total
                x[:, j] -= level[g]
                largest = max(largest, float(np.abs(level).max()))
        if largest < tol:
            break
    return x


def fit(table: pd.DataFrame, target: str, terms: list, levels: list, weight: str, cluster: str) -> pd.DataFrame:
    """Weighted least squares of `target` on `terms` with a level for every group of each of `levels`; standard
    errors by `cluster`.  Levels that cut across the clusters (a team-game level under player-season clusters) use up
    rows the clustered formula does not count, so the variance is scaled by rows over rows less those levels (the
    audit of 2026-12-08: on pure noise the unscaled standard error was 1.12 times too small with team-game levels;
    the scaling takes back about half of that)."""
    rows = table.dropna(subset=[target, *terms, weight])
    rows = rows[rows[weight] > 0]
    w = rows[weight].to_numpy(float)
    groups = [pd.factorize(rows[level])[0] for level in levels]
    z = absorb(rows[[target, *terms]].to_numpy(float), groups, w)
    y, x = z[:, 0], z[:, 1:]
    xw = x * w[:, None]
    bread = np.linalg.inv(xw.T @ x)
    beta = bread @ (xw.T @ y)
    scores = xw * (y - x @ beta)[:, None]
    by = pd.DataFrame(scores).groupby(pd.factorize(rows[cluster])[0]).sum().to_numpy()
    crossing = sum(int(g.max()) + 1 for level, g in zip(levels, groups) if level != cluster)
    se = np.sqrt(np.diag(bread @ (by.T @ by) @ bread) * len(rows) / max(len(rows) - crossing, 1))
    return pd.DataFrame({"target": target, "term": terms, "coefficient": beta, "standard_error": se,
                         "in_standard_errors": beta / se, "rows": len(rows),
                         "mean_of_target": float(np.average(rows[target], weights=w))})


def readings(games: pd.DataFrame, pairs: pd.DataFrame, tops: pd.DataFrame, attackers: pd.DataFrame,
             dates: pd.Series) -> None:
    pd.set_option("display.width", 250)
    games = games[(games.def_poss >= 10) & (games.matchup_poss > 0)].copy()
    games["player_season"] = games.player_id.astype(str) + "|" + games.season.astype(str)
    games["team_game"] = games.game_id + "|" + games.team_id.astype(str)
    games["opponent_season"] = games.opponent_id.astype(str) + "|" + games.season.astype(str)
    for rate in RATES:
        games[f"{rate}_per100"] = 100.0 * games[rate] / games.def_poss

    # who is a stopper, and who guards the small or the middle: from the season's totals
    season = games.groupby(["season", "player_id"]).agg(def_poss=("def_poss", "sum"), top=("on_top_poss", "sum"),
                                                        matchup=("matchup_poss", "sum"),
                                                        creation=("creation_x", "sum")).reset_index()
    season["season_share"] = season.top / season.matchup
    season["season_creation"] = season.creation / season.matchup
    regular = season[season.def_poss >= 1000].copy()
    regular["fifth"] = regular.groupby("season").season_share.transform(
        lambda c: pd.qcut(c.rank(method="first"), 5, labels=False)) + 1
    regular["creation_fifth"] = regular.groupby("season").season_creation.transform(
        lambda c: pd.qcut(c.rank(method="first"), 5, labels=False)) + 1
    games = games.merge(regular[["season", "player_id", "fifth", "season_share", "creation_fifth",
                                 "season_creation"]], on=["season", "player_id"], how="left")
    games["stopper"] = (games.fifth == 5).astype(float)
    games["creation_stopper"] = (games.creation_fifth == 5).astype(float)
    groups = pd.read_parquet(wd.OUT / "regulars.parquet")[["season", "player_id", "group"]]
    games = games.merge(groups, on=["season", "player_id"], how="left")
    print(f"player-games: {len(games):,} over seasons {sorted(games.season.unique())}; share mean "
          f"{np.average(games.share, weights=games.def_poss):.3f}, its spread inside a player-season "
          f"{games.groupby('player_season').share.transform(lambda c: c - c.mean()).std():.3f}")

    print("\n== A. The same defender against the same game's teammates: each rate per 100 defensive possessions on his "
          "share of matchup possessions on the opposing top creator (coefficient: a share of 1 against 0)")
    out = []
    games["share_x_stopper"] = games.share * games.stopper
    for label, part in (("everyone", games), ("guards the small or the middle", games[games.group.isin(
            ["guards the small", "guards the middle"])])):
        for rate in RATES:
            for terms in (["share"], ["share", "floor_share"]):
                got = fit(part, f"{rate}_per100", terms, ["player_season", "team_game"], "def_poss", "player_season")
                out.append(got[got.term == "share"].assign(who=label, beside=" + ".join(terms[1:]) or "nothing"))
    for rate in RATES:
        # the stoppers' own slope: the share's coefficient for them is the sum of the two terms
        got = fit(games[games.fifth.notna()], f"{rate}_per100", ["share", "share_x_stopper", "floor_share"],
                  ["player_season", "team_game"], "def_poss", "player_season")
        out.append(got[got.term == "share_x_stopper"].assign(who="stoppers minus the other regulars",
                                                             beside="share + floor_share"))
    a = pd.concat(out, ignore_index=True)
    a["at_a_share_of_0.30"] = 0.30 * a.coefficient
    print(a[["who", "target", "beside", "coefficient", "standard_error", "in_standard_errors", "at_a_share_of_0.30",
             "mean_of_target", "rows"]].round(3).to_string(index=False))

    print("\n== A2. The same, with a level for every player-season and every opposing team-season instead of every "
          "team-game (the registered form), and with the floor share beside it (without it a higher share also means "
          "more of his minutes against starters)")
    out = []
    for rate in RATES:
        for term in ("share", "creation_guarded"):
            for terms in ([term], [term, "floor_share"]):
                got = fit(games, f"{rate}_per100", terms, ["player_season", "opponent_season"], "def_poss",
                          "player_season")
                out.append(got[got.term == term].assign(beside=" + ".join(terms[1:]) or "nothing"))
    print(pd.concat(out, ignore_index=True).round(3).to_string(index=False))

    inside = games.groupby("player_season").creation_guarded.transform(lambda c: c - c.mean())
    print(f"\n== A3. The owner's signal: each rate on the self-creation of the attackers he guarded that game "
          f"(coefficient: one more self-created shot per 100; its mean "
          f"{np.average(games.creation_guarded.dropna(), weights=games.def_poss[games.creation_guarded.notna()]):.2f}, "
          f"its spread inside a player-season {inside.std():.2f}, across regulars' seasons "
          f"{regular.season_creation.std():.2f})")
    out = []
    for label, part in (("everyone", games), ("guards the small or the middle", games[games.group.isin(
            ["guards the small", "guards the middle"])])):
        for rate in RATES:
            for terms in (["creation_guarded"], ["creation_guarded", "floor_share"]):
                got = fit(part, f"{rate}_per100", terms, ["player_season", "team_game"], "def_poss", "player_season")
                out.append(got[got.term == "creation_guarded"].assign(who=label,
                                                                      beside=" + ".join(terms[1:]) or "nothing"))
    a3 = pd.concat(out, ignore_index=True)
    a3["at_3_more"] = 3.0 * a3.coefficient
    print(a3[["who", "target", "beside", "coefficient", "standard_error", "in_standard_errors", "at_3_more",
              "mean_of_target", "rows"]].round(3).to_string(index=False))

    print("\n== B. The opposing team's usual top creator sat out: stoppers against their teammates that night (only "
          "games between his first and his last game for that team, so a trade or a lost season is not a night off)")
    steady = games[games.usual_top_steady].copy()
    steady["date"] = steady.game_id.map(dates)
    window = steady[~steady.usual_top_out].groupby(["season", "opponent_id"]).date.agg(["min", "max"])
    steady = steady.join(window, on=["season", "opponent_id"])
    steady = steady[(steady.date >= steady["min"]) & (steady.date <= steady["max"])]
    steady["out"] = steady.usual_top_out.astype(float)
    steady["stopper_x_out"] = steady.stopper * steady.out
    known = steady[steady.fifth.notna()]
    print(f"games of regulars: {len(known):,}; with the usual top out: {int(known.out.sum()):,}; of stoppers with "
          f"him out: {int(known.stopper_x_out.sum()):,}")
    out = []
    for rate in (*RATES, "share"):
        target = rate if rate == "share" else f"{rate}_per100"
        out.append(fit(known, target, ["stopper_x_out"], ["player_season", "team_game"], "def_poss", "player_season"))
    print(pd.concat(out, ignore_index=True).round(3).to_string(index=False))
    print("the same with stoppers named by the self-creation of the attackers they guard over the season:")
    known = known.assign(creation_stopper_x_out=known.creation_stopper * known.out)
    out = []
    for rate in (*RATES, "creation_guarded"):
        target = rate if rate == "creation_guarded" else f"{rate}_per100"
        out.append(fit(known, target, ["creation_stopper_x_out"], ["player_season", "team_game"], "def_poss",
                       "player_season"))
    print(pd.concat(out, ignore_index=True).round(3).to_string(index=False))
    print("the plain means, per 100 defensive possessions:")
    plain = known.groupby(["stopper", "out"]).apply(lambda g: pd.Series(
        {**{r: 100 * g[r].sum() / g.def_poss.sum() for r in RATES}, "share": np.average(g.share, weights=g.def_poss),
         "player_games": len(g)}), include_groups=False)
    print(plain.round(3).to_string())

    # A matchup possession is a share of time; a shot, a turnover or a block is credited when it happens.  So a rate
    # per 100 matchup possessions rises with how much the attacker has the ball (the audit of 2026-12-08), which is
    # the number the box score sees.  The rate per shot says how hard the event is to get on one chance.  Both.
    print("\n== C. Inside the matchups, the same defender, on top creators against on everyone else: per 100 matchup "
          "possessions (what reaches the box score), then per 100 of the attacker's shots or plays (how hard one "
          "chance is)")
    pairs = pairs[pairs.poss > 0].copy()
    pairs["defender_season"] = pairs.defender_id.astype(str) + "|" + pairs.season.astype(str)
    pairs["plays"] = pairs.fga + pairs.turnovers
    out = []
    for event, base in (("turnovers", "poss"), ("blocks", "poss"), ("shooting_fouls", "poss"), ("fga", "poss"),
                        ("points", "poss"), ("turnovers", "plays"), ("blocks", "fga"), ("shooting_fouls", "fga"),
                        ("points", "fga")):
        name = f"{event}_per100_{base}"
        pairs[name] = 100.0 * pairs[event] / pairs[base].where(pairs[base] > 0)
        got = fit(pairs, name, ["on_top"], ["defender_season"], base, "defender_season")
        others = pairs[pairs.on_top == 0]
        got["on_everyone_else"] = 100.0 * others[event].sum() / others[base].sum()
        out.append(got)
    print(pd.concat(out, ignore_index=True).round(3).to_string(index=False))

    print("\n== C2. Inside the matchups, the same defender: for each more self-created shot per 100 of the attacker, "
          "per 100 matchup possessions and per 100 shots or plays")
    attackers = attackers[(attackers.poss > 0) & attackers.attacker_creation.notna()].copy()
    attackers["defender_season"] = attackers.defender_id.astype(str) + "|" + attackers.season.astype(str)
    attackers["plays"] = attackers.fga + attackers.turnovers
    out = []
    for event, base in (("turnovers", "poss"), ("blocks", "poss"), ("shooting_fouls", "poss"), ("fga", "poss"),
                        ("points", "poss"), ("turnovers", "plays"), ("blocks", "fga"), ("points", "fga")):
        name = f"{event}_per100_{base}"
        attackers[name] = 100.0 * attackers[event] / attackers[base].where(attackers[base] > 0)
        out.append(fit(attackers, name, ["attacker_creation"], ["defender_season"], base, "defender_season"))
    print(pd.concat(out, ignore_index=True).round(3).to_string(index=False))

    print("\n== D. The same top creator, a stopper on him against another regular (a level for every top creator's "
          "season).  Per 100 matchup possessions this follows the matchup's length, a short matchup being one a "
          "defender is switched into as the shot goes up: read it with the log of the matchup's possessions beside "
          "it, on matchups of 10 or more, and per shot")
    tops = tops[tops.poss > 0].merge(regular[["season", "player_id", "fifth", "season_share"]]
                                     .rename(columns={"player_id": "defender_id"}), on=["season", "defender_id"])
    tops["stopper"] = (tops.fifth == 5).astype(float)
    tops["attacker_season"] = tops.attacker_id.astype(str) + "|" + tops.season.astype(str)
    tops["defender_season"] = tops.defender_id.astype(str) + "|" + tops.season.astype(str)
    tops["log_poss"] = np.log(tops.poss)
    tops["plays"] = tops.fga + tops.turnovers
    tops["scoring_chances"] = tops.fga + 0.44 * tops.fta
    out = []
    for event in ("points", "team_points", "fga", "fta", "turnovers", "assists"):
        tops[f"{event}_per100"] = 100.0 * tops[event] / tops.poss
        for label, part, terms in (("as first run", tops, ["stopper"]),
                                   ("with the log of the matchup's possessions", tops, ["stopper", "log_poss"]),
                                   ("matchups of 10 or more", tops[tops.poss >= 10], ["stopper"])):
            got = fit(part, f"{event}_per100", terms, ["attacker_season"], "poss", "defender_season")
            out.append(got[got.term == "stopper"].assign(read=label))
    for event, base in (("points", "fga"), ("points", "scoring_chances"), ("turnovers", "plays"), ("fgm", "fga")):
        name = f"{event}_per100_{base}"
        tops[name] = 100.0 * tops[event] / tops[base].where(tops[base] > 0)
        got = fit(tops, name, ["stopper"], ["attacker_season"], base, "defender_season")
        out.append(got[got.term == "stopper"].assign(read="per 100 of the base in the name"))
    print(f"matchup possessions on top creators by regulars: {tops.poss.sum():,.0f}, by stoppers "
          f"{tops[tops.stopper == 1].poss.sum():,.0f}; of them in matchups under 5 possessions: stoppers "
          f"{tops[(tops.stopper == 1) & (tops.poss < 5)].poss.sum() / tops[tops.stopper == 1].poss.sum():.0%}, other "
          f"regulars {tops[(tops.stopper == 0) & (tops.poss < 5)].poss.sum() / tops[tops.stopper == 0].poss.sum():.0%}")
    print(pd.concat(out, ignore_index=True).round(3).to_string(index=False))

    print("\n== E. Do stoppers take more of the assignment in the playoffs?  Stoppers named on every other regular-"
          "season game of theirs and measured on the rest (named and measured on the same games, the top fifth falls "
          "back by chance alone); players with 200 or more defensive possessions in the playoffs")
    known = games[games.fifth.notna()]
    regular_season = known[known.phase == "RS"].sort_values(["season", "player_id", "game_id"]).copy()
    regular_season["half"] = regular_season.groupby(["season", "player_id"]).cumcount() % 2

    def totals(frame: pd.DataFrame, by: list) -> pd.DataFrame:
        t = frame.groupby(by)[["on_top_poss", "matchup_poss", "creation_x", "def_poss"]].sum()
        return pd.DataFrame({"share": t.on_top_poss / t.matchup_poss, "creation": t.creation_x / t.matchup_poss,
                             "def_poss": t.def_poss})

    halves = totals(regular_season, ["season", "player_id", "half"]).unstack("half")
    playoffs = totals(known[known.phase == "PO"], ["season", "player_id"])
    if playoffs.empty:
        return
    for trait, word in (("creation", "the self-creation of the attackers guarded"), ("share", "the top-creator share")):
        table = pd.DataFrame({"named_on": halves[(trait, 0)], "regular_season": halves[(trait, 1)]}) \
            .join(playoffs[[trait, "def_poss"]].rename(columns={trait: "playoffs"}), how="inner").dropna()
        table = table[table.def_poss >= 200]
        ranked = table.groupby(level="season").named_on.transform(
            lambda c: pd.qcut(c.rank(method="first"), 5, labels=False)) + 1
        print(f"  {word}:")
        for label, part in (("stoppers", table[ranked == 5]), ("other regulars", table[ranked < 5])):
            diff = part.playoffs - part.regular_season
            print(f"    {label}: {len(part)} player-seasons; regular season {part.regular_season.mean():.3f}, playoffs "
                  f"{part.playoffs.mean():.3f}, difference {diff.mean():+.3f}, standard error "
                  f"{diff.std(ddof=1) / np.sqrt(len(diff)):.3f}")


def main(argv=None) -> int:
    use_utf8()
    wd.low_priority()
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--first", type=int, default=2018)
    parser.add_argument("--last", type=int, default=2026)
    args = parser.parse_args(argv)
    GAMES.mkdir(parents=True, exist_ok=True)
    PAIRS.mkdir(parents=True, exist_ok=True)
    TOPS.mkdir(parents=True, exist_ok=True)
    ATTACKERS.mkdir(parents=True, exist_ok=True)
    cfg = wd.config()
    started = time.time()
    for season in range(args.first, args.last + 1):
        if (GAMES / f"{season}.parquet").exists():
            continue
        wanted = set()
        for phase in played_phases(season, cfg):
            wanted |= set(game_table(load_gamelog(season, phase, cfg)).game_id.astype(str))
        on_disk = {path.stem for path in wd.game_folder(season).glob("*.parquet")}
        if wanted - on_disk:
            print(f"  {season}: {len(wanted - on_disk)} of {len(wanted)} games have no matchup file yet, skipped")
            continue
        table, by_pair, on_top, by_attacker = build(season, cfg)
        by_attacker.to_parquet(ATTACKERS / f"{season}.parquet", index=False)
        by_pair.to_parquet(PAIRS / f"{season}.parquet", index=False)
        on_top.to_parquet(TOPS / f"{season}.parquet", index=False)
        table.to_parquet(GAMES / f"{season}.parquet", index=False)
        print(f"  {season}: {len(table):,} player-games ({time.time() - started:.0f}s)", flush=True)
    files = sorted(GAMES.glob("*.parquet"))
    if not files:
        return 0
    games = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
    pairs = pd.concat([pd.read_parquet(PAIRS / p.name) for p in files], ignore_index=True)
    tops = pd.concat([pd.read_parquet(TOPS / p.name) for p in files], ignore_index=True)
    attackers = pd.concat([pd.read_parquet(ATTACKERS / p.name) for p in files], ignore_index=True)
    dates = pd.concat([game_table(load_gamelog(int(p.stem), phase, cfg))[["game_id", "game_date"]]
                       for p in files for phase in played_phases(int(p.stem), cfg)], ignore_index=True)
    dates = dates.assign(game_id=dates.game_id.astype(str)).drop_duplicates("game_id").set_index("game_id").game_date
    readings(games, pairs, tops, attackers, dates)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
