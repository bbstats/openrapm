"""The owner's test cases (2026-12-08, in answer to "which players should be the named test cases?"): "for each season,
take the player who 'guards the opponents highest self creator' in the playoffs, for any team that made it out of the
first round. so you should have 8 players for each season."

For each season 2018-2026 and each of the eight teams with a game in the second round: over all of the team's playoff
games, the defender with the most matchup possessions on the opposing team's top creator (of the attackers a team used
in a game, the one with the most self-created shots per game over the season: the package's rule, as 11_mechanism.py
names him; the pairs are 11's outputs/wing_defense/top_pairs/<season>.parquet).

  the table      one row per team: the player, the creators he guarded, how much of his team's time on them was his,
                 his regular-season assignment and its rank, his defensive rating with its three parts, and where the
                 rating stands among the season's regulars (1,000 or more defensive possessions)
  the read       read 1's fit with the count of these players on the floor in place of the summed trait: on every
                 held-back stint; free to differ on playoff stints, each playoff team's own playoff level free on both
                 ends (a team is in the list because it won a round, so its playoff results beat the ratings whoever is
                 on the floor); free to differ when the attacking five holds its top creator
  the control    the same fit with, for each of the eight teams, another of its seven most-used playoff defenders
                 drawn at random in the player's place (200 draws): what the read gives for a rotation player of a
                 team that won a round

Positive: the games say the player is better than his rating; points per 100 with him on the floor.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/19_playoff_stoppers.py [--draws=200] [--first=2018 --last=2026]

Writes outputs/wing_defense/playoff_stoppers.csv, playoff_stoppers_lean_seasons.csv and
playoff_stoppers_lean_control.parquet.
"""
import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lean  # noqa: E402
import wd  # noqa: E402

from openrapm.commands.console import one_thread, use_utf8  # noqa: E402
from openrapm.data.ingest import game_table, load_gamelog, played_phases  # noqa: E402

spec = importlib.util.spec_from_file_location("matchup_lean", HERE / "09_matchup_lean.py")
m09 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m09)

TEAMS = {1610612737: "ATL", 1610612738: "BOS", 1610612739: "CLE", 1610612740: "NOP", 1610612741: "CHI",
         1610612742: "DAL", 1610612743: "DEN", 1610612744: "GSW", 1610612745: "HOU", 1610612746: "LAC",
         1610612747: "LAL", 1610612748: "MIA", 1610612749: "MIL", 1610612750: "MIN", 1610612751: "BKN",
         1610612752: "NYK", 1610612753: "ORL", 1610612754: "IND", 1610612755: "PHI", 1610612756: "PHX",
         1610612757: "POR", 1610612758: "SAC", 1610612759: "SAS", 1610612760: "OKC", 1610612761: "TOR",
         1610612762: "UTA", 1610612763: "MEM", 1610612764: "WAS", 1610612765: "DET", 1610612766: "CHA"}
SETTINGS = ("playoffs", "top_on", "star_on")
FLAGS = ("flag", "wing")      # every listed player; the listed players who guard the small or the middle
PLAIN_PENALTY = 3000.0
READ = wd.OUT / "playoff_stoppers_read"
ROTATION = 7
SEED = 20261208
ENDS = ("offense", "defense")


# ------------------------------------------------------------------------------------------------------ the players
def playoff_pairs(season: int, cfg: dict) -> pd.DataFrame:
    """Every playoff matchup on a game's top creator: game, round, the defender and his team, the creator and his."""
    games = game_table(load_gamelog(season, "PO", cfg))
    games = games.assign(game_id=games.game_id.astype(str))
    tops = pd.read_parquet(wd.OUT / "top_pairs" / f"{season}.parquet")
    tops = tops[tops.game_id.astype(str).isin(set(games.game_id))].assign(game_id=lambda t: t.game_id.astype(str))
    sides = wd.game_matchups(season)[["game_id", "attacker_id", "attacker_team_id"]].drop_duplicates()
    sides = sides.assign(game_id=sides.game_id.astype(str))
    tops = tops.merge(sides, on=["game_id", "attacker_id"]).merge(games[["game_id", "home_team_id", "away_team_id"]],
                                                                  on="game_id")
    tops["team_id"] = np.where(tops.attacker_team_id == tops.home_team_id, tops.away_team_id, tops.home_team_id)
    tops["round"] = tops.game_id.str[7].astype(int)
    return tops


def stoppers(season: int, cfg: dict, names: pd.Series) -> pd.DataFrame:
    """One row per team that played in the second round: its defender with the most matchup possessions on the
    opposing top creators over its playoff games."""
    pairs = playoff_pairs(season, cfg)
    advanced = sorted(pairs[pairs["round"] >= 2].team_id.unique())
    rows = []
    for team in advanced:
        mine = pairs[pairs.team_id == team]
        by = mine.groupby("defender_id").poss.sum().sort_values(ascending=False)
        player = int(by.index[0])
        his = mine[mine.defender_id == player]
        faced = his.groupby("attacker_id").poss.sum().sort_values(ascending=False)
        rows.append(dict(season=season, team_id=int(team), team=TEAMS.get(int(team), str(team)), player_id=player,
                         playoff_games=mine.game_id.nunique(), last_round=int(mine["round"].max()),
                         possessions_on_top_creators=float(by.iloc[0]),
                         share_of_team_time_on_them=float(by.iloc[0] / by.sum()),
                         next_teammate=names.get(int(by.index[1]), str(by.index[1])),
                         next_teammate_share=float(by.iloc[1] / by.sum()),
                         creators_guarded=", ".join(f"{names.get(int(a), a)} {p:.0f}" for a, p in faced.items()),
                         points_allowed_per100_on_them=100.0 * his.points.sum() / his.poss.sum(),
                         team_points_allowed_per100_on_them=100.0 * mine.points.sum() / mine.poss.sum(),
                         rotation=[int(p) for p in mine.groupby("defender_id").poss.sum().index]))
    return pd.DataFrame(rows)


def with_ratings(table: pd.DataFrame) -> pd.DataFrame:
    seasons = pd.read_parquet(wd.OUT / "player_seasons.parquet")
    groups = pd.read_parquet(wd.OUT / "regulars.parquet")[["season", "player_id", "group"]]
    seasons = seasons.merge(groups, on=["season", "player_id"], how="left")
    # plus-minus with no box score read at all (03_plain_rapm.py), at the penalty a one-season RAPM is usually run at
    plain = pd.read_parquet(wd.OUT / "plain_rapm.parquet")
    plain = plain[plain.penalty == PLAIN_PENALTY][["season", "player_id", "plain_def"]]
    seasons = seasons.merge(plain, on=["season", "player_id"], how="left")
    regulars = seasons[seasons.poss_def >= 1000].copy()
    perimeter = regulars[regulars.group.isin(["guards the small", "guards the middle"])].copy()
    regulars["better_than_share_of_regulars"] = regulars.groupby("season").rating_def.rank(pct=True)
    regulars["plain_better_than_share_of_regulars"] = regulars.groupby("season").plain_def.rank(pct=True)
    for column, name in (("rating_def", "better_than_share_of_perimeter"), ("prior_def", "prior_share_of_perimeter"),
                         ("u_def", "games_part_share_of_perimeter"),
                         ("plain_def", "plain_better_than_share_of_perimeter")):
        perimeter[name] = perimeter.groupby("season")[column].rank(pct=True)
    perimeter["assignment_rank_among_perimeter"] = perimeter.groupby("season").creation_guarded.rank(ascending=False)
    keep = ["season", "player_id", "player_name", "group", "poss_def", "height_in", "creation_guarded", "top_share",
            "steals_per100", "blocks_per100", "rating_def", "prior_def", "box_adj_def", "u_def", "rating_off",
            "plain_def"]
    out = table.merge(seasons[keep], on=["season", "player_id"], how="left")
    out = out.merge(regulars[["season", "player_id", "better_than_share_of_regulars",
                              "plain_better_than_share_of_regulars"]], on=["season", "player_id"], how="left")
    out = out.merge(perimeter[["season", "player_id", "better_than_share_of_perimeter", "prior_share_of_perimeter",
                               "games_part_share_of_perimeter", "plain_better_than_share_of_perimeter",
                               "assignment_rank_among_perimeter"]],
                    on=["season", "player_id"], how="left")
    out["box_score_part_def"] = out.prior_def - out.box_adj_def
    return out


# --------------------------------------------------------------------------------------------------------- the read
def playoff_teams(fold) -> list:
    g = fold.stints
    return sorted(set(g.team_def[g.playoffs == 1]) | set(g.team_off[g.playoffs == 1]))


def columns_from(chosen: dict, fixed: list, teams: list):
    """`chosen`: {name of FLAGS: the players it counts}."""
    def columns(k, fold):
        keep = fixed[k]
        g = fold.stints
        out = {}
        for name in FLAGS:
            flag = np.isin(fold.ids, list(chosen[name])).astype(float)
            for end, p in lean.ENDS:
                count = lean.lineup_sum(flag[:, None], fold.where[p])[:, 0]
                out[f"{name}|{end}"] = count
                for setting in SETTINGS:
                    out[f"{name}.x.{setting}|{end}"] = count * keep["settings"][setting]
        playoffs = keep["settings"]["playoffs"]
        for team in teams:
            out[f"po_def.{team}"] = playoffs * (g.team_def == team).to_numpy(float)
            out[f"po_off.{team}"] = playoffs * (g.team_off == team).to_numpy(float)
        for setting in SETTINGS:
            inside = keep["settings"][setting]
            out[f"{setting}.flag"] = inside
            out[f"{setting}.sum_off"], out[f"{setting}.sum_def"] = inside * keep["sum_off"], inside * keep["sum_def"]
            out[f"{setting}.time_off"], out[f"{setting}.time_def"] = inside * keep["time_off"], inside * keep["time_def"]
        return out
    return columns


def models(teams: list) -> dict:
    levels = [f"po_{side}.{team}" for team in teams for side in ("def", "off")]
    out = {}
    for name in FLAGS:
        flag = [f"{name}|{end}" for end in ENDS]
        playoffs = flag + [f"{name}.x.playoffs|{end}" for end in ENDS]
        playoffs += ["playoffs.sum_off", "playoffs.sum_def", "playoffs.time_off", "playoffs.time_def"]
        out[f"every stint::{name}"] = flag
        out[f"playoffs::{name}"] = playoffs + levels
        out[f"playoffs, no team levels::{name}"] = playoffs
        for on in ("top_on", "star_on"):
            out[f"{on}::{name}"] = flag + [f"{name}.x.{on}|{end}" for end in ENDS] \
                + [f"{on}.sum_off", f"{on}.sum_def", f"{on}.time_off", f"{on}.time_def", f"{on}.flag"]
    return out


def perimeter_players(folds: list, fixed: list) -> set:
    """The players who guard the small or the middle in half or more of the folds that have their height guarded."""
    inside, known = {}, {}
    for fold, keep in zip(folds, fixed):
        seen = keep["perimeter"] | keep["bigs"]
        for player, yes, ok in zip(fold.ids, keep["perimeter"], seen):
            if ok:
                known[player] = known.get(player, 0) + 1
                inside[player] = inside.get(player, 0) + int(yes)
    return {player for player, n in known.items() if inside[player] >= 0.5 * n}


def own_numbers(data, mine: pd.DataFrame) -> pd.DataFrame:
    """Each listed player's own held-back number: in each repeat (every game of the season held back once), weighted
    least squares of the miss on his presence in the defending five and in the attacking five, all the season's listed
    players at once, beside the free terms of the width-free run.  The coefficient is the mean of the three repeats;
    the standard error is the mean of the three (the repeats hold the same games), from the fit's own residual spread
    with a stint's variance taken as one over its possessions."""
    players = mine.player_id.to_numpy(np.int64)
    sizes = np.cumsum([0] + [len(f.w) for f in data.folds])
    y, free = data.y["shipped"], data.free["shipped"]
    coefficients, errors, possessions = [], [], np.zeros(len(players))
    for repeat in sorted({f.repeat for f in data.folds}):
        blocks, rows = [], []
        for k, f in enumerate(data.folds):
            if f.repeat != repeat:
                continue
            on_d = (f.stints[lean.SLOTS["d"]].to_numpy(np.int64)[:, :, None] == players).any(axis=1).astype(float)
            on_o = (f.stints[lean.SLOTS["o"]].to_numpy(np.int64)[:, :, None] == players).any(axis=1).astype(float)
            possessions += (on_d * f.w[:, None]).sum(axis=0)
            blocks.append(f.project(np.column_stack([on_d, on_o])))
            rows.append(np.arange(sizes[k], sizes[k + 1]))
        rows = np.concatenate(rows)
        z = np.column_stack([np.vstack(blocks), free[rows]])
        w = data.w[rows]
        gram = (z * w[:, None]).T @ z
        inverse = np.linalg.pinv(gram)
        beta = inverse @ ((z * w[:, None]).T @ y[rows])
        spread = np.sum(w * (y[rows] - z @ beta) ** 2) / (len(rows) - z.shape[1])
        coefficients.append(-beta[:len(players)])                          # the study's sign, defense end
        errors.append(np.sqrt(spread * np.diag(inverse)[:len(players)]))
    return pd.DataFrame({"season": data.season, "player_id": players,
                         "held_back_points_better_than_rated": np.mean(coefficients, axis=0),
                         "held_back_standard_error": np.mean(errors, axis=0),
                         "held_back_defensive_possessions": possessions / len(coefficients)})


def read(table: pd.DataFrame, seasons, draws: int) -> tuple:
    """(real, control, own) over the seasons.  A season is read once and saved under outputs/wing_defense/
    playoff_stoppers_read/ (real_, control_, own_<season>.parquet); a season on disk is not read again, and its
    control draws come from the season's own random stream, so the result does not depend on which seasons a run
    covered."""
    READ.mkdir(parents=True, exist_ok=True)
    started = time.time()
    done = []
    for season in seasons:
        mine = table[table.season == season]
        if mine.empty or not (lean.FOLD_TRAITS / f"{season}.parquet").exists():
            continue
        files = {kind: READ / f"{kind}_{season}.parquet" for kind in ("real", "control", "own")}
        done.append(files)
        if all(path.exists() for path in files.values()):
            print(f"  {season}: on disk", flush=True)
            continue
        rng = np.random.default_rng(SEED + season)
        real, control, own = [], [], []
        data = lean.load_season(season, (), with_matchups=True)
        fixed = [m09.fixed_of(fold) for fold in data.folds]
        teams = sorted(set().union(*[playoff_teams(f) for f in data.folds]))
        chosen = set(mine.player_id)
        perimeter = perimeter_players(data.folds, fixed)
        columns = columns_from({"flag": chosen, "wing": chosen & perimeter}, fixed, teams)
        real += m09.signed(data.fit(columns, models(teams)), season=season)
        own.append(own_numbers(data, mine).assign(
            guards_small_or_middle=[p in perimeter for p in mine.player_id]))
        # the seven most-used playoff defenders of each team, by their defensive possessions in the held-back stints
        used = {}
        for row in mine.itertuples():
            poss = {}
            for f in data.folds:
                g = f.stints[(f.stints.playoffs == 1) & (f.stints.team_def == row.team_id)]
                for slot in lean.SLOTS["d"]:
                    for player, w in g.groupby(slot).w.sum().items():
                        poss[player] = poss.get(player, 0.0) + w
            ranked = sorted(poss, key=poss.get, reverse=True)[:ROTATION]
            used[row.team_id] = [p for p in ranked if p != row.player_id]
        # for a listed wing, the control of the "wing" flag is another of those seven who guards the small or the middle
        wings = {row.team_id: [p for p in used[row.team_id] if p in perimeter]
                 for row in mine.itertuples() if row.player_id in perimeter}
        for draw in range(draws):
            drawn = {int(rng.choice(used[team])) for team in used if used[team]}
            drawn_wings = {int(rng.choice(wings[team])) for team in wings if wings[team]}
            columns = columns_from({"flag": drawn, "wing": drawn_wings}, fixed, teams)
            control += m09.signed(data.fit(columns, models(teams)), season=season, draw=draw)
        pd.DataFrame(real).to_parquet(files["real"], index=False)
        pd.DataFrame(control).to_parquet(files["control"], index=False)
        pd.concat(own, ignore_index=True).to_parquet(files["own"], index=False)
        print(f"  {season}: read ({time.time() - started:.0f}s)", flush=True)
    return tuple(pd.concat([pd.read_parquet(files[kind]) for files in done], ignore_index=True)
                 for kind in ("real", "control", "own"))


def main(argv=None) -> int:
    use_utf8()
    wd.low_priority()
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--draws", type=int, default=200)
    parser.add_argument("--first", type=int, default=2018)
    parser.add_argument("--last", type=int, default=2026)
    parser.add_argument("--no-read", action="store_true")
    parser.add_argument("--quiet", action="store_true", help="read and save the seasons, print no result")
    args = parser.parse_args(argv)
    pd.set_option("display.width", 320)
    pd.set_option("display.max_rows", 300)
    pd.set_option("display.max_colwidth", 70)
    cfg = wd.config()
    names = pd.read_parquet(wd.OUT / "player_seasons.parquet").drop_duplicates("player_id").set_index("player_id") \
        .player_name
    seasons = [s for s in range(args.first, args.last + 1) if (wd.OUT / "top_pairs" / f"{s}.parquet").exists()]
    table = with_ratings(pd.concat([stoppers(s, cfg, names) for s in seasons], ignore_index=True))
    table.drop(columns="rotation").to_csv(wd.OUT / "playoff_stoppers.csv", index=False)
    shown = ["season", "team", "player_name", "group", "last_round", "share_of_team_time_on_them", "creators_guarded",
             "assignment_rank_among_perimeter", "rating_def", "box_score_part_def", "box_adj_def", "u_def",
             "plain_def", "better_than_share_of_regulars", "plain_better_than_share_of_regulars",
             "better_than_share_of_perimeter", "plain_better_than_share_of_perimeter"]
    print(table[shown].round(2).to_string(index=False))
    print(f"\n{len(table)} player-seasons over {table.season.nunique()} seasons, {table.player_id.nunique()} players; "
          f"teams per season {table.groupby('season').size().tolist()}")
    for label, part in (("all listed", table), ("guard the small or the middle",
                                                table[table.group.isin(["guards the small", "guards the middle"])]),
                        ("guard the big", table[table.group == "guards the big"])):
        rated = part[part.rating_def.notna()]
        regular = part[part.better_than_share_of_regulars.notna()]
        if rated.empty or regular.empty:
            continue
        print(f"{label}, {len(part)}: mean defensive rating {rated.rating_def.mean():+.2f}, box-score part "
              f"{rated.box_score_part_def.mean():+.2f}, Box Adj {rated.box_adj_def.mean():+.2f}, games' part "
              f"{rated.u_def.mean():+.2f}, plain plus-minus with no box score {rated.plain_def.mean():+.2f}; among "
              f"the season's regulars the rating is better than {regular.better_than_share_of_regulars.mean():.0%} on "
              f"average, above the median in {(regular.better_than_share_of_regulars > 0.5).mean():.0%}, in the top "
              f"tenth in {(regular.better_than_share_of_regulars > 0.9).mean():.0%}; the plain plus-minus is better "
              f"than {regular.plain_better_than_share_of_regulars.mean():.0%} on average, above the median in "
              f"{(regular.plain_better_than_share_of_regulars > 0.5).mean():.0%}, in the top tenth in "
              f"{(regular.plain_better_than_share_of_regulars > 0.9).mean():.0%}")
    if args.no_read:
        return 0
    with one_thread():
        real, control, own = read(table, seasons, args.draws)
    if args.quiet:
        return 0
    table = table.merge(own, on=["season", "player_id"], how="left")
    table.drop(columns="rotation").to_csv(wd.OUT / "playoff_stoppers.csv", index=False)
    print("\n== each player's own held-back number (rough: one player's standard error is beside it)")
    print(table[["season", "team", "player_name", "rating_def", "held_back_points_better_than_rated",
                 "held_back_standard_error", "held_back_defensive_possessions"]].round(2).to_string(index=False))
    precision = 1.0 / table.held_back_standard_error ** 2
    pooled = np.average(table.held_back_points_better_than_rated, weights=precision)
    print(f"their precision-weighted mean {pooled:+.3f}, standard error {1.0 / np.sqrt(precision.sum()):.3f}; plain "
          f"mean {table.held_back_points_better_than_rated.mean():+.3f}; above 0: "
          f"{(table.held_back_points_better_than_rated > 0).sum()} of {len(table)}")
    real.to_csv(wd.OUT / "playoff_stoppers_lean_seasons.csv", index=False)
    control.to_parquet(wd.OUT / "playoff_stoppers_lean_control.parquet", index=False)
    keys = ["stage", "run", "model", "trait", "what", "end"]
    summary = lean.summarize(real, control, keys).rename(columns={
        "shuffled_mean": "control_mean", "shuffled_spread": "control_spread", "against_shuffled": "against_control"})
    summary = summary[summary.what.str.startswith(FLAGS)]
    print("\n== the held-back read: positive means the games say he is better than his rating; 'flag' is every listed "
          "player, 'wing' the listed players who guard the small or the middle")
    print(summary[summary.end == "defense"].drop(columns=["stage", "trait", "end"]).round(3).to_string(index=False))
    print("offense end:")
    print(summary[summary.end == "offense"].drop(columns=["stage", "trait", "end"]).round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
