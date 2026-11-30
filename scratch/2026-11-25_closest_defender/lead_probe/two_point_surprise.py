"""Is a defense's two-point make-or-miss surprise luck, or the looks it forces?

    OMP_NUM_THREADS=3 .venv/Scripts/python scratch/2026-11-25_closest_defender/lead_probe/two_point_surprise.py

The read registered in notes/DECISIONS.md on 2026-11-29, "Is a defense's two-point make-or-miss surprise luck, or the
looks it forces?", before any result.  2013-14 and 2014-15, two-point attempts with a logged closest defender.

Three prices of each two (the chance it goes in, from what is known before the result), each fitted on the other four
fifths of the season's games:
    pbp     location group, how the possession reached the shot, distance in two bands inside 10 ft, the shooter and
            the shooter's twos that quarter
    counts  the same, with the four range chances placed from the NBA's per-quarter counts (no per-shot truth)
    true    the same, with the shot log's closest-defender distance

A team's surprise is makes less price per two-point attempt: on defense over its opponents' twos, on offense over its
own.  Each team's games alternate between halves A and B in date order.  Over the 60 team-seasons the covariance of
the two halves is the variance of the part that repeats.  The play-by-play surprise is exactly the sum of
    the look       true price less play-by-play price
    what is left   makes less true price
and each piece's repeating variance, and their overlap, is reported; the same split with the counts price.
Standard errors: 2,000 resamples of the team-seasons; differences between prices are paired.

Then the same for every defender on the floor (each two counts for the five defenders), his team-season's mean taken
out of each half, resampling team-seasons.

Writes two_point_surprise_teams.csv, two_point_surprise_players.csv and two_point_surprise_prices.parquet beside this
script.
"""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from openrapm.data.config import load_config
from openrapm.data.ingest import load_gamelog

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
BASE = HERE.parent
SEASONS = (2014, 2015)
CHANCES = ["free_b0_2", "free_b2_4", "free_b4_6", "free_b6p"]
PRICES = ("pbp", "counts", "true")
ZONES = {"all twos": ["rim", "paint", "mid", "long_two"], "rim": ["rim"], "other twos": ["paint", "mid", "long_two"]}
DRAWS = 2000
rng = np.random.default_rng(20261129)


def load(season: int) -> pd.DataFrame:
    """The season's logged two-point attempts with their counts chances, the defending team and each team's half."""
    truth = pd.read_parquet(BASE / "shared" / f"shotlog_{season}_full_joined.parquet")
    chances = pd.read_parquet(next((BASE / "season" / "out").glob(f"{season}_*d_per_shot.parquet")),
                              columns=["game_id", "action_number", "has_counts", *CHANCES])
    floor = pd.read_parquet(BASE / "shared" / f"floor_{season}_RS.parquet", columns=["game_id", "home_id", "away_id"])
    teams = floor.drop_duplicates("game_id")
    shots = truth.merge(chances, on=["game_id", "action_number"]).merge(teams, on="game_id")
    shots = shots[shots.has_counts.astype(bool) & shots.valid & (shots.value == 2)].copy()
    shots["season"] = season
    shots["off_team"] = shots.shooter_team
    shots["def_team"] = np.where(shots.shooter_team == shots.home_id, shots.away_id, shots.home_id)
    games = load_gamelog(season, "RS", load_config())[["GAME_ID", "GAME_DATE"]].drop_duplicates("GAME_ID")
    dates = dict(zip(games.GAME_ID.astype(str).str.zfill(10), pd.to_datetime(games.GAME_DATE)))
    shots["date"] = shots.game_id.map(dates)
    quarter = np.minimum(shots.period.to_numpy(), 5)
    shots["twos_this_quarter"] = shots.assign(q=quarter).groupby(["game_id", "shooter", "q"]).made.transform("size")
    return shots.reset_index(drop=True)


def price(shots: pd.DataFrame, shooter: bool = True) -> pd.DataFrame:
    """The three prices of every two, each from a model fitted on the other four fifths of the season's games.
    `shooter=False` leaves the shooter and his twos that quarter out of every price (the offense's second reading)."""
    base = pd.DataFrame({
        "spot": shots.spot.astype("category").cat.codes.to_numpy(),
        "context": shots.context.astype("category").cat.codes.to_numpy(),
        "distance": np.where(shots.shot_dist < 6, 3.0, np.where(shots.shot_dist < 10, 8.0, shots.shot_dist)),
        "twos_this_quarter": shots.twos_this_quarter.to_numpy(),
        "shooter": shots.shooter.astype("category").cat.codes.to_numpy(),
    })
    categories = ["spot", "context", "shooter"]
    if not shooter:
        base = base.drop(columns=["shooter", "twos_this_quarter"])
        categories = ["spot", "context"]
    extra = {"pbp": pd.DataFrame(index=base.index),
             "counts": shots[CHANCES].reset_index(drop=True),
             "true": pd.DataFrame({"def_dist": shots.def_dist.to_numpy()})}
    made, games = shots.made.to_numpy(), shots.game_id.to_numpy()
    folds = list(GroupKFold(n_splits=5).split(base, made, games))
    out = {}
    for name in PRICES:
        features = pd.concat([base, extra[name]], axis=1)
        p = np.zeros(len(features))
        for fit_rows, score_rows in folds:
            model = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=200,
                                       subsample=0.8, subsample_freq=1, colsample_bytree=0.9, n_jobs=3, verbose=-1,
                                       cat_smooth=50)
            model.fit(features.iloc[fit_rows], made[fit_rows], categorical_feature=categories)
            p[score_rows] = model.predict_proba(features.iloc[score_rows])[:, 1]
        out[name] = np.clip(p, 1e-6, 1 - 1e-6)
        loss = -(made * np.log(out[name]) + (1 - made) * np.log(1 - out[name])).mean()
        print(f"  {name:7s} {'with' if shooter else 'without'} the shooter: held-out log loss on twos {loss:.5f}; "
              f"mean price {out[name].mean():.4f}, made {made.mean():.4f}", flush=True)
    suffix = "" if shooter else "_no_shooter"
    return pd.DataFrame({f"{name}{suffix}": values for name, values in out.items()}, index=shots.index)


def halves(shots: pd.DataFrame, unit: str) -> np.ndarray:
    """A or B for every shot: each unit's games alternate in date order."""
    order = shots[[unit, "date", "game_id"]].drop_duplicates().sort_values([unit, "date", "game_id"])
    order["half"] = np.where(order.groupby(unit).cumcount() % 2 == 0, "A", "B")
    key = pd.MultiIndex.from_frame(shots[[unit, "game_id"]])
    return order.set_index([unit, "game_id"]).half.reindex(key).to_numpy()


def pieces(shots: pd.DataFrame) -> dict:
    """Per shot: the surprise under each price, and the two splits of the play-by-play surprise."""
    made = shots.made.to_numpy()
    return {
        "surprise, play-by-play price": made - shots.pbp,
        "surprise, counts price": made - shots.counts,
        "surprise, true-distance price": made - shots.true,
        "the look, true distance": shots.true - shots.pbp,
        "the look, counts": shots.counts - shots.pbp,
    }


def unit_halves(shots: pd.DataFrame, unit: str, group: list, minimum: int = 0, half_unit: str | None = None) -> pd.DataFrame:
    """One row per unit: the mean of every piece in half A and in half B, and the unit's shots.  The halves are the
    unit's own alternating games, or `half_unit`'s: teammates must share their halves, or one player's half A holds
    shots of a teammate's half B and their shared luck reads as a negative repeat."""
    frame = pd.DataFrame(pieces(shots))
    frame["half"] = halves(shots, half_unit or unit)
    for column in group + [unit]:
        frame[column] = shots[column].to_numpy()
    means = frame.groupby(group + [unit, "half"]).mean().unstack("half")
    counts = frame.groupby(group + [unit, "half"]).size().unstack("half")
    means.columns = [f"{piece}|{half}" for piece, half in means.columns]
    means["shots_A"], means["shots_B"] = counts["A"], counts["B"]
    means = means.dropna()
    return means[(means.shots_A >= minimum) & (means.shots_B >= minimum)].reset_index()


def repeat_cov(table: pd.DataFrame, first: str, second: str | None = None) -> float:
    """The covariance over units of half A of `first` with half B of `second` (and the other way round, averaged):
    the variance of what repeats, in squared points of two-point percentage."""
    second = second or first
    a1, b1 = 100 * table[f"{first}|A"], 100 * table[f"{first}|B"]
    a2, b2 = 100 * table[f"{second}|A"], 100 * table[f"{second}|B"]
    return 0.5 * (np.cov(a1, b2)[0, 1] + np.cov(a2, b1)[0, 1])


def summarize(table: pd.DataFrame, clusters: np.ndarray) -> pd.DataFrame:
    """The repeating variance of every piece, the overlaps, and what each price takes away, with resampling errors."""
    def numbers(t: pd.DataFrame) -> dict:
        pbp = repeat_cov(t, "surprise, play-by-play price")
        counts = repeat_cov(t, "surprise, counts price")
        true = repeat_cov(t, "surprise, true-distance price")
        look_true = repeat_cov(t, "the look, true distance")
        look_counts = repeat_cov(t, "the look, counts")
        half_var = 0.5 * ((100 * t["surprise, play-by-play price|A"]).var() + (100 * t["surprise, play-by-play price|B"]).var())
        return {
            "repeating variance: surprise, play-by-play price": pbp,
            "repeating variance: surprise, counts price": counts,
            "repeating variance: surprise, true-distance price": true,
            "repeating variance: the look, true distance": look_true,
            "repeating variance: the look, counts": look_counts,
            "overlap: the look and what is left, true distance": 2 * repeat_cov(t, "the look, true distance",
                                                                               "surprise, true-distance price"),
            "taken away by the true-distance price": pbp - true,
            "taken away by the counts price": pbp - counts,
            "share of the play-by-play repeating variance taken away, true distance": (pbp - true) / pbp,
            "share taken away, counts": (pbp - counts) / pbp,
            "counts take away this share of what true distance does": (pbp - counts) / (pbp - true),
            "one half's variance of the play-by-play surprise": half_var,
            "share of one half's play-by-play surprise that repeats": pbp / half_var,
            "counts look against true look, repeating covariance over true look's": repeat_cov(
                t, "the look, counts", "the look, true distance") / look_true,
        }
    point = numbers(table)
    unique = np.unique(clusters)
    rows_of = {c: np.flatnonzero(clusters == c) for c in unique}
    draws = []
    for _ in range(DRAWS):
        picked = rng.choice(unique, size=len(unique), replace=True)
        draws.append(numbers(table.iloc[np.concatenate([rows_of[c] for c in picked])]))
    errors = pd.DataFrame(draws).std()
    out = pd.DataFrame({"value": pd.Series(point), "standard_error": errors})
    out["units"] = len(table)
    return out


def main() -> None:
    parts = []
    for season in SEASONS:
        shots = load(season)
        print(f"{season}: {len(shots)} logged twos with counts, {shots.game_id.nunique()} games", flush=True)
        shots = pd.concat([shots, price(shots), price(shots, shooter=False)], axis=1)
        parts.append(shots)
    shots = pd.concat(parts, ignore_index=True)
    shots[["season", "game_id", "action_number", "made", "spot", "shooter", "off_team", "def_team", *PRICES]].to_parquet(
        HERE / "two_point_surprise_prices.parquet", index=False)

    team_rows, player_rows = [], []
    for zone, spots in ZONES.items():
        part = shots[shots.spot.isin(spots)].reset_index(drop=True)
        for side, unit in (("defense", "def_team"), ("offense", "off_team")):
            table = unit_halves(part, unit, ["season"])
            centered = table.copy()
            value_columns = [c for c in table.columns if "|" in c]
            centered[value_columns] = table[value_columns] - table.groupby("season")[value_columns].transform("mean")
            summary = summarize(centered, np.arange(len(centered)))
            summary.insert(0, "side", side)
            summary.insert(0, "zone", zone)
            team_rows.append(summary.reset_index(names="number"))
        # The offense again with the shooter left out of every price.  With him in, a team's own shooters' makes in
        # one half set their prices in the other, so its two halves' surprises are opposite by construction.
        plain = part.drop(columns=list(PRICES)).rename(columns={f"{name}_no_shooter": name for name in PRICES})
        table = unit_halves(plain, "off_team", ["season"])
        value_columns = [c for c in table.columns if "|" in c]
        centered = table.copy()
        centered[value_columns] = table[value_columns] - table.groupby("season")[value_columns].transform("mean")
        summary = summarize(centered, np.arange(len(centered)))
        summary.insert(0, "side", "offense, the shooter left out of the price")
        summary.insert(0, "zone", zone)
        team_rows.append(summary.reset_index(names="number"))
        # every defender on the floor, his team-season's mean taken out of each half
        long = part.melt(id_vars=[c for c in part.columns if c not in ("d1", "d2", "d3", "d4", "d5")],
                         value_vars=["d1", "d2", "d3", "d4", "d5"], value_name="defender").drop(columns="variable")
        long = long[long.defender > 0].reset_index(drop=True)
        table = unit_halves(long, "defender", ["season", "def_team"], minimum=600, half_unit="def_team")
        value_columns = [c for c in table.columns if "|" in c]
        centered = table.copy()
        centered[value_columns] = table[value_columns] - table.groupby(["season", "def_team"])[value_columns].transform("mean")
        clusters = (table.season.astype(str) + "_" + table.def_team.astype(str)).to_numpy()
        summary = summarize(centered, clusters)
        summary.insert(0, "side", "defenders on the floor, within team")
        summary.insert(0, "zone", zone)
        player_rows.append(summary.reset_index(names="number"))

    teams = pd.concat(team_rows, ignore_index=True)
    players = pd.concat(player_rows, ignore_index=True)
    teams.to_csv(HERE / "two_point_surprise_teams.csv", index=False)
    players.to_csv(HERE / "two_point_surprise_players.csv", index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 90)
    pd.set_option("display.float_format", lambda x: f"{x:.3f}")
    for label, table in (("TEAMS", teams), ("DEFENDERS ON THE FLOOR", players)):
        for (zone, side), block in table.groupby(["zone", "side"], sort=False):
            print(f"\n{label} | {zone} | {side} | units {int(block.units.iloc[0])}")
            print(block[["number", "value", "standard_error"]].to_string(index=False))


if __name__ == "__main__":
    main()
