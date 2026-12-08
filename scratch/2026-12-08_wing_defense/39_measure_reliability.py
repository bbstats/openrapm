"""How repeatable is "who he guards"?  A description of the matchup tables; no rating is scored.

For each season 2018-2026, the season's games in the order played are cut into odd and even games.  In each half, for
every defender with 1,000 or more defensive possessions in the season:

  guarded     over his matchup possessions, the self_creation_per100 of the attackers the league's tables pair him
              with (the attacker's number is his whole season's, the same in both halves, so the halves differ only in
              who the defender was paired with)
  faced       over his defensive possessions, the same number for the average attacker of the opposing five (stints)
  assignment  guarded minus faced

and the share of his matchup possessions on the attacker he was paired with most in a game.  Prints, per season, the
correlation of the two halves over defenders (weighted by defensive possessions) and what it implies for a whole
season (2r / (1 + r)); then the correlation of a defender's whole-season numbers in one season and the next.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/39_measure_reliability.py
"""
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wd  # noqa: E402

from openrapm.commands.console import one_thread, use_utf8  # noqa: E402

floor = importlib.import_module("30_floor_or_assignment")
TRAITS = ("guarded", "faced", "assignment")


def traits_of(pairs: pd.DataFrame, stints: pd.DataFrame, creation: pd.Series) -> pd.DataFrame:
    """player_id -> guarded, faced, assignment from the given games' pairs and stints."""
    value = pairs.attacker_id.map(creation).to_numpy(float)
    ok = np.isfinite(value)
    sums = pd.DataFrame({"player_id": pairs.defender_id.to_numpy()[ok], "top": (value * pairs.poss.to_numpy(float))[ok],
                         "bottom": pairs.poss.to_numpy(float)[ok]}).groupby("player_id").sum()
    out = pd.DataFrame({"guarded": sums.top / sums.bottom})
    out["faced"] = floor.faced_of(stints, creation).reindex(out.index)
    out["assignment"] = out.guarded - out.faced
    return out


def weighted_sd(values, weight) -> float:
    values, weight = np.asarray(values, dtype=float), np.asarray(weight, dtype=float)
    keep = np.isfinite(values) & (weight > 0)
    mean = np.average(values[keep], weights=weight[keep])
    return float(np.sqrt(np.average((values[keep] - mean) ** 2, weights=weight[keep])))


def main() -> int:
    use_utf8()
    one_thread()
    wd.low_priority()
    halves, whole = [], {}
    for season in range(2018, 2027):
        players = wd.player_seasons(season)
        creation = players.self_creation.astype(float)
        regulars = players.index[players.poss_def >= 1000]
        weight = players.poss_def.reindex(regulars).to_numpy(float)
        pairs, stints = wd.game_matchups(season), floor.season_stints(season)
        order = {game: k for k, game in enumerate(sorted(pairs.game_id.unique()))}
        half_of_pair = pairs.game_id.map(order).to_numpy() % 2
        half_of_stint = stints.game_id.map(order)
        parts = [traits_of(pairs[half_of_pair == h], stints[half_of_stint % 2 == h], creation).reindex(regulars)
                 for h in (0, 1)]
        row = {"season": season, "defenders": len(regulars)}
        for trait in TRAITS:
            r = wd.weighted_corr(parts[0][trait].to_numpy(float), parts[1][trait].to_numpy(float), weight)
            row[f"{trait}_halves"] = r
            row[f"{trait}_season"] = 2 * r / (1 + r)
        whole[season] = traits_of(pairs, stints, creation).reindex(regulars).assign(weight=weight)
        row["sd_guarded"] = weighted_sd(whole[season].guarded, weight)
        row["sd_assignment"] = weighted_sd(whole[season].assignment, weight)
        halves.append(row)
        print(f"{season} done", flush=True)
    table = pd.DataFrame(halves)
    print(table.round(3).to_string(index=False))
    print("mean over seasons")
    print(table.drop(columns=["season"]).mean().round(3).to_string())
    rows = []
    for season in range(2018, 2026):
        both = whole[season].join(whole[season + 1], lsuffix="_a", rsuffix="_b", how="inner")
        w = np.minimum(both.weight_a, both.weight_b).to_numpy(float)
        rows.append({"season": season, "next": season + 1, "defenders": len(both),
                     **{trait: wd.weighted_corr(both[f"{trait}_a"].to_numpy(float),
                                                both[f"{trait}_b"].to_numpy(float), w) for trait in TRAITS}})
    yearly = pd.DataFrame(rows)
    print("the same defender, one season and the next")
    print(yearly.round(3).to_string(index=False))
    print(yearly[list(TRAITS)].mean().round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
