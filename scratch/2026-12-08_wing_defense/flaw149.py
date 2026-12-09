"""Read-only: the two matchup inputs of Box Adj by how much a player played, each season 2018-2026, from the side
panel of experiment 148 (`outputs/prior148/season_panel.parquet`, whose two columns are Box Adj's own read of a whole
season).  For each group of defensive possessions: players, the mean and the spread of each input, and both in the
regulars' standard deviations.  Then the players the Box Adj arm `wing147b` moved most among those under 100.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/flaw149.py [--panel outputs/prior148/season_panel.parquet]
"""
import argparse
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 400)
COVER = "attackers_guarded_self_creation_over_faced_per100"
FORCED = "matchup_turnovers_forced_per100"
GROUPS = [(0, 20, "20 or fewer"), (20, 100, "21 to 99"), (100, 300, "100 to 299"), (300, 1000, "300 to 999"),
          (1000, np.inf, "1,000 or more")]


def group_of(poss: pd.Series) -> pd.Series:
    out = pd.Series("", index=poss.index, dtype=object)
    for low, high, label in GROUPS:
        out[(poss > low) & (poss <= high)] = label
    out[poss >= 1000] = "1,000 or more"
    return out


def main() -> None:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--panel", default="outputs/prior148/season_panel.parquet")
    parser.add_argument("--arm", default="wing147b")
    args = parser.parse_args()
    panel = pd.read_parquet(args.panel)
    side = panel[panel["side"] == "D"] if "side" in panel.columns else panel
    poss = "possessions"
    side = side[(side["season"] >= 2018) & (side["season"] <= 2026)].drop_duplicates(["season", "player_id"])
    side = side[["season", "player_id", poss, COVER, FORCED]].rename(columns={poss: "poss_def"})
    side["group"] = group_of(side["poss_def"])
    rows = []
    for season, frame in side.groupby("season"):
        regular = frame[frame["poss_def"] >= 1000]
        sd = {name: regular[name].std() for name in (COVER, FORCED)}
        mean = {name: regular[name].mean() for name in (COVER, FORCED)}
        for _, _, label in GROUPS:
            part = frame[frame["group"] == label]
            record = {"season": season, "group": label, "players": len(part),
                      "with inputs": int(part[COVER].notna().sum())}
            for name, short in ((COVER, "cover"), (FORCED, "forced")):
                record[f"{short} mean"] = part[name].mean()
                record[f"{short} sd"] = part[name].std()
                record[f"{short} mean in regulars' sd"] = (part[name].mean() - mean[name]) / sd[name]
                record[f"{short} sd in regulars' sd"] = part[name].std() / sd[name]
            rows.append(record)
    table = pd.DataFrame(rows)
    print(table.round(2).to_string(index=False))
    pooled = (table.groupby("group", sort=False)
              .agg(**{"players": ("players", "sum"),
                      "cover mean in regulars' sd": ("cover mean in regulars' sd", "mean"),
                      "cover sd in regulars' sd": ("cover sd in regulars' sd", "mean"),
                      "forced mean in regulars' sd": ("forced mean in regulars' sd", "mean"),
                      "forced sd in regulars' sd": ("forced sd in regulars' sd", "mean")}))
    print("\nmean over the nine seasons")
    print(pooled.round(2).to_string())

    ratings = pd.read_parquet(f"outputs/season_ratings_{args.arm}.parquet")
    today = pd.read_parquet("outputs/season_ratings_rd143.parquet")
    both = ratings[["season", "player_id", "rating_def"]].merge(
        today[["season", "player_id", "rating_def"] + [c for c in ("player_name",) if c in today.columns]],
        on=["season", "player_id"], suffixes=("", "_today"))
    both = both[(both["season"] >= 2018) & (both["season"] <= 2026)]
    both["move"] = both["rating_def"] - both["rating_def_today"]
    both = both.merge(side, on=["season", "player_id"], how="left")
    if "player_name" not in both.columns:
        from openrapm.data.config import load_config
        from openrapm.data.ingest import load_players
        both["player_name"] = both["player_id"].map(load_players(load_config()).set_index("player_id")["player_name"])
    small = both[both["poss_def"] < 100].copy()
    regular = side[side["poss_def"] >= 1000].groupby("season")[[COVER, FORCED]].agg(["mean", "std"])
    for name, short in ((COVER, "cover"), (FORCED, "forced")):
        small[f"{short} in sd"] = ((small[name] - small["season"].map(regular[(name, "mean")]))
                                   / small["season"].map(regular[(name, "std")]))
    print(f"\n{args.arm}: the 25 largest moves on defense among {len(small)} player-seasons under 100 defensive "
          f"possessions")
    show = ["season", "player_name", "poss_def", "move", COVER, FORCED, "cover in sd", "forced in sd"]
    print(small.reindex(small["move"].abs().sort_values(ascending=False).index)[show].head(25).round(2)
          .to_string(index=False))
    fit = small.dropna(subset=["cover in sd", "forced in sd", "move"])
    design = np.c_[np.ones(len(fit)), fit["cover in sd"], fit["forced in sd"]]
    coef, *_ = np.linalg.lstsq(design, fit["move"].to_numpy(), rcond=None)
    pred = design @ coef
    print(f"\nmove ~ {coef[0]:+.3f} {coef[1]:+.3f} x cover in sd {coef[2]:+.3f} x forced in sd; "
          f"R2 {1 - ((fit['move'] - pred) ** 2).sum() / ((fit['move'] - fit['move'].mean()) ** 2).sum():.3f}; "
          f"n {len(fit)}")
    for name in ("cover in sd", "forced in sd"):
        print(f"  {name}: mean {fit[name].mean():+.2f}, sd {fit[name].std():.2f}, "
              f"mean abs contribution {np.abs(coef[1 if name.startswith('cover') else 2] * fit[name]).mean():.3f}")


if __name__ == "__main__":
    main()
