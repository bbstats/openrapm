"""Read-only: how the box-score prior's defensive booster uses experiment 148's two matchup inputs, from the saved
boosters (outputs/prior_models_<arm>.pkl, written by `openrapm rate --save-models`), and what a regular's move on
defense is worth per standard deviation of each input in each arm.

  1. per rated season, the defensive booster fitted on every training player: each input's splits and its share of
     the booster's gain, with its place among the booster's columns, and the number of leaves whose straight line
     carries it; the same for the control's shuffled copies
  2. regulars of 2018-2026 (1,000 or more defensive possessions): each arm's move on defense against today's regressed
     on the two inputs together, each in standard deviations among those regulars

    .venv/Scripts/python scratch/2026-12-08_wing_defense/importance148.py [--arms prior148,prior148p]
Writes outputs/csv/importance148.csv and outputs/csv/slopes148.csv.
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 200)

INPUTS = ["attackers_guarded_self_creation_over_faced_per100", "matchup_turnovers_forced_per100"]
SHORT = {INPUTS[0]: "harder cover", INPUTS[1]: "turnovers forced", f"{INPUTS[0]}_shuffled": "harder cover, shuffled",
         f"{INPUTS[1]}_shuffled": "turnovers forced, shuffled"}
SEASONS = list(range(2018, 2027))
REGULAR = 1000


def booster_rows(arm: str) -> list:
    models = pickle.load(open(OUT / f"prior_models_{arm}.pkl", "rb"))
    rows = []
    for season in SEASONS:
        side = models[season]["D"]
        names = list(side["model_feats"])
        # the booster fitted on every training player, then the ten fitted on a draw of the players each
        fitted = [side["full"], *[bag["full"] for bag in side.get("bags", [])]]
        gain = pd.Series(0.0, index=names)
        splits = pd.Series(0.0, index=names)
        leaves = pd.Series(0.0, index=names)
        total_leaves = 0

        def walk(node):
            nonlocal total_leaves
            if "left_child" not in node:
                total_leaves += 1
                for k in node.get("leaf_features", []):
                    leaves[names[k]] += 1
                return
            walk(node["left_child"])
            walk(node["right_child"])
        for model in fitted:
            booster = model.booster_
            assert booster.num_feature() == len(names), (season, booster.num_feature(), len(names))
            gain += booster.feature_importance(importance_type="gain")
            splits += booster.feature_importance(importance_type="split")
            for tree in booster.dump_model()["tree_info"]:
                walk(tree["tree_structure"])
        place = gain.rank(ascending=False, method="min")
        for name in names:
            if name in SHORT:
                rows.append({"arm": arm, "season": season, "input": SHORT[name], "columns": len(names),
                             "boosters": len(fitted), "splits": int(splits[name]), "all splits": int(splits.sum()),
                             "share of gain": gain[name] / gain.sum(), "place by gain": int(place[name]),
                             "leaves with it in the line": int(leaves[name]), "leaves": total_leaves})
        top = gain.sort_values(ascending=False)
        rows.append({"arm": arm, "season": season, "input": "largest: " + top.index[0], "columns": len(names),
                     "boosters": len(fitted), "splits": int(splits[top.index[0]]), "all splits": int(splits.sum()),
                     "share of gain": top.iloc[0] / gain.sum(), "place by gain": 1,
                     "leaves with it in the line": int(leaves[top.index[0]]), "leaves": total_leaves})
        for name in names:
            EVERY.append({"arm": arm, "season": season, "column": name, "share of splits": splits[name] / splits.sum(),
                          "share of gain": gain[name] / gain.sum(), "place by gain": int(place[name]),
                          "share of leaves with it in the line": leaves[name] / total_leaves})
    return rows


EVERY = []          # every column of every rated season's defensive boosters, filled by booster_rows


def slopes() -> pd.DataFrame:
    today = pd.read_parquet(OUT / "season_ratings_rd143.parquet")
    today = today[today.season.isin(SEASONS) & (today.poss_def >= REGULAR)].set_index(["season", "player_id"])
    panel = pd.read_parquet(OUT / "prior148" / "season_panel.parquet", columns=["season", "player_id", "side", *INPUTS])
    panel = panel[panel.side == "D"].set_index(["season", "player_id"])[INPUTS]
    frame = today[["rating_def", "prior_def", "u_def"]].join(panel).dropna()
    z = (frame[INPUTS] - frame[INPUTS].mean()) / frame[INPUTS].std()
    design = np.column_stack([np.ones(len(z)), z.to_numpy()])
    rows = []
    for arm, label in (("wing147b", "Box Adj arm"), ("prior148", "prior arm"), ("prior148p", "prior arm's control")):
        path = OUT / f"season_ratings_{arm}.parquet"
        if not path.exists():
            continue
        table = pd.read_parquet(path).set_index(["season", "player_id"]).reindex(frame.index)
        for column, what in (("rating_def", "rating"), ("prior_def", "prior part"), ("u_def", "games' part")):
            move = (table[column] - frame[column]).to_numpy()
            beta, *_ = np.linalg.lstsq(design, move, rcond=None)
            fitted = design @ beta
            rows.append({"arm": label, "part": what, "regulars": len(move),
                         "per standard deviation of harder cover": beta[1],
                         "per standard deviation of turnovers forced": beta[2],
                         "share of the move's variance the two explain": 1 - ((move - fitted) ** 2).sum()
                         / ((move - move.mean()) ** 2).sum()})
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--arms", default="prior148,prior148p")
    args = parser.parse_args()
    rows = []
    for arm in args.arms.split(","):
        if (OUT / f"prior_models_{arm}.pkl").exists():
            rows += booster_rows(arm)
        else:
            print(f"prior_models_{arm}.pkl is not on disk")
    if rows:
        table = pd.DataFrame(rows)
        table.to_csv(OUT / "csv" / "importance148.csv", index=False)
        print("=== 1. the defensive booster's use of the inputs, by rated season ===")
        print(table.round(4).to_string(index=False))
        print("\nmean over the seasons:")
        named = table[~table.input.str.startswith("largest")]
        print(named.groupby(["arm", "input"])[["splits", "all splits", "share of gain", "place by gain",
                                               "leaves with it in the line", "leaves"]].mean().round(4).to_string())
        every = pd.DataFrame(EVERY)
        every.to_csv(OUT / "csv" / "importance148_all.csv", index=False)
        print("\nevery column of the defensive booster, the mean over the rated seasons 2018-2026:")
        mean = every.groupby(["arm", "column"])[["share of gain", "share of splits", "place by gain",
                                                 "share of leaves with it in the line"]].mean()
        print(mean.sort_values(["arm", "share of gain"], ascending=[True, False]).round(4).to_string())
    table = slopes()
    if len(table):
        table.to_csv(OUT / "csv" / "slopes148.csv", index=False)
        print("\n=== 2. a regular's move on defense per standard deviation of each input, both in one regression ===")
        print(table.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
