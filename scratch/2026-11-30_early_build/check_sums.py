"""Read-only: the package's season-so-far sums (`openrapm early-columns`, outputs/early_columns/<tag>/) against the
read's (outputs/direct/early/sums4_<folds>/, scratch/2026-11-25_closest_defender/early/early_sums.py --fourth) on the
columns both hold: the two fitted parts, each end's line inputs and its missed-games gap.  Also the within layer
against the one the read used.

    python scratch/2026-11-30_early_build/check_sums.py [--tag rd143_so_far] [--seasons 2016]
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd

from openrapm import second_prior
from openrapm.data.config import load_config, resolve
from openrapm.data.second_prior_files import early_directory, read_run

sys.stdout.reconfigure(encoding="utf-8")
parser = argparse.ArgumentParser()
parser.add_argument("--tag", default="rd143_so_far")
parser.add_argument("--seasons", default="")
args = parser.parse_args()
cfg = load_config()
out = resolve(cfg, "outputs")
directory = early_directory(cfg, args.tag)
record = read_run(directory)
names = list(second_prior.INPUT_SETS["context_types_no_age_team_zones_defence_only_centred"])
assert record["inputs"] == names
meta = json.loads((out / "direct" / "early" / "names4.json").read_text())
at = {name: i for i, name in enumerate(meta["names"])}
theirs = np.array([at["O:fitted"], at["D:fitted"], *[at[f"O:{n}"] for n in names], at["O:gap"],
                   *[at[f"D:{n}"] for n in names], at["D:gap"]])
seasons = [int(s) for s in args.seasons.split(",")] if args.seasons else record["seasons"]
worst = {"Q": 0.0, "c": 0.0, "yy": 0.0, "sw": 0.0, "share": 0.0}
for folds in record["folds"]:
    for season in seasons:
        mine = np.load(directory / f"sums_{folds}_{season}.npz")
        read = np.load(out / "direct" / "early" / f"sums4_{folds}" / f"season_{season}.npz")
        q = read["Q"][np.ix_(theirs, theirs)]
        worst["Q"] = max(worst["Q"], float(np.max(np.abs(mine["Q"] - q)) / np.max(np.abs(q))))
        worst["c"] = max(worst["c"], float(np.max(np.abs(mine["c"] - read["c"][theirs])) / np.max(np.abs(read["c"]))))
        worst["yy"] = max(worst["yy"], abs(float(mine["yy"]) - float(read["yy"])) / float(read["yy"]))
        worst["sw"] = max(worst["sw"], abs(float(mine["sw"]) - float(read["sw"])) / float(read["sw"]))
        worst["share"] = max(worst["share"], abs(float(mine["share"]) - float(read["season_share"])))
print(f"{len(record['folds'])} fold sets x {len(seasons)} seasons, largest relative gap to the read's sums: "
      + ", ".join(f"{key} {value:.1e}" for key, value in worst.items()))
mine = pd.read_csv(directory / "within.csv").set_index("season")
read = pd.read_csv(out / "direct" / "looks_held" / "within.csv").set_index("season")
columns = [c for c in mine.columns if c in read.columns]
gap = float((mine[columns] - read.loc[mine.index, columns]).abs().max().max())
print(f"the within layer against the read's, {len(mine)} seasons, columns {columns}: largest gap {gap:.1e}")
