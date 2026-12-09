"""Experiment 149, reading 1 (notes/DECISIONS.md, "Experiment 149"): Box Adj's two matchup inputs over whole seasons,
as experiment 147 built them against padded for a player of few matchup possessions (config key
`matchup_defence_few_possessions`), each season 2018-2026 from every game of the season.

For each season and setting: the pad k of each input and the group pad (read from the calls themselves), then, by
defensive possessions, the group's mean and spread of each input in the regulars' standard deviations around the
regulars' mean.  Then a regular's inputs under the two settings: the correlation and the largest change in his
standard deviations; and harder cover with a pad k of 0, which is the change of weighting alone.  The as-built numbers
are checked against experiment 148's side panel, which holds Box Adj's own read.

Writes outputs/wing149/inputs.parquet (season, player_id, poss_def, the two inputs under each setting) and
outputs/csv/inputs149_groups.csv.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/inputs149.py [--seasons 2018-2026]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from openrapm.commands.build import season_lineup_rows
from openrapm.data import matchups
from openrapm.data.config import load_config
from openrapm.features import CREATION, add_features
from openrapm.second_prior import GUARDED_OVER_FACED as COVER
from openrapm.second_prior import TURNOVERS_FORCED as FORCED

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 400)
ROOT = Path(__file__).resolve().parents[2]
GROUPS = [(0, 20, "20 or fewer"), (20, 99.999, "21 to 99"), (99.999, 299.999, "100 to 299"),
          (299.999, 999.999, "300 to 999"), (999.999, np.inf, "1,000 or more")]
SEEN = {}


def recorded(name: str, function):
    """`function` with each call's answer kept in SEEN[name], in call order."""
    def inner(*args, **kwargs):
        out = function(*args, **kwargs)
        SEEN.setdefault(name, []).append(float(np.asarray(out).ravel()[0]))
        return out
    return inner


def group_of(poss: pd.Series) -> pd.Series:
    out = pd.Series("", index=poss.index, dtype=object)
    for low, high, label in GROUPS:
        out[(poss > low) & (poss <= high)] = label
    return out


def groups(frame: pd.DataFrame, suffix: str) -> list:
    regular = frame[frame["poss_def"] >= 1000]
    rows = []
    for _, _, label in GROUPS:
        part = frame[frame["group"] == label]
        record = {"group": label, "players": len(part)}
        for name, short in ((COVER, "cover"), (FORCED, "forced")):
            column = f"{name}{suffix}"
            sd, mean = regular[column].std(), regular[column].mean()
            record[f"{short} mean"] = (part[column].mean() - mean) / sd
            record[f"{short} spread"] = part[column].std() / sd
        rows.append(record)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--seasons", default="2018-2026")
    args = parser.parse_args()
    first, last = (int(part) for part in args.seasons.split("-"))
    cfg = load_config()
    panel = pd.read_parquet(ROOT / "outputs" / "season_panel.parquet")
    side = pd.read_parquet(ROOT / "outputs" / "prior148" / "season_panel.parquet",
                           columns=["season", "player_id", "side", COVER, FORCED])
    side = side[side["side"] == "D"].drop_duplicates(["season", "player_id"])
    matchups.split_half_k = recorded("k", matchups.split_half_k)
    matchups.group_k = recorded("group", matchups.group_k)
    frames, table = [], []
    for season in range(first, last + 1):
        rows = panel[panel["season"] == season]
        offence = rows[(rows["side"] == "O") & (rows["possessions"] > 0)]
        poss = rows[rows["side"] == "D"].drop_duplicates("player_id").set_index("player_id")["possessions"]
        stints = season_lineup_rows(cfg, season)
        SEEN.clear()
        built = matchups.matchup_defence_inputs(cfg, season, stints, offence)
        k_built = list(SEEN.get("k", []))
        SEEN.clear()
        padded = matchups.matchup_defence_inputs({**cfg, "matchup_defence_few_possessions": "padded"}, season, stints,
                                                 offence)
        k_padded, k_group = list(SEEN.get("k", [])), list(SEEN.get("group", []))
        # harder cover with a pad k of 0: the change of weighting alone
        game = stints["game_id"].astype(str)
        pairs, read = matchups.matchup_pairs(cfg, season, set(game), turnovers=True)
        creation_rows = offence.drop_duplicates("player_id")
        if CREATION[0] not in creation_rows.columns:
            creation_rows = add_features(creation_rows.copy(), CREATION)
        creation = creation_rows.set_index("player_id")[CREATION[0]].astype(float)
        counted = matchups.guarded_over_faced(pairs, stints[game.isin(read).to_numpy()], creation, pad=0.0)
        frame = pd.DataFrame({"poss_def": poss}).join(built.add_suffix("_built"), how="left")
        frame = frame.join(padded.add_suffix("_padded"), how="left").join(counted.rename(f"{COVER}_counted"))
        frame = frame[frame["poss_def"] > 0].reset_index().rename(columns={"index": "player_id"})
        frame.insert(0, "season", season)
        frame["group"] = group_of(frame["poss_def"])
        mine = frame.merge(side[side["season"] == season], on=["season", "player_id"], how="inner")
        gap = {name: float(np.nanmax(np.abs(mine[f"{name}_built"] - mine[name]))) for name in (COVER, FORCED)}
        regular = frame[frame["poss_def"] >= 1000]
        line = [f"{season}: {len(frame)} players, {int(frame[f'{COVER}_padded'].notna().sum())} with a padded cover",
                f"pad k as built: turnovers {k_built[0]:.0f}" if k_built else "pad k as built: none",
                f"padded: cover {k_padded[0]:.1f}, turnovers {k_padded[1]:.0f}; group pad cover {k_group[0]:.0f}, "
                f"turnovers {k_group[1]:.0f}",
                f"as built against the side panel: largest gap cover {gap[COVER]:.2g}, turnovers {gap[FORCED]:.2g}"]
        print("; ".join(line))
        for name, short in ((COVER, "cover"), (FORCED, "turnovers")):
            sd = regular[f"{name}_built"].std()
            change = (regular[f"{name}_padded"] - regular[f"{name}_built"]) / sd
            text = (f"  regulars, {short}: correlation {regular[f'{name}_padded'].corr(regular[f'{name}_built']):.5f}, "
                    f"largest change {change.abs().max():.3f} sd, mean change {change.mean():+.3f} sd")
            if name == COVER:
                weighting = (regular[f"{COVER}_counted"] - regular[f"{COVER}_built"]) / sd
                text += f"; of which the weighting alone, largest {weighting.abs().max():.3f} sd"
            print(text)
        for suffix, label in (("_built", "as built"), ("_padded", "padded")):
            for record in groups(frame, suffix):
                table.append({"season": season, "setting": label, **record})
        frames.append(frame)
    out = pd.concat(frames, ignore_index=True)
    (ROOT / "outputs" / "wing149").mkdir(parents=True, exist_ok=True)
    out.to_parquet(ROOT / "outputs" / "wing149" / "inputs.parquet", index=False)
    table = pd.DataFrame(table)
    table.to_csv(ROOT / "outputs" / "csv" / "inputs149_groups.csv", index=False)
    lowest = table[table["group"] == "20 or fewer"].pivot(index="season", columns="setting",
                                                          values=["players", "forced mean", "cover spread"])
    print("\nthe 20-or-fewer group, in the regulars' standard deviations")
    print(lowest.round(2).to_string())
    padded_low = table[(table["group"] == "20 or fewer") & (table["setting"] == "padded")]
    print(f"\nreading 1: mean turnovers forced within 1 sd in {int((padded_low['forced mean'].abs() <= 1).sum())} of "
          f"{len(padded_low)} seasons; spread of harder cover at most the regulars' in "
          f"{int((padded_low['cover spread'] <= 1).sum())} of {len(padded_low)}")
    pooled = (table.groupby(["setting", "group"], sort=False)[["players", "cover mean", "cover spread", "forced mean",
                                                                "forced spread"]]
              .agg({"players": "sum", "cover mean": "mean", "cover spread": "mean", "forced mean": "mean",
                    "forced spread": "mean"}))
    print("\nmean over the seasons")
    print(pooled.round(2).to_string())


if __name__ == "__main__":
    main()
