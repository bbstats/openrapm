"""Review 2, probe 2: the tables from outputs/wing_defense/review2/p2_seasons.csv."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rv  # noqa: E402

pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 600)


def se(v) -> float:
    v = np.asarray(v, float)
    return float(v.std(ddof=1) / np.sqrt(len(v)))


def main() -> int:
    frame = pd.read_csv(rv.OUT / "p2_seasons.csv")
    every = frame[frame.stints == "every stint"]
    # 1. the study's own numbers
    study = pd.read_csv(rv.wd.OUT / "floor_or_assignment_nine_seasons.csv")
    study = study[(study.stage == "shipped") & (study.model == "assignment alone")]
    mine = every[every.model == "assignment alone"]
    joined = mine.merge(study, on=["season", "run", "end"], suffixes=("", "_study"))
    print(f"1. replication of 'assignment alone': largest gap to the study's season values "
          f"{(joined.value - joined.value_study).abs().max():.6f} over {len(joined)} numbers")

    # 2. the total
    print("\n2. the total: offense + defense of the same joint fit, a season at a time")
    for model, trait in (("assignment alone", "a"), ("guarded alone", "g"), ("beside everything", "a"),
                         ("beside own role", "a"), ("beside position", "a")):
        for run in ("width free", "own width"):
            part = every[(every.model == model) & (every.trait == trait) & (every.run == run)]
            wide = part.pivot(index="season", columns="end", values="value")
            total = wide.offense + wide.defense
            corr = np.corrcoef(wide.offense, wide.defense)[0, 1]
            print(f"  {model:>20} {trait} {run:>10}: defense {wide.defense.mean():+.3f} se {se(wide.defense):.3f} | "
                  f"offense {wide.offense.mean():+.3f} se {se(wide.offense):.3f} | total {total.mean():+.3f} "
                  f"se {se(total):.3f}, above 0 in {(total > 0).sum()} of {len(total)} | season correlation of the two "
                  f"ends {corr:+.2f}")
            if model == "assignment alone" and run == "width free":
                print("      seasons, total:", " ".join(f"{s}:{v:+.2f}" for s, v in total.items()))
    for model in ("total constrained", "guarded total constrained"):
        for run in ("width free", "own width"):
            part = every[(every.model == model) & (every.run == run)].sort_values("season")
            v = 2 * part.value.to_numpy()
            print(f"  {model:>26} {run:>10}: twice the one coefficient {v.mean():+.3f} se {se(v):.3f}, above 0 in "
                  f"{(v > 0).sum()} of {len(v)}")

    # 3. every model
    rest = every[~every.model.str.startswith("drop team")]
    table = rv.across(rest, ["run", "model", "trait", "end"])
    for run in ("width free", "own width"):
        for end in ("defense", "offense"):
            shown = table[(table.run == run) & (table.end == end)].drop(columns=["run", "end"])
            print(f"\n3. {end}, {run}: positive = better than rated")
            print(shown.round(3).to_string(index=False))

    # 4. stint filters
    print("\n4. stint filters")
    filtered = rv.across(frame[frame.model.isin(["assignment alone", "top or bottom"])],
                         ["stints", "run", "model", "trait", "end"])
    print(filtered[filtered.run == "width free"].round(3).to_string(index=False))

    # 5. one team's stints dropped at a time
    print("\n5. one team's stints dropped at a time (width free)")
    drops = every[every.model.str.startswith("drop team") & (every.run == "width free")].copy()
    drops["team"] = drops.model.str.split("::").str[1].astype("int64")
    base = every[(every.model == "assignment alone") & (every.run == "width free")].set_index(["season", "end"]).value
    for end in ("defense", "offense"):
        part = drops[drops.end == end]
        by_team = part.groupby("team").value.agg(["mean", "count"])
        full = base.xs(end, level="end")
        print(f"  {end}: all teams {full.mean():+.3f}; with one franchise dropped in every season: lowest "
              f"{by_team['mean'].min():+.3f} (team {by_team['mean'].idxmin()}), highest {by_team['mean'].max():+.3f} "
              f"(team {by_team['mean'].idxmax()})")
        # delete-one-team-season jackknife of the nine-season mean
        influence = []
        for season, group in part.groupby("season"):
            n = len(group)
            pseudo = n * full.loc[season] - (n - 1) * group.value.to_numpy()
            influence.append(pseudo.var(ddof=1) / n)
        jack = np.sqrt(np.sum(influence)) / len(influence)
        worst = part.assign(shift=part.value - part.season.map(full)).sort_values("shift")
        print(f"     delete-one-team jackknife standard error of the nine-season mean {jack:.3f}; the season spread "
              f"gives {se(full):.3f}")
        print("     largest single team-season pulls on its own season's lean:",
              ", ".join(f"{int(r.season)}/{int(r.team) % 100}: {-r['shift']:+.3f}" for _, r in
                        pd.concat([worst.head(3), worst.tail(3)]).iterrows()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
