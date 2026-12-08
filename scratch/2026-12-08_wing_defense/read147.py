"""Read-only: experiment 147's within-season test against the rule registered in notes/DECISIONS.md, "Experiment 147".
The rule: 2017-2026 better by 2 standard errors or more, 2018-2026 better in 7 or more of its 9 seasons, and 1997-2006
and 2007-2016 not worse by more than the noise control reads there.  Check 151's files are
outputs/csv/wowy_<name>_eras.csv (one row an era and system, the shipped stage on every stint) and
outputs/csv/wowy_<name>_seasons.csv (each system's error by season).
    .venv/Scripts/python scratch/2026-12-08_wing_defense/read147.py [--name wing147] [--ref rd143]
"""
import argparse

import numpy as np
import pandas as pd

pd.set_option("display.width", 200)


def main() -> None:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--name", default="wing147")
    parser.add_argument("--ref", default="rd143")
    args = parser.parse_args()
    eras = pd.read_csv(f"outputs/csv/wowy_{args.name}_eras.csv")
    eras = eras[(eras.stage == "step4") & (eras.slice == "all")]
    print("the within-season test by era, the shipped stage on every stint; below 0 is better")
    print(eras[["system", "era", "mean_change", "se", "z", "z_newey_west", "seasons_better", "seasons"]]
          .round(4).to_string(index=False))
    seasons = pd.read_csv(f"outputs/csv/wowy_{args.name}_seasons.csv")
    seasons = seasons[(seasons.stage == "step4") & (seasons.slice == "all")]
    error = seasons.pivot(index="season", columns="system", values="error")
    noise = f"noise_{args.ref}"
    change = pd.DataFrame({"candidate": error[args.name] - error[args.ref], "noise control": error[noise] - error[args.ref]})
    print("\nchange in the error by season, 2017-2026")
    print(change.loc[2017:].round(4).to_string())
    rows = []
    for label, first, last in (("1997-2017", 1997, 2017), ("2018-2026", 2018, 2026), ("2017-2026", 2017, 2026)):
        for system in change.columns:
            part = change.loc[first:last, system]
            se = part.std(ddof=1) / np.sqrt(len(part))
            rows.append({"seasons": label, "system": system, "mean change": part.mean(), "standard error": se,
                         "in standard errors": part.mean() / se, "seasons better": int((part < 0).sum()),
                         "of": len(part)})
    print("\nthe seasons that have the matchup tables against those that do not")
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    mine = eras[eras.system == args.name].set_index("era")
    control = eras[eras.system == noise].set_index("era")
    late = mine.loc["2017-2026"]
    better = int((change.loc[2018:2026, "candidate"] < 0).sum())
    print("\nthe registered rule")
    print(f"  2017-2026 better by 2 standard errors or more: {late.mean_change:+.4f}, {late.z:+.2f} standard errors, "
          f"{'yes' if late.z <= -2 else 'NO'}")
    print(f"  2018-2026 better in 7 or more of its 9 seasons: {better} of 9, {'yes' if better >= 7 else 'NO'}")
    for era in ("1997-2006", "2007-2016"):
        worst = abs(float(control.loc[era].mean_change))
        got = float(mine.loc[era].mean_change)
        print(f"  {era} not worse by more than the noise control's {worst:.4f}: {got:+.4f}, "
              f"{'yes' if got <= worst else 'NO'}")


if __name__ == "__main__":
    main()
