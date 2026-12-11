"""Read-only: experiment 151's rule (notes/DECISIONS.md, "Experiment 151", readings 1 and 2), from check 151's seasons
file of the four arms, oncourt150 and wing149 (outputs/csv/wowy_est151_seasons.csv).

At the shipped stage (step 4, every stint), each season's error less another build's, below 0 better, by era and over
30 seasons: each arm against oncourt150, each arm against its shuffled copy, and against wing149.  Then the rule: an
arm counts if it beats oncourt150 in every era by more than its copy does.  Then the share of the removal's cost
back: the arm's change against oncourt150 over oncourt150's against wing149.

    .venv/Scripts/python -I scratch/2026-12-10_body_estimate/pairs151.py [TAG]
"""
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 220)
ERAS = (("1997-2006", 1997, 2006), ("2007-2016", 2007, 2016), ("2017-2026", 2017, 2026), ("all 30", 1997, 2026))
ARMS = {"est151p": "est151s", "est151a": "est151as"}
WHERE = {"est151p": "the box-score prior", "est151s": "the box-score prior, shuffled",
         "est151a": "Box Adj", "est151as": "Box Adj, shuffled"}


def change(errors: pd.DataFrame, system: str, reference: str) -> list:
    """By era: the mean of the season's error less the reference's, its standard error, seasons better, of."""
    diff = (errors[system] - errors[reference]).dropna()
    out = []
    for era, first, last in ERAS:
        part = diff[(diff.index >= first) & (diff.index <= last)]
        se = part.std(ddof=1) / np.sqrt(len(part)) if len(part) > 1 else np.nan
        out.append({"era": era, "mean change": part.mean(), "standard error": se,
                    "seasons better": int((part < 0).sum()), "of": len(part)})
    return out


def main() -> int:
    tag = sys.argv[1] if len(sys.argv) > 1 else "est151"
    seasons = pd.read_csv(f"outputs/csv/wowy_{tag}_seasons.csv")
    shipped = seasons[(seasons.stage == "step4") & (seasons.slice == "all")]
    errors = shipped.pivot(index="season", columns="system", values="error")
    rows = []
    for system in ("est151p", "est151s", "est151a", "est151as", "wing149"):
        for record in change(errors, system, "oncourt150"):
            rows.append({"build": system, "against": "oncourt150", **record})
    for arm, copy in ARMS.items():
        for record in change(errors, arm, copy):
            rows.append({"build": arm, "against": copy, **record})
    for system in ("est151p", "est151a", "oncourt150"):
        for record in change(errors, system, "wing149"):
            rows.append({"build": system, "against": "wing149", **record})
    table = pd.DataFrame(rows)
    print("the shipped stage, every stint: the season's error less the other build's, below 0 better")
    print(table.round(4).to_string(index=False))

    cost = table[(table.build == "oncourt150") & (table.against == "wing149")].set_index("era")["mean change"]
    print("\nthe rule: better than oncourt150 in every era, by more than the shuffled copy is")
    for arm, copy in ARMS.items():
        own = table[(table.build == arm) & (table.against == "oncourt150")].set_index("era")["mean change"]
        theirs = table[(table.build == copy) & (table.against == "oncourt150")].set_index("era")["mean change"]
        eras = [era for era, _, _ in ERAS[:3]]
        better = all(own[era] < 0 for era in eras)
        beyond = all(own[era] < theirs[era] for era in eras)
        back = {era: -own[era] / cost[era] if cost[era] else np.nan for era in own.index}
        print(f"{arm}, the estimate in {WHERE[arm]}: better than oncourt150 in every era {better}; by more than its copy "
              f"in every era {beyond}; counts {better and beyond}")
        print("   share of the removal's cost back, by era: "
              + ", ".join(f"{era} {back[era]:.0%}" for era in own.index))
    return 0


if __name__ == "__main__":
    sys.exit(main())
