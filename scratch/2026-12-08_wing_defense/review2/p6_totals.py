"""Review 2, probe 6: offense + defense for the top and for the bottom apart, from the seasons' numbers of probes 2,
3 and 5 (no new fit).  Positive = better than rated.  For a_neg the trait is below 0, so a player one standard
deviation BELOW the mean is better than rated by MINUS the number shown."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rv  # noqa: E402


def line(frame: pd.DataFrame, label: str) -> None:
    wide = frame.pivot(index="season", columns="end", values="value")
    total = wide.offense + wide.defense
    se = lambda v: v.std(ddof=1) / np.sqrt(len(v))      # noqa: E731
    print(f"  {label:<62} defense {wide.defense.mean():+.3f} se {se(wide.defense):.3f} | offense "
          f"{wide.offense.mean():+.3f} se {se(wide.offense):.3f} | total {total.mean():+.3f} se {se(total):.3f} "
          f"above 0 in {(total > 0).sum()} of {len(total)}")


def main() -> int:
    p2 = pd.read_csv(rv.OUT / "p2_seasons.csv")
    p2 = p2[(p2.stints == "every stint") & (p2.run == "width free")]
    print("points as scored, run 'width free'")
    for model, trait in (("assignment alone", "a"), ("top or bottom", "a_pos"), ("top or bottom", "a_neg"),
                         ("fifths", "q5"), ("fifths", "q1"), ("inside groups", "a_perim"),
                         ("without the top 30", "flag30"), ("without the bottom 30", "flagb30")):
        line(p2[(p2.model == model) & (p2.trait == trait)], f"{model}: {trait}")
    p5 = pd.read_csv(rv.OUT / "p5_seasons.csv")
    p5 = p5[p5.run == "width free"]
    for stage in ("miss", "target_miss", "three_part", "ft_luck"):
        print(f"\nthe flags of probe 5, part '{stage}'")
        for model, trait in (("the study's tail", "gtop"), ("top and bottom fifth by assignment", "atop"),
                             ("top and bottom fifth by assignment", "abottom"),
                             ("top and bottom fifth by assignment", "big")):
            line(p5[(p5.model == model) & (p5.trait == trait) & (p5.stage == stage)], f"{model}: {trait}")
    p3 = pd.read_csv(rv.OUT / "p3_seasons.csv")
    p3 = p3[p3.run == "width free"]
    print("\nthe line and its halves by part (probe 3)")
    for stage in ("target_miss", "three_part", "ft_luck"):
        for model, trait in (("assignment alone", "a"), ("top or bottom", "a_pos"), ("top or bottom", "a_neg")):
            line(p3[(p3.model == model) & (p3.trait == trait) & (p3.stage == stage)], f"{stage}: {model}: {trait}")
    # the offense rating's own target is the defense target plus the three part
    print("\noffense on the offense rating's own target (target miss + three part), and defense on its own")
    for model, trait in (("assignment alone", "a"), ("top or bottom", "a_pos"), ("top or bottom", "a_neg")):
        part = p3[(p3.model == model) & (p3.trait == trait)]
        off = part[(part.end == "offense") & part.stage.isin(["target_miss", "three_part"])].groupby("season").value.sum()
        dfn = part[(part.end == "defense") & (part.stage == "target_miss")].set_index("season").value
        total = off + dfn
        se = lambda v: v.std(ddof=1) / np.sqrt(len(v))      # noqa: E731
        print(f"  {model}: {trait:<6} defense {dfn.mean():+.3f} se {se(dfn):.3f} | offense {off.mean():+.3f} se "
              f"{se(off):.3f} | total {total.mean():+.3f} se {se(total):.3f} above 0 in {(total > 0).sum()} of {len(total)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
