"""The chain's incumbent after experiment 149 and its noise control (2026-12-09): scripts/experiment_chain.sh,
101_log_run.py's default, GLOSSARY.md, CONTRIBUTING.md and the handoff name wing149 and noise_wing149.  Every
replacement must find its text once, or nothing is written; each file keeps its line endings.  Run with no build
running.  After scratch/2026-11-19_box_adj_reads/incumbent143.py.

The noise control's numbers are read from check 151's file of the chain, outputs/csv/wowy_noise_wing149_seasons.csv,
not typed in: the mean over seasons of the control's stint error less the incumbent's at the shipped stage, its paired
t-statistic, the seasons better, and the same by era.  `--try FILE NAME REF` prints the same reading of another file.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/incumbent149.py [--dry]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ERAS = [(1997, 2006), (2007, 2016), (2017, 2026)]


def control() -> dict:
    """The within-season WOWY test of noise_wing149 against wing149, from the chain's own file."""
    return against(pd.read_csv("outputs/csv/wowy_noise_wing149_seasons.csv"), "noise_wing149", "wing149")


def against(frame: pd.DataFrame, name: str, ref: str) -> dict:
    """`name` less `ref` at the shipped stage on every stint, as 101_log_run.py's `wowy` reads check 151's file."""
    frame = frame[(frame.stage == "step4") & (frame.slice == "all")]
    errors = frame.pivot_table(index="season", columns="system", values="error")
    diff = (errors[name] - errors[ref]).dropna()
    if len(diff) != 30:
        raise SystemExit(f"{len(diff)} seasons in the noise control's file, not 30: nothing written")

    def z(part: pd.Series) -> float:
        return float(part.mean() / (part.std(ddof=1) / np.sqrt(len(part))))

    out = {"change": float(diff.mean()), "z": z(diff), "better": int((diff < 0).sum())}
    for first, last in ERAS:
        part = diff[(diff.index >= first) & (diff.index <= last)]
        out[f"change_{first}"], out[f"z_{first}"] = float(part.mean()), z(part)
    return out


def changes(c: dict) -> dict:
    change, z, better = f"{c['change']:+.3f}", f"{c['z']:+.2f}", c["better"]
    early_change, early_z = f"{c['change_1997']:+.3f}", f"{c['z_1997']:+.2f}"
    eras = f"{c['change_1997']:+.3f}, {c['change_2007']:+.3f}, {c['change_2017']:+.3f}"
    return {
        "scripts/experiment_chain.sh": [
            ("""# The incumbent: experiment 143, rd143, adopted 2026-11-19 (notes/DECISIONS.md, "Experiment 143"): Box Adj's line
# with two defense inputs, its own folds rd143_early and rd143_within.  Its noise control noise_rd143
# (--fold-assignment 1): -0.012, z -1.37, 17 of 30, built 2026-11-19.  Each adoption""",
             f"""# The incumbent: experiment 149, wing149, adopted 2026-12-09 (notes/DECISIONS.md, "Experiment 149: adopted"): Box
# Adj's line with the two matchup inputs on defense, its own folds wing149_early and wing149_within.  Its noise
# control noise_wing149 (--fold-assignment 1): {change}, z {z}, {better} of 30, built 2026-12-09.  Each adoption"""),
            ("INC_NAME=${INC_NAME:-rd143}", "INC_NAME=${INC_NAME:-wing149}"),
            ("INC_SYSTEM=${INC_SYSTEM:-rd143}         ", "INC_SYSTEM=${INC_SYSTEM:-wing149}       "),
            ("CONTROL_NAME=${CONTROL_NAME:-noise_rd143}  ", "CONTROL_NAME=${CONTROL_NAME:-noise_wing149}"),
            ("INC_FOLDS=${INC_FOLDS:-rd143_early,rd143_within}", "INC_FOLDS=${INC_FOLDS:-wing149_early,wing149_within}"),
        ],
        "scripts/checks/101_log_run.py": [
            ("[--incumbent=rd143]", "[--incumbent=wing149]"),
            ('"--incumbent", default="rd143"', '"--incumbent", default="wing149"'),
        ],
        "CONTRIBUTING.md": [
            ("--controls=noise_rd143 --ref=rd143", "--controls=noise_wing149 --ref=wing149"),
        ],
        "GLOSSARY.md": [
            ("""today `rd143`, experiment 143 built at the test setting, with its held-back games `rd143_early` and
`rd143_within`.""",
             """today `wing149`, experiment 149 built at the test setting, with its held-back games `wing149_early` and
`wing149_within`."""),
            ("""`noise_rd143`. It shows how far every reading moves when nothing real changes: -0.012 on the within-season WOWY
test, paired z -1.37, better in 17 of 30 seasons.""",
             f"""`noise_wing149`. It shows how far every reading moves when nothing real changes: {change} on the within-season
WOWY test, paired z {z}, better in {better} of 30 seasons."""),
        ],
        "notes/HANDOFF.md": [
            ("""- **The incumbent is `rd143`, its noise control `noise_rd143`**, -0.012 on the within-season test; the chain
  names both since 2026-11-19.  Before it `noage142` and `noise_noage142`, -0.013.""",
             f"""- **The incumbent is `wing149`, its noise control `noise_wing149`**, {change} on the within-season test; the chain
  names both since 2026-12-09.  Before it `rd143` and `noise_rd143`, -0.012; before that `noage142` and
  `noise_noage142`, -0.013."""),
            ("""- The incumbent is `rd143`: tables `outputs/season_ratings_rd143*`, folds `rd143_early`, `rd143_within`,
  year-over-year score 8.6900.  Its noise control is `noise_rd143`: -0.012 on the within-season test, paired z -1.37,
  17 of 30, and -0.031, z -3.18 in 1997-2006 alone, so that era is read beside it.  The incumbent before it,
  `noage142`, and `noise_noage142` are still on disk.""",
             f"""- The incumbent is `wing149`: tables `outputs/season_ratings_wing149*`, folds `wing149_early`, `wing149_within`,
  year-over-year score 8.6903.  Its noise control is `noise_wing149`: {change} on the within-season test, paired z
  {z}, {better} of 30, and {early_change}, z {early_z} in 1997-2006 alone, so that era is read beside it.  The
  incumbent before it, `rd143`, and `noise_rd143` are still on disk."""),
            ("--systems=rd143,noise_rd143,NAME --ref=rd143 --tag=NAME",
             "--systems=wing149,noise_wing149,NAME --ref=wing149 --tag=NAME"),
            ("""- **Left to do, in order:** the noise control `noise_wing149`, started 4:46 PM on 2026-12-09 as one process below
  normal priority (`scratch/2026-12-08_wing_defense/noise_wing149.sh`; how it ended in
  `outputs/wing149/noise_wing149.out`, its log `outputs/noise_wing149_chain.log`; it must not run into 5:50 AM);
  when it ends, the chain's incumbent switched to `wing149` and `noise_wing149` as
  `scratch/2026-11-19_box_adj_reads/incumbent143.py` did for 143, with no build running.  Until then
  `scripts/experiment_chain.sh` still names `rd143`: a new experiment sets `INC_NAME`, `INC_SYSTEM`, `INC_FOLDS` and
  `CONTROL_NAME` as the noise control's driver does.
""",
             f"""- **Done after the publish:** the noise control `noise_wing149` (`scratch/2026-12-08_wing_defense/
  noise_wing149.sh`, one process below normal priority, log `outputs/noise_wing149_chain.log`): {change} on the
  within-season test, z {z}, {better} of 30 seasons, by era {eras}; the chain names `wing149` and it
  (`scratch/2026-12-08_wing_defense/incumbent149.py`).
"""),
        ],
    }


def main() -> None:
    if "--try" in sys.argv:
        path, name, ref = sys.argv[sys.argv.index("--try") + 1:][:3]
        print({k: round(v, 4) for k, v in against(pd.read_csv(path), name, ref).items()})
        return
    numbers = control()
    print("noise_wing149 against wing149:", {k: round(v, 4) for k, v in numbers.items()})
    texts = {}
    for path, pairs in changes(numbers).items():
        raw = Path(path).read_bytes()
        crlf = b"\r\n" in raw
        text = raw.decode("utf-8").replace("\r\n", "\n")
        for old, new in pairs:
            if text.count(old) != 1:
                raise SystemExit(f"{path}: found {text.count(old)} times, nothing written:\n{old}")
            long = [line for line in new.split("\n") if len(line) > 120]
            if long:
                raise SystemExit(f"{path}: a new line over 120 characters, nothing written:\n{long[0]}")
            text = text.replace(old, new)
        texts[path] = (text.replace("\n", "\r\n") if crlf else text).encode("utf-8")
    if "--dry" in sys.argv:
        print(f"every replacement found once in {len(texts)} files; nothing written")
        return
    for path, data in texts.items():
        Path(path).write_bytes(data)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
