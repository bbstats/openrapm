"""The chain's incumbent after experiment 151 and its noise control (2026-12-11): scripts/experiment_chain.sh,
101_log_run.py's default, GLOSSARY.md, CONTRIBUTING.md and the handoff name est151a and noise_est151a.  Every
replacement must find its text once, or nothing is written; each file keeps its line endings.  Run with no build
running, after scratch/2026-12-10_body_estimate/noise_est151a.sh has ended.  After
scratch/2026-12-08_wing_defense/incumbent149.py.

The noise control's numbers are read from check 151's file of the chain, outputs/csv/wowy_noise_est151a_seasons.csv,
not typed in: the mean over seasons of the control's stint error less the incumbent's at the shipped stage, its paired
t-statistic, the seasons better, and the same by era.  `--try FILE NAME REF` prints the same reading of another file.
est151a's year-over-year score, 8.6911 over 56 readings, is its chain's own (outputs/est151a_chain.log).

    .venv/Scripts/python scratch/2026-12-10_body_estimate/incumbent151.py [--dry]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ERAS = [(1997, 2006), (2007, 2016), (2017, 2026)]


def control() -> dict:
    """The within-season WOWY test of noise_est151a against est151a, from the chain's own file."""
    return against(pd.read_csv("outputs/csv/wowy_noise_est151a_seasons.csv"), "noise_est151a", "est151a")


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
    return {
        "scripts/experiment_chain.sh": [
            ("""# The incumbent: experiment 149, wing149, adopted 2026-12-09 (notes/DECISIONS.md, "Experiment 149: adopted"): Box
# Adj's line with the two matchup inputs on defense, its own folds wing149_early and wing149_within.  Its noise
# control noise_wing149 (--fold-assignment 1): -0.012, z -1.40, 17 of 30, built 2026-12-09.  Each adoption""",
             f"""# The incumbent: experiment 151, est151a, adopted 2026-12-11 (notes/DECISIONS.md, "Experiment 151: adopted"): Box
# Adj's line on the height and weight estimated from the play-by-play counts, the box-score prior without the
# listings, its own folds est151a_early and est151a_within.  Its noise control noise_est151a
# (--fold-assignment 1): {change}, z {z}, {better} of 30, built 2026-12-11.  Each adoption"""),
            ("INC_NAME=${INC_NAME:-wing149}", "INC_NAME=${INC_NAME:-est151a}"),
            ("INC_SYSTEM=${INC_SYSTEM:-wing149}       ", "INC_SYSTEM=${INC_SYSTEM:-est151a}       "),
            ("CONTROL_NAME=${CONTROL_NAME:-noise_wing149}", "CONTROL_NAME=${CONTROL_NAME:-noise_est151a}"),
            ("INC_FOLDS=${INC_FOLDS:-wing149_early,wing149_within}", "INC_FOLDS=${INC_FOLDS:-est151a_early,est151a_within}"),
        ],
        "scripts/checks/101_log_run.py": [
            ("[--incumbent=wing149]", "[--incumbent=est151a]"),
            ('"--incumbent", default="wing149"', '"--incumbent", default="est151a"'),
        ],
        "CONTRIBUTING.md": [
            ("--controls=noise_wing149 --ref=wing149", "--controls=noise_est151a --ref=est151a"),
        ],
        "GLOSSARY.md": [
            ("""today `wing149`, experiment 149 built at the test setting, with its held-back games `wing149_early` and
`wing149_within`.""",
             """today `est151a`, experiment 151 built at the test setting, with its held-back games `est151a_early` and
`est151a_within`."""),
            ("""`noise_wing149`. It shows how far every reading moves when nothing real changes: -0.012 on the within-season
WOWY test, paired z -1.40, better in 17 of 30 seasons.""",
             f"""`noise_est151a`. It shows how far every reading moves when nothing real changes: {change} on the within-season
WOWY test, paired z {z}, better in {better} of 30 seasons."""),
        ],
        "notes/HANDOFF.md": [
            ("""- **The incumbent is `wing149`, its noise control `noise_wing149`**, -0.012 on the within-season test; the chain
  names both since 2026-12-09.  Before it `rd143` and `noise_rd143`, -0.012; before that `noage142` and
  `noise_noage142`, -0.013.""",
             f"""- **The incumbent is `est151a`, its noise control `noise_est151a`**, {change} on the within-season test; the chain
  names both since 2026-12-11.  Before it `wing149` and `noise_wing149`, -0.012; before that `rd143` and
  `noise_rd143`, -0.012."""),
            ("""- The incumbent is `wing149`: tables `outputs/season_ratings_wing149*`, folds `wing149_early`, `wing149_within`,
  year-over-year score 8.6903.  Its noise control is `noise_wing149`: -0.012 on the within-season test, paired z
  -1.40, 17 of 30, and -0.031, z -3.18 in 1997-2006 alone, so that era is read beside it.  The
  incumbent before it, `rd143`, and `noise_rd143` are still on disk.""",
             f"""- The incumbent is `est151a`: tables `outputs/season_ratings_est151a*`, folds `est151a_early`, `est151a_within`,
  year-over-year score 8.6911.  Its noise control is `noise_est151a`: {change} on the within-season test, paired z
  {z}, {better} of 30, and {early_change}, z {early_z} in 1997-2006 alone, so that era is read beside it.  The
  incumbent before it, `wing149`, and `noise_wing149` are still on disk."""),
            ("--systems=wing149,noise_wing149,NAME --ref=wing149 --tag=NAME",
             "--systems=est151a,noise_est151a,NAME --ref=est151a --tag=NAME"),
        ],
    }


def main() -> None:
    if "--try" in sys.argv:
        path, name, ref = sys.argv[sys.argv.index("--try") + 1:][:3]
        print({k: round(v, 4) for k, v in against(pd.read_csv(path), name, ref).items()})
        return
    numbers = control()
    print("noise_est151a against est151a:", {k: round(v, 4) for k, v in numbers.items()})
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
