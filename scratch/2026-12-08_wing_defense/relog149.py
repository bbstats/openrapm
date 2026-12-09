"""Experiment 149's row of experiments/runs.csv logged again with the owner's verdict (2026-12-09): the change and
the notes are the row's own, read from the file, with the adoption added to the notes; every number is read again
from the files the row was made from by scripts/checks/101_log_run.py.  Refuses if a number of the row would change.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/relog149.py SITE_COMMIT [--dry]
"""
import subprocess
import sys

import pandas as pd

EXP = "149"
NUMBERS = ["wowy_change", "wowy_z", "wowy_seasons_better", "error", "baseline_error", "change", "z", "seasons_better"]


def row() -> pd.Series:
    table = pd.read_csv("experiments/runs.csv", dtype=str)
    return table[table["exp"] == EXP].iloc[0]


def main() -> None:
    site_commit = sys.argv[1]
    dry = "--dry" in sys.argv
    before = row()
    added = (" Adopted by the owner 2026-12-09 through the question tool, \"Adopt and publish\": the settings name"
             " wing149_line, the published tables took the full build's rows of 2017-18 on and kept the seasons before,"
             f" and the morning job's run of that afternoon published it, site commit {site_commit}.")
    notes = before["notes"] if "Adopted by the owner" in before["notes"] else before["notes"] + added
    command = [sys.executable, "scripts/checks/101_log_run.py", "--name=wing149", f"--exp={EXP}", "--idea=owner",
               f"--date={before['date']}", "--incumbent=rd143", f"--changed={before['change_made']}",
               f"--notes={notes}", f"--verdict=Adopted by the owner 2026-12-09; published 2026-12-09, {site_commit}"]
    if dry:
        command.append("--dry")
    subprocess.run(command, check=True)
    if dry:
        return
    after = row()
    moved = [name for name in NUMBERS if str(before[name]) != str(after[name])]
    if moved:
        raise SystemExit(f"these numbers of the row changed, look before committing: {moved}")
    print("row 149 logged again; no number changed; verdict:", after["verdict"])


if __name__ == "__main__":
    main()
