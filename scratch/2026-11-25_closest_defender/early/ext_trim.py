"""Read-only, an extra beside the registered read: the final set of ext_read.py trimmed to the columns that hold up,
scored on the same checks.  (a) without the defense's bench opponents and other-end prior, whose weights change sign
across seasons; (b) the same with each role group replaced by the single input it stands in for.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/early/ext_trim.py
"""
import sys
from pathlib import Path

import pandas as pd

source = (Path(__file__).parent / "ext_read.py").read_text(encoding="utf-8").split("# ---------------------------------------------------------------- the group sums both ways")[0]
space: dict = {"__name__": "ext_read_functions"}
exec(compile(source, "ext_read.py", "exec"), space)
f = space
PAIR = f["PAIR"]
A = PAIR + [("group", "O", "role"), ("group", "D", "role"), ("input", "O", "turnovers_per100"),
            ("input", "D", "teammates_offence_on")]
B = PAIR + [("input", "O", "team_possession_share"), ("input", "D", "garbage_time_share"),
            ("input", "O", "turnovers_per100"), ("input", "D", "teammates_offence_on")]
FINAL = A + [("input", "D", "opponents_offence_bench"), ("input", "D", "box_prior_other_end")]
ALL = (*f["FIT"], *f["UNSEEN"])
rows = []
final = f["changes"](f["real"](FINAL), ALL)
pair = f["changes"](f["real"](PAIR), ALL)
for name, cs in (("trimmed, role groups", A), ("trimmed, single inputs for role", B)):
    r = f["changes"](f["real"](cs), ALL)
    for s in ALL:
        rows.append(dict(set=name, share=s, **{f"vs line {k}": v for k, v in f["summary"](r[s]).items()
                                                if k in ("change", "z", "better")},
                         **{f"vs pair {k}": v for k, v in f["summary"](r[s] - pair[s]).items()
                            if k in ("change", "z", "1997-2006", "2007-2016", "2017-2026")},
                         vs_final=(r[s] - final[s]).mean()))
sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 250)
table = pd.DataFrame(rows)
table.to_csv(f["D"] / "ext_trim.csv", index=False)
print(table.round(4).to_string(index=False))
