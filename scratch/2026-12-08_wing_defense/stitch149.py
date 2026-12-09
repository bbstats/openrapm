"""Experiment 149's preflight (notes/DECISIONS.md, "Experiment 149", The build): one season rated alone with the
config key matchup_defence_few_possessions unset, on Box Adj's line of experiment 147 and its list, against the step-3
rows of the build before the repair, `wing147b`.  The same comparison as stitch148.py's `same`, read against that
build and not against today's.  It shows two things at once: the repair's code leaves experiment 147's numbers as they
were when the key is unset, and a season rated alone is the row the whole build gave it.

    stitch149.py same NAME SEASON      exit 1 when a number is more than 1e-9 from wing147b's
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stitch148  # noqa: E402

stitch148.INCUMBENT = "wing147b"

if __name__ == "__main__":
    what, name, season = sys.argv[1], sys.argv[2], int(sys.argv[3])
    assert what == "same", what
    raise SystemExit(stitch148.same(name, season))
