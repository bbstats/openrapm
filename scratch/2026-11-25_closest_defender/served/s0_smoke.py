"""One request to see that the route works: the 2014-15 shooter table for one date, no band."""
import sys

from ask import get, table
from s1_shooter_bands import shooter_params
from truth import DATES

sys.stdout.reconfigure(encoding="utf-8")
body = get("shooter_2015_all", "leaguedashplayerptshot", shooter_params(2015, DATES[2015]))
print({k: v for k, v in body.items() if k != "resultSets"} if "_error" not in body else body)
t = table(body)
print(t.shape if t is not None else None)
print(t.head().to_string() if t is not None else None)
