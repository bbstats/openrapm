"""Question 6: requests and wall time for every regular-season game date, 2013-14 to 2026-27.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/pinning/q6_scale.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from openrapm.data.config import load_config  # noqa: E402
from openrapm.data.ingest import load_gamelog  # noqa: E402

cfg = load_config()
rows = []
for season in range(2014, 2028):
    for phase in ("RS", "PO"):
        try:
            gl = load_gamelog(season, phase, cfg)
        except Exception as e:  # noqa: BLE001
            print(season, phase, "no gamelog:", type(e).__name__)
            continue
        rows.append(dict(season=season, phase=phase, dates=gl.GAME_DATE.nunique(), games=gl.GAME_ID.nunique()))
t = pd.DataFrame(rows)
print(t.to_string(index=False))
plans = {"shooter 4 bands + defender Overall, 3 Pointers, <6, <10, >15 ft (9 a date)": 9,
         "shooter 4 bands only (4 a date)": 4,
         "defender 5 categories only (5 a date)": 5,
         "the 9, per quarter and overtime (45 a date)": 45}
for ph in ("RS", "PO"):
    d = t[t.phase == ph].dates.sum()
    for name, k in plans.items():
        n = d * k
        print(f"{ph}: {d} dates; {name}: {n} requests, {n * 2 / 3600:.1f} hours at 2 s a request")
t.to_csv(Path(__file__).resolve().parent / "q6_dates.csv", index=False)
