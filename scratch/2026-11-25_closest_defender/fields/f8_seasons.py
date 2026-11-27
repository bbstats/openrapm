"""Do the tracking fields mean the same thing in the 2013-14 and 2014-15 logs?  Share of shots in each site range by
season and shot value, and the make rate in each.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/fields/f8_seasons.py

writes f8_seasons.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fcommon import FIELDS, load  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 250)
rows = []
for season in (2014, 2015):
    s = load(season)
    for field, names in FIELDS.items():
        for v in (2, 3):
            g = s[s.value == v]
            for k, name in enumerate(names):
                m = g[f"c_{field}"] == k
                rows.append(dict(season=season, field=field, value=v, range=name, share=m.mean(),
                                 make_rate=g.made[m].mean() if m.any() else np.nan))
    t = s.touch_time
    for v in (2, 3):
        g = s[s.value == v]
        rows.append(dict(season=season, field="touch exactly 0", value=v, range="0", share=(g.touch_time == 0).mean(),
                         make_rate=g.made[g.touch_time == 0].mean()))
        rows.append(dict(season=season, field="touch under 0", value=v, range="<0", share=(g.touch_time < 0).mean(),
                         make_rate=g.made[g.touch_time < 0].mean()))
        for lo, hi in ((0, 0.5), (0.5, 1), (1, 1.5), (1.5, 2), (2, 3), (3, 6), (6, 30)):
            m = (g.touch_time >= lo) & (g.touch_time < hi)
            rows.append(dict(season=season, field="touch fine", value=v, range=f"{lo}-{hi}", share=m.mean(),
                             make_rate=g.made[m].mean()))
out = pd.DataFrame(rows)
w = out.pivot_table(index=["field", "value", "range"], columns="season", values=["share", "make_rate"], sort=False)
print(w.round(3).to_string())
out.to_csv(HERE / "f8_seasons.csv", index=False)
