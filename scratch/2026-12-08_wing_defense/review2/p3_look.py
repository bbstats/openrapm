"""Review 2, probe 3, a first look: what a season's designs hold and how long they take to build (one season)."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rv  # noqa: E402
from rv import lean, wd  # noqa: E402

from openrapm.commands.console import one_thread, use_utf8  # noqa: E402

DEF = "points_with_expected_opponent_threes_late_as_scored"
FT = "points_with_expected_free_throws"


def main() -> int:
    use_utf8()
    wd.low_priority()
    from openrapm.data.designs import DesignCache
    started = time.time()
    with one_thread():
        cache = DesignCache(wd.config(), keep=4)
        season = 2024
        pts = cache.season(season, "pts")
        print(f"pts design ({time.time() - started:.0f}s): rows {len(pts.rows):,}; row columns {list(pts.rows.columns)}")
        print("counters:", list(pts.counters.columns))
        ft = cache.season(season, FT)
        print(f"ft design ({time.time() - started:.0f}s)")
        dfn = cache.season(season, DEF)
        print(f"defense design ({time.time() - started:.0f}s)")
        print("same rows:", len(pts.y), len(ft.y), len(dfn.y),
              (pts.rows["stint"].to_numpy() == dfn.rows["stint"].to_numpy()).all())
        w = pts.w
        for name, d in (("pts", pts), ("ft", ft), ("def", dfn)):
            print(f"  {name}: mean {np.average(d.y, weights=w):.3f}")
        print("three part (ft - def): weighted sd of the stint values", np.sqrt(np.average((ft.y - dfn.y) ** 2, weights=w)))
        print("ft luck (pts - ft): weighted sd", np.sqrt(np.average((pts.y - ft.y) ** 2, weights=w)))
        stints = pd.read_parquet(lean.STINTS / f"stints_{season}.parquet", columns=["stint", "is_home_off", "y", "w"])
        rows = pts.rows.reset_index()
        print(rows.head(3).T.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
