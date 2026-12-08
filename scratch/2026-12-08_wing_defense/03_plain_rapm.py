"""Plain single-season RAPM with no box-score prior, every season 1997-2026: is the tilt of defensive ratings toward
big men there when no steal, block or rebound is read?

The shipped ridge (prior_rapm.fit) with every prior at 0 and its scales held at 0, on the shipped targets, at the
shipped penalty 13,037 and at 3,000 (about what a one-season RAPM without a prior is usually run at).  Centered at a
possession-weighted 0 per season and side, as the published table.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/03_plain_rapm.py

Writes outputs/wing_defense/plain_rapm.parquet: player_id, season, penalty, plain_off, plain_def (positive is good on
both ends), poss_off.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wd  # noqa: E402

from openrapm import prior_rapm  # noqa: E402
from openrapm.commands.console import one_thread, use_utf8  # noqa: E402
from openrapm.data.designs import DesignCache  # noqa: E402
from openrapm.settings import PRODUCT  # noqa: E402

use_utf8()
PENALTIES = (13037.0, 3000.0)
cfg = wd.config()
cache = DesignCache(cfg, keep=2)
targets = PRODUCT.targets
rows, started = [], time.time()
with one_thread():
    for season in range(1997, 2027):
        designs = {name: cache.season(season, name) for name in targets.distinct()}
        for penalty in PENALTIES:
            fits = {name: prior_rapm.fit(designs[name], {}, {}, penalty, scale=(0.0, 0.0)) for name in designs}
            off = fits[targets.offence].ratings
            dfn = fits[targets.defence].ratings
            table = pd.DataFrame({"player_id": off.player_id.to_numpy(), "season": season, "penalty": penalty,
                                  "plain_off": off.offense.to_numpy(), "plain_def": -dfn.defense.to_numpy(),
                                  "poss_off": off.possessions.to_numpy()})
            for column in ("plain_off", "plain_def"):
                table[column] -= np.average(table[column], weights=table.poss_off)
            rows.append(table)
        print(f"  {season} ({time.time() - started:.0f}s)", flush=True)
out = pd.concat(rows, ignore_index=True)
wd.OUT.mkdir(parents=True, exist_ok=True)
out.to_parquet(wd.OUT / "plain_rapm.parquet", index=False)
print(out.groupby("penalty")[["plain_off", "plain_def"]].std())
