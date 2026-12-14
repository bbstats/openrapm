"""Writes two side folders of stints for step 3: data/stints_court/, every zone count scaled by its arena-season's
correction (step3_inputs.factors, both teams at that arena, regular season and playoffs alike, from the regular
season's fit), and data/stints_court_placebo/, the same corrections handed to the wrong arenas, a permutation within
each season.  Every other column and file is copied as it is.  Neutral-site games are left as logged.

    python scratch/2026-12-13_court_factors/make_stints.py
"""
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step3_inputs as s3  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data" / "stints"
TARGETS = {"court": ROOT / "data" / "stints_court", "placebo": ROOT / "data" / "stints_court_placebo"}
SEASONS = range(1997, 2027)


def main() -> int:
    for folder in TARGETS.values():
        folder.mkdir(exist_ok=True)
    rng = np.random.default_rng(152)
    rewritten = set()
    rows = []
    for season in SEASONS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f = s3.factors(season)
        order = rng.permutation(len(f))
        while (order == np.arange(len(f))).any():       # no arena keeps its own correction
            order = rng.permutation(len(f))
        shuffled = pd.DataFrame(f.to_numpy()[order], index=f.index, columns=f.columns)
        f.assign(season=season).to_csv(TARGETS["court"] / f"factors_{season}.csv")
        for phase in ("RS", "PO"):
            path = SOURCE / f"{season}_{phase}.parquet"
            if not path.exists():
                continue
            stints = pd.read_parquet(path)
            teams = pd.read_parquet(SOURCE / f"{season}_{phase}_diag.parquet",
                                    columns=["game_id", "home_team_id"]).drop_duplicates("game_id")
            joined = stints.merge(teams, on="game_id", how="left", sort=False)
            assert len(joined) == len(stints) and joined.home_team_id.notna().all()
            for name, table in (("court", f), ("placebo", shuffled)):
                out = s3.corrected(joined, table).drop(columns="home_team_id")[stints.columns]
                out.to_parquet(TARGETS[name] / path.name, index=False)
            rewritten.add(path.name)
            rows.append(dict(season=season, phase=phase, rim=float(stints.fga_rim_h.sum() + stints.fga_rim_a.sum()),
                             rim_placebo=float(out.fga_rim_h.sum() + out.fga_rim_a.sum())))
        print(f"  {season}", flush=True)
    for path in SOURCE.iterdir():
        if path.is_file() and path.name not in rewritten:
            for folder in TARGETS.values():
                shutil.copy2(path, folder / path.name)
    print(pd.DataFrame(rows).tail(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
