"""Which 2026-27 dates have every game in the matchup, hustle and floor tables."""
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
R = Path("A:/code/spmm/data/raw")
S = Path("A:/code/spmm/scratch/2026-11-25_closest_defender/shared")

gl = pd.read_parquet(R / "gamelog/2027_RS.parquet")
print(gl.columns.tolist())
print(gl.head(2).T)
mg = {p.stem for p in (R / "dashboards/matchups/games/2027").glob("*.parquet")}
hg = {p.stem for p in (R / "dashboards/hustle/games/2027").glob("*.parquet")}
fl = set(pd.read_parquet(S / "floor_2027_RS.parquet", columns=["game_id"]).game_id.unique())
bx = list((R / "box/2027").glob("*"))[:3]
print(bx)
gl["gid"] = gl["GAME_ID"].astype(str).str.zfill(10)
g = gl.groupby("gid").agg(date=("GAME_DATE", "first")).reset_index()
g["m"] = g.gid.isin(mg)
g["h"] = g.gid.isin(hg)
g["f"] = g.gid.isin(fl)
d = g.groupby("date").agg(n=("gid", "size"), m=("m", "sum"), h=("h", "sum"), f=("f", "sum"))
print(d.to_string())
# empty matchup files
small = []
for gid in sorted(mg):
    x = pd.read_parquet(R / f"dashboards/matchups/games/2027/{gid}.parquet")
    if len(x) == 0:
        small.append(gid)
print("empty matchup files", small)
