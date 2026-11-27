"""2025-26: the shots tracking gave no range, as the solve places them, against the others, by location.

    .venv/Scripts/python scratch/2026-11-25_closest_defender/season/no_range_look.py
"""
import sys
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent / "out"
sys.stdout.reconfigure(encoding="utf-8")
tag = sorted(OUT.glob("2026_*_per_shot.parquet"))[-1]
p = pd.read_parquet(tag)
p = p[p.has_counts]
p["no_range"] = p.free_none > 0.5
p["share_sure"] = p.free_none > 0.99
t = p.groupby(["spot", "no_range"]).agg(shots=("made", "size"), make_rate=("made", "mean")).unstack("no_range")
print(t.round(3).to_string())
print(f"shots with a no-range chance over 0.5: {p.no_range.sum()}, of which certain {p.share_sure.sum()}")
