"""Read-only: the tables and folds identity.sh built with the code before the change (`early_before*`) against the
ones built with it switched off (`early_after*`).  Tables go through `openrapm compare`, which must print
IDENTICAL-BYTES; a fold folder's player tables and held-back games are compared value by value, and its fold records
field by field, the seconds each fold took aside.

    python scratch/2026-11-30_early_build/compare_identity.py
"""
import json
import subprocess
import sys

import numpy as np
import pandas as pd

from openrapm.data.config import load_config, resolve

sys.stdout.reconfigure(encoding="utf-8")
cfg = load_config()
out, within = resolve(cfg, "outputs"), resolve(cfg, "within")
failed = []
for name in ("2027", "", "test"):
    stem = "_".join(part for part in ("early_{arm}", name) if part)
    suffixes = ("_step3",) if name == "test" else ("_step3", "_step4", "")
    for suffix in suffixes:
        before = out / f"season_ratings_{stem.format(arm='before')}{suffix}.parquet"
        after = out / f"season_ratings_{stem.format(arm='after')}{suffix}.parquet"
        result = subprocess.run([sys.executable, "-m", "openrapm", "compare", str(before), str(after)],
                                capture_output=True, text=True)
        verdict = (result.stdout.strip().splitlines() or [result.stderr.strip()[-200:]])[-1]
        print(f"{before.name} against {after.name}: {verdict}")
        if "IDENTICAL-BYTES" not in result.stdout:
            failed.append(before.name)

for tag in ("k10", "cut25"):
    a, b = within / f"early_before_{tag}", within / f"early_after_{tag}"
    names = sorted(p.name for p in a.glob("*") if p.suffix in (".parquet", ".npz", ".json") and p.name != "boosters.json")
    other = sorted(p.name for p in b.glob("*") if p.suffix in (".parquet", ".npz", ".json") and p.name != "boosters.json")
    same_files = names == other
    worst, differing = 0.0, []
    for name in names if same_files else []:
        if name.endswith(".parquet"):
            x, y = pd.read_parquet(a / name), pd.read_parquet(b / name)
            x, y = (frame.drop(columns=[c for c in ("seconds",) if c in frame.columns]) for frame in (x, y))
            if not x.equals(y):
                differing.append(name)
        elif name.endswith(".npz"):
            x, y = np.load(a / name, allow_pickle=True), np.load(b / name, allow_pickle=True)
            if sorted(x.files) != sorted(y.files) or not all(np.array_equal(x[k], y[k]) for k in x.files):
                differing.append(name)
        else:
            x, y = json.loads((a / name).read_text()), json.loads((b / name).read_text())
            for record in (x, y):
                if isinstance(record.get("summary"), dict):
                    record["summary"].pop("seconds", None)
            if x != y:
                differing.append(name)
    print(f"outputs/within/early_before_{tag} against early_after_{tag}: {len(names)} files, the same names "
          f"{same_files}, differing {differing if differing else 'none'}")
    if not same_files or differing:
        failed.append(tag)
print("EVERY TABLE AND FOLD THE SAME" if not failed else f"DIFFERENT: {failed}")
sys.exit(1 if failed else 0)
