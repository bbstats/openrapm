"""Read-only: today's season-so-far folds rebuilt for experiment 149's early reading, `rd143_cut<NN>`, against
experiment 146's published arm, `early_gap_cut<NN>`, for 2018-2026: the players files and the held-back games' files.
The two were built with the same flags, the first by this checkout's code and the second by the side checkout's before
it was merged, so they should be the same numbers.  Exits 1 when a number is 1e-6 away or a file is missing.

    .venv/Scripts/python scratch/2026-12-08_wing_defense/early149_same.py 25
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from samefolds147b import held_back_gap, players_gap  # noqa: E402

WITHIN = Path("outputs/within")
SAME = 1e-6


def main(cut: str) -> int:
    mine, published = WITHIN / f"rd143_cut{cut}", WITHIN / f"early_gap_cut{cut}"
    worst, compared, missing = 0.0, 0, 0
    for season in range(2018, 2027):
        for path in sorted(mine.glob(f"players_{season}_r*_f*.parquet")):
            test = path.name.replace("players_", "test_").replace(".parquet", ".npz")
            if not (published / path.name).exists() or not (published / test).exists():
                missing += 1
                continue
            worst = max(worst, players_gap(path, published / path.name), held_back_gap(mine / test, published / test))
            compared += 1
    ok = compared == 9 and not missing and worst < SAME
    print(f"{'ok' if ok else 'DIFFERENT'}: rd143_cut{cut} against early_gap_cut{cut}, {compared} folds of 2018-2026 "
          f"compared, {missing} without a twin, largest difference {worst:.1e}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main(sys.argv[1]))
