#!/usr/bin/env bash
# After each season's matchup games are down (fetch_driver.py writes "<season>: finished, 0 games missing" to
# outputs/wing_defense/fetch.log): build that season's fold traits.  After the last season: reads 1 to 4 and 6 on the
# nine seasons (09_matchup_lean.py, 100 shuffled copies) and read 5 (11_mechanism.py).  One process at a time, each
# at low priority; every step skips what is on disk, so the script can be started again after a stop.
#
#     bash scratch/2026-12-08_wing_defense/16_after_fetch.sh <pid of fetch_driver.py>
cd /a/code/spmm || exit 1
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python
HERE=scratch/2026-12-08_wing_defense
OUT=outputs/wing_defense
LOG=$OUT/fetch.log
DRIVER=${1:-0}
for season in 2026 2025 2024 2023 2022 2021 2020 2019 2018; do
  until grep -q " $season: finished" "$LOG"; do
    if ! grep -q "matchup games done" "$LOG" && ! tasklist //FI "PID eq $DRIVER" 2>/dev/null | grep -q " $DRIVER "; then
      echo "$(date +%r) the download is not running and $season is not finished"; exit 2
    fi
    sleep 30
  done
  if ! grep -q " $season: finished, 0 games missing" "$LOG"; then
    echo "$(date +%r) $season finished with games missing:"; grep " $season: finished" "$LOG"; exit 3
  fi
  $PY $HERE/06_fold_traits.py --first=$season --last=$season || exit 4
done
MARK=$OUT/matchup_lean/full_run.marker
if [ ! -f "$MARK" ]; then
  # the 2026 files on disk are the one-season test of 9:00 AM, their shuffled copies drawn from one season's careers
  rm -f $OUT/matchup_lean/real_2026.parquet $OUT/matchup_lean/null_2026.parquet
  date > "$MARK"
fi
echo "$(date +%r) fold traits done; the matchup lean, nine seasons"
$PY $HERE/09_matchup_lean.py --draws=100 > $OUT/matchup_lean_full.log 2>&1 || { tail -n 5 $OUT/matchup_lean_full.log; exit 5; }
echo "$(date +%r) the mechanism read, nine seasons"
$PY $HERE/11_mechanism.py > $OUT/mechanism_full.log 2>&1 || { tail -n 5 $OUT/mechanism_full.log; exit 6; }
echo "$(date +%r) all reads done"
