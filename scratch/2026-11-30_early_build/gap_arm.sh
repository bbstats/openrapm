# The third arm (notes/DECISIONS.md, "A third arm, the missed-games gap alone"): each season of 1997-2026 rated from
# its first tenth and its first quarter with the offense's missed-games gap alone, by the side checkout's code, then
# the two shares scored again with it in.  After that, the close of the shot-count download: 2026-27's players on the
# floor at every play, and its season scored like the other thirteen.  One process at a time at below-normal
# priority; nothing new starts from 5:15 AM (guard.sh).
#   nohup bash A:/code/spmm_early/scratch/2026-11-30_early_build/gap_arm.sh > /dev/null 2>&1 &
S=/a/code/spmm_early/scratch/2026-11-30_early_build
. $S/guard.sh
low_priority
L=$EARLY_BUILD/logs
PY=/a/code/spmm/.venv/Scripts/python
note() { echo "$1 exit $2 $(date '+%I:%M %p')" >> $L/gap_arm.done; }
cd /a/code/spmm_early
for cut in 10 25; do
  stop_now && exit 3
  [ -f /a/code/spmm/outputs/within/early_gap_cut$cut/summary.parquet ] && continue
  PYTHONPATH="A:/code/spmm_early/src" OPENRAPM_CONFIG="A:/code/spmm/outputs/early_build/config_side.yaml" \
    $PY -u -m openrapm folds --models rd143 --base season_ratings_rd143_step3 --seasons 1997-2026 \
    --tag early_gap_cut$cut --cut 0.$cut --hold-prior-scale season_ratings_rd143_step3 --blend-through 0.75 \
    --blend-from 0.25 --early-columns rd143_so_far --early-columns-set missed_games --jobs 1 \
    > $L/early_gap_cut$cut.log 2>&1
  note "early_gap cut $cut" $?
done
stop_now && exit 3
bash $S/score.sh 10 25
note "score 10 25" $?
cd /a/code/spmm
stop_now && exit 3
$PY scratch/2026-11-25_closest_defender/shared/floor_log.py 2027 RS > $L/pull_floor_2027.log 2>&1
note "floor_log 2027" $?
stop_now && exit 3
OMP_NUM_THREADS=3 $PY scratch/2026-11-25_closest_defender/season/check_season.py 2027 > $L/pull_check_2027.log 2>&1
note "check_season 2027" $?
echo "ALL DONE $(date '+%I:%M %p')" >> $L/gap_arm.done
