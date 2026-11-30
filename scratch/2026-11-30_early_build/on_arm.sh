# The test's arms that read the early columns, built by the side checkout's code: each season of 1997-2026 rated from
# its season so far by the shipped test-setting boosters and line (rd143) with both fixes on (on), and with the
# two-point pair alone at a tenth and a quarter (pair).  Same folds, boosters and prior scales as off_arm.sh's `off`.
# One process at a time; a fold already on disk is skipped, so a stopped run resumes.
#   bash A:/code/spmm_early/scratch/2026-11-30_early_build/on_arm.sh
. /a/code/spmm_early/scratch/2026-11-30_early_build/guard.sh
cd /a/code/spmm_early
export PYTHONPATH="A:/code/spmm_early/src"
export OPENRAPM_CONFIG="A:/code/spmm/outputs/early_build/config_side.yaml"
PY=/a/code/spmm/.venv/Scripts/python
L=/a/code/spmm/outputs/early_build/logs
run() {   # $1 the tag's first part, $2 the cut's two digits, $3 the early columns
  [ -f /a/code/spmm/outputs/within/$1_cut$2/summary.parquet ] && return 0
  stop_now && exit 3          # stopped, not finished
  $PY -u -m openrapm folds --models rd143 --base season_ratings_rd143_step3 --seasons 1997-2026 \
    --tag $1_cut$2 --cut 0.$2 --hold-prior-scale season_ratings_rd143_step3 --blend-through 0.75 --blend-from 0.25 \
    --early-columns rd143_so_far --early-columns-set $3 --jobs 1 > $L/$1_cut$2.log 2>&1
  code=$?
  echo "$1 cut $2 exit $code $(date '+%I:%M %p')" >> $L/on_arm.done
  [ $code -eq 0 ] || failed=1
}
failed=0
run early_on 10 twos_and_missed_games
run early_on 25 twos_and_missed_games
run early_pair 10 twos
run early_pair 25 twos
for cut in 50 05 15 35 75; do run early_on $cut twos_and_missed_games; done
echo "ALL DONE $(date '+%I:%M %p')" >> $L/on_arm.done
exit $failed
