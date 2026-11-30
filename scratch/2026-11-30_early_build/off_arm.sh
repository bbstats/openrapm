# The test's arms that need none of the new code: each season of 1997-2026 rated from its season so far by the shipped
# test-setting boosters and line (rd143), prior scales held and blended as the season in progress has them (off), and
# the same from the noise control's boosters (noise_rd143), at a tenth and a quarter.  Run from the main folder's
# code.  One process at a time; a fold set already gathered is skipped and a fold already on disk is too, so a stopped
# run resumes.
#   bash A:/code/spmm_early/scratch/2026-11-30_early_build/off_arm.sh
. /a/code/spmm_early/scratch/2026-11-30_early_build/guard.sh
cd /a/code/spmm
L=outputs/early_build/logs
run() {   # $1 the boosters, $2 the tag's first part, $3 the cut's two digits
  [ -f outputs/within/$2_cut$3/summary.parquet ] && return 0
  stop_now && exit 3          # stopped, not finished
  .venv/Scripts/python -u -m openrapm folds --models $1 --base season_ratings_$1_step3 --seasons 1997-2026 \
    --tag $2_cut$3 --cut 0.$3 --hold-prior-scale season_ratings_$1_step3 --blend-through 0.75 --blend-from 0.25 \
    --jobs 1 > $L/$2_cut$3.log 2>&1
  code=$?
  echo "$2 cut $3 exit $code $(date '+%I:%M %p')" >> $L/off_arm.done
  [ $code -eq 0 ] || failed=1
}
failed=0
run rd143 early_off 10
run rd143 early_off 25
run noise_rd143 early_noise 10
run noise_rd143 early_noise 25
for cut in 50 05 15 35 75; do run rd143 early_off $cut; done
echo "ALL DONE $(date '+%I:%M %p')" >> $L/off_arm.done
exit $failed
