# The missed-games gap alone at the shares the third arm had not built (notes/DECISIONS.md, "The gap alone at the
# other shares"): 2026-27 rated with it, then each season of 1997-2026 from its first 0.50, 0.05, 0.15, 0.35 and 0.75,
# then those shares scored again with it in; last, 2026-27's shot counts scored on the dates on disk.  One process at
# a time at below-normal priority; nothing new starts from 5:15 AM (guard.sh).
#   nohup bash A:/code/spmm_early/scratch/2026-11-30_early_build/gap_rest.sh > /dev/null 2>&1 &
S=/a/code/spmm_early/scratch/2026-11-30_early_build
. $S/guard.sh
low_priority
L=$EARLY_BUILD/logs
PY=/a/code/spmm/.venv/Scripts/python
note() { echo "$1 exit $2 $(date '+%I:%M %p')" >> $L/gap_rest.done; }
side() { PYTHONPATH="A:/code/spmm_early/src" OPENRAPM_CONFIG="A:/code/spmm/outputs/early_build/config_side.yaml" "$@"; }
cd /a/code/spmm_early
stop_now && exit 3
side $PY -u -m openrapm build --seasons 2027 --name early_tbl_gap --early-columns rd143_so_far \
  --early-columns-set missed_games > $L/gap_table.log 2>&1
note "table gap" $?
for cut in 50 05 15 35 75; do
  stop_now && exit 3
  [ -f /a/code/spmm/outputs/within/early_gap_cut$cut/summary.parquet ] && continue
  side $PY -u -m openrapm folds --models rd143 --base season_ratings_rd143_step3 --seasons 1997-2026 \
    --tag early_gap_cut$cut --cut 0.$cut --hold-prior-scale season_ratings_rd143_step3 --blend-through 0.75 \
    --blend-from 0.25 --early-columns rd143_so_far --early-columns-set missed_games --jobs 1 \
    > $L/early_gap_cut$cut.log 2>&1
  note "early_gap cut $cut" $?
done
stop_now && exit 3
bash $S/score.sh 50 05 15 35 75
note "score 50 05 15 35 75" $?
cd /a/code/spmm
stop_now && exit 3
OMP_NUM_THREADS=3 $PY scratch/2026-11-25_closest_defender/season/check_season.py 2027 --partial \
  > $L/pull_check_2027.log 2>&1
note "check_season 2027 partial" $?
echo "ALL DONE $(date '+%I:%M %p')" >> $L/gap_rest.done
