# The season-so-far folds the early weights' fit never sees, built as the season in progress is rated (prior scales held
# at the 8 nearest finished seasons' mean through a quarter, then a straight line to the fold's own by three quarters):
# 0.15 and 0.35 for the unseen-share check, 0.75 for the check that nothing moves at three quarters.  One process.
#   bash scratch/2026-11-25_closest_defender/early/early_folds.sh
cd /a/code/spmm
L=outputs/direct/early/logs
mkdir -p $L
for cut in 15 35 75; do
  .venv/Scripts/python -m openrapm folds --models rebuilt_base --base season_ratings_rebuilt_base_step3 \
    --seasons 1997-2026 --tag early_cut${cut}_held --cut 0.$cut \
    --hold-prior-scale season_ratings_rebuilt_base_step3 --blend-through 0.75 --blend-from 0.25 --jobs 1 \
    > $L/folds_cut${cut}_held.log 2>&1
  echo "cut $cut exit $?" >> $L/early_folds.done
done
