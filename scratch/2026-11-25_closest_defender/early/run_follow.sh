# The lead's follow-up, in order, one heavy process at a time: waits for the twentieth-of-a-season test set, then the
# second sums on every test set, the follow-up read, 2027 rated with the two-point pair, and the pair's table.
#   bash scratch/2026-11-25_closest_defender/early/run_follow.sh
cd /a/code/spmm
P=.venv/Scripts/python
E=scratch/2026-11-25_closest_defender/early
L=outputs/direct/early/logs
until grep -q "pass/fail checks" $L/folds_cut05_held.log 2>/dev/null; do sleep 30; done
$P $E/early_sums.py --second \
  --tags looks_cut10_held,looks_cut25_held,looks_cut50_held,early_cut15_held,early_cut35_held,early_cut05_held \
  > $L/sums2.log 2>&1 || { echo "sums2 failed" >> $L/run_follow.done; exit 1; }
$P $E/follow_read.py > $L/follow_read.log 2>&1 || { echo "follow read failed" >> $L/run_follow.done; exit 1; }
$P $E/rate_2027.py --weights weights_pair_2027.json --arms pair --label pair > $L/rate_pair.log 2>&1 \
  || { echo "rate pair failed" >> $L/run_follow.done; exit 1; }
$P $E/pair_table.py > $L/pair_table.log 2>&1 || { echo "pair table failed" >> $L/run_follow.done; exit 1; }
echo "done" >> $L/run_follow.done
