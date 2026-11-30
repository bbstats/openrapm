# The whole read in order, one heavy process at a time: waits for early_folds.sh's three fold sets, then the sums on
# every fold set, the read from the sums, 2027 rated both ways, its tables, and 2026 rated both ways (a finished
# season, where the early columns are 0).  Starts nothing heavy between 5:55 and 6:25 AM.
#   bash scratch/2026-11-25_closest_defender/early/run_all.sh
cd /a/code/spmm
P=.venv/Scripts/python
E=scratch/2026-11-25_closest_defender/early
L=outputs/direct/early/logs
mkdir -p $L
quiet_hours() {
  while true; do
    now=$(date +%H%M)
    if [ "$now" -ge 0555 ] && [ "$now" -le 0625 ]; then sleep 60; else break; fi
  done
}
while [ "$(cat $L/early_folds.done 2>/dev/null | wc -l)" -lt 3 ]; do sleep 30; done
quiet_hours
$P $E/early_sums.py --tags looks_cut10_held,looks_cut25_held,looks_cut50_held,early_cut15_held,early_cut35_held,early_cut75_held \
  > $L/sums.log 2>&1 || { echo "sums failed" >> $L/run_all.done; exit 1; }
$P $E/early_read.py > $L/read.log 2>&1 || { echo "read failed" >> $L/run_all.done; exit 1; }
quiet_hours
$P $E/rate_2027.py > $L/rate_2027.log 2>&1 || { echo "rate 2027 failed" >> $L/run_all.done; exit 1; }
$P $E/table_2027.py > $L/table_2027.log 2>&1 || { echo "table failed" >> $L/run_all.done; exit 1; }
quiet_hours
$P $E/rate_2027.py --season 2026 > $L/rate_2026.log 2>&1 || { echo "rate 2026 failed" >> $L/run_all.done; exit 1; }
echo "done" >> $L/run_all.done
