# The extension, in order: the read from the sums (sums3 must exist), 2027 with the final set, its table, and 2026 with
# the final set, where the fade is 0.  Nothing heavy between 5:55 and 6:25 AM.
#   bash scratch/2026-11-25_closest_defender/early/run_ext.sh
cd /a/code/spmm
P=.venv/Scripts/python
E=scratch/2026-11-25_closest_defender/early
L=outputs/direct/early/logs
quiet_hours() {
  while true; do
    now=$(date +%H%M)
    if [ "$now" -ge 0555 ] && [ "$now" -le 0625 ]; then sleep 60; else break; fi
  done
}
$P $E/ext_read.py > $L/ext_read.log 2>&1 || { echo "ext read failed" >> $L/run_ext.done; exit 1; }
quiet_hours
$P $E/rate_2027.py --weights weights_ext_2027.json --arms ext --label ext > $L/rate_ext.log 2>&1 \
  || { echo "rate ext failed" >> $L/run_ext.done; exit 1; }
$P $E/ext_table.py > $L/ext_table.log 2>&1 || { echo "ext table failed" >> $L/run_ext.done; exit 1; }
quiet_hours
$P $E/rate_2027.py --season 2026 --weights weights_ext_2027.json --label ext > $L/rate_ext_2026.log 2>&1 \
  || { echo "rate ext 2026 failed" >> $L/run_ext.done; exit 1; }
echo "done" >> $L/run_ext.done
