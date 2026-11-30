# The pass registered at the end of "The rest of Box Adj's line offered an early column", in order, after the fourth
# sums: the read, 2027 with the final set, its table, and 2026 with the final set, where the fade is 0.
#   bash scratch/2026-11-25_closest_defender/early/run_ext2.sh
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
$P $E/ext2_read.py > $L/ext2_read.log 2>&1 || { echo "ext2 read failed" >> $L/run_ext2.done; exit 1; }
quiet_hours
$P $E/rate_2027.py --weights weights_ext2_2027.json --arms ext2 --label ext2 > $L/rate_ext2.log 2>&1 \
  || { echo "rate ext2 failed" >> $L/run_ext2.done; exit 1; }
$P $E/ext2_table.py > $L/ext2_table.log 2>&1 || { echo "ext2 table failed" >> $L/run_ext2.done; exit 1; }
quiet_hours
$P $E/rate_2027.py --season 2026 --weights weights_ext2_2027.json --label ext2 > $L/rate_ext2_2026.log 2>&1 \
  || { echo "rate ext2 2026 failed" >> $L/run_ext2.done; exit 1; }
echo "done" >> $L/run_ext2.done
