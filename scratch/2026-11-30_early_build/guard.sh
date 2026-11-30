# Sourced by the build's scripts.  `stop_now` is true when a new step must not start: a file named STOP in
# outputs/early_build, or the clock between 5:15 AM and 9:30 PM, when the owner uses the machine and the 6 AM job runs
# (the owner, 2026-11-30, on two runs in the afternoon: "pause what your'e doing, its eating my cpui"; then, through
# the question tool: "Tonight at 9:30 PM").  ANYTIME=1 lifts the clock rule for a run the owner asked for by day.
# `low_priority` sets the calling shell to below-normal priority; every program it starts afterwards inherits it.
EARLY_BUILD=/a/code/spmm/outputs/early_build
clock() { echo $((10#$(date +%H%M))); }
stop_now() {
  [ -f $EARLY_BUILD/STOP ] && return 0
  [ "${ANYTIME:-0}" = "1" ] && return 1
  now=$(clock)
  [ $now -ge 515 ] && [ $now -lt 2130 ]
}
low_priority() {
  powershell.exe -NoProfile -Command "(Get-Process -Id $(cat /proc/$$/winpid)).PriorityClass = 'BelowNormal'" \
    > /dev/null 2>&1
}
