#!/bin/sh
# Board resource sampler v2 (BusyBox sh). Usage: board_sample2.sh OUT N INTERVAL_S [PATTERN]
# As board_sample.sh, plus per sample: /proc/pressure/{cpu,memory}, cpufreq of each core, wlan0 rx/tx bytes;
# and per-thread schedstat (run ns, runqueue-wait ns, slices) at start and end for the processes whose
# cmdline matches the extended-regex PATTERN (e.g. 'cobalt|stream_run|surface-manager').
out=$1; n=$2; iv=$3; pat=${4:-'^$'}
snap() {
  for p in /proc/[0-9]*; do
    s=$(cat "$p/stat" 2>/dev/null) || continue
    m=$(cat "$p/statm" 2>/dev/null)
    c=$(tr '\0' ' ' < "$p/cmdline" 2>/dev/null | cut -c1-160)
    echo "P|$s|$m|$c"
    if echo "$c" | grep -q -E "$pat"; then
      for t in "$p"/task/*; do echo "T|${p#/proc/}|${t##*/}|$(cat "$t/schedstat" 2>/dev/null)|$(cut -d' ' -f2 "$t/stat" 2>/dev/null)"; done
      echo "M|${p#/proc/}|$(grep -E '^(Pss|Private_Dirty|Private_Clean|Swap):' "$p/smaps_rollup" 2>/dev/null | tr -s ' ' | tr '\n' ' ')"
    fi
  done
}
{
  echo "== snap_start $(cut -d' ' -f1 /proc/uptime)"; snap
  i=0
  while [ "$i" -lt "$n" ]; do
    echo "== t $(cut -d' ' -f1 /proc/uptime)"
    cat /proc/loadavg
    grep -E '^(cpu|procs_running|procs_blocked)' /proc/stat
    grep -E '^(MemTotal|MemFree|MemAvailable|Buffers|Cached|Shmem|SwapTotal|SwapFree|Slab|SReclaimable|CmaTotal|CmaFree):' /proc/meminfo
    for f in cpu memory; do [ -r /proc/pressure/$f ] && sed "s/^/psi_$f /" /proc/pressure/$f; done
    echo "freq $(cat /sys/devices/system/cpu/cpu[0-3]/cpufreq/scaling_cur_freq 2>/dev/null | tr '\n' ' ')"
    echo "wlan $(cat /sys/class/net/wlan0/statistics/rx_bytes /sys/class/net/wlan0/statistics/tx_bytes 2>/dev/null | tr '\n' ' ')"
    i=$((i + 1)); sleep "$iv"
  done
  echo "== snap_end $(cut -d' ' -f1 /proc/uptime)"; snap
  echo "== done"
} > "$out" 2>/dev/null
