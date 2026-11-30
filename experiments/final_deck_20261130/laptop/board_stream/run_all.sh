#!/usr/bin/env bash
# The report's board load rows (5.4) on the deck's model, crop-min vs one full window, same session (user 11-30:
# "md 파일에 있는 보드 성능 시험도 지금 바뀐 모델에서 다시 해야하는거 있으면 다시해줘"). TV on the home app, no YouTube
# (a video needs the remote). Conditions: idle (5 min samples), 4 CPU workers L4 and 2 memory-copy workers M2 (3 min).
# Stops the laptop :8002 Realtime stream first (one board stream reader) and restarts it at the end, also on error.
set -u
P=$(cd "$(dirname "$0")" && pwd)
B=root@192.168.50.80
export PAT='stream_run|csi_stream|load_worker|WebAppMgr|starfish-media-pipeline|surface-manager'
bssh() { ssh -o ConnectTimeout=5 -o BatchMode=yes "$B" "$@" 2>/dev/null </dev/null; }
tv() {
  ssh -tt -o ConnectTimeout=5 -o BatchMode=yes "$B" 'luna-send -n 1 -f luna://com.webos.applicationManager/getForegroundAppInfo "{}" | grep appId; luna-send -n 1 -f luna://com.webos.service.tvpower/power/getPowerState "{}" | grep "\"state\""' \
    </dev/null 2>/dev/null | tr -d '\r ' | paste -sd' '
}
cleanup() {
  bssh "/var/csi/stream/perf/load_ctl.sh stop"
  curl -s -m 40 -X POST http://127.0.0.1:8002/api/realtime/start > /dev/null && echo "realtime restarted $(date +%H:%M:%S)"
}
trap cleanup EXIT
curl -s -m 40 -X POST http://127.0.0.1:8002/api/realtime/stop > /dev/null && echo "realtime stopped $(date +%H:%M:%S)"
for i in $(seq 1 30); do bssh 'ps -o args | grep -q "[c]si_stream.sh"' || break; sleep 2; done
echo "tv: $(tv)"
"$P/run_cm.sh" C_cm cropmin 100 151
"$P/run_cm.sh" C_base base 100 151
for spec in "L4 4 0" "M2 0 2"; do
  set -- $spec; LV=$1
  echo "=== level $LV: $2 cpu + $3 mem workers $(date +%H:%M:%S) tv: $(tv)"
  bssh "/var/csi/stream/perf/load_ctl.sh start cm$LV $2 $3"
  sleep 20
  "$P/run_cm.sh" "S_${LV}_cm" cropmin 75 91
  "$P/run_cm.sh" "S_${LV}_base" base 75 91
  bssh "/var/csi/stream/perf/load_ctl.sh stop"
  echo "-- tv: $(tv)"
  sleep 10
done
echo "ALL DONE $(date +%H:%M:%S)"
