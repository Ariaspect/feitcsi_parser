#!/usr/bin/env bash
# Board runner load test on the deck's model (11-24 run_ours.sh with cm_stream_run.py in place of backend.stream_run).
# Usage: run_cm.sh LABEL MODE [WARM_S] [SAMPLE_N]   (MODE cropmin | base; model seq13pw, fold scnC, the 11-24 reference)
# Starts the runner (always-on stream + a judgment every 5 s, 1 BLAS thread), waits WARM_S, samples the board every 2 s
# SAMPLE_N times, stops the runner and cleans up its tree. Needs the laptop Realtime stream stopped (one stream reader).
set -u
LABEL=$1; MODE=$2; WARM=${3:-100}; N=${4:-151}
P=$(cd "$(dirname "$0")" && pwd)
PY=/home/cyphy/feitcsi_parser/.venv/bin/python
B=root@192.168.50.80
OUT=/var/csi/stream/perf/cm_$LABEL
PATTERN=${PAT:-'stream_run|csi_stream|WebAppMgr|starfish-media-pipeline|umediaserver|audiod|surface-manager'}
bssh() { ssh -o ConnectTimeout=5 -o BatchMode=yes "$B" "$@" 2>/dev/null </dev/null; }

echo "== $LABEL ($MODE) $(date +%H:%M:%S)"
if bssh 'ps -o args | grep -q "[c]si_stream.sh"'; then echo "board stream busy, abort"; exit 1; fi
bssh "rm -rf $OUT; mkdir -p $OUT; cd /tmp/bench_cm && DECK_NPZ=/tmp/bench_cm/deck_seed3_60.npz CM_MODE=$MODE OMP_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 setsid nohup python3 -W ignore /tmp/bench_cm/cm_stream_run.py --out $OUT --model seq13pw --fold scnC \
  --ref /var/csi/stream/perf/ref_seq13pw.npz --segs /tmp/csi-stream-perf --keep 3 --secs 1200 > $OUT/runner.log 2>&1 < /dev/null & echo started \$!"
sleep "$WARM"
bssh "echo sample_start \$(date +%s) > $OUT/marks; /tmp/board_sample2.sh /tmp/perf_$LABEL.txt $N 2 '$PATTERN'; echo sample_end \$(date +%s) >> $OUT/marks"
bssh "pid=\$(ps -o pid,args | grep '[c]m_stream_run' | awk '{print \$1}'); [ -n \"\$pid\" ] && kill -TERM \$pid; \
  i=0; while [ \$i -lt 30 ] && ps -o args | grep -q -E '[c]m_stream_run|[c]si_stream.sh'; do sleep 1; i=\$((i+1)); done; \
  for q in \$(ps -o pid,args | grep -E '[p]ing -I wlan0|[c]si_stream.sh' | awk '{print \$1}'); do kill \$q; done; sleep 1; \
  ps -o pid,args | grep -E '[c]si_stream|[p]ing -I|[c]m_stream_run' || echo 'board clean'"
bssh "cat /tmp/perf_$LABEL.txt" > "$P/perf_$LABEL.txt"
bssh "cat $OUT/judgments.jsonl" > "$P/judg_$LABEL.jsonl"
bssh "cat $OUT/marks" > "$P/marks_$LABEL.txt"
bssh "tail -3 $OUT/runner.log; tail -3 $OUT/stream.stderr"
"$PY" -I "$P/parse_sample2.py" "$P/perf_$LABEL.txt" "$LABEL" | grep -v '^JSON'
"$PY" -I "$P/parse_sample2.py" "$P/perf_$LABEL.txt" "$LABEL" | grep '^JSON' | cut -c6- > "$P/sum_$LABEL.json"
"$PY" -I "$P/judge_stats.py" "$P/judg_$LABEL.jsonl" "$P/marks_$LABEL.txt" | tee "$P/jstat_$LABEL.txt"
