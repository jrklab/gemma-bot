#!/usr/bin/env bash
# Start the brain's two Gemma 4 model servers (llama.cpp), wait until both answer /health, and
# keep them running until Ctrl-C, which stops both and frees their memory (~26 GB; ~5.3 GB with
# --small). The commands and files are docs/setup/computer.md's, sections 5 and 6.
#
#   tools/start_models.sh            # 26B-A4B on :8081 (plans, first sightings) + E2B on :8082 (repeat looks)
#   tools/start_models.sh --small    # E2B on :8082 only; then pass --small to the brain's commands
#
# GEMMA_BOT_MODELS overrides the model folder (default ~/models/gguf). Each server's output goes
# to runs/models/<alias>.log.
set -u

MODELS="${GEMMA_BOT_MODELS:-$HOME/models/gguf}"
LOGS="$(cd "$(dirname "$0")/.." && pwd)/runs/models"
# The flags every robot run was tested with (computer.md section 6): one slot, 4096 context,
# 70 image tokens per frame.
FLAGS=(-ngl 99 --jinja -np 1 -c 4096 --swa-full --cache-ram 0 --image-min-tokens 70 --image-max-tokens 70)
WAIT_S=300   # seconds for both to load; generous, for a slow disk

SERVERS=("gemma4-26b 8081 gemma-4-26B_gemma-4-26B-A4B-it-UD-Q4_K_M.gguf gemma-4-26B_mmproj-F16.gguf"
         "gemma4-e2b 8082 gemma-4-E2B_gemma-4-E2B-it-Q4_K_M.gguf gemma-4-E2B_mmproj-F16.gguf")
case "${1:-}" in
  --small) SERVERS=("${SERVERS[1]}") ;;
  "") ;;
  -h|--help) sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
  *) echo "unknown option: $1 (use --small, or nothing)" >&2; exit 2 ;;
esac

command -v llama-server >/dev/null || { echo "llama-server not found: install it (docs/setup/computer.md, section 4)" >&2; exit 1; }
healthy() { curl -s -m 2 "http://127.0.0.1:$1/health" | grep -q '"ok"'; }
mkdir -p "$LOGS"

PIDS=()
stop() {
  trap - INT TERM
  if [ ${#PIDS[@]} -gt 0 ]; then
    kill "${PIDS[@]}" 2>/dev/null
    wait "${PIDS[@]}" 2>/dev/null
    echo "model servers stopped; their memory is free"
  fi
  exit "${1:-0}"
}
trap 'stop 0' INT TERM

for s in "${SERVERS[@]}"; do
  set -- $s; alias=$1 port=$2 model=$MODELS/$3 proj=$MODELS/$4
  if healthy "$port"; then
    echo "$alias: already running on :$port, left as it is"
    continue
  fi
  if lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "port $port is taken by another program: lsof -nP -iTCP:$port -sTCP:LISTEN" >&2; stop 1
  fi
  for f in "$model" "$proj"; do
    [ -f "$f" ] || { echo "missing $f (docs/setup/computer.md, section 5)" >&2; stop 1; }
  done
  llama-server -m "$model" --mmproj "$proj" --alias "$alias" --port "$port" "${FLAGS[@]}" \
    >"$LOGS/$alias.log" 2>&1 &
  PIDS+=($!)
  echo "$alias: starting on :$port (log: runs/models/$alias.log)"
done

for s in "${SERVERS[@]}"; do
  set -- $s; alias=$1 port=$2
  for ((i = 0; i < WAIT_S; i++)); do
    healthy "$port" && break
    for p in ${PIDS[@]+"${PIDS[@]}"}; do
      kill -0 "$p" 2>/dev/null || { echo "a model server exited; the end of its log:" >&2; tail -5 "$LOGS"/*.log >&2; stop 1; }
    done
    sleep 1
  done
  healthy "$port" || { echo "$alias not ready after ${WAIT_S}s: see runs/models/$alias.log" >&2; stop 1; }
done

echo "models ready: $(for s in "${SERVERS[@]}"; do set -- $s; printf '%s :%s  ' "$1" "$2"; done)"
if [ ${#PIDS[@]} -eq 0 ]; then
  echo "(all were already running; stop them where they were started)"
  exit 0
fi
echo "leave this running; Ctrl-C stops the servers and frees their memory"
wait
stop 0
