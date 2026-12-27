#!/usr/bin/env bash
# WIN-6: muse-glimmer-1.5 サーブスモーク（先生のターミナルで実行。Gufo を止める必要なし）
# 使い方: bash tools/win/serve-smoke.sh [--ctx 32768] [--keep]
#   --keep  smoke 成功後もサーバーを生かし続ける（別窓から curl 可）。既定は終了時に停止。
set -u
cd "$(dirname "$0")/../.."
CTX=32768
KEEP=0
while [ $# -gt 0 ]; do
  case "$1" in
    --ctx) CTX="$2"; shift 2 ;;
    --keep) KEEP=1; shift ;;
    *) echo "unknown flag: $1" >&2; exit 2 ;;
  esac
done

. tools/win/env.sh
CFG="C:/models/osmos/muse-glimmer-1.5/osmos.json"
LOG="build/serve-smoke.log"
API="./bin/osmos-api.exe --config $CFG --engine ./bin/osmos-serve.exe --port 8091 --ctx $CTX"

$API > "$LOG" 2>&1 &
SRV=$!
trap '[ "$KEEP" = 1 ] || kill $SRV 2>/dev/null' EXIT

echo "waiting /health (モデルロードで 1-2 分かかります)..."
for i in $(seq 1 120); do
  sleep 2
  kill -0 $SRV 2>/dev/null || { echo "server died (rc?): see $LOG:"; tail -20 "$LOG"; exit 1; }
  curl -sf "http://127.0.0.1:8091/health" >/dev/null && { echo "healthy after $((i*2))s"; break; }
  [ "$i" = 120 ] && { echo "TIMEOUT waiting /health"; tail -20 "$LOG"; exit 1; }
done

echo "--- chat smoke (1+1 は?) ---"
curl -s http://127.0.0.1:8091/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"osmos-muse-glimmer-1.5","messages":[{"role":"user","content":"1+1は？一言で。"}],"max_tokens":32}' | tail -c 1200
echo
if [ "$KEEP" = 1 ]; then
  trap - EXIT
  echo "server kept on :8091 (pid $SRV). stop: kill $SRV"
  wait $SRV
fi
