#!/usr/bin/env bash
# api が渡すのと同じ serve コマンド単体で READY までの実測時間をはかる（gufo を閉じて実行すること）
# 使い方: bash tools/win/serve-ready-time.sh   # 結果は build/serve-ready-time.log
set -u
cd "$(dirname "$0")/../.."
. tools/win/env.sh
M=C:/models/osmos/.hf/meta-models/Muse-Glimmer-1.5-30B-GGUF
LOG=build/serve-ready-time.log
: > "$LOG"
START=$SECONDS
# READY が出たら kill（EOF では抜けない実測あり）。elapsed ≒ READY 到達時刻
./bin/osmos-serve.exe \
  --model "$M/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" \
  --dspark "$M/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" \
  --vision "$M/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf" \
  --max-context 32768 --budget auto --parallel 1 --max-tokens 4096 --fill 3 \
  < /dev/null >> "$LOG" 2>&1 &
SPID=$!
DONE=0
for i in $(seq 1 300); do
  grep -q "^READY " "$LOG" && { echo "healthy after ${i}s" >> "$LOG"; DONE=1; break; }
  kill -0 $SPID 2>/dev/null || { echo "serve died at ${i}s" >> "$LOG"; DONE=1; break; }
  sleep 2
done
[ "$DONE" = 1 ] || echo "TIMEOUT waiting READY (600s)" >> "$LOG"
kill $SPID 2>/dev/null
tail -8 "$LOG"
