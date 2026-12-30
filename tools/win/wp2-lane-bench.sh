#!/usr/bin/env bash
# WIN-13.3(WP2/AC4): CPU lane あり・なしの tok/s（C-q4-stream20 基準に cpu_threads を注入）
# 先生の PowerShell で（gufo を閉じてから）:
#   & "C:\Program Files\Git\bin\bash.exe" -lc "cd ~/ghq/github.com/102782/libosmos && bash tools/win/wp2-lane-bench.sh"
set -u
cd "$(dirname "$0")/../.."
mkdir -p build
SUM="build/wp2-summary-$(date +%Y%m%d-%H%M).log"
BASE=C:/models/qwen4-35b/osmos.json
for ct in 0 8; do
  # shortcut: 1行目が "{" 前提で先頭にキー注入（cpu_threads 既存なら要 python 化）。python は git-bash に無い（uv のみ）
  sed "1s/{/{\n  \"cpu_threads\": $ct,/" "$BASE" > "build/osmos-lane$ct.json"
  log="build/wp2-lane$ct-$(date +%Y%m%d-%H%M%S).log"
  echo "== [lane$ct] start $(date +%H:%M:%S)" | tee -a "$SUM"
  CFG="build/osmos-lane$ct.json" MODEL=qwen4 ROUNDS=3 bash tools/win/bench-session.sh >"$log" 2>&1
  grep -E "^round |server died" "$log" | tee -a "$SUM"
done
echo "== WP2 lane bench done $(date +%H:%M:%S)" | tee -a "$SUM"
