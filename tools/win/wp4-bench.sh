#!/usr/bin/env bash
# WIN-13.5(WP4): 高分解能 nanosleep 適用後の sleep 実測 + spin 区間スイープ（A 構成）+ B/C 基準再測
# 先生の PowerShell で（gufo を閉じてから）:
#   & "C:\Program Files\Git\bin\bash.exe" -lc "cd ~/ghq/github.com/102782/libosmos && bash tools/win/wp4-bench.sh"
# 生ログ build/wp4-<構成>-*.log、サマリ build/wp4-summary-*.log（wp0-bench.sh と同じ抽出）。
# 判定: 各構成の wait-stats から sleep 合計/トークン所要比を出し、全構成 <1% なら spin 変更不要。
#       >=1% なら A のスイープで最大 tok/s の GPU_WAIT_SPIN_NS を採用値とする。
set -u
cd "$(dirname "$0")/../.."
. tools/win/env.sh
mkdir -p build
echo "== build $(date +%H:%M:%S)"
make WIN=1 api serve || { echo "build failed"; exit 1; }
SUM="build/wp4-summary-$(date +%Y%m%d-%H%M).log"

run() { # $1=ラベル $2..=構成固有env（wp0-bench.sh と同じ）
  local label="$1"; shift
  echo "" | tee -a "$SUM"
  echo "== [$label] start $(date +%H:%M:%S) $*" | tee -a "$SUM"
  local log="build/wp4-$label-$(date +%Y%m%d-%H%M%S).log"
  env OSMO_WAIT_STATS=1 ROUNDS=3 "$@" bash tools/win/bench-session.sh >"$log" 2>&1
  local rc=$?
  grep -E "^round |TIMEOUT|server died" "$log" | tee -a "$SUM"
  local srv
  srv=$(ls -t build/win7-bench-*.log 2>/dev/null | head -1)
  [ -n "$srv" ] && grep "wait-stats" "$srv" | tail -2 | tee -a "$SUM"
  echo "   (rc=$rc log=$log srv=${srv:-none})" | tee -a "$SUM"
}

# A: spin 区間スイープ（WP0 で sleep 1回 15.4ms だった構成。既定 50µs も対照として含む）
for s in 50000 500000 1000000 2000000; do
  run "A-spin$s" GPU_WAIT_SPIN_NS=$s
done
# B: Qwen4 discrete（sleeps 2 — spin 変更に無感と見て既定値のまま）
run B-q4-disc64 CFG=build/osmos-budget64.json MODEL=qwen4 OSMO_DISCRETE=1
# C: Qwen4 streamed
run C-q4-stream20 CFG=C:/models/qwen4-35b/osmos.json MODEL=qwen4

echo "" | tee -a "$SUM"
echo "== WP4 bench done $(date +%H:%M:%S) → round 3行の中央値と wait-stats から sleep比・採用spin を docs/10_調査記録.md へ" | tee -a "$SUM"
