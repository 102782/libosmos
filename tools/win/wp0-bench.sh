#!/usr/bin/env bash
# WIN-13.1(WP0): 基準値取得（3構成 x 3回）+ OSMO_WAIT_STATS（sleep 落ち回数・実時間）
# 先生の PowerShell で（gufo を閉じてから）:
#   & "C:\Program Files\Git\bin\bash.exe" -lc "cd ~/ghq/github.com/102782/libosmos && bash tools/win/wp0-bench.sh"
# 生ログは build/wp0-<構成>-*.log、サマリは build/wp0-summary-*.log（各 round 行と wait-stats 最終行を抽出）。
set -u
cd "$(dirname "$0")/../.."
mkdir -p build
SUM="build/wp0-summary-$(date +%Y%m%d-%H%M).log"

run() { # $1=ラベル $2..=構成固有env。ROUNDS=3 は全構成共通
  local label="$1"; shift
  echo "" | tee -a "$SUM"
  echo "== [$label] start $(date +%H:%M:%S) $*" | tee -a "$SUM"
  local log="build/wp0-$label-$(date +%Y%m%d-%H%M%S).log"
  env OSMO_WAIT_STATS=1 ROUNDS=3 "$@" bash tools/win/bench-session.sh >"$log" 2>&1
  local rc=$?
  # WIN-13.2/WP1(AC3): 生成テキストを構成別に退避（上書きされる build/win7-resp-*.json を保持）
  for f in build/win7-resp-*.json; do [ -f "$f" ] && cp "$f" "build/text-$label-$(basename "$f" .json).txt"; done
  grep -E "^round |TIMEOUT|server died" "$log" | tee -a "$SUM"
  # wait-stats はサーバログ（$OUT=build/win7-bench-*）側に出る。taskkill /F なので atexit 分は無く、256回ごと dumps の末尾が最終値
  local srv
  srv=$(ls -t build/win7-bench-*.log 2>/dev/null | head -1)
  [ -n "$srv" ] && grep "wait-stats" "$srv" | tail -2 | tee -a "$SUM"
  echo "   (rc=$rc log=$log srv=${srv:-none})" | tee -a "$SUM"
}

# A: muse-glimmer（WIN-7 構成: ctx32768・fill=osmos.json の 3）
run A-muse
# B: Qwen4 discrete（WIN-10 比較表と同じ budget 64 + OSMO_DISCRETE=1）
run B-q4-disc64 CFG=build/osmos-budget64.json MODEL=qwen4 OSMO_DISCRETE=1
# C: Qwen4 streamed（基準 osmos.json = budget 20 / fill 0）
run C-q4-stream20 CFG=C:/models/qwen4-35b/osmos.json MODEL=qwen4

echo "" | tee -a "$SUM"
echo "== WP0 done $(date +%H:%M:%S) → 各 log の round 3行の中央値/最小/最大を docs/10_調査記録.md へ" | tee -a "$SUM"
