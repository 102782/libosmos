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
  python - "$ct" "$BASE" <<'EOF'
import json,sys
cfg=json.load(open(sys.argv[2]))
cfg["cpu_threads"]=int(sys.argv[1])
json.dump(cfg,open("build/osmos-lane%s.json"%sys.argv[1],"w"),indent=1)
EOF
  log="build/wp2-lane$ct-$(date +%Y%m%d-%H%M%S).log"
  echo "== [lane$ct] start $(date +%H:%M:%S)" | tee -a "$SUM"
  CFG="build/osmos-lane$ct.json" MODEL=qwen4 ROUNDS=3 bash tools/win/bench-session.sh >"$log" 2>&1
  grep -E "^round |server died" "$log" | tee -a "$SUM"
done
echo "== WP2 lane bench done $(date +%H:%M:%S)" | tee -a "$SUM"
