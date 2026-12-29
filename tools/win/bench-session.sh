#!/usr/bin/env bash
# WIN-7: muse-glimmer-1.5 単一ストリーム greedy デコードの実測（README 公称 106 tok/s greedy coding session との乖離評価）
# 先生の PowerShell で（gufo を閉じてから）:
#   & "C:\Program Files\Git\bin\bash.exe" -lc "cd ~/ghq/github.com/102782/libosmos && bash tools/win/bench-session.sh"
# 公称環境は 128GB Strix Halo の 1M all-resident (23.1GiB)。本機は 32GB なので osmos.json 通り ctx=32768 での実測になる。
set -u
cd "$(dirname "$0")/../.."
# WIN-9 用: 環境変数で上書き可（CTX=2048 bash tools/win/bench-session.sh …）
CTX=${CTX:-32768}; TOKS=${TOKS:-512}; ROUNDS=${ROUNDS:-2}; FILL=${FILL:-}
# WIN-11: Win は hipMalloc へ CPU 書込不可 & ピン留め累計8GiB壁 → experts は discrete ルート（VRAM 常駐+H2D）が正。env のまま上書き可（無効化は OSMO_DISCRETE= ）
export OSMO_DISCRETE=${OSMO_DISCRETE-1}
# エンジン A/B 用: BASE_URL 指定時は起動済みサーバ（gufo 等）へ打つだけ。MODEL はそのサーバの id
BASE_URL=${BASE_URL:-}; MODEL=${MODEL:-osmos-muse-glimmer-1.5}
. tools/win/env.sh
CFG=${CFG:-"C:/models/osmos/muse-glimmer-1.5/osmos.json"}
# FILL 指定時は osmos.json の写し（fill_gib のみ差替。shard は絶対パスなので置き場自由）
[ -n "$FILL" ] && { mkdir -p build; sed -E "s/(\"fill_gib\"[: ]*)[0-9.]+/\1$FILL/" "$CFG" > "build/osmos-fill$FILL.json"; CFG="build/osmos-fill$FILL.json"; }
OUT="build/win7-bench-$(date +%Y%m%d-%H%M)_ctx${CTX}${FILL:+_fill${FILL}}.log"
API="./bin/osmos-api.exe --config $CFG --engine ./bin/osmos-serve.exe --port 8091 --ctx $CTX"
URL="${BASE_URL:-http://127.0.0.1:8091/v1}"
echo "== bench url=$URL model=$MODEL ctx=$CTX toks=$TOKS rounds=$ROUNDS fill=${FILL:-osmos.json}"

if [ -z "$BASE_URL" ]; then
$API > "$OUT" 2>&1 &
SRV=$!
# shortcut: bash の $! は MSYS PID で taskkill の Windows PID とずれるので画像名掃除（並列 osmos 起動中は使わない）
trap 'taskkill /IM osmos-api.exe /F /T >/dev/null 2>&1; taskkill /IM osmos-serve.exe /F /T >/dev/null 2>&1' EXIT
else
OUT=build/ab-$(date +%Y%m%d-%H%M)-$(basename "$URL" | tr -dc 'a-z0-9').log; SRV=""
fi

echo "waiting health (モデルロードで 1-2 分かかります)..."
for i in $(seq 1 ${WAIT:-300}); do
  sleep 2
  [ -n "$SRV" ] && { kill -0 $SRV 2>/dev/null || { echo "server died, see $OUT:"; tail -20 "$OUT"; exit 1; }; }
  curl -sf "$([ -n "$BASE_URL" ] && echo "${URL%/}/models" || echo "${URL%/v1}/health" )" >/dev/null && { echo "healthy after $((i*2))s"; break; }
  [ "$i" = "${WAIT:-300}" ] && { echo "TIMEOUT waiting health"; tail -20 "$OUT"; exit 1; }
done

BODY=build/win7-body.json   # mktemp の /tmp は native curl から見えない（build/ は cd 済み）
# warmup: 初回パスページ・prefix コストを落としてから計る
printf '{"model":"%s","messages":[{"role":"user","content":"Reply with OK."}],"max_tokens":8,"temperature":0}' "$MODEL" > "$BODY"
curl -s "$URL/chat/completions" -H 'Content-Type: application/json' --data-binary "@$BODY" > build/win7-warmup-resp.json
python -c "import json;print(json.load(open('build/win7-warmup-resp.json'))['choices'][0]['message']['content'])" 2>/dev/null || true

for r in $(seq 1 "$ROUNDS"); do
  printf '{"model":"%s","messages":[{"role":"user","content":"Write a Python function that merges two sorted lists into one sorted list, with docstring and type hints. Then explain its time complexity in one paragraph."}],"max_tokens":%d,"temperature":0}' "$MODEL" "$TOKS" > "$BODY"
  RESP=$(curl -s -w '\n%{time_total}' "$URL/chat/completions" -H 'Content-Type: application/json' --data-binary "@$BODY")
  T=$(echo "$RESP" | tail -1); J=$(echo "$RESP" | head -n -1)
  echo "$J" > "build/win7-resp-$r.json"   # 生成本文を確認用に保存
  CT=$(echo "$J" | grep -o '"completion_tokens": *[0-9]*' | head -1 | grep -o '[0-9]*$')
  if [ -n "$CT" ]; then
    awk -v c="$CT" -v t="$T" -v r="$r" 'BEGIN{printf "round %d: %d tok / %.1f s = %.1f tok/s\n", r, c, t, c/t}'
  else
    echo "round $r: completion_tokens _PARSE_FAIL（response tail）"; echo "$J" | tail -c 400
  fi
done
rm -f "$BODY"
# WIN-10: ラウンド完了直後（trap の kill 前）に常駐メモリを撮る。stdout が消せてもログに残す
{ echo "== WIN-10 capture $(date +%H:%M:%S)"
  powershell -NoProfile -Command 'Get-Process osmos-serve,osmos-api,gufo -ErrorAction SilentlyContinue | Select-Object Name,WorkingSet64,PrivateMemorySize64 | Format-Table -AutoSize'
  powershell -NoProfile -Command 'try { (Get-Counter "\GPU Dedicated Memory\*").CounterSamples | Select-Object InstanceName,CookedValue | Format-Table -AutoSize } catch { "GPU counter NA" }'
} >> "$OUT" 2>&1
[ -f "$OUT" ] && grep -iE "fit|gib" "$OUT" | tail -5   # ロード時のメモリ fit 行（公称 23.1GiB との比較材料。ctx32K なので縮む）
echo "== bench done log=$OUT"
