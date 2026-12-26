#!/usr/bin/env bash
# GPU動作確認: GufoがGPUを空けた時に回す。make gpu-tests のwin向けラッパ
# (makeは1失敗で全滅するので、全件回ってサマリ出るこちらを使う)。
# 使い方: bash tools/win/gpu-check.sh [対象glob]  # 例: bash tools/win/gpu-check.sh 'bin/gpu/test_ledger*'
cd "$(dirname "$0")/../.." || exit 1
. tools/win/env.sh
export PATH="C:/TheRock/build/lib:$PATH"
# native HOME: the tests are UCRT binaries — bash's /c/... HOME passes their access() gate but fopen() returns NULL and the loader dies c0000409 (WIN-5.2.3 probe)
export HOME="${USERPROFILE:-C:/Users/rocke}"
out=build/gpu-check-$(date +%Y%m%d-%H%M).log; mkdir -p build
{ for t in ${1:-bin/gpu/*} bin/bench/alloc_count_bench; do
  [ -x "$t" ] || continue
  timeout 1800 "$t" > "build/gpu-check-$(basename "$t").log" 2>&1; rc=$?
  case $rc in
    0)  echo "PASS $t" ;;
    77) echo "SKIP $t" ;;
    *)  echo "FAIL($rc) $t" ;;
  esac
done; } | tee "$out"
echo "== pass=$(LC_ALL=C grep -c '^PASS' "$out") skip=$(LC_ALL=C grep -c '^SKIP' "$out") fail=$(LC_ALL=C grep -c '^FAIL' "$out") log=$out"
