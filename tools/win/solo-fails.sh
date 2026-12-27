#!/usr/bin/env bash
# WIN-5.2 残FAIL3件の単体切り分け（先生用）: PowerShellのクォート問題を避けるためファイル化
export HOME="$USERPROFILE"
cd "$(dirname "$0")/../.."
for t in engine_ledger w4a4_models lfm3_safety; do
  echo "== $t"
  ./bin/gpu/test_${t}_gpu > "build/solo-$t.log" 2>&1
  echo "rc=$?"
done
