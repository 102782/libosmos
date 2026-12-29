#!/usr/bin/env bash
# WIN-11: 全常駐(budget_gib 64)の 'experts table' 拒否を ledger_why 付きで再現（gufo を閉じてから先生が実行）
# 拒否メッセージに「X asked, Y left (...kept)」が出れば台帳RAM側、無ければ hipMalloc/hipMemcpy の実失敗。
set -u
cd "$(dirname "$0")/../.."
mkdir -p build
B=${OSMO_BUDGET:-64}
sed 's/"budget_gib": *20/"budget_gib": '"$B"'/' "C:/models/qwen4-35b/osmos.json" > build/osmos-budget$B.json
CFG=build/osmos-budget$B.json MODEL=qwen4 WAIT=${WAIT:-240} bash tools/win/bench-session.sh
