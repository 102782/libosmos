#!/usr/bin/env bash
# WIN-11: 全常駐(budget_gib 64)の 'experts table' 拒否を ledger_why 付きで再現（gufo を閉じてから先生が実行）
# 拒否メッセージに「X asked, Y left (...kept)」が出れば台帳RAM側、無ければ hipMalloc/hipMemcpy の実失敗。
set -u
cd "$(dirname "$0")/../.."
mkdir -p build
sed 's/"fill_gib"/"budget_gib": 64, "fill_gib"/' "C:/models/osmos/muse-glimmer-1.5/osmos.json" > build/osmos-budget64.json
CFG=build/osmos-budget64.json WAIT=${WAIT:-240} bash tools/win/bench-session.sh
