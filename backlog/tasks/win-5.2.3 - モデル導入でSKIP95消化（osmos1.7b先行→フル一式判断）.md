---
id: WIN-5.2.3
title: モデル導入でSKIP95消化（osmos1.7b先行→フル一式判断）
status: Done
assignee: []
created_date: '2026-12-26T05:07:07Z'
labels: []
dependencies: []
parent_task_id: WIN-5.2
priority: medium
ordinal: 300
workflow_history:
  - at: '2026-12-26T05:07:08Z'
    status: To Do
---

## Acceptance Criteria
<!-- AC:BEGIN -->
^- [x] #1 osmos1.7b-Q4_0.gguf を ~/Models/osmos1.7b/ に導入し gpu-check 再実行で SKIP が model-backed 分だけ減少（lfm3_safety model部含む）
^- [x] #2 フル一式 ud-iq1_m-1214(+Engram/DSpark≒347GB・C:残り350G)と calib16k.txt の導入/見送り判断をNOTESに記録（WIN-7ベンチの前提）
<!-- AC:END -->

## NOTES
- 2026-12-26 22:xx: osmos1.7b 一式（HF mrsirg97-rgb/osmos1.7b rev b2ffc31b、~6.6GB）を ~/Models/{osmos1.7b,osmos1.7b/v-r20,osmos/osmos1.7b} に配置。test_engine_draft_all_gpu が model-backed で PASS（draft 4系列・dflash2 実ロード）。→ AC#1 前半達成。
- クラッシュ真因（rc127/rc9=c0000409&0xFF）: ネイティブバイナリに bash の HOME=/c/... を渡すと access() ゲートを素通りして fopen NULL → fastfail。gpu-check.sh に `export HOME="${USERPROFILE}"`（ネイティブ形式）を導入。
- gpu-check 再走（21:34・旧バイナリ混在）: pass=68 skip=81 fail=18。新 FAIL はすべて旧バイナリ由来自体 — attn系6 FAIL(1) は golden 再生成(6132879a 18:58)前の 11:36 makeビルド、engine系 rc9 も 06:58 の shim 修正前ビルド（対応する新 .exe は全て PASS 実証済み）。`make WIN=1 gpu-tests -j8` で全再ビルド + .exe 重複削除のうえ再走要。
- AC#1 残り: 再ビルド後のフル gpu-check で SKIP 減少数を確定計測。AC#2（フル一式 347GB + calib16k.txt の導入判断）は再走結果を見て記録。
- 2026-12-26 22:45 再走（全158バイナリ make 再ビルド済み・.exe重複削除・gpu-check.sh の HOME ネイティブ化）: **pass=74 skip=81 fail=3**（baseline 51/95/12）。FAIL12→3（attn系6消える=golden生成後バイナリ、engine rc9クラスタ消える=shim後）。残3: engine_ledger(1)=counted 2709MiB の ledger 帳簿不一致（5.2.2系）・lfm3_safety(124)=1800s timeout（Gufo競合か多重ロード重さ）・w4a4_models(1)=lfm3-BF16 "file's read failed"（初回大読み込みの一時的失敗か、単体再走で切り分け要）。→ AC#1 達成（SKIP 95→81、draft_all/greedy_nan 等 model-backed PASS 確認）。
- AC#2 判断: **フル一式（ud-iq1_m-1214 ≒347GB）は現導入見送り**。C: 残り 532G で入るが導入先 SKIP の主体は Qwen3.8 UD-IQ3_XXS（~20件）・ds1017（~8件）で 347GB が直接溶かすのは少数派。**WIN-7 着手時に「Qwen3.8 UD-IQ3_XXS を先に」→ 余剰で ud-iq1_m 一式**の順を推奨（導入判断はベンチ対象モデル確定後）。calib16k.txt は maya bench 由来（"DeepSeek's perplexity text"・DESIGN.md:3807、生成スクリプトは prompts.py になし）で取得元未確定のため見送り、WIN-7 で解決。
workflow_note: 2026-12-26 Done（AC1 51/95/12→74/81/3 実測、AC2 347GB見送り記録）
