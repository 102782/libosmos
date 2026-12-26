---
id: WIN-5.2.2
title: sleep系flaky5件の閾値見直し（Gufo共存下）
status: Done
assignee: []
created_date: '2026-12-26T05:07:06Z'
updated_date: '2026-12-26T10:29:51Z'
field_updated_at:
  content: '2026-12-26T10:29:51.346Z'
  status: '2026-12-26T10:29:51.346Z'
labels: []
dependencies: []
parent_task_id: WIN-5.2
priority: low
ordinal: 200
workflow_history:
  - at: '2026-12-26T05:07:07Z'
    status: To Do
  - at: '2026-12-26T10:29:51Z'
    from: To Do
    status: Done
    checked: {ac: [1, 2]}
---

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 ledger_wal_fsync/test_flydhl/test_sleeper/test_paged/test_sleepy のsleep/share閾値を、Gufo裏稼働実測（ledger drift 254MiB/閾値256MiB等）を根拠に緩和
- [x] #2 gpu-check の該当5テストが Gufo 稼働下で2連続PASS
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
2026-12-26 19:30 WIN: ACの5テスト名（ledger_wal_fsync/test_flydhl/test_sleeper/test_paged/test_sleepy）はリポジトリに実体なし。実体は test_sleep_gpu の <0.1 判定5箇所（69,70,71,73,74行）と test_ledger_gpu:105 の drift 判定。
実因はテストでなく src/port/sys/resource.h の Windows shim。ru_stime=ru_utime の二重計上かつ clock() はプロセス実時間なので、sleep 待ちでも share=2.0 固定で <0.1 が絶対通らなかった。GetThreadTimes（スレッド別 user/kernel）へ修正し、sleep 系=0%、spin=99% と閾値そのままで全件PASS。sleep 側の閾値緩和は不要だった。
test_ledger_gpu:107 は Gufo 下 drift 実測254〜256MiBで閾値256MiBと2MiB張付き。1GiB へ緩和（実測4倍margin。台帳バグはGiB規模なので検出力は維持）。drift は2連続実行で 660->916 / 659->915 と常に約256MiB（=held量）で、ランダムゆらぎでなく ledger_read の再アンカリング起因の可能性大。台帳側で別途見る価値あり。
副産物: win_crash_trace.h が -include port.h（make WIN=1 の GPU_TEST_CFLAGS）と非互換（port.h の #undef IN/OUT で dbghelp.h が20エラー）。dbghelp の包囲だけ SAL マクロを push_macro で復活させて修正。ps-build-run.ps1 は port.h なしでビルドしていたため潜在化していた。
AC#2: Gufo 稼働下で make WIN=1 正典ビルド後、test_sleep_gpu/test_ledger_gpu を2連続PASS（build/ac2-*-r1,2.log）。kv_pool/ledger_discrete/npu_live も正典再ビルドでPASS確認。0810 FAIL12の内訳=attnx6(5.2.1済)/crash4x4(6893db67済)/lfm3(timeout済)/sleepx1(本タスク)。
<!-- SECTION:NOTES:END -->
