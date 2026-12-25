---
id: WIN-5.1
title: hipリンク経路のWindows化（-l形式・hsa-runtime64インポートlib・HIP_RUNPATH・--wrap代替）
status: To Do
assignee: []
created_date: '2026-12-25T14:13:54Z'
labels: []
milestone: m-1
dependencies: []
parent_task_id: WIN-5
ordinal: 5100
workflow_history:
  - at: '2026-12-25T14:13:56Z'
    status: To Do
---

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 make WIN=1 で libosmos_hip.a がビルドできる
- [ ] #2 tests/gpu/*.hip 158枚（test_mm_fp4除く）のリンクが bin/gpu/ まで通る
- [ ] #3 ALLOC_COUNT_WRAP の2テスト（engine_ledger・vision）が /ALTERNATENAME で通るか、スキップ(77)理由をメモ
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Makefile 150行頃の gpu ルールが Linux 前提: -L/-l 形式、-lhsa-runtime64、HIP_RUNPATH(@rpath)、-Wl,--wrap=hipMalloc... は GNU ld 専用。hipcc 自体は WIN-3 で gfx1151 コンパイル済み、hsa-runtime64 相当は WIN-2 で確認済み。FPC(clの-ffp-contract=off相当なし)はリンクでは効かず、実行パリティは WIN-5.2 の側で出る。
<!-- SECTION:NOTES:END -->
