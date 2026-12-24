---
id: WIN-4.3
title: portフラグをビルド系に反映（-FIport.h / -Isrc/port / c11atomics / utf-8 / libevt -I）
status: To Do
assignee: []
created_date: '2026-12-24T14:27:18Z'
updated_date: '2026-12-24T15:10:02Z'
field_updated_at:
  content: '2026-12-24T15:10:02.354Z'
labels: []
milestone: m-0
dependencies:
  - WIN-4.1
parent_task_id: WIN-4
ordinal: 10000
workflow_history:
  - at: '2026-12-24T14:27:20Z'
    status: To Do
---

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Makefile変種か変数でWindowsビルドが再現できる
- [ ] #2 git statusのport変更がコミット済み
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
スイープで実証済みMSVCフラグ: /std:c17 /utf-8 /experimental:c11atomics -D_USE_MATH_DEFINES -FIport.h -Isrc/port (+q8/lane/parに/arch:AVX512、image_stb.cに-Ithird_party/stb)。INCLUDE/LIB環境変数はvcvars相当を明示指定。
<!-- SECTION:NOTES:END -->
