---
id: WIN-1
title: ROCm 10.2 pip導入でhipInfoがgfx1151を認識
status: In Progress
assignee: []
created_date: '2026-12-22T14:09:32Z'
updated_date: '2026-12-22T15:03:33Z'
field_updated_at:
  status: '2026-12-22T14:56:14.380Z'
  content: '2026-12-22T15:03:33.041Z'
labels: []
milestone: m-0
dependencies: []
priority: high
ordinal: 1000
workflow_history:
  - at: '2026-12-22T14:09:33Z'
    status: To Do
  - at: '2026-12-22T14:56:14Z'
    from: To Do
    status: In Progress
---

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Win11 25H2 + Adrenalin 26.11.2 以上
- [ ] #2 hipInfo出力にRadeon 8060S/gfx1151
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
winver=26H2。matrix(2026-08-27時点)のSupport行は25H2で、26H2は未記載（matrixが古いだけ）。26H2+現行Adrenalinで実地確認に進む。残AC: Adrenalin 26.11.2以上確認 / hipInfoがgfx1151表示

Adrenalin 26.12.1 確認（26.11.2以上クリア）
<!-- SECTION:NOTES:END -->
