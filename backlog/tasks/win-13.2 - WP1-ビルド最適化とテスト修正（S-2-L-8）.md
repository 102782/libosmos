---
id: WIN-13.2
title: WP1 ビルド最適化とテスト修正（S-2, L-8）
status: In Progress
assignee: []
created_date: '2026-12-30T07:21:51Z'
updated_date: '2026-12-30T11:10:31Z'
field_updated_at:
  status: '2026-12-30T11:10:31.230Z'
  content: '2026-12-30T11:10:31.231Z'
labels: []
dependencies:
  - WIN-13.1
parent_task_id: WIN-13
ordinal: 200
workflow_history:
  - at: '2026-12-30T07:21:53Z'
    status: To Do
  - at: '2026-12-30T11:10:31Z'
    from: To Do
    status: In Progress
    checked: {ac: [1, 2]}
---

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 cl /O2でfp_contract(off)既定化・INLINE解決・test_cpu_q8がclで通る
- [x] #2 build.pyのfails.append修正（dict側）とDEPFLAGS二重管理の解消
- [ ] #3 参照パッチのWP1相当ハンクのみ取り込み（一括適用しない）
<!-- AC:END -->
