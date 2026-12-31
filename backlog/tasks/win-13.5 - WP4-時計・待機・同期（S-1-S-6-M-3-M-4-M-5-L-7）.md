---
id: WIN-13.5
title: WP4 時計・待機・同期（S-1, S-6, M-3, M-4, M-5, L-7）
status: Done
assignee: []
created_date: '2026-12-30T07:21:56Z'
updated_date: '2026-12-31T14:18:00Z'
field_updated_at:
  status: '2026-12-31T14:18:00.000Z'
labels: []
dependencies:
  - WIN-13.4
parent_task_id: WIN-13
ordinal: 500
workflow_history:
  - at: '2026-12-30T07:21:58Z'
    status: To Do
  - at: '2026-12-31T14:13:37Z'
    from: To Do
    status: In Progress
  - at: '2026-12-31T14:18:00Z'
    from: In Progress
    status: Done
    checked: {ac: [1, 2, 3, 4]}
---

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 nanosleep=waitable timer高分解能・MONOTONIC=QPC
- [x] #2 atomic load/storeをvolatile系へ（SEQ_CST storeのみxchg維持）
- [x] #3 mutex=SRWLOCK・cond=CONDITION_VARIABLE化（再帰ロック箇所確認）
- [x] #4 WP0の結果でspin区間方針を決定し構成A〜Cのtok/s記録
<!-- AC:END -->
