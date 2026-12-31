---
id: WIN-13.5
title: WP4 時計・待機・同期（S-1, S-6, M-3, M-4, M-5, L-7）
status: In Progress
assignee: []
created_date: '2026-12-30T07:21:56Z'
labels: []
dependencies:
  - WIN-13.4
parent_task_id: WIN-13
ordinal: 500
workflow_history:
  - at: '2026-12-30T07:21:58Z'
    status: To Do
---

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 nanosleep=waitable timer高分解能・MONOTONIC=QPC
- [ ] #2 atomic load/storeをvolatile系へ（SEQ_CST storeのみxchg維持）
- [ ] #3 mutex=SRWLOCK・cond=CONDITION_VARIABLE化（再帰ロック箇所確認）
- [ ] #4 WP0の結果でspin区間方針を決定し構成A〜Cのtok/s記録
<!-- AC:END -->
