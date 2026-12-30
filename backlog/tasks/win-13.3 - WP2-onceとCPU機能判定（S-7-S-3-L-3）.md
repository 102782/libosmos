---
id: WIN-13.3
title: WP2 onceとCPU機能判定（S-7, S-3, L-3）
status: Done
assignee: []
created_date: '2026-12-30T07:21:53Z'
updated_date: '2026-12-30T20:36:16Z'
field_updated_at:
  status: '2026-12-30T20:36:16.931Z'
  content: '2026-12-30T13:16:07.794Z'
labels: []
dependencies:
  - WIN-13.2
parent_task_id: WIN-13
ordinal: 300
workflow_history:
  - at: '2026-12-30T07:21:54Z'
    status: To Do
  - at: '2026-12-30T13:09:18Z'
    from: To Do
    status: In Progress
  - at: '2026-12-30T13:16:07Z'
    checked: {ac: [1, 2, 3]}
  - at: '2026-12-30T20:36:16Z'
    from: In Progress
    status: Done
---

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 pthread_onceをINIT_ONCE化（sizeof一致static_assertで担保）
- [x] #2 CPUIDプローブが一度だけ走る（ds4/m5で確認）
- [x] #3 f16変換をF16Cへ（test_cpu_q8のビット一致維持）
<!-- AC:END -->
