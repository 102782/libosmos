---
id: WIN-13.3
title: WP2 onceとCPU機能判定（S-7, S-3, L-3）
status: To Do
assignee: []
created_date: '2026-12-30T07:21:53Z'
labels: []
dependencies:
  - WIN-13.2
parent_task_id: WIN-13
ordinal: 300
workflow_history:
  - at: '2026-12-30T07:21:54Z'
    status: To Do
---

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 pthread_onceをINIT_ONCE化（sizeof一致static_assertで担保）
- [ ] #2 CPUIDプローブが一度だけ走る（ds4/m5で確認）
- [ ] #3 f16変換をF16Cへ（test_cpu_q8のビット一致維持）
<!-- AC:END -->
