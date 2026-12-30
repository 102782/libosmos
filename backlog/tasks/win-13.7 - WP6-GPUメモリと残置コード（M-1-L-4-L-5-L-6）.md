---
id: WIN-13.7
title: WP6 GPUメモリと残置コード（M-1, L-4, L-5, L-6）
status: To Do
assignee: []
created_date: '2026-12-30T07:22:00Z'
labels: []
dependencies:
  - WIN-13.4
parent_task_id: WIN-13
ordinal: 700
workflow_history:
  - at: '2026-12-30T07:22:01Z'
    status: To Do
---

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 M-1はhipHostMalloc Default/Portableを実測して決める（ds4のみ使用）
- [ ] #2 muldiv_u64をsrc/cpu/muldiv.hへ集約（rowreadのmulhi_u64は据置）
- [ ] #3 resident.c:353 pre削除・host_slotsのregisteredをWindowsでは立てない
<!-- AC:END -->
