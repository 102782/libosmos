---
id: WIN-4.1
title: MSVC残り4コンパイルエラー潰し（libevt -I / lane.c __atomic_* / q8.c _Float16）
status: To Do
assignee: []
created_date: '2026-12-24T14:27:07Z'
labels: []
milestone: m-0
dependencies: []
parent_task_id: WIN-4
priority: high
ordinal: 8000
workflow_history:
  - at: '2026-12-24T14:27:09Z'
    status: To Do
---

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 fetchq.c/reads.c: -Ithird_party/libevt/includeで通る
- [ ] #2 lane.c: port.hに_MSC_VER向け__atomic_*エミュ（bool/int/unsigned/uint64+seq）で通る
- [ ] #3 q8.c: f16()の_MSC_VER差し替えで通る
- [ ] #4 スイープ110/110（hip_*とcuda_slots.c除く）
<!-- AC:END -->
