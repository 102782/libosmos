---
id: WIN-4.1
title: MSVC残り4コンパイルエラー潰し（libevt -I / lane.c __atomic_* / q8.c _Float16）
status: Done
assignee: []
created_date: '2026-12-24T14:27:07Z'
updated_date: '2026-12-24T15:10:42Z'
field_updated_at:
  status: '2026-12-24T15:10:42.706Z'
  content: '2026-12-24T15:10:42.706Z'
labels: []
milestone: m-0
dependencies: []
parent_task_id: WIN-4
priority: high
ordinal: 8000
workflow_history:
  - at: '2026-12-24T14:27:09Z'
    status: To Do
  - at: '2026-12-24T15:10:42Z'
    from: To Do
    status: Done
    checked: {ac: [1, 2, 3, 4]}
---

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 fetchq.c/reads.c: -Ithird_party/libevt/includeで通る
- [x] #2 lane.c: port.hに_MSC_VER向け__atomic_*エミュ（bool/int/unsigned/uint64+seq）で通る
- [x] #3 q8.c: f16()の_MSC_VER差し替えで通る
- [x] #4 スイープ110/110（hip_*とcuda_slots.c除く）
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
2026-12-24 MSVCスイープ110/110達成(cl 14.50, /std:c17 /experimental:c11atomics -FIport.h -D_USE_MATH_DEFINES)。AC#2: port.hに_MSC_VER向け__atomic_*エミュ(Interlocked+sizeof分岐)。AC#3: q8.c f16の_MSC_VER再バイアス、32768値総当たり一致。追加: MSVCはsizeofを>>右辺に使えない(C2143)ためCPU_ISSETをenum定数化、q8.cのrnをenum化。注意: このマシンにgcc無くGCC回帰未再確認(変更は_MSC_VER/_WIN32ガード内+q8.cのenumのみ、GCCでは無害なはず)。
<!-- SECTION:NOTES:END -->
