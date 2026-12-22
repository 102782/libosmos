---
id: WIN-3
title: hipcc --offload-arch=gfx1151で.hip 1枚をコンパイル
status: In Progress
assignee: []
created_date: '2026-12-22T14:09:35Z'
updated_date: '2026-12-22T15:36:54Z'
field_updated_at:
  status: '2026-12-22T15:36:54.690Z'
  content: '2026-12-22T15:36:54.690Z'
labels: []
milestone: m-0
dependencies:
  - WIN-1
priority: high
ordinal: 3000
workflow_history:
  - at: '2026-12-22T14:09:37Z'
    status: To Do
  - at: '2026-12-22T15:36:54Z'
    from: To Do
    status: In Progress
---

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 WMMA intrinsicを使うkernels/*.hipが1枚成功
- [ ] #2 wave32/マスク型(_sync系)の差異を記録
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
初射: PS5 '>' がUTF-16LE+BOMを書きclang不対応でfatal（toolchainは無罪、gfx1151デバイスパス到達・clang/lld-linkはvenv内_rocm_sdk_devel解決済み）。再射は Set-Content -Encoding ascii
<!-- SECTION:NOTES:END -->
