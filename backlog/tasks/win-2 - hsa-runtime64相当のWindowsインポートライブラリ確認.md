---
id: WIN-2
title: hsa-runtime64相当のWindowsインポートライブラリ確認
status: In Progress
assignee: []
created_date: '2026-12-22T14:09:33Z'
updated_date: '2026-12-22T16:00:35Z'
field_updated_at:
  status: '2026-12-22T16:00:35.047Z'
  content: '2026-12-22T16:00:35.048Z'
labels: []
milestone: m-0
dependencies:
  - WIN-1
ordinal: 2000
workflow_history:
  - at: '2026-12-22T14:09:35Z'
    status: To Do
  - at: '2026-12-22T16:00:35Z'
    from: To Do
    status: In Progress
---

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Makefile:121の-lhsa-runtime64がそのまま通るか判明しタスクコメントに記録
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
実測: pip配布にhsa*.lib/dllなし。在库: amdhip64.lib(HIP)/amdocl64/amd_comgr+HIP系。HSA直接使用はhip_slots.cのみ(hsa_iterate_agents/pool_allocate/agents_allow_access、fail-closed)+テストの--wrap。npu_xrtはXRT用でStrix HIPビルドでは不要方向。判定待ち: amdhip64.libにhsaシンボル有無+hsaヘッダ有無 → (a)リンク名変更 or (b)hip_slots.cをhipMalloc張替
<!-- SECTION:NOTES:END -->
