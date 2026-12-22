---
id: WIN-2
title: hsa-runtime64相当のWindowsインポートライブラリ確認
status: Done
assignee: []
created_date: '2026-12-22T14:09:33Z'
updated_date: '2026-12-22T16:53:45Z'
field_updated_at:
  status: '2026-12-22T16:53:45.987Z'
  content: '2026-12-22T16:53:45.070Z'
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
  - at: '2026-12-22T16:53:45Z'
    from: In Progress
    status: Done
---

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Makefile:121の-lhsa-runtime64がそのまま通るか判明しタスクコメントに記録
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
実測: pip配布にhsa*.lib/dllなし。在库: amdhip64.lib(HIP)/amdocl64/amd_comgr+HIP系。HSA直接使用はhip_slots.cのみ(hsa_iterate_agents/pool_allocate/agents_allow_access、fail-closed)+テストの--wrap。npu_xrtはXRT用でStrix HIPビルドでは不要方向。判定待ち: amdhip64.libにhsaシンボル有無+hsaヘッダ有無 → (a)リンク名変更 or (b)hip_slots.cをhipMalloc張替

判定(a): amdhip64.libがhsa_iterate_agents/hsa_amd_memory_pool_allocateをexport確認(llvm-nm)。→Windowsでは-lhsa-runtime64単に外す(hipccがamdhip64自動リンク)。残: hsa_ext_amd.h検索ヒットせず=ヘッダ不在の可能性、hip_slots.c実射で最終確認（無ければROCrヘッダvendoring）

ヘッダ不在確定→rocm-systems develop projects/rocr-runtime/runtime/hsa-runtime/inc の12枚をinclude/hsa/へvendoringコミット。hip_*.cは-D__HIP_PLATFORM_AMD__必須(Makefile:103と同一方針)。最終射: hip_slots.c -c 成功ならDone

DONE: hip_slots.c -c → exit 0（vendored include/hsa + _rocm_sdk_devel\include + -D__HIP_PLATFORM_AMD__）。結論(a): リンクはamdhip64.libがhsaシンボル内包で-lhsa-runtime64不要
<!-- SECTION:NOTES:END -->
