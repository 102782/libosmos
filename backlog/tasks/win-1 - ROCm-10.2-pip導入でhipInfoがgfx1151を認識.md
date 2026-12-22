---
id: WIN-1
title: ROCm 10.2 pip導入でhipInfoがgfx1151を認識
status: Done
assignee: []
created_date: '2026-12-22T14:09:32Z'
updated_date: '2026-12-22T15:27:38Z'
field_updated_at:
  status: '2026-12-22T15:27:38.314Z'
  content: '2026-12-22T15:27:37.448Z'
labels: []
milestone: m-0
dependencies: []
priority: high
ordinal: 1000
workflow_history:
  - at: '2026-12-22T14:09:33Z'
    status: To Do
  - at: '2026-12-22T14:56:14Z'
    from: To Do
    status: In Progress
  - at: '2026-12-22T15:27:38Z'
    from: In Progress
    status: Done
---

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Win11 25H2 + Adrenalin 26.11.2 以上
- [ ] #2 hipInfo出力にRadeon 8060S/gfx1151
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
winver=26H2。matrix(2026-08-27時点)のSupport行は25H2で、26H2は未記載（matrixが古いだけ）。26H2+現行Adrenalinで実地確認に進む。残AC: Adrenalin 26.11.2以上確認 / hipInfoがgfx1151表示

Adrenalin 26.12.1 確認（26.11.2以上クリア）

公式pip手順確定: python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ 'rocm[libraries,devel,device-gfx1151]==10.2.0'（devel=ビルド用headers/CMake/static libs。検証はhipinfo。代替=C:\TheRockへtherock-dist-windows-multiarch-10.2.0.tar.gz）

DONE: hipinfo実測 (docs/hipinfo.txt)。gfx1151/8060S認識、totalGlobalMem=107.87GB(Winはttm相当不要と判明)、warpSize=32、CU=20、clockRate=2900MHz、sharedMem/block=64KB、maxSharedMem/SM=128KB。留意(WIN-3へ): cooperativeLaunch=0、hasFunnelShift=0、hasSurfaceFuncs=0、hasDynamicParallelism=0
<!-- SECTION:NOTES:END -->
