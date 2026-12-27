---
id: WIN-5.2.4
title: 対症療法（poll 30s devsync escape）で gpu-check 全面再実行し WIN-5.2 を閉じる
status: To Do
assignee: []
created_date: '2026-12-27T04:28:25Z'
updated_date: '2026-12-27T04:56:43Z'
field_updated_at:
  content: '2026-12-27T04:56:43.474Z'
labels: []
dependencies: []
parent_task_id: WIN-5.2
priority: high
type: task
ordinal: 11000
workflow_history:
  - at: '2026-12-27T04:28:26Z'
    status: To Do
---

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 対症療法・計装・調査記録を commit（solo-fails.sh の採用可否も決める）
- [ ] #2 make WIN=1 gpu-build で全テストを修正ライブラリに再リンク
- [ ] #3 先生の gpu-check 全面実行で FAIL なし（全緑）
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
2026-12-27: lsa_closer ハングは TheRock の hipStreamQuery NotReady 固定と確定（repro_lsa phase2 再起動後も100%再現）。src/run/hip_gpu.c poll() に GPU_WAIT_CAP_NS=30s + hipDeviceSynchronize escape を実装、test_lfm3_safety_gpu 単体は rc=0 全suite PASS 実測（build/solo-lfm3-safety-fixed.log）。残りはフルセットでの緑確認のみ。

[2026-12-27 13:56 JST] fix committed b221c98c (poll devsync escape + tests instrumentation + docs). Full relink done: make WIN=1 gpu-build rc=0, 158 fresh test bins, no stale .exe. Awaiting teacher gpu-check full-green.
<!-- SECTION:NOTES:END -->
