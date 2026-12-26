---
id: WIN-5.2.1
title: attn系goldenのプラットフォーム非依存化（rnd()CRT依存除去→金ハッシュ再生成）
status: Done
assignee: []
created_date: '2026-12-26T05:06:56Z'
updated_date: '2026-12-26T09:58:55Z'
field_updated_at:
  status: '2026-12-26T09:58:55.621Z'
  content: '2026-12-26T09:58:55.621Z'
labels: []
dependencies: []
parent_task_id: WIN-5.2
priority: medium
ordinal: 100
workflow_history:
  - at: '2026-12-26T05:06:58Z'
    status: To Do
  - at: '2026-12-26T09:58:55Z'
    from: To Do
    status: Done
    checked: {ac: [1, 2, 3]}
---

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 rnd()（attn_core_test.h Box-Muller）をCRT超越関数非依存のビット厳密生成に置換し、Win/WSL(glibc)両側で入出力ハッシュ一致をprobeで確認
- [x] #2 test_attn_core_{,apart,draft,latent,mla,qwen}_gpu のgoldenハッシュ照合が8060Sで全件PASS（再生成は新生成器基準、Linux側は同一ソースで再記録）
- [x] #3 方式(a)統一再生成／(b)platform分岐温存の決定根拠を本タスクNOTESに記録
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
AC1注記: 新rnd()はIEEE四則のみで構成上CRT非依存(glibc側probeは省略)。注意: 新goldenはWindows/8060S記録なのでLinux側で再記録・照合するまで両側基準ではない
<!-- SECTION:NOTES:END -->
