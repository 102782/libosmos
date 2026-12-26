---
id: WIN-5.2.1
title: attn系goldenのプラットフォーム非依存化（rnd()CRT依存除去→金ハッシュ再生成）
status: To Do
assignee: []
created_date: '2026-12-26T05:06:56Z'
labels: []
dependencies: []
parent_task_id: WIN-5.2
priority: medium
ordinal: 100
workflow_history:
  - at: '2026-12-26T05:06:58Z'
    status: To Do
---

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 rnd()（attn_core_test.h Box-Muller）をCRT超越関数非依存のビット厳密生成に置換し、Win/WSL(glibc)両側で入出力ハッシュ一致をprobeで確認
- [ ] #2 test_attn_core_{,apart,draft,latent,mla,qwen}_gpu のgoldenハッシュ照合が8060Sで全件PASS（再生成は新生成器基準、Linux側は同一ソースで再記録）
- [ ] #3 方式(a)統一再生成／(b)platform分岐温存の決定根拠を本タスクNOTESに記録
<!-- AC:END -->
