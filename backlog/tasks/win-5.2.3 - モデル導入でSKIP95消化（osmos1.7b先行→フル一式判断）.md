---
id: WIN-5.2.3
title: モデル導入でSKIP95消化（osmos1.7b先行→フル一式判断）
status: To Do
assignee: []
created_date: '2026-12-26T05:07:07Z'
labels: []
dependencies: []
parent_task_id: WIN-5.2
priority: medium
ordinal: 300
workflow_history:
  - at: '2026-12-26T05:07:08Z'
    status: To Do
---

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 osmos1.7b-Q4_0.gguf を ~/Models/osmos1.7b/ に導入し gpu-check 再実行で SKIP が model-backed 分だけ減少（lfm3_safety model部含む）
- [ ] #2 フル一式 ud-iq1_m-1214(+Engram/DSpark≒347GB・C:残り350G)と calib16k.txt の導入/見送り判断をNOTESに記録（WIN-7ベンチの前提）
<!-- AC:END -->
