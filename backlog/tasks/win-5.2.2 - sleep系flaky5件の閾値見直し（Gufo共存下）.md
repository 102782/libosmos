---
id: WIN-5.2.2
title: sleep系flaky5件の閾値見直し（Gufo共存下）
status: To Do
assignee: []
created_date: '2026-12-26T05:07:06Z'
labels: []
dependencies: []
parent_task_id: WIN-5.2
priority: low
ordinal: 200
workflow_history:
  - at: '2026-12-26T05:07:07Z'
    status: To Do
---

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 ledger_wal_fsync/test_flydhl/test_sleeper/test_paged/test_sleepy のsleep/share閾値を、Gufo裏稼働実測（ledger drift 254MiB/閾値256MiB等）を根拠に緩和
- [ ] #2 gpu-check の該当5テストが Gufo 稼働下で2連続PASS
<!-- AC:END -->
