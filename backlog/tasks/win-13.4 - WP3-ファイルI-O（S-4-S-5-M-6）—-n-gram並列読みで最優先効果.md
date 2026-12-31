---
id: WIN-13.4
title: WP3 ファイルI/O（S-4, S-5, M-6）— n-gram並列読みで最優先効果
status: In Progress
assignee: []
created_date: '2026-12-30T07:21:55Z'
updated_date: '2026-12-30T20:48:42Z'
field_updated_at:
  status: '2026-12-30T20:48:42.201Z'
labels: []
dependencies:
  - WIN-13.3
parent_task_id: WIN-13
ordinal: 400
workflow_history:
  - at: '2026-12-30T07:21:56Z'
    status: To Do
  - at: '2026-12-30T20:48:42Z'
    from: To Do
    status: In Progress
---

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 O_DIRECT→NO_BUFFERING+pooled read（fetchq末尾pread==0維持）
- [ ] #2 OSMOS_O_PREAD新設でn-gram表の64スレッド並列読み
- [ ] #3 open_commonに_O_BINARY（streamed構成でS-4効果確認）
<!-- AC:END -->
