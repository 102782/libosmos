---
id: WIN-4.2
title: tools/の実行ファイルをリンク・起動（port_win.obj + ws2_32.lib）
status: To Do
assignee: []
created_date: '2026-12-24T14:27:16Z'
labels: []
milestone: m-0
dependencies:
  - WIN-4.1
parent_task_id: WIN-4
ordinal: 9000
workflow_history:
  - at: '2026-12-24T14:27:18Z'
    status: To Do
---

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 clリンクが通る（unresolved symbolゼロ）
- [ ] #2 いずれかのtool（server等）が起動しPOSIX shim（stat/mmap/socket）が動作
<!-- AC:END -->
