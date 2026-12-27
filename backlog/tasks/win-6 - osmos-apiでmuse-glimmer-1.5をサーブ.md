---
id: WIN-6
title: osmos-apiでmuse-glimmer-1.5をサーブ
status: Done
assignee: []
created_date: '2026-12-22T14:09:41Z'
updated_date: '2026-12-27T20:40:20Z'
field_updated_at:
  status: '2026-12-27T20:40:20.208Z'
  content: '2026-12-27T20:40:20.210Z'
labels: []
milestone: m-2
dependencies:
  - WIN-5
ordinal: 6000
workflow_history:
  - at: '2026-12-22T14:09:43Z'
    status: To Do
  - at: '2026-12-27T20:40:20Z'
    from: To Do
    status: Done
    checked: {ac: [1]}
---

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 http://127.0.0.1:8091でchat完了
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
2026-12-28 クローズ: 実model serve-smoke で stop 完了（233tok @38t/s、gufo共存下）。実差分は 664cdda4（api_util.h WSA probe 修正+engine.c spawn/serve 配線、serve-smoke 256tok）。調査記録 WIN-6.1/6.2/6.3（f0b05f3c）。
<!-- SECTION:NOTES:END -->
