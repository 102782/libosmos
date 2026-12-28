---
id: WIN-7
title: ベンチ比較：README公称値（106tok/s・23.1GiB）との乖離評価
status: Done
assignee: []
created_date: '2026-12-22T14:09:43Z'
updated_date: '2026-12-28T06:04:53Z'
field_updated_at:
  status: '2026-12-28T06:04:53.580Z'
  content: '2026-12-28T06:04:53.580Z'
labels: []
milestone: m-2
dependencies:
  - WIN-6
ordinal: 7000
workflow_history:
  - at: '2026-12-22T14:09:45Z'
    status: To Do
  - at: '2026-12-28T06:04:53Z'
    from: To Do
    status: Done
    checked: {ac: [1]}
---

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 実測tok/s記録（Atlas教訓: Linux値はそのまま出ない想定）
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
2026-12-28 実測: ctx32768 greedy 512tok×2 = 48.2/48.3 tok/s（build/win7-bench-20261228-1456.log）。公称 106 tok/s（128GB・1M all-resident）比 約46%。本機 32GB の縮小設定（ctx32K/fill_gib3）が主因と見られる。docs/10_調査記録.md の WIN-7 節参照。
<!-- SECTION:NOTES:END -->
