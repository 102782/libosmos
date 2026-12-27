---
id: WIN-8
title: 'TheRock バグ報告: 完了済みストリームの hipStreamQuery が NotReady を返し続ける（gfx1151/Windows）'
status: To Do
assignee: []
created_date: '2026-12-27T04:28:26Z'
labels: []
dependencies: []
priority: low
type: bug
ordinal: 12000
workflow_history:
  - at: '2026-12-27T04:28:27Z'
    status: To Do
---

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 repro_lsa.hip phase2 最小再現と docs/10_調査記録.md の証拠で issue を起こす
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
2026-12-27 調査: 再起動・gufo停止でも決定論的再現。devsync は通る（完了認識）が同ストリームの query だけ NotReady 固定。escape 実行後に query 状態も解錠される。libosmos 側のロック設計は正常と確認済み。
<!-- SECTION:NOTES:END -->
