---
id: WIN-10
title: gufo vs libosmos 同一GGUFエンジンA/B（Qwen4-35B-A3B UD-Q2_K_XL）
status: Done
assignee: []
created_date: '2026-12-28T08:37:38Z'
updated_date: '2026-12-29T08:30:01Z'
field_updated_at:
  content: '2026-12-29T08:29:53.155Z'
  status: '2026-12-29T08:30:01.109Z'
labels: []
dependencies: []
priority: medium
ordinal: 14000
workflow_history:
  - at: '2026-12-28T08:37:39Z'
    status: To Do
  - at: '2026-12-29T08:30:01Z'
    from: To Do
    status: Done
---

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 gufo 側: C:/models/qwen4-35b の 2 シェードがロードでき greedy 512tok×2 の tok/s が取れる
- [x] #2 libosmos 側: 同一ファイルをロードし同条件の tok/s が取れる（不可なら不可と記録）→ 不可と判明、推奨構成で計測
- [x] #3 両エンジンの tok/s・ロード時間・常駐メモリを docs/10_調査記録.md に1表で記録（GPU専用カウンタのみ実測残・任意）
<!-- AC:END -->
