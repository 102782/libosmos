---
id: WIN-11
title: '専用GPUメモリ96GiB活用: q4xexp 全常駐で experts table 拒否の解明'
status: To Do
assignee: []
created_date: '2026-12-28T21:24:19Z'
updated_date: '2026-12-28T21:24:27Z'
field_updated_at:
  content: '2026-12-28T21:24:27.199Z'
labels: []
dependencies: []
priority: medium
ordinal: 15000
workflow_history:
  - at: '2026-12-28T21:24:20Z'
    status: To Do
---

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 gufo停止下で budget_gib>=40 の全常駐が ledger_why 付き拒否の生数値付きで再現できる
- [ ] #2 拒否が台帳RAM側かhipMalloc実失敗か切り分け済み（ログ/テスト根拠つき）
- [ ] #3 解明結果と打ち手をタスクノートに記録、解けた場合は全常駐で起動→bench再計測
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
2026-12-29 調査済: budget 40/64 とも 'q4xexp: GPU memory refused (the experts' table)' (hip_q4x_resident.c:355, exp_tab=小ポインタテーブル)。budget 20 の streamed なら起動→28tok/s(round2, ctx32768)。台帳は room=min(hipMemGetInfo free, RAM空き-fill) で APU は RAM 側が壁。hipMemGetInfo は gufo の 87GiB 占有を引かず free 100%(TheRock)。次の一手: 拒否箇所で ledger_why() を出す1行パッチ。stream_room(engram分?)が host 18.89GiB の中身か未確認。
<!-- SECTION:NOTES:END -->
