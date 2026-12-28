---
id: WIN-9
title: WIN-7.1 乖離の主因切り分け（ctx / fill_gib / Windows移植の寄与）
status: Done
assignee: []
created_date: '2026-12-28T06:13:04Z'
updated_date: '2026-12-28T06:49:56Z'
field_updated_at:
  content: '2026-12-28T06:49:56.436Z'
  status: '2026-12-28T06:49:56.435Z'
labels: []
milestone: m-2
dependencies:
  - WIN-7
priority: low
type: task
ordinal: 13000
workflow_history:
  - at: '2026-12-28T06:13:06Z'
    status: To Do
  - at: '2026-12-28T06:49:56Z'
    from: To Do
    status: Done
    checked: {ac: [1, 2, 3]}
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
WIN-7 で実測 48 tok/s は公称 106 tok/s（128GB 機・1M all-resident）の約46%。乖離の要因を ctx 縮小（1M→32K）/ fill_gib=3 / Windows移植+本機32GB硬件差 の寄与に分解する。測定は tools/win/bench-session.sh のバリエーション（gufo 停止下、先生の PowerShell 実行）。Linux 直実測（WSL2+ROCm が gfx1151 で不可の可能性あり）が取れない場合はその旨を結論に明記して公称記録との比較で寄与を出す。
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 ctx 4096/8192/32768 の greedy 512tok デコード tok/s を docs/10_調査記録.md に記録（※2048 は osmos-api の --ctx 下限 4096 に抵触するため 4096 に変更）
- [x] #2 fill_gib 3→8（ctx 32768）の decode tok/s を記録
- [x] #3 ctx / fill_gib / 移植・硬件差の各寄与を根拠付きで docs に明記（Linux 直実測不可ならその旨も）
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
3点実測すべて約48 tok/s（ctx8倍・fill3→8で不変）→ 乖離は移植・硬件差側の寄与。Linux直実測不可のため分離数値はデュアルブート待ち。
<!-- SECTION:NOTES:END -->
