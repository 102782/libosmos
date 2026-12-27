---
id: WIN-5
title: make gpu-tests全緑（HIP 7.17でf16誤検知が復活しない確認）
status: Done
assignee: []
created_date: '2026-12-22T14:09:39Z'
updated_date: '2026-12-27T07:08:29Z'
field_updated_at:
  status: '2026-12-27T07:08:29.928Z'
  content: '2026-12-27T07:08:29.928Z'
labels: []
milestone: m-1
dependencies:
  - WIN-3
  - WIN-4
priority: high
ordinal: 5000
workflow_history:
  - at: '2026-12-22T14:09:41Z'
    status: To Do
  - at: '2026-12-27T07:08:29Z'
    from: To Do
    status: Done
    checked: {ac: [1]}
---

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 gpu-tests失敗0
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
[2026-12-27 JST クローズ] AC#1 失敗0: gpu-check-20261227-1411 = PASS77/SKIP81/実FAIL0(表示2件は残骸ファイル、削除済)。サブ WIN-5.1/5.2 Done。f16誤検知は attn golden の CRT 依存(WIN-5.2.1)として出所特定、7.17 での再検知なし。lsa_closer ハングは対症療法(poll devsync escape, b221c98c)込みで、上流修正は WIN-8 追跡。
<!-- SECTION:NOTES:END -->
