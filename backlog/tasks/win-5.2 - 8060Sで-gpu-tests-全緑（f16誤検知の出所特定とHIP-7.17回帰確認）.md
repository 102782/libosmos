---
id: WIN-5.2
title: 8060Sで gpu-tests 全緑（f16誤検知の出所特定とHIP 7.17回帰確認）
status: To Do
assignee: []
created_date: '2026-12-25T14:14:03Z'
labels: []
milestone: m-1
dependencies:
  - WIN-5.1
parent_task_id: WIN-5
ordinal: 5200
workflow_history:
  - at: '2026-12-25T14:14:05Z'
    status: To Do
---

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 make WIN=1 gpu-tests の失敗0（exit 0 または 77 のみ）
- [ ] #2 f16誤検知の元を検証テスト名で特定し、7.17で再検知しないことを記録
- [ ] #3 合格/スキップ枚数をImplementation Notesに記録
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
WIN-5本体のAC#1を実行で満たすタスク。f16誤検知の出所はリポジトリ内grepではWIN-5タイトルにしか現れず、元事例の特定が先（HIP 7.16系での検知と推定）。CPU側パリティ（FPCなしのcl丸め、port_win engineスタブ）は本実行で不一致が出た場合のみ切り分け、engineリリンク自体はserveのWIN-6で。
<!-- SECTION:NOTES:END -->
