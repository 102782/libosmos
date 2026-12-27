---
id: WIN-4
title: Makefileと経路をWindows化（O_DIRECT/pthread/runpath）
status: Done
assignee: []
created_date: '2026-12-22T14:09:37Z'
updated_date: '2026-12-27T07:08:29Z'
field_updated_at:
  status: '2026-12-27T07:08:29.209Z'
  content: '2026-12-27T07:08:29.209Z'
labels: []
milestone: m-1
dependencies:
  - WIN-2
ordinal: 4000
workflow_history:
  - at: '2026-12-22T14:09:39Z'
    status: To Do
  - at: '2026-12-23T13:38:17Z'
    from: To Do
    status: In Progress
  - at: '2026-12-27T07:08:29Z'
    from: In Progress
    status: Done
    checked: {ac: [1, 2]}
---

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 O_DIRECT→FILE_FLAG_NO_BUFFERING
- [x] #2 ビルドが通る
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
兵站: GNU Make 3.81(GnuWin32, C:\Program Files (x86)\GnuWin32\bin)起動確認 / VS2026 MSVC有 / cmake+ninja導入済み(予備) / HIPはvenv clang。戦場: O_DIRECT 17ファイル32箇所+pthread12ファイル+Makefile(ROCm/rpath/-lhsa-runtime64)

[2026-12-27 JST クローズ確認] AC#1: FILE_FLAG_NO_BUFFERING は src/port/port_win.c:112 実装済み。AC#2: libosmos.a / libosmos_hip.a ビルド成功(12/27)、osmos-api/serve/vision.exe 実在。サブ4.1〜4.3 Done。取り込み漏れだった親ステータスの整理のみ。
<!-- SECTION:NOTES:END -->
