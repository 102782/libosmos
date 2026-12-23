---
id: WIN-4
title: Makefileと経路をWindows化（O_DIRECT/pthread/runpath）
status: In Progress
assignee: []
created_date: '2026-12-22T14:09:37Z'
updated_date: '2026-12-23T13:38:17Z'
field_updated_at:
  status: '2026-12-23T13:38:17.906Z'
  content: '2026-12-23T13:38:17.906Z'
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
---

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 O_DIRECT→FILE_FLAG_NO_BUFFERING
- [ ] #2 ビルドが通る
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
兵站: GNU Make 3.81(GnuWin32, C:\Program Files (x86)\GnuWin32\bin)起動確認 / VS2026 MSVC有 / cmake+ninja導入済み(予備) / HIPはvenv clang。戦場: O_DIRECT 17ファイル32箇所+pthread12ファイル+Makefile(ROCm/rpath/-lhsa-runtime64)
<!-- SECTION:NOTES:END -->
