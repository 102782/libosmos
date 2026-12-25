---
id: WIN-4.3
title: portフラグをビルド系に反映（-FIport.h / -Isrc/port / c11atomics / utf-8 / libevt -I）
status: Done
assignee: []
created_date: '2026-12-24T14:27:18Z'
updated_date: '2026-12-25T14:04:35Z'
field_updated_at:
  content: '2026-12-25T14:04:35.332Z'
  status: '2026-12-25T14:04:35.332Z'
labels: []
milestone: m-0
dependencies:
  - WIN-4.1
parent_task_id: WIN-4
ordinal: 10000
workflow_history:
  - at: '2026-12-24T14:27:20Z'
    status: To Do
  - at: '2026-12-25T14:04:35Z'
    from: To Do
    status: Done
    checked: {ac: [1, 2]}
---

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Makefile変種か変数でWindowsビルドが再現できる
- [x] #2 git statusのport変更がコミット済み
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
スイープで実証済みMSVCフラグ: /std:c17 /utf-8 /experimental:c11atomics -D_USE_MATH_DEFINES -FIport.h -Isrc/port (+q8/lane/parに/arch:AVX512、image_stb.cに-Ithird_party/stb)。INCLUDE/LIB環境変数はvcvars相当を明示指定。

make WIN=1 api クリーンビルド成功（2026-12-25: rm -rf build bin lib → exit 0、osmos-api.exe --version 0.35.2 / --help 起動確認）。ハマりポイント: Makefile のアーカイブ変数が LIB だったため、make が環境変数 LIB（vcvars相当の検索パス）をこの値で上書きして cl/link に渡してしまい LNK1181（ws2_32.lib が見つからない）。LIBARCHIVE へリネームして解消。コミット 7342c05e（Makefile WIN分岐 + port_win.c engineスタブ + tools/win/build.py）。
<!-- SECTION:NOTES:END -->
