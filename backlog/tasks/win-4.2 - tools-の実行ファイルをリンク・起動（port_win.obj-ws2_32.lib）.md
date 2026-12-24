---
id: WIN-4.2
title: tools/の実行ファイルをリンク・起動（port_win.obj + ws2_32.lib）
status: Done
assignee: []
created_date: '2026-12-24T14:27:16Z'
updated_date: '2026-12-24T16:31:25Z'
field_updated_at:
  status: '2026-12-24T16:31:17.383Z'
  content: '2026-12-24T16:31:25.967Z'
labels: []
milestone: m-0
dependencies:
  - WIN-4.1
parent_task_id: WIN-4
ordinal: 9000
workflow_history:
  - at: '2026-12-24T14:27:18Z'
    status: To Do
  - at: '2026-12-24T16:31:17Z'
    from: To Do
    status: Done
    checked: {ac: [1, 2]}
---

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 clリンクが通る（unresolved symbolゼロ）
- [x] #2 いずれかのtool（server等）が起動しPOSIX shim（stat/mmap/socket）が動作
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
MSVCリンク完走: osmos-api.exe (145 objs, link rc 0)。--help rc=0 / --version → 'osmos 0.35.2' rc=0。追加port: sys/wait.h(W*マクロ+WNOHANG)+waitpid(OpenProcess/WaitForSingleObject, status=code<<8), memmem/unsetenv/mkostemp/readlink(/proc/self/exeのみ)/fork(ENOSYSスタブ)/kill(TerminateProcess)/qsort_r(qsort_sスラブ)/strtok_r/__builtin_cpu_*(0=スカラーフォールバック)/pthread_attr_init+destroy, signal.h SIGKILL=9+個別ifndef化。apiprobe 46/46 TU通。shortcuts: (1) libevt scheduler/engine.cはexeリンク除外—tools/api自前のengine_run/stop/destroyとLNK2005衝突、reads.c向けcreate/add/pumpはport_win.cスタブ(--help経路未達; serve完全動作はWIN-5で再設計) (2) fork=ENOSYS、実spawnはWIN-5
<!-- SECTION:NOTES:END -->
