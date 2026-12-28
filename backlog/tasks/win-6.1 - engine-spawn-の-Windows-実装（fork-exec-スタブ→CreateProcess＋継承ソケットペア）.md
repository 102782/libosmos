---
id: WIN-6.1
title: engine spawn の Windows 実装（fork/exec スタブ→CreateProcess＋継承ソケットペア）
status: Done
assignee: []
created_date: '2026-12-27T09:09:33Z'
updated_date: '2026-12-28T04:09:56Z'
field_updated_at:
  status: '2026-12-28T04:09:56.254Z'
  content: '2026-12-28T04:09:56.254Z'
labels: []
dependencies: []
parent_task_id: WIN-6
ordinal: 6100
workflow_history:
  - at: '2026-12-27T09:09:35Z'
    status: To Do
  - at: '2026-12-27T20:40:35Z'
    from: To Do
    status: In Progress
    checked: {ac: [1, 2]}
  - at: '2026-12-28T04:09:56Z'
    from: In Progress
    status: Done
    checked: {ac: [3]}
---

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 osmos-api 実起動で /health が green（serve-smoke.sh 完走）
- [x] #2 1+1 chat 1 往復が :8091 で返る
- [x] #3 make gpu-check 相当が回帰なし（port_win 変更の全テスト影響確認）
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
2026-12-27 調査済: 原因3点のうち pipe2 WSAStartup と recv/send msg_flags は修正済み(55022155)。残は本タスク本体。実装方針: engine.c の fork+子側dup2/execv の筋を _WIN32 では osmos_win_spawn(argv, in[0], out[1]) 1発に置換。pipe2 は既に socketpair 由来なので WSAPoll/poll はそのままで各行く。CreateProcessW + STARTUPINFO(hStdInput/hStdOutput=_get_osfhandle、SetHandleInformation で継承)。子(osmos-serve)の CRT が fd0/1 をソケットハンドルとして adopt できるか要実機確認(ReadFile on socket)。parent 側は子の反対側 end を close。kill() は既存 OpenProcess 版で可。shortcut 候補: fcntl F_SETFL が no-op のため in_fd nonblock 未適用→特大 prompt で write ブロック可能性、必要なら ioctlsocket で適用。

2026-12-28: AC1/2 確認済（serve-smoke 完走・1+1 chat 往復、先生環境 stop 完了 233tok@38t/s）。残 AC3=port_win.c +105 行(spawn)に対する make gpu-check 回帰確認のみ。

2026-12-28 AC3 完了: bin/gpu 158/158 を現行 lib に再リンクし gpu-check 全量 = PASS76/SKIP81/FAIL1 (build/gpu-check-20261228-0558.log)。唯一 FAIL の test_lfm3_attn_gpu は 2M コンテキストケースの dk/dv 各4GiB hipMalloc が gufo 常駐下の VRAM 実質上限で弾かれる環境要因（純 HIP プロブで再現、port_win 非経由）。gufo を閉じて単体再走 → PASS (build/gpu-check-20261228-1305.log) = baseline (77/81/0) と実質同結果。回帰なし。
<!-- SECTION:NOTES:END -->
