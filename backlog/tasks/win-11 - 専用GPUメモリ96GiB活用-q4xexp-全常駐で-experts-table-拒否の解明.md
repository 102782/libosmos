---
id: WIN-11
title: '専用GPUメモリ96GiB活用: q4xexp 全常駐で experts table 拒否の解明'
status: Done
assignee: []
created_date: '2026-12-28T21:24:19Z'
updated_date: '2026-12-29T05:36:10Z'
field_updated_at:
  content: '2026-12-28T21:24:27.199Z'
  status: '2026-12-29T05:36:10.429Z'
labels: []
dependencies: []
priority: medium
ordinal: 15000
workflow_history:
  - at: '2026-12-28T21:24:20Z'
    status: To Do
  - at: '2026-12-29T05:36:10Z'
    from: To Do
    status: Done
---

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 gufo停止下で budget_gib>=40 の全常駐が ledger_why 付き拒否の生数値付きで再現できる
- [x] #2 拒否が台帳RAM側かhipMalloc実失敗か切り分け済み（ログ/テスト根拠つき）
- [x] #3 解明結果と打ち手をタスクノートに記録、解けた場合は全常駐で起動→bench再計測
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
2026-12-29 調査済: budget 40/64 とも 'q4xexp: GPU memory refused (the experts' table)' (hip_q4x_resident.c:355, exp_tab=小ポインタテーブル)。budget 20 の streamed なら起動→28tok/s(round2, ctx32768)。台帳は room=min(hipMemGetInfo free, RAM空き-fill) で APU は RAM 側が壁。hipMemGetInfo は gufo の 87GiB 占有を引かず free 100%(TheRock)。次の一手: 拒否箇所で ledger_why() を出す1行パッチ。stream_room(engram分?)が host 18.89GiB の中身か未確認。
2026-12-29 パッチ済(ffbe1bc2, ビルド確認済): 拒否メッセージに ledger_why を付録。take_pool(hip_ledger.c:328) が台帳拒否時に 'X asked, Y left (...kept)' を why へ、成功時 clear するので、メッセージに出れば台帳側・出なければ hipMalloc/hipMemcpy 実失敗の切り分けになる。再現は tools/win/win11-repro.sh（gufo 停止→budget_gib 64 写しで bench-session 起動、server died の tail に新メッセージが出るはず）。
2026-12-29 再現中に判明: muse-glimmer は budget オプション自体を engine 側で弾く(hip_engine.c untaken)ので repro は qwen4-35b 設定へ修正(013ee98b)。gufo 起動下の budget 64 では experts table より手前で 'host slots: refused by the ledger: 18.89 GiB asked, 14.22 GiB left' — ノートの 'host 18.89GiB' の中身は experts の pinned host slots と判明。実 RAM 空き 12.77GiB(gufo 起動下)なので台帳 RAM 側の拒否は妥当。gufo 停止では host slots を通って experts table 拒否に至るはず → その ledger_why 数値が AC#1/#2 の証拠。
2026-12-29 gufo 停止下 repro(07:19, win7-bench-20261229-1000_ctx32768.log): 'GPU memory refused (the experts' table)' が ledger_why 無しで出る → バイナリはパッチ済み(strings で %s%s 確認済)なので **台帳は通って hipMalloc か hipMemcpy が断った**(AC#2 答え: 台帳側でなく実 hip 失敗)。tab_bytes=L*E*3*8 で MiB サイズの小さいアロケなのでプールの実枯渇が濃厚。診断強化(e60a2fc6): 拒否時に脚名(readiness table/hipMalloc/hipMemcpy)・要求 MiB・hipMemGetInfo free/total・ledger why を1行で出す。→ もう一度同じ repro 実行が AC#1/#2 の最終証拠。
2026-12-29 10:00 再実行結果: **'the experts' table refused at hipMemcpy: 0.23 MiB asked, hipMemGetInfo 0.00 free of 0.00 GiB'** — hipMalloc は通って **hipMemcpy だけ失敗**。しかも total も 0.00 ＝ hipMemGetInfo 自体が失敗していそう(ランタイム/ctx が壊れ気味)。次診断: hipGetErrorString(cp) をメッセージに追加(5e9f7d40、ビルド確認済)。切り分け後は打ち手候補: pageable コピーのスタグリング→pinned 経由、または TheRock 側 issue。
2026-12-29 10:10 最終切り分け(AC#2 完了): 'hip says **unspecified launch failure**' — 同期 hipMemcpy が受けたのは直前に走っていた非同期ジョブ(メモbrane の experts fill か)の粘着エラー。ctx が既に死んでいるので hipMemGetInfo 0/0 も説明つく。＝拒否箇所(exp_tab コピー)は被害者で、犯人は full 常駐モードの experts ロード中に起動する kernel/DMA。打ち手調査は次: AMD_LOG_LEVEL=3 で再現し GPUVM fault/カーネル名を出す。注意: このマシンは APU 経路(ledger_is_discrete=false、'of the GPU's memory or the RAM past' 書式)で、discrete 分岐(hip_experts_dev.c)は通っていない。
2026-12-29 probe-pinned (tools/win/probe-pinned.hip) による最小再現: serve 不要、単一プログラム (hipHostMalloc Portable→GetDevicePointer→1MiB H2D copy→sync) で **単一マッピング ≤8GiB は copy 成功 / ≥9GiB は copy が hipErrorLaunchFailure** (a3e4c35c)。Portable(1)/Portable|WriteCombined(5) で差なし＝フラグ無関係。2^33 ちょうどに壁＝TheRock/gfx1151 ドライバ側の上限と見る。serve の experts pinned slots 18.9GiB はこの壁を越えており、死に様（コピー前的 LaunchFailure・hipMemGetInfo 0/0）と一致。
2026-12-29 チャンクモード (c0b1526e) 実行中に **ドライバ自体が落ちる**（AMD Graphics Tools が driver timeout を検出・incident 作成、PC 再起動）。System イベントログには amd/dxgkrnl/Display/Live 系イベントゼロ（このマシンでは WDDM リセットが System ログに残らない）。次: 再起動後に `probe-pinned 1 4,4,4,4` → `1 8,8` で単一マッピング上限か累計上限かを確定させ、勝ち筋（スロット分割 vs hipMalloc デバイス側スロット）を決める。
2026-12-29 再起動後 `probe-pinned 1 4,4,4,4`: 4×4GiB の alloc は全成功、最初の devptr/copy で**ハング**（ドライバ落ちなし、手動終了）。単一 8GiB 成功との合わせ技で**壁は累計 8GiB（ピン留め登録合計）**と判定 → チャンク分割は勝ち筋にならない。次候補は experts スロットの hipMalloc デバイス側化（e1958785 に device モード: `probe-pinned 2 19` = 19GiB 一括 hipMalloc + CPU書込 + D2Hコピー）。
2026-12-29 device モード probe: `hipMalloc 19GiB alloc hipSuccess` → **CPU 書き込みで access violation (0xC0000005)** = Windows では hipMalloc 領域へ CPU 書込不可 → 「ピン留め host スロット + CPU memcpy fill」は Win では原理的に使えない（累計8GiB壁とも二重に不利）。一方コードベースには discrete 用ルート（pageable staging → H2D upload、CPU はスロット非接触）が既にある。→ **f061a3db: 台帳に OSMO_DISCRETE env ノブ**（carve-out 大きい APU を discrete 扱いにする診断用）。次: `OSMO_DISCRETE=1 bash tools/win/win11-repro.sh`（gufo 停止）で全常駐起動→bench 再計測（AC#3）。
2026-12-29 13:30 **OSMO_DISCRETE=1 repro 通った**（budget 64、gufo 停止、win7-bench-20261229-1330_ctx32768.log）: healthy 34s、**round1 30.3 / round2 34.6 tok/s**（基準 streamed budget20 = 28、+23%）。refusal ゼロ。全常駐自体は serve 静か目（residency 行なし）なので「refusal ゼロ＋budget 64＋速度向上」からの推定。解決の形: **Windows は hipMalloc へ CPU 書込不可なので discrete ルート（pageable stage→H2D upload）が正**。恒久化の設計判断（carve-out 大きめ APU で自動有効 vs env のまま）だけ残る。ベンチの待ち時間短縮のため次回以降 WAIT 調整可。
<!-- SECTION:NOTES:END -->
