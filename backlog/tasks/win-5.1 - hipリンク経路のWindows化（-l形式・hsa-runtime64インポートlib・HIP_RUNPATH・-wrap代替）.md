---
id: WIN-5.1
title: hipリンク経路のWindows化（-l形式・hsa-runtime64インポートlib・HIP_RUNPATH・--wrap代替）
status: Done
assignee: []
created_date: '2026-12-25T14:13:54Z'
updated_date: '2026-12-27T07:06:13Z'
field_updated_at:
  status: '2026-12-27T07:06:13.707Z'
  content: '2026-12-27T07:06:13.707Z'
labels: []
milestone: m-1
dependencies: []
parent_task_id: WIN-5
ordinal: 5100
workflow_history:
  - at: '2026-12-25T14:13:56Z'
    status: To Do
  - at: '2026-12-27T07:06:13Z'
    from: To Do
    status: Done
    checked: {ac: [1, 2, 3]}
---

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 make WIN=1 で libosmos_hip.a がビルドできる
- [x] #2 tests/gpu/*.hip 158枚（test_mm_fp4除く）のリンクが bin/gpu/ まで通る
- [x] #3 ALLOC_COUNT_WRAP の2テスト（engine_ledger・vision）が /ALTERNATENAME で通るか、スキップ(77)理由をメモ
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Makefile 150行頃の gpu ルールが Linux 前提: -L/-l 形式、-lhsa-runtime64、HIP_RUNPATH(@rpath)、-Wl,--wrap=hipMalloc... は GNU ld 専用。hipcc 自体は WIN-3 で gfx1151 コンパイル済み、hsa-runtime64 相当は WIN-2 で確認済み。FPC(clの-ffp-contract=off相当なし)はリンクでは効かず、実行パリティは WIN-5.2 の側で出る。

2026-12-26 進捗（test_q4x_qsa のリンク成功を first light として確認。適用済修正）:
- hipcc ドライバは --offload-arch 指定時に素の .a/.lib 入力を gfx デバイスコンパイルへ回して致命的エラー化 → GPU_LINK は全アーカイブを `-Xlinker` でバイパス必須（amdhip64.lib・ws2_32.lib も同形式）。ws2_32 は engine オブジェクトの winsock インポート用。
- port.h: TheRock の clang は `__GNUC__` 未定義なので `#define __attribute__(x)` シムが `ext_vector_type` を破壊 → `!defined(__clang__)` ガード追加。UCRT `clock()` と HIP `__device__ clock()` の戻り値型衝突 → HIP TU では `#define clock osmos_hip_clock`。windows.h の near/far マクロは undef。
- port.h: 宣言部を extern "C" で包む（.hip は C++。C++ マングリングで port_win.c の C 定義に届かず undefined symbol 量産していた）。device ブランチには open/close/getenv/setenv/stub と O_RDONLY 等。
- Makefile: GPU_TEST_CFLAGS に `-std=gnu++17`（TheRock hipcc のデフォルト gnu++14 だと CTAD/構造化バインディングで落ちる。Linux 側にも対称に追加）。bench ルールにも GPU_TEST_CFLAGS。
- 残課題（gpubuild2 で116失敗→gpubuild3 で再計測中）: engine_create duplicate 41（/ALTERNATENAME とアーカイブ semantics の相互作用: test スタブの engine_create と libosmos.a の engine.o が同居 → GNU ld の --wrap と違い lld は参照解決前に定義衝突を見る可能性。AC#3 の検討対象）、shadow pthread.h の GetLastError/DWORD 未定義（windows.h のインクルード順序? hipcc 素の TU では windows.h 正常なので HIP TU 固有）。llvm-nm は bus error で使えず（C:\TheRock 読み取り不安定 or msys SIGBUS）。
2026-12-25/26 進捗（gpubuild12 で gpu-build+bench 全緑。適用済修正）:
- Makefile: hipcc のリンクは clang ドライバなので MSVC 式 `-Fe` を黙殺してカレントに main.o を出すだけの幽霊成功になっていた（exit 0・成果物なし）→ `HIP_EXELOUT := -o` を分離し hipcc 系4ルール（gpu テスト/bench/serve/vision）へ。`-MF` も clang 専用なので WIN の cl ルールでは DEPFLAGS 側で無効化済み。WIN で serve/vision 名に `.exe` 付与（cl の -Fe は名前そのまま使うため）。
- port.h: windows.h/winsock の sal.h パラメータマクロ（IN/OUT/OPTIONAL）と near/far が `IN = KV*64`（lfm3）や hsa_ext_amd.h:3253 の `agent_ptr` を破壊 → host ブランチは `#include <windows.h>` 直後、device ブランチは該当 include 直後に undef を配置（位置が早すぎると効かない）。device ブランチにコンパイル専用の `mkdir(const char*, int)` スタブ（実行は host の osmos_mkdir が担う）。`hsa_amd_memory_lock_to_pool` のショートカットマクロは実宣言を壊したので撤去。
- sys/resource.h: `clock` はオブジェクト風マクロなので `(clock)()` でも防げない → `#pragma push_macro("clock")/#undef/pop` で UCRT のホスト clock() にバインド。
- hostbw.hip: WIN では hsa ライブラリをリンクしないので coarse 分岐を `#ifdef _WIN32` でスキップ（実行時短絡は呼び出しが消えず undefined symbol になった）。
- port_win.c: `realpath`（GetFullPathNameA。shortcut: シンボリンク未解決、必要なら GetFinalPathNameByHandleA へ）と `mkostemps`（_mktemp_s+_open）追加。
- 結果: `make -k -j8 WIN=1 gpu-build bench` → exit 0 / Error 1 ゼロ / bin/gpu 158・bin/bench 31。`make WIN=1 serve api vision` → osmos-serve.exe / osmos-api.exe / osmos-vision.exe 揃う。
- スモーク: test_sleep_gpu は GPU 稼働だが `share < 0.1` チェックが Windows の待ち時間特性で失敗（チューニング項目）。test_lfm3_safety_gpu は 420s 超で未完（TheRock 初回起動のカーネルコンパイルが遅い可能性、未調査）。

[2026-12-27 JST クローズ確認] AC#1: lib/libosmos_hip.a 12/27 13:33 実在(make WIN=1)。AC#2: bin/gpu 158枚(test_mm_fp4除く)リンク済み・gpu-build リンクエラー0。AC#3: /ALTERNATENAME 代替は Makefile 47-50 (ALLOC_COUNT_WRAP + WRAP_ENGINE、WIN側) に入る済み。engine_ledger PASS(14:11 log)。vision系4 SKIPはリンク通過後のモデルゲート理由。本タスクは WIN-5.2.4 の全面再リンクで実質完了済み、AC検証のみ残っていた。
<!-- SECTION:NOTES:END -->
