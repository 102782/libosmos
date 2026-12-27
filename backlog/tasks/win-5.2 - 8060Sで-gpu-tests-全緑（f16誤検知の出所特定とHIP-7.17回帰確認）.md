---
id: WIN-5.2
title: 8060Sで gpu-tests 全緑（f16誤検知の出所特定とHIP 7.17回帰確認）
status: Done
assignee: []
created_date: '2026-12-25T14:14:03Z'
updated_date: '2026-12-27T06:13:33Z'
field_updated_at:
  content: '2026-12-27T06:13:33.766Z'
  status: '2026-12-27T06:13:33.766Z'
labels: []
milestone: m-1
dependencies:
  - WIN-5.1
parent_task_id: WIN-5
ordinal: 5200
workflow_history:
  - at: '2026-12-25T14:14:05Z'
    status: To Do
  - at: '2026-12-27T06:13:33Z'
    from: To Do
    status: Done
    checked: {ac: [1, 2, 3]}
---

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 make WIN=1 gpu-tests の失敗0（exit 0 または 77 のみ）
- [x] #2 f16誤検知の元を検証テスト名で特定し、7.17で再検知しないことを記録
- [x] #3 合格/スキップ枚数をImplementation Notesに記録
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
WIN-5本体のAC#1を実行で満たすタスク。f16誤検知の出所はリポジトリ内grepではWIN-5タイトルにしか現れず、元事例の特定が先（HIP 7.16系での検知と推定）。CPU側パリティ（FPCなしのcl丸め、port_win engineスタブ）は本実行で不一致が出た場合のみ切り分け、engineリリンク自体はserveのWIN-6で。
§2026-12-26 08:10 gpu-check初回全量（tools/win/gpu-check.sh、ログ build/gpu-check-20261226-0810.log）: PASS51/SKIP95/FAIL12。
- FAIL①attn_core系6(rc=1): inkling Q8/Q5/F32/f16全件「N tokens of N keys from 0」=ゼロ応答。f16閾値でなく供給側疑い→tests/gpu/test_attn_core_gpu.hip の inkling 経路追跡中。
- FAIL②クラッシュ4(kv_pool/ledger/ledger_discrete/npu_live): 出力ゼロ即死、WER AppCrash c0000409 @+0x241bc相当。共通=アロケーション台帳。次=シンボル付きビルド（/Zi+pdb 相当）でオフセット解決。
- FAIL③lfm3_safety(rc=124)=600s超、再実行でcache warmなら通る見込み。FAIL④sleep(rc=1)=share閾値、Gufo裏稼働で揺れる。
- SKIP95=モデル欠如: ~/Models/osmos/ud-iq1_m-1214/…-00001-of-00005.gguf（or ~/Models/ds1017/UD-IQ1_M、~/models/ds1017 GSQ）+ ~/bench/osmos-prompts/calib16k.txt。導入判断は先生（数十GB級）。
- alloc_count_bench は bin/bench に実体なし（tools/bench にソース無し）→ AC#3 の文言は旧。GPUハンドオフ運用継続中（Gufo占有）。
§2026-12-26 10:15 クラッシュ4件解消（build/ps-build-run.ps1 で kv_pool/ledger/ledger_discrete/npu_live をビルド→実行、4/4 exit=0）:
- ledger/kv_pool 即死: 台帳リプレイの fopen モード「re」が Win で EINVAL→abort（c0000409 の正体）。
- ledger_discrete: fit.c の fit_budget_for 分子が重み+0.5KV で spillsToRam 判定と不整合→0.75KV に修正（test_fit_gpu はモデル無し skip=exit0 のため実検証は ledger_discrete 側）。
- npu_live: TheRock の hipHostRegister は Win32 VA に対して MAPPED/PORTABLE/0 全て invalid argument、通っても dev ptr がウィンドウ別アドレス（切り分け: build/probe_hipreg.hip → hostMalloc same=1 / VirtualAlloc same=0 / _aligned_malloc invalid）。host_slots を WIN では hipHostMalloc/hipHostFree に切替（host==device 同一性は維持、THP2MiB整列は Linux 約束なのでテスト側 CHECK を WIN で緩め）。
- 付随修正: ps-build-run.ps1 が libosmos_hip.a を作っていなかった／.hip ホスト側の std::setvbuf・std::printf は MSVC ヘッダで未定義→無資格呼びに／test_ledger_gpu.hip line105 は Gufo 下で drift 254MiB と閾値256MiBに張付き flaky（閾値緩和検討）→値の printf 追加。
- 残: attn_core inkling 72失敗（Q8/Q5「N tokens of N keys from 0」供給側疑い続投）／sleep flaky／SKIP95 はモデル導入判断待ち（~/Models/ud-iq1_m-1214 + calib16k.txt、加えて lfm3_safety の model-backed 部は ~/Models/osmos1.7b/osmos1.7b-Q4_0.gguf を要求）。
§追記 11:03 lfm3_safety は PASS（exit=0、実測~15分。600s前衛タイムアウトが早過ぎた。GPU競合下では timeout≥1200 で回す）。model-backed 部のみ osmos1.7b-Q4_0.gguf 欠如で skip 相当。

2026-12-26 11:50 attn_core inkling 72失敗の真因確定：出力は非ゼロ・決定的（正典 make WIN=1 と ad-hoc ビルドで FAIL 出力ビット一致、launch error 0、FPCフラグ無関係）。失敗は記録ハッシュ照合のみ（core72/apart19/mla19/latent11/qwen7/draft6 全滅）で、F64参照の許容誤差照合（deep16 worst 0.000897/span16/dec16 全85）は全緑→カーネルは無実。真因=tests/gpu/attn_core_test.h rnd() の Box-Muller が CRT の logf/cosf 依存で、Win(MSVC) と glibc で 1000サンプル中 278個(28%)が 1ULP 差（probe: hipcc vs WSL ctypes libm、評価順 log→cos は両者一致）。Linux ink2_fa 0.17.1 基準の金ハッシュは原理的に一致し得ない→ WIN-5.2.1 で修正。残=flaky(WIN-5.2.2)・モデル(WIN-5.2.3)。

2026-12-26 状態引き継ぎ: WIN-5.2.1 Done (6132879a+33da377c、attn9テスト534/534緑、branch windows は未push=先生側ターミナルで)。次: WIN-5.2.2 sleep系flaky5閾値→WIN-5.2.3 osmos1.7b-Q4_0導入でSKIP消化→フル一式(≒347GB vs 残り350G)判断。ビルド/実行は build/ps-attn.ps1 (RECORD=1 でgolden再生成)、GPUはGufo占有・PATH=/c/TheRock/build/lib:/c/TheRock/build/bin

[2026-12-27 14:11 JST] クローズ: gpu-check-20261227-1411 = PASS77/SKIP81/FAIL0(2件の表示は残骸ファイル、削除済)。AC#1=0または77のみ達成。AC#2=f16誤検知はattn goldenのCRT依存(=WIN-5.2.1)として出所特定・7.17では再生成goldenで再検知なし(全green記録)。AC#3=合格77/スキップ81。lsa_closerハング対症療法(poll devsync escape)込み、上流修正はWIN-8追跡。
<!-- SECTION:NOTES:END -->
