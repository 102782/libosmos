---
id: WIN-12
title: >-
  qwen4exp dialect の thinking 対応（Huihui Flash-Next で content 空・reasoning
  に特殊トークンかけら）
status: To Do
assignee: []
created_date: '2026-12-29T14:30:14Z'
updated_date: '2026-12-29T14:30:25Z'
field_updated_at:
  content: '2026-12-29T14:30:25.210Z'
labels: []
dependencies: []
priority: medium
ordinal: 16000
workflow_history:
  - at: '2026-12-29T14:30:15Z'
    status: To Do
---

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 同一プロンプトで gufo 比較時と同等に reasoning が think_end で切れ、content に最終回答が出る
- [ ] #2 reasoning_content 内の特殊トークンかけら（iWrite…paragraph.iii 状）が消える
- [ ] #3 TOKS=512 bench で finish_reason=stop になる（EOS or think_end）
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
2026-12-30 調査サマリ: 同一GGUF(UD-Q4_K_XL)で gufo 62.8/67.6 tok/s(EOS停止・Jinjaテンプレ) vs osmos+MTP 9.3/11.9。osmos側は dialect=qwen4exp が think_end トークンと不一致で reasoning が枯れて content 空(finish=length)。再現手順=tools/win/bench-session.sh + CFG=models/.../osmos-b90-mtp.json。詳細は docs/10_調査記録.md 2026-12-29 節。なお速度差(約6倍)はテンプレとは別に engine 側の解析対象
<!-- SECTION:NOTES:END -->
