/* Self-contained synthetic GGUF host tests for Inkling-2 geometry (geo.c), weights (weights.c), and MTP drafter
   (mtp.c) across all four dialects (OURS, UNSLOTH_SMALL, UPSTREAM, UPSTREAM_LOOP) with zero external model files. */
#include <assert.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "gguf_writer.h"
#include "osmos/gpu/attn_core.h"
#include "osmos/ink2/mtp.h"
#include "osmos/ink2/weights.h"
#include "osmos/model/gguf.h"
#include "osmos/model/qtype.h"

/* KV encoding helpers for gguf_writer.h */
static void kv_str(Buf *b, uint64_t *n, const char *k, const char *v)
{
  str(b, k);
  u32(b, GGUF_STRING);
  str(b, v);
  (*n)++;
}

static void kv_u32(Buf *b, uint64_t *n, const char *k, uint32_t v)
{
  str(b, k);
  u32(b, GGUF_UINT32);
  u32(b, v);
  (*n)++;
}

static void kv_f32(Buf *b, uint64_t *n, const char *k, float v)
{
  str(b, k);
  u32(b, GGUF_FLOAT32);
  put(b, &v, 4);
  (*n)++;
}

static void kv_bool(Buf *b, uint64_t *n, const char *k, bool v)
{
  str(b, k);
  u32(b, GGUF_BOOL);
  uint8_t x = v ? 1u : 0u;
  put(b, &x, 1);
  (*n)++;
}

static void kv_i32_arr(Buf *b, uint64_t *n, const char *k, const int32_t *v, uint64_t len)
{
  str(b, k);
  u32(b, GGUF_ARRAY);
  u32(b, GGUF_INT32);
  u64(b, len);
  for (uint64_t i = 0; i < len; i++)
    put(b, &v[i], 4);
  (*n)++;
}

static void kv_bool_arr(Buf *b, uint64_t *n, const char *k, const bool *v, uint64_t len)
{
  str(b, k);
  u32(b, GGUF_ARRAY);
  u32(b, GGUF_BOOL);
  u64(b, len);
  for (uint64_t i = 0; i < len; i++)
  {
    uint8_t x = v[i] ? 1u : 0u;
    put(b, &x, 1);
  }
  (*n)++;
}

typedef struct
{
  Spec *s;
  char **names;
  int n, cap;
} SpecList;

static void sl_add(SpecList *sl, const char *name, uint32_t type, uint32_t nd, uint64_t d0, uint64_t d1, uint64_t d2)
{
  if (sl->n == sl->cap)
  {
    sl->cap = sl->cap ? sl->cap * 2 : 64;
    sl->s = realloc(sl->s, (size_t)sl->cap * sizeof *sl->s);
    sl->names = realloc(sl->names, (size_t)sl->cap * sizeof *sl->names);
    assert(sl->s && sl->names);
  }
  char *dup = strdup(name);
  assert(dup);
  uint64_t vals = d0;
  if (nd >= 2)
    vals *= d1;
  if (nd >= 3)
    vals *= d2;
  uint64_t bytes = gguf_bytes(type, vals);
  assert(bytes > 0);
  sl->names[sl->n] = dup;
  sl->s[sl->n] = (Spec){dup, type, nd, {d0, d1, d2, 0}, bytes};
  sl->n++;
}

static void sl_free(SpecList *sl)
{
  for (int i = 0; i < sl->n; i++)
    free(sl->names[i]);
  free(sl->names);
  free(sl->s);
}

/* Build a minimal valid synthetic Ink2 GGUF in any of the 4 dialects:
   C=128, H=2, KV=1, D=128, R=16, window=64, rel_extent=64, conv=4, res_block=1, E=4, K=2, F=128, V=32, VR=32.
   Unlooped: 2 layers (0 sliding, 1 full). Looped (UPSTREAM / UPSTREAM_LOOP): 3 physical layers (0 sliding, 1 sliding,
   2 full), core [1, 2), 2 passes -> 4 slots. */
static Gguf *make_ink2(Ink2Keys dialect, bool nvfp4_exps, bool extra_tensor, bool mtp_extra, bool unsloth_opt_scale)
{
  const bool looped = (dialect == INK2_KEYS_UPSTREAM || dialect == INK2_KEYS_UPSTREAM_LOOP);
  const bool loop_arch = (dialect == INK2_KEYS_UPSTREAM_LOOP);
  const char *arch = loop_arch ? "inkling2_loop" : "inkling2";
  const uint32_t C = 128, H = 2, KV = 1, D = 128, R = 16, W = 64, EXT = 64, CONV = 4;
  const uint32_t E = 4, K = 2, F = 128, V = 32, VR = 32, RANK = 32;
  const int n_layers = looped ? 3 : 2;
  const int n_slots = looped ? 4 : 2;
  const bool sliding_l[3] = {true, looped ? true : false, false};
  const bool sliding_s[4] = {true, true, false, true};

  Buf kv = {0};
  uint64_t nkv = 0;
  char key[96];
#define K(suf) (snprintf(key, sizeof key, "%s.%s", arch, suf), key)

  kv_str(&kv, &nkv, "general.architecture", arch);
  kv_u32(&kv, &nkv, K("block_count"), (uint32_t)(loop_arch ? n_layers : n_slots));
  kv_u32(&kv, &nkv, K("attn_res.block_size"), 1);
  if (dialect == INK2_KEYS_UPSTREAM)
  {
    kv_u32(&kv, &nkv, "inkling2.num_loops", 2);
    kv_u32(&kv, &nkv, "inkling2.loop.core_start", 1);
    kv_u32(&kv, &nkv, "inkling2.loop.core_end", 2);
    kv_u32(&kv, &nkv, "inkling2.loop.gate_rank", RANK);
  }
  else if (dialect == INK2_KEYS_UPSTREAM_LOOP)
  {
    kv_u32(&kv, &nkv, "inkling2_loop.loop.count", 2);
    kv_u32(&kv, &nkv, "inkling2_loop.loop.start", 1);
    kv_u32(&kv, &nkv, "inkling2_loop.loop.end", 2);
    kv_u32(&kv, &nkv, "inkling2_loop.loop.gate_rank", RANK);
    kv_bool(&kv, &nkv, "inkling2_loop.loop.varying", false);
  }
  kv_u32(&kv, &nkv, K("embedding_length"), C);
  kv_u32(&kv, &nkv, K("context_length"), 4096);
  kv_f32(&kv, &nkv, K("attention.layer_norm_rms_epsilon"), 1e-6f);
  kv_u32(&kv, &nkv, K("attention.head_count"), H);
  kv_u32(&kv, &nkv, K("attention.head_count_kv"), KV);
  kv_u32(&kv, &nkv, K("attention.key_length"), D);
  kv_u32(&kv, &nkv, K("attention.value_length"), D);
  kv_u32(&kv, &nkv, K("attention.sliding_window"), W);
  kv_u32(&kv, &nkv, K("expert_count"), E);
  kv_u32(&kv, &nkv, K("expert_used_count"), K);
  kv_u32(&kv, &nkv, K("expert_feed_forward_length"), F);
  kv_f32(&kv, &nkv, K("final_logit_softcapping"), 30.0f);

  if (dialect == INK2_KEYS_OURS)
  {
    const int32_t sl_idx[1] = {0};
    kv_u32(&kv, &nkv, "inkling2.vocab_size", V);
    kv_i32_arr(&kv, &nkv, "inkling2.attention.sliding_layers", sl_idx, 1);
    kv_u32(&kv, &nkv, "inkling2.attention.relative_dim", R);
    kv_u32(&kv, &nkv, "inkling2.attention.relative_extent", EXT);
    kv_u32(&kv, &nkv, "inkling2.attention.log_scaling_floor", 1024);
    kv_f32(&kv, &nkv, "inkling2.attention.log_scaling_alpha", 0.1f);
    kv_f32(&kv, &nkv, "inkling2.attention.q_clip", 20.0f);
    kv_f32(&kv, &nkv, "inkling2.attention.k_clip", 20.0f);
    kv_f32(&kv, &nkv, "inkling2.attention.relative_clip", 8.0f);
    kv_u32(&kv, &nkv, "inkling2.conv_kernel", CONV);
    kv_u32(&kv, &nkv, "inkling2.expert_gating_func", 2);
    kv_bool(&kv, &nkv, "inkling2.expert_weights_norm", true);
    kv_f32(&kv, &nkv, "inkling2.expert_weights_scale", 8.0f);
    kv_f32(&kv, &nkv, "inkling2.expert_gate_softcap", 4.0f);
    kv_f32(&kv, &nkv, "inkling2.expert_up_softcap", 25.0f);
  }
  else if (dialect == INK2_KEYS_UNSLOTH_SMALL)
  {
    kv_bool_arr(&kv, &nkv, "inkling2.attention.sliding_window_pattern", sliding_l, (uint64_t)n_layers);
    kv_u32(&kv, &nkv, "inkling2.unpadded_vocab_size", V);
    kv_u32(&kv, &nkv, "inkling2.d_rel", R);
    kv_u32(&kv, &nkv, "inkling2.rel_extent", EXT);
    kv_u32(&kv, &nkv, "inkling2.rel_extent_swa", W);
    kv_u32(&kv, &nkv, "inkling2.log_scaling_n_floor", 1024);
    kv_f32(&kv, &nkv, "inkling2.log_scaling_alpha", 0.1f);
    kv_f32(&kv, &nkv, "inkling2.qk_clip_threshold", 20.0f);
    kv_f32(&kv, &nkv, "inkling2.rel_clip_threshold", 8.0f);
    kv_u32(&kv, &nkv, "inkling2.shortconv_kernel", CONV);
    kv_f32(&kv, &nkv, "inkling2.expert_weights_scale", 8.0f);
    kv_f32(&kv, &nkv, "inkling2.mlp_gate_softcap", 4.0f);
    kv_f32(&kv, &nkv, "inkling2.mlp_up_softcap", 25.0f);
    kv_bool(&kv, &nkv, "inkling2.attn_res_normalize_values", true);
    kv_bool(&kv, &nkv, "inkling2.value_norm", true);
  }
  else
  {
    kv_bool_arr(&kv, &nkv, K("attention.sliding_window_pattern"), loop_arch ? sliding_l : sliding_s,
                (uint64_t)(loop_arch ? n_layers : n_slots));
    kv_u32(&kv, &nkv, K("vocab_size_unpadded"), V);
    kv_u32(&kv, &nkv, K("attention.relative_length"), R);
    kv_u32(&kv, &nkv, K("attention.relative_extent"), EXT);
    kv_u32(&kv, &nkv, K("attention.log_scale_floor"), 1024);
    kv_f32(&kv, &nkv, K("attention.log_scale_alpha"), 0.1f);
    kv_f32(&kv, &nkv, K("attention.qk_clip"), 20.0f);
    kv_f32(&kv, &nkv, K("attention.relative_clip"), 8.0f);
    kv_u32(&kv, &nkv, K("shortconv.l_cache"), CONV);
    kv_f32(&kv, &nkv, K("activation.situ_beta"), 4.0f);
    kv_f32(&kv, &nkv, K("activation.situ_linear_beta"), 25.0f);
    kv_f32(&kv, &nkv, K("expert_weights_scale"), 8.0f);
    kv_u32(&kv, &nkv, K("rope.dimension_count"), 0);
    kv_u32(&kv, &nkv, K("attention.key_length_swa"), D);
    kv_u32(&kv, &nkv, K("attention.value_length_swa"), D);
  }
#undef K

  SpecList sl = {0};
  const uint32_t ety = nvfp4_exps ? QTYPE_NVFP4 : QTYPE_Q8_0;
  sl_add(&sl, "token_embd.weight", QTYPE_BF16, 2, C, VR, 0);
  sl_add(&sl, "token_embd_norm.weight", QTYPE_F32, 1, C, 0, 0);
  sl_add(&sl,
         dialect == INK2_KEYS_OURS            ? "output_res_query"
         : dialect == INK2_KEYS_UNSLOTH_SMALL ? "output_res_score.weight"
                                              : "output_res_query.weight",
         QTYPE_F32, 1, C, 0, 0);
  sl_add(&sl, "output_norm.weight", QTYPE_F32, 1, C, 0, 0);
  sl_add(&sl, "output.weight", QTYPE_F32, 2, C, VR, 0);
  if (dialect == INK2_KEYS_UPSTREAM)
  {
    sl_add(&sl, "loop_res_query.weight", QTYPE_F32, 2, C, 2, 0);
    sl_add(&sl, "loop_kv_res_query.weight", QTYPE_F32, 2, C, 2, 0);
  }
  char nm[96];
#define L(fmt, ...) (snprintf(nm, sizeof nm, "blk.%d." fmt, l, ##__VA_ARGS__), nm)
  for (int l = 0; l < n_layers; l++)
  {
    const bool sw = sliding_l[l];
    if (l > 0)
    {
      const char *arq = dialect == INK2_KEYS_OURS            ? "attn_res_query"
                        : dialect == INK2_KEYS_UNSLOTH_SMALL ? "attn_res_score.weight"
                                                             : "attn_res_query.weight";
      if (sw)
        sl_add(&sl, L("%s", arq), QTYPE_F32, 1, C, 0, 0);
      else
        sl_add(&sl, L("%s", arq), QTYPE_F32, 2, C, INK2_RES_QUERIES, 0);
    }
    sl_add(&sl,
           L("%s", dialect == INK2_KEYS_OURS            ? "ffn_res_query"
                   : dialect == INK2_KEYS_UNSLOTH_SMALL ? "ffn_res_score.weight"
                                                        : "ffn_res_query.weight"),
           QTYPE_F32, 1, C, 0, 0);
    if (sw)
      sl_add(&sl, L("attn_norm.weight"), QTYPE_F32, 1, C, 0, 0);
    else
    {
      const char *sfx = dialect == INK2_KEYS_OURS            ? "norm.weight"
                        : dialect == INK2_KEYS_UNSLOTH_SMALL ? "in_norm.weight"
                                                             : "inp_norm.weight";
      sl_add(&sl, L("attn_q_%s", sfx), QTYPE_F32, 1, C, 0, 0);
      sl_add(&sl, L("attn_k_%s", sfx), QTYPE_F32, 1, C, 0, 0);
      sl_add(&sl, L("attn_v_%s", sfx), QTYPE_F32, 1, C, 0, 0);
    }
    sl_add(&sl, L("attn_q.weight"), QTYPE_F32, 2, C, H * D, 0);
    sl_add(&sl, L("attn_k.weight"), QTYPE_F32, 2, C, KV * D, 0);
    sl_add(&sl, L("attn_v.weight"), QTYPE_F32, 2, C, KV * D, 0);
    sl_add(&sl, L("%s", dialect == INK2_KEYS_UNSLOTH_SMALL ? "attn_r.weight" : "attn_rel.weight"), QTYPE_F32, 2, C,
           H * R, 0);
    sl_add(&sl, L("attn_output.weight"), QTYPE_F32, 2, H * D, C, 0);
    sl_add(&sl, L("attn_gate.weight"), QTYPE_F32, 2, C, H * D, 0);
    sl_add(&sl, L("%s", dialect == INK2_KEYS_OURS ? "attn_sink.weight" : "attn_sink_proj.weight"), QTYPE_F32, 2, C, H,
           0);
    sl_add(&sl, L("%s", dialect == INK2_KEYS_OURS ? "attn_q_clip" : "attn_q_clip.weight"), QTYPE_F32, 2, D, H, 0);
    sl_add(&sl,
           L("%s", dialect == INK2_KEYS_OURS            ? "attn_rel_clip"
                   : dialect == INK2_KEYS_UNSLOTH_SMALL ? "attn_r_clip.weight"
                                                        : "attn_rel_clip.weight"),
           QTYPE_F32, 2, R, H, 0);
    const uint32_t ext = sw ? W : EXT;
    if (dialect == INK2_KEYS_OURS)
      sl_add(&sl, L("attn_rel_proj"), QTYPE_F32, 2, ext, R, 0);
    else if (dialect == INK2_KEYS_UNSLOTH_SMALL)
      sl_add(&sl, L("attn_rel_proj.weight"), QTYPE_F32, 2, ext, R, 0);
    else
      sl_add(&sl, L("attn_rel_bias.weight"), QTYPE_F32, 2, R, ext, 0);
    if (sw)
    {
      const char *kc = dialect == INK2_KEYS_OURS            ? "attn_k_conv"
                       : dialect == INK2_KEYS_UNSLOTH_SMALL ? "shortconv_k.weight"
                                                            : "attn_k_conv.weight";
      const char *vc = dialect == INK2_KEYS_OURS            ? "attn_v_conv"
                       : dialect == INK2_KEYS_UNSLOTH_SMALL ? "shortconv_v.weight"
                                                            : "attn_v_conv.weight";
      sl_add(&sl, L("%s", kc), QTYPE_F32, 2, CONV, KV * D, 0);
      sl_add(&sl, L("%s", vc), QTYPE_F32, 2, CONV, KV * D, 0);
    }
    else
    {
      if (dialect == INK2_KEYS_OURS)
      {
        sl_add(&sl, L("attn_k_conv_static"), QTYPE_F32, 2, KV * D, CONV, 0);
        sl_add(&sl, L("attn_v_conv_static"), QTYPE_F32, 2, KV * D, CONV, 0);
      }
      else
      {
        const char *kc = dialect == INK2_KEYS_UNSLOTH_SMALL ? "shortconv_k.weight" : "attn_k_conv.weight";
        const char *vc = dialect == INK2_KEYS_UNSLOTH_SMALL ? "shortconv_v.weight" : "attn_v_conv.weight";
        sl_add(&sl, L("%s", kc), QTYPE_F32, 2, CONV, KV * D, 0);
        sl_add(&sl, L("%s", vc), QTYPE_F32, 2, CONV, KV * D, 0);
      }
      sl_add(&sl, L("%s", dialect == INK2_KEYS_UNSLOTH_SMALL ? "shortconv_k_dyn.weight" : "attn_k_conv_proj.weight"),
             QTYPE_F32, 2, C, KV * CONV, 0);
      sl_add(&sl, L("%s", dialect == INK2_KEYS_UNSLOTH_SMALL ? "shortconv_v_dyn.weight" : "attn_v_conv_proj.weight"),
             QTYPE_F32, 2, C, KV * CONV, 0);
    }
    sl_add(&sl,
           L("%s", dialect == INK2_KEYS_OURS            ? "attn_out_conv"
                   : dialect == INK2_KEYS_UNSLOTH_SMALL ? "shortconv_attn.weight"
                                                        : "attn_post_conv.weight"),
           QTYPE_F32, 2, CONV, C, 0);
    sl_add(&sl,
           L("%s", dialect == INK2_KEYS_OURS            ? "ffn_out_conv"
                   : dialect == INK2_KEYS_UNSLOTH_SMALL ? "shortconv_mlp.weight"
                                                        : "ffn_post_conv.weight"),
           QTYPE_F32, 2, CONV, C, 0);
    sl_add(&sl, L("ffn_norm.weight"), QTYPE_F32, 1, C, 0, 0);
    sl_add(&sl, L("ffn_gate_inp.weight"), QTYPE_F32, 2, C, E, 0);
    sl_add(&sl, L("exp_probs_b.bias"), QTYPE_F32, 1, E, 0, 0);
    if (dialect == INK2_KEYS_OURS || dialect == INK2_KEYS_UNSLOTH_SMALL)
    {
      sl_add(&sl, L("ffn_gate_exps.weight"), ety, 3, C, F, E);
      sl_add(&sl, L("ffn_up_exps.weight"), ety, 3, C, F, E);
      sl_add(&sl, L("ffn_down_exps.weight"), ety, 3, F, C, E);
      if (nvfp4_exps || (dialect == INK2_KEYS_UNSLOTH_SMALL && unsloth_opt_scale))
      {
        sl_add(&sl, L("ffn_gate_exps.scale"), QTYPE_F32, 1, E, 0, 0);
        sl_add(&sl, L("ffn_up_exps.scale"), QTYPE_F32, 1, E, 0, 0);
        sl_add(&sl, L("ffn_down_exps.scale"), QTYPE_F32, 1, E, 0, 0);
      }
    }
    else
    {
      sl_add(&sl, L("ffn_gate_up_exps.weight"), ety, 3, C, 2 * F, E);
      sl_add(&sl, L("ffn_down_exps.weight"), ety, 3, F, C, E);
      if (nvfp4_exps)
      {
        sl_add(&sl, L("ffn_gate_up_exps.scale"), QTYPE_F32, 1, E, 0, 0);
        sl_add(&sl, L("ffn_down_exps.scale"), QTYPE_F32, 1, E, 0, 0);
      }
    }
    if (looped && l == 1)
    {
      const char *cn[4] = {loop_arch ? "q_ctrl" : "attn", loop_arch ? "k_ctrl" : "k", loop_arch ? "v_ctrl" : "v",
                           loop_arch ? "ffn_ctrl" : "mlp"};
      for (int c = 0; c < 4; c++)
      {
        sl_add(&sl, L("loop_%s_down.weight", cn[c]), QTYPE_F32, 2, 2 * C, RANK, 0);
        sl_add(&sl, L("loop_%s_gain.weight", cn[c]), QTYPE_F32, 2, RANK, C, 0);
        sl_add(&sl, L("loop_%s_forget.weight", cn[c]), QTYPE_F32, 2, RANK, C, 0);
      }
      if (loop_arch)
        sl_add(&sl, L("loop_msg_query.weight"), QTYPE_F32, 2, C, INK2_CTRLS, 0);
    }
  }
#undef L
  if (extra_tensor)
    sl_add(&sl, "rogue.unexpected.weight", QTYPE_F32, 1, 16, 0, 0);
  if (mtp_extra)
    sl_add(&sl, "mtp.ignored.weight", QTYPE_F32, 1, 16, 0, 0);

  Buf w = model(sl.s, sl.n, 32, 0, 0, &kv, nkv);
  char fname[64];
  static int seq = 0;
  snprintf(fname, sizeof fname, "ink2_%d_%d.gguf", (int)dialect, seq++);
  const char *path = write_file(fname, &w);
  free(w.b);
  free(kv.b);
  sl_free(&sl);

  char err[OSMOS_ERR] = "";
  Gguf *g = gguf_create(path, err);
  if (!g)
  {
    fprintf(stderr, "gguf_create(%s) failed: %s\n", path, err);
    exit(1);
  }
  unlink(path);
  return g;
}

static Gguf *make_mtp(uint32_t C, uint32_t VR, int n_slots, bool extra_tensor, bool dup_local)
{
  const uint32_t NL = 2, FF = 128, H = 4, KV = 1, D = 128, W = 64, B = 4, R = 256;
  const int32_t local_ok[1] = {0}, local_dup[2] = {0, 0};
  const int32_t taps[2] = {0, n_slots};

  Buf kv = {0};
  uint64_t nkv = 0;
  kv_str(&kv, &nkv, "general.architecture", "inkling2_mtp");
  kv_u32(&kv, &nkv, "inkling2_mtp.block_count", NL);
  kv_u32(&kv, &nkv, "inkling2_mtp.embedding_length", C);
  kv_u32(&kv, &nkv, "inkling2_mtp.feed_forward_length", FF);
  kv_u32(&kv, &nkv, "inkling2_mtp.attention.head_count", H);
  kv_u32(&kv, &nkv, "inkling2_mtp.attention.head_count_kv", KV);
  kv_u32(&kv, &nkv, "inkling2_mtp.attention.key_length", D);
  kv_f32(&kv, &nkv, "inkling2_mtp.attention.layer_norm_rms_epsilon", 1e-6f);
  kv_f32(&kv, &nkv, "inkling2_mtp.rope.freq_base", 10000.0f);
  kv_u32(&kv, &nkv, "inkling2_mtp.attention.sliding_window", W);
  kv_u32(&kv, &nkv, "inkling2_mtp.block_size", B);
  kv_u32(&kv, &nkv, "inkling2_mtp.markov_rank", R);
  if (dup_local)
    kv_i32_arr(&kv, &nkv, "inkling2_mtp.local_layers", local_dup, 2);
  else
    kv_i32_arr(&kv, &nkv, "inkling2_mtp.local_layers", local_ok, 1);
  kv_i32_arr(&kv, &nkv, "inkling2_mtp.target_layers", taps, 2);

  SpecList sl = {0};
  char nm[128];
  for (uint32_t l = 0; l < NL; l++)
  {
#define ML(suf, ty, nd, a, b) (snprintf(nm, sizeof nm, "layers.%u." suf, l), sl_add(&sl, nm, ty, nd, a, b, 0))
    ML("input_layernorm.weight", QTYPE_F32, 1, C, 0);
    ML("post_attention_layernorm.weight", QTYPE_F32, 1, C, 0);
    ML("dflare_norm.weight", QTYPE_F32, 1, C, 0);
    ML("self_attn.q_norm.weight", QTYPE_F32, 1, D, 0);
    ML("self_attn.k_norm.weight", QTYPE_F32, 1, D, 0);
    ML("self_attn.k_norm_ctx.weight", QTYPE_F32, 1, D, 0);
    ML("self_attn.q_proj.weight", QTYPE_F32, 2, C, H * D);
    ML("self_attn.k_proj.weight", QTYPE_F32, 2, C, KV * D);
    ML("self_attn.v_proj.weight", QTYPE_F32, 2, C, KV * D);
    ML("self_attn.k_proj_ctx.weight", QTYPE_F32, 2, C, KV * D);
    ML("self_attn.v_proj_ctx.weight", QTYPE_F32, 2, C, KV * D);
    ML("self_attn.o_proj.weight", QTYPE_F32, 2, H * D, C);
    ML("mlp.gate_proj.weight", QTYPE_F32, 2, C, FF);
    ML("mlp.up_proj.weight", QTYPE_F32, 2, C, FF);
    ML("mlp.down_proj.weight", QTYPE_F32, 2, FF, C);
#undef ML
  }
  sl_add(&sl, "fuse_weight", QTYPE_F32, 2, 2, NL + 1, 0);
  sl_add(&sl, "mask_embed", QTYPE_F32, 1, C, 0, 0);
  sl_add(&sl, "norm.weight", QTYPE_F32, 1, C, 0, 0);
  sl_add(&sl, "markov_head.dflare_norm.weight", QTYPE_F32, 1, C, 0, 0);
  sl_add(&sl, "markov_head.hidden_out.weight", QTYPE_F32, 2, R, C, 0);
  sl_add(&sl, "markov_head.hidden_out.bias", QTYPE_F32, 1, C, 0, 0);
  sl_add(&sl, "markov_head.rnn_proj.weight", QTYPE_F32, 2, 2 * R + 2 * C, 3 * R, 0);
  sl_add(&sl, "markov_head.rnn_proj.bias", QTYPE_F32, 1, 3 * R, 0, 0);
  sl_add(&sl, "markov_head.markov_w1.weight", QTYPE_BF16, 2, R, VR, 0);
  if (extra_tensor)
    sl_add(&sl, "rogue.extra.weight", QTYPE_F32, 1, 8, 0, 0);

  Buf w = model(sl.s, sl.n, 32, 0, 0, &kv, nkv);
  char fname[64];
  static int seq = 0;
  snprintf(fname, sizeof fname, "mtp_%d.gguf", seq++);
  const char *path = write_file(fname, &w);
  free(w.b);
  free(kv.b);
  sl_free(&sl);

  char err[OSMOS_ERR] = "";
  Gguf *g = gguf_create(path, err);
  if (!g)
  {
    fprintf(stderr, "gguf_create(%s) failed: %s\n", path, err);
    exit(1);
  }
  unlink(path);
  return g;
}

static GgufKv *mut_kv(Gguf *g, const char *k)
{
  GgufKv *kv = (GgufKv *)gguf_kv(g, k);
  assert(kv);
  return kv;
}

static GgufTensor *mut_t(Gguf *g, const char *name)
{
  GgufTensor *t = (GgufTensor *)gguf_tensor(g, name);
  assert(t);
  return t;
}

static void expect_geo_fail(const Gguf *g, const char *what)
{
  Ink2Geometry geo;
  char err[OSMOS_ERR] = "";
  if (ink2_geometry(g, &geo, err) || !err[0])
  {
    fprintf(stderr, "FAIL geo %s: accepted or empty err (\"%s\")\n", what, err);
    exit(1);
  }
}

static void expect_weights_fail(const Gguf *g, const char *what, const char *needle)
{
  char err[OSMOS_ERR] = "";
  Ink2Weights *w = ink2_weights_create(g, err);
  if (w || !err[0] || (needle && !strstr(err, needle)))
  {
    fprintf(stderr, "FAIL weights %s: %s (err=\"%s\", want=\"%s\")\n", what, w ? "ACCEPTED" : "wrong err", err,
            needle ? needle : "");
    ink2_weights_destroy(w);
    exit(1);
  }
}

static void expect_mtp_fail(const Gguf *g, const Ink2Weights *target, const char *what)
{
  char err[OSMOS_ERR] = "";
  Ink2Mtp *m = ink2_mtp_create(g, target, err);
  if (m || !err[0])
  {
    fprintf(stderr, "FAIL mtp %s: accepted or empty err (\"%s\")\n", what, err);
    ink2_mtp_destroy(m);
    exit(1);
  }
}

static void test_all_dialects(void)
{
  const Ink2Keys ds[4] = {INK2_KEYS_OURS, INK2_KEYS_UNSLOTH_SMALL, INK2_KEYS_UPSTREAM, INK2_KEYS_UPSTREAM_LOOP};
  for (int i = 0; i < 4; i++)
  {
    Gguf *g = make_ink2(ds[i], i % 2 == 0, false, i == 0, i == 1);
    char err[OSMOS_ERR];
    strcpy(err, "dirty");
    Ink2Geometry geo;
    assert(ink2_geometry(g, &geo, err));
    assert(err[0] == 0);
    assert(geo.keys == ds[i]);
    strcpy(err, "dirty");
    Ink2Weights *w = ink2_weights_create(g, err);
    assert(w && err[0] == 0);
    if (ds[i] == INK2_KEYS_UNSLOTH_SMALL)
    {
      /* optional .scale beside non-NVFP4 Q8_0 experts is claimed */
      assert(w->layer[0].exp_gate->type == QTYPE_Q8_0);
      assert(w->layer[0].exp_gate_scale && w->layer[0].exp_up_scale && w->layer[0].exp_down_scale);
    }
    ink2_weights_destroy(w);
    gguf_destroy(g);
  }
  /* Extra unclaimed tensor refused (while mtp.* was accepted above) */
  {
    Gguf *g = make_ink2(INK2_KEYS_OURS, false, true, false, false);
    expect_weights_fail(g, "unclaimed extra tensor", "rogue.unexpected.weight");
    gguf_destroy(g);
  }
  /* UNSLOTH_SMALL specific key refusals */
  {
    Gguf *g = make_ink2(INK2_KEYS_UNSLOTH_SMALL, false, false, false, false);
    GgufKv *k = mut_kv(g, "inkling2.rel_extent_swa");
    uint64_t was = k->v.u;
    k->v.u = 32;
    expect_geo_fail(g, "unsloth rel_extent_swa != window");
    k->v.u = was;

    k = mut_kv(g, "inkling2.attn_res_normalize_values");
    k->v.u = 0;
    expect_geo_fail(g, "unsloth attn_res_normalize_values=0");
    k->v.u = 1;

    k = mut_kv(g, "inkling2.value_norm");
    k->v.u = 0;
    expect_geo_fail(g, "unsloth value_norm=0");
    k->v.u = 1;

    k = mut_kv(g, "inkling2.shortconv_kernel");
    was = k->v.u;
    k->v.u = 1;
    expect_geo_fail(g, "unsloth shortconv_kernel=1");
    k->v.u = was;
    gguf_destroy(g);
  }
  /* UPSTREAM rope / swa key checks */
  {
    Gguf *g = make_ink2(INK2_KEYS_UPSTREAM, false, false, false, false);
    GgufKv *k = mut_kv(g, "inkling2.rope.dimension_count");
    k->v.u = 64;
    expect_geo_fail(g, "upstream rope.dimension_count != 0");
    k->v.u = 0;

    k = mut_kv(g, "inkling2.attention.key_length_swa");
    k->v.u = 64;
    expect_geo_fail(g, "upstream key_length_swa != head_dim");
    k->v.u = 128;
    gguf_destroy(g);
  }
  printf("  all 4 dialects + dialect-specific refusals: ok\n");
}

static void test_geo_kernel_limits_and_nulls(void)
{
  Gguf *g = make_ink2(INK2_KEYS_OURS, false, false, false, false);
  char err[OSMOS_ERR] = "";
  Ink2Geometry geo;

  /* NULL argument guards */
  assert(!ink2_geometry(NULL, &geo, err) && err[0]);
  err[0] = 0;
  assert(!ink2_geometry(g, NULL, err) && err[0]);

  /* Kernel hard limits */
  struct
  {
    const char *key, *what;
    uint64_t bad;
  } ucases[] = {
      {"inkling2.conv_kernel", "conv == 1", 1},
      {"inkling2.attention.key_length", "head_dim != 128 (64)", 64},
      {"inkling2.attention.relative_dim", "d_rel != 16 (8)", 8},
      {"inkling2.attention.relative_extent", "rel_extent > 1024", 1025},
      {"inkling2.attention.sliding_window", "window > 1024", 1040},
      {"inkling2.attention.sliding_window", "window % 16 != 0", 30},
      {"inkling2.expert_count", "n_experts > 1024", 1025},
  };
  for (size_t i = 0; i < sizeof ucases / sizeof *ucases; i++)
  {
    GgufKv *k = mut_kv(g, ucases[i].key);
    uint64_t was = k->v.u;
    GgufKv *vl = !strcmp(ucases[i].key, "inkling2.attention.key_length") ? mut_kv(g, "inkling2.attention.value_length")
                                                                        : NULL;
    uint64_t vl_was = vl ? vl->v.u : 0;
    k->v.u = ucases[i].bad;
    if (vl)
      vl->v.u = ucases[i].bad;
    expect_geo_fail(g, ucases[i].what);
    k->v.u = was;
    if (vl)
      vl->v.u = vl_was;
  }

  /* Unsupported GQA ratios (5 and 16) */
  {
    GgufKv *hk = mut_kv(g, "inkling2.attention.head_count");
    uint64_t was = hk->v.u;
    hk->v.u = 5;
    expect_geo_fail(g, "GQA ratio 5");
    hk->v.u = 16;
    expect_geo_fail(g, "GQA ratio 16");
    hk->v.u = was;
  }

  /* n_used > 16 */
  {
    GgufKv *ek = mut_kv(g, "inkling2.expert_count"), *uk = mut_kv(g, "inkling2.expert_used_count");
    uint64_t ew = ek->v.u, uw = uk->v.u;
    ek->v.u = 32;
    uk->v.u = 17;
    expect_geo_fail(g, "n_used > 16");
    ek->v.u = ew;
    uk->v.u = uw;
  }

  /* ceil(n_layers / res_block) + 1 > INK2_MAX_RES (16): n_layers=16, res_block=1 -> 17 states */
  {
    GgufKv *bk = mut_kv(g, "inkling2.block_count");
    uint64_t bw = bk->v.u;
    bk->v.u = 16;
    expect_geo_fail(g, "attn_res states > 16");
    bk->v.u = bw;
  }

  /* NaN / +Inf / -Inf / <= 0 float metadata */
  {
    const double badf[4] = {NAN, INFINITY, -INFINITY, -1.0};
    GgufKv *fk = mut_kv(g, "inkling2.expert_gate_softcap");
    double was = fk->v.f;
    for (int i = 0; i < 4; i++)
    {
      fk->v.f = badf[i];
      expect_geo_fail(g, "non-finite/negative float metadata");
    }
    fk->v.f = was;
  }

  assert(ink2_geometry(g, &geo, err));
  gguf_destroy(g);
  printf("  geo kernel limits + NULL guards + float checks: ok\n");
}

static void test_weights_edge_cases(void)
{
  Gguf *g = make_ink2(INK2_KEYS_OURS, false, false, false, false);
  GgufTensor *emb = mut_t(g, "token_embd.weight");

  /* embed->dims[1] == 0: must fail with non-empty err */
  uint64_t was1 = emb->dims[1];
  emb->dims[1] = 0;
  expect_weights_fail(g, "embed dims[1] == 0", "token_embd.weight");

  /* embed->dims[1] > INT32_MAX (e.g. (1<<32) + 32): must NOT truncate to 32 */
  emb->dims[1] = (1ull << 32) + 32u;
  expect_weights_fail(g, "embed dims[1] > INT32_MAX", "token_embd.weight");
  emb->dims[1] = was1;

  /* embed->n_dims != 2: must NOT say "missing" */
  emb->n_dims = 1;
  {
    char err[OSMOS_ERR] = "";
    Ink2Weights *w = ink2_weights_create(g, err);
    assert(!w && err[0] && !strstr(err, "missing"));
  }
  emb->n_dims = 2;

  /* n_vocab > n_vocab_rows */
  GgufKv *vk = mut_kv(g, "inkling2.vocab_size");
  uint64_t vw = vk->v.u;
  vk->v.u = 64;
  expect_weights_fail(g, "n_vocab > n_vocab_rows", "vocab");
  vk->v.u = vw;

  /* Valid creation + ink2_weights_experts non-fused & negative-count guards */
  char err[OSMOS_ERR] = "";
  Ink2Weights *w = ink2_weights_create(g, err);
  assert(w);
  const int fds[1] = {11};
  PoolUnit units[8];
  assert(ink2_weights_experts(w, fds, units, 8) == 8);
  assert(units[0].part[0].fd == 11 && units[0].part[0].bytes == w->layer[0].exp_gate->bytes / 4);
  assert(units[0].part[1].bytes == w->layer[0].exp_up->bytes / 4);
  assert(units[0].part[2].bytes == w->layer[0].exp_down->bytes / 4);
  /* Partial cap */
  PoolUnit small_u[2];
  assert(ink2_weights_experts(w, fds, small_u, 2) == 8);
  /* Negative n_layers / n_experts must return 0 safely (no OOB) */
  w->geo.n_layers = -1;
  assert(ink2_weights_experts(w, fds, units, 8) == 0);
  w->geo.n_layers = 2;
  w->geo.n_experts = -4;
  assert(ink2_weights_experts(w, fds, units, 8) == 0);
  w->geo.n_experts = 0;
  assert(ink2_weights_experts(w, fds, units, 8) == 0);

  ink2_weights_destroy(w);
  gguf_destroy(g);
  printf("  weights embed truncation/0/dims + experts guards: ok\n");
}

static void test_mtp_host(void)
{
  Gguf *tg = make_ink2(INK2_KEYS_OURS, false, false, false, false);
  char err[OSMOS_ERR] = "";
  Ink2Weights *tw = ink2_weights_create(tg, err);
  assert(tw);

  /* Valid MTP */
  {
    Gguf *mg = make_mtp((uint32_t)tw->geo.n_embd, (uint32_t)tw->geo.n_vocab_rows, tw->geo.n_slots, false, false);
    strcpy(err, "dirty");
    Ink2Mtp *m = ink2_mtp_create(mg, tw, err);
    assert(m && err[0] == 0);
    assert(m->n_layers == 2 && m->local[0] && !m->local[1] && m->n_taps == 2);

    /* Truncated t->bytes on a matrix tensor and on markov_w1 must be refused */
    GgufTensor *q = mut_t(mg, "layers.0.self_attn.q_proj.weight");
    uint64_t qb = q->bytes;
    q->bytes -= 4;
    expect_mtp_fail(mg, tw, "truncated q_proj bytes");
    q->bytes = qb;

    GgufTensor *w1 = mut_t(mg, "markov_head.markov_w1.weight");
    uint64_t w1b = w1->bytes;
    w1->bytes -= 2;
    expect_mtp_fail(mg, tw, "truncated markov_w1 bytes");
    w1->bytes = w1b;

    /* markov_w1 wrong type */
    w1->type = QTYPE_F32;
    expect_mtp_fail(mg, tw, "markov_w1 F32");
    w1->type = QTYPE_BF16;

    /* ATTN_DRAFT_G16 (16 heads / 1 kv head) refused */
    GgufKv *hk = mut_kv(mg, "inkling2_mtp.attention.head_count");
    uint64_t hw = hk->v.u;
    hk->v.u = ATTN_DRAFT_G16;
    expect_mtp_fail(mg, tw, "ATTN_DRAFT_G16");

    /* block * G > 48: block=8, H=8, KV=1 -> 64 > 48 */
    GgufKv *bk = mut_kv(mg, "inkling2_mtp.block_size");
    uint64_t bw = bk->v.u;
    hk->v.u = 8;
    bk->v.u = 8;
    expect_mtp_fail(mg, tw, "block * G > 48");
    hk->v.u = hw;
    bk->v.u = bw;

    /* rank != 256 refused */
    GgufKv *rk = mut_kv(mg, "inkling2_mtp.markov_rank");
    rk->v.u = 128;
    expect_mtp_fail(mg, tw, "rank != 256");
    rk->v.u = 256;

    /* n_embd != target->geo.n_embd refused */
    GgufKv *ek = mut_kv(mg, "inkling2_mtp.embedding_length");
    ek->v.u = 256;
    expect_mtp_fail(mg, tw, "n_embd != target");
    ek->v.u = (uint64_t)tw->geo.n_embd;

    /* target_layers bad ordering / bad last */
    GgufKv *tk = mut_kv(mg, "inkling2_mtp.target_layers");
    int32_t *tv = (int32_t *)tk->v.items;
    tv[1] = tw->geo.n_slots - 1;
    expect_mtp_fail(mg, tw, "target_layers last != n_slots");
    tv[1] = tw->geo.n_slots;
    tv[0] = tw->geo.n_slots;
    expect_mtp_fail(mg, tw, "target_layers not ascending");
    tv[0] = 0;

    ink2_mtp_destroy(m);
    gguf_destroy(mg);
  }

  /* Unclaimed extra tensor in MTP GGUF must be refused */
  {
    Gguf *mg = make_mtp((uint32_t)tw->geo.n_embd, (uint32_t)tw->geo.n_vocab_rows, tw->geo.n_slots, true, false);
    expect_mtp_fail(mg, tw, "unclaimed extra tensor in MTP");
    gguf_destroy(mg);
  }

  /* Duplicate local_layers entry must be refused */
  {
    Gguf *mg = make_mtp((uint32_t)tw->geo.n_embd, (uint32_t)tw->geo.n_vocab_rows, tw->geo.n_slots, false, true);
    expect_mtp_fail(mg, tw, "duplicate local_layers");
    gguf_destroy(mg);
  }

  ink2_weights_destroy(tw);
  gguf_destroy(tg);
  printf("  mtp valid + unclaimed + truncated + dup local + limits: ok\n");
}

int main(void)
{
  printf("[test_ink2_geo_mtp] start\n");
  assert(mkdtemp(dir));
  test_all_dialects();
  test_geo_kernel_limits_and_nulls();
  test_weights_edge_cases();
  test_mtp_host();
  rmdir(dir);
  printf("[test_ink2_geo_mtp] ok\n");
  return 0;
}
