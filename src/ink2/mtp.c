#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gguf_meta.h"
#include "osmos/gpu/attn_core.h"
#include "osmos/ink2/mtp.h"
#include "osmos/model/qtype.h"
#include "osmos/err.h"

/* the drafter's geometry and tensors (osmos/ink2/mtp.h), each checked */

#define ARCH "inkling2_mtp"
#define TY(name) (1u << QTYPE_##name)

/* claim a tensor by name, shape (ne, innermost first), path/type, and byte count via gguf_claim_tensor */
static const GgufTensor *want(const Gguf *g, bool *taken, const char *name, uint64_t d0, uint64_t d1, uint32_t path,
                              uint32_t types, char *err)
{
  const uint64_t dims[2] = {d0, d1};
  const int nd = d1 ? 2 : 1;
  char cerr[OSMOS_ERR] = "";
  const GgufTensor *t = gguf_claim_tensor(g, taken, name, dims, nd, path, types, cerr);
  if (!t)
    osmos_fail(err, "the drafter: %s", cerr);
  return t;
}

Ink2Mtp *ink2_mtp_create(const Gguf *g, const Ink2Weights *target, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!g || !target)
    return osmos_fail(err, "the drafter: %s: %s", "create", "no drafter or no target"), NULL;
  Ink2Mtp *m = calloc(1, sizeof *m);
  bool *taken = calloc(g->n_tensors ? g->n_tensors : 1, sizeof *taken);
  if (!m || !taken)
    return free(taken), ink2_mtp_destroy(m), osmos_fail(err, "the drafter: %s: %s", "create", "out of memory"), NULL;
  GgufMeta meta = {g, err, NULL, 0};
  int heads_dim = 0;
  int64_t local[INK2_MTP_MAX_LAYERS], taps[INK2_MTP_MAX_TAPS];
  size_t n_local = 0, n_taps = 0;
  bool ok = meta_text_is(&meta, "general.architecture", ARCH) &&
            meta_uint_in(&meta, ARCH ".block_count", 1, INK2_MTP_MAX_LAYERS, &m->n_layers) &&
            meta_uint_in(&meta, ARCH ".embedding_length", 1, 1 << 16, &m->n_embd) &&
            meta_uint_in(&meta, ARCH ".feed_forward_length", 1, 1 << 20, &m->ff) &&
            meta_uint_in(&meta, ARCH ".attention.head_count", 1, 1024, &m->n_heads) &&
            meta_uint_in(&meta, ARCH ".attention.head_count_kv", 1, m->n_heads, &m->n_kv_heads) &&
            meta_uint_in(&meta, ARCH ".attention.key_length", 1, 1024, &heads_dim) &&
            meta_real(&meta, ARCH ".attention.layer_norm_rms_epsilon", &m->eps) &&
            meta_real(&meta, ARCH ".rope.freq_base", &m->rope_base) &&
            meta_uint_in(&meta, ARCH ".attention.sliding_window", 1, 1 << 24, &m->window) &&
            meta_uint_in(&meta, ARCH ".block_size", 2, INK2_MTP_BLOCK, &m->block) &&
            meta_uint_in(&meta, ARCH ".markov_rank", 1, 1 << 16, &m->rank) &&
            meta_ints(&meta, ARCH ".local_layers", 0, INK2_MTP_MAX_LAYERS, local, &n_local) &&
            meta_ints(&meta, ARCH ".target_layers", 1, INK2_MTP_MAX_TAPS, taps, &n_taps);
  if (!ok)
    return free(taken), ink2_mtp_destroy(m), NULL;
  const Ink2Geometry *tg = &target->geo;
  if (m->n_embd != tg->n_embd)
    ok = osmos_fail(err, "the drafter: %s: %s", ARCH ".embedding_length", "not the target's width");
  else if (heads_dim != INK2_MTP_HEAD || m->n_heads % m->n_kv_heads)
    ok = osmos_fail(err, "the drafter: %s: %s", ARCH ".attention.key_length", "heads not of 128 (the kernels'), or not a KV heads' multiple");
  else if (m->n_heads / m->n_kv_heads == ATTN_DRAFT_G16)
    ok = osmos_fail(err, "the drafter: %s: %s", ARCH ".attention.head_count_kv", "a group of 16 heads a KV head (DSpark's attention's, not the MTP's)");
  else if (m->block * (m->n_heads / m->n_kv_heads) > INK2_MTP_ATTN_ROWS)
    ok = osmos_fail(err, "the drafter: %s: %s", ARCH ".block_size", "a block's queries times a KV head's heads past the attention's 48 rows");
  else if (m->rank != INK2_MTP_RANK)
    ok = osmos_fail(err, "the drafter: %s: %s", ARCH ".markov_rank", "not 256 (the kernels')");
  m->n_taps = (int)n_taps;
  for (size_t i = 0; ok && i < n_taps; i++)
  {
    m->targets[i] = (int32_t)taps[i];
    const bool last = i + 1 == n_taps;
    if ((last && taps[i] != tg->n_slots) || (!last && (taps[i] < 0 || taps[i] >= tg->n_slots)) ||
        (i && taps[i] <= taps[i - 1]))
      ok = osmos_fail(err, "the drafter: %s: %s", ARCH ".target_layers", "not the target's steps ascending, the last its n_slots");
  }
  for (size_t i = 0; ok && i < n_local; i++)
    if (local[i] < 0 || local[i] >= m->n_layers)
      ok = osmos_fail(err, "the drafter: %s: %s", ARCH ".local_layers", "a layer not the drafter's");
    else if (m->local[local[i]])
      ok = osmos_fail(err, "the drafter: %s: %s", ARCH ".local_layers", "a layer listed twice");
    else
      m->local[local[i]] = true;
  if (!ok)
    return free(taken), ink2_mtp_destroy(m), NULL;
  m->model = g;
  const uint64_t C = (uint64_t)m->n_embd, Q = (uint64_t)m->n_heads * INK2_MTP_HEAD,
                 KV = (uint64_t)m->n_kv_heads * INK2_MTP_HEAD, F = (uint64_t)m->ff, R = (uint64_t)m->rank;
  char n[128];
#define W(field, suffix, d0, d1, mat)                                                                                  \
  (snprintf(n, sizeof n, "layers.%d." suffix, l),                                                                      \
   (L->field = want(g, taken, n, d0, d1, (mat) ? QTYPE_MV : 0u, (mat) ? 0u : TY(F32), err)) != NULL)
  for (int l = 0; ok && l < m->n_layers; l++)
  {
    Ink2MtpLayer *L = &m->layer[l];
    ok = W(in_norm, "input_layernorm.weight", C, 0, false) && W(post_norm, "post_attention_layernorm.weight", C, 0, false) &&
         W(dflare_norm, "dflare_norm.weight", C, 0, false) && W(q_norm, "self_attn.q_norm.weight", INK2_MTP_HEAD, 0, false) &&
         W(k_norm, "self_attn.k_norm.weight", INK2_MTP_HEAD, 0, false) &&
         W(k_norm_ctx, "self_attn.k_norm_ctx.weight", INK2_MTP_HEAD, 0, false) && W(q, "self_attn.q_proj.weight", C, Q, true) &&
         W(k, "self_attn.k_proj.weight", C, KV, true) && W(v, "self_attn.v_proj.weight", C, KV, true) &&
         W(k_ctx, "self_attn.k_proj_ctx.weight", C, KV, true) && W(v_ctx, "self_attn.v_proj_ctx.weight", C, KV, true) &&
         W(o, "self_attn.o_proj.weight", Q, C, true) && W(gate, "mlp.gate_proj.weight", C, F, true) &&
         W(up, "mlp.up_proj.weight", C, F, true) && W(down, "mlp.down_proj.weight", F, C, true);
  }
#undef W
  const uint64_t V = target->output->dims[1];
  ok = ok && (m->fuse = want(g, taken, "fuse_weight", n_taps, (uint64_t)m->n_layers + 1, 0u, TY(F32), err)) &&
       (m->mask = want(g, taken, "mask_embed", C, 0, 0u, TY(F32), err)) &&
       (m->norm = want(g, taken, "norm.weight", C, 0, 0u, TY(F32), err)) &&
       (m->m_dflare = want(g, taken, "markov_head.dflare_norm.weight", C, 0, 0u, TY(F32), err)) &&
       (m->m_hidden_w = want(g, taken, "markov_head.hidden_out.weight", R, C, 0u, TY(F32), err)) &&
       (m->m_hidden_b = want(g, taken, "markov_head.hidden_out.bias", C, 0, 0u, TY(F32), err)) &&
       (m->m_rnn_w = want(g, taken, "markov_head.rnn_proj.weight", 2 * R + 2 * C, 3 * R, 0u, TY(F32), err)) &&
       (m->m_rnn_b = want(g, taken, "markov_head.rnn_proj.bias", 3 * R, 0, 0u, TY(F32), err)) &&
       (m->m_w1 = want(g, taken, "markov_head.markov_w1.weight", R, V, 0u, TY(BF16), err));
  if (ok)
  {
    char uerr[OSMOS_ERR] = "";
    if (!gguf_check_unclaimed(g, taken, NULL, NULL, "a tensor no drafter role takes", uerr))
      ok = osmos_fail(err, "the drafter: %s", uerr);
  }
  free(taken);
  if (!ok)
    return ink2_mtp_destroy(m), NULL;
  return m;
}

void ink2_mtp_destroy(Ink2Mtp *m) { free(m); }
