/* Mistral 5 decoder block forward: Wide Residual (fused write+next-read) + GDP / DSA + Dense FFN / Shortcut MoE */
#include "m5_impl.h"
#include "osmos/gpu/m5_ops.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"

bool m5_dsa_run(M5Forward *f, const M5DsaTensors *dt, const float *ix_qnw, const float *ix_qnb, const float *ix_knw,
                const float *ix_knb, uint8_t *kv_base, uint8_t *ix_base, uint64_t kv_page_stride, bool fp8_kv,
                uint32_t n_seqs, uint32_t n, uint32_t max_pos, const float *x_in, bool on_x, bool read, float *out,
                int layer_id)
{
  const M5Geometry *g = &f->w->geo;
  const uint32_t D = (uint32_t)g->n_embd, HQ = (uint32_t)g->n_heads, HD = (uint32_t)g->head_dim;
  const uint32_t IH = (uint32_t)g->ix_heads, ID = (uint32_t)g->ix_dim, TOPK = (uint32_t)g->ix_topk;
  f->x16 = f->x16_dsa;

  /* 1. Main MQA Q, K, V + indexer K (always stored so future tokens > topk have full indexer history!) */
  bool ready = on_x;
  const void *j_dsa = layer_id >= 0 ? f->j_dsa[g->dsa_idx[layer_id]] : f->j_mtp_dsa;
  bool ok;
  if (!read && j_dsa)
  {
    const MvOut outs[3] = {{f->dsa_q, HQ * HD, HQ * HD}, {f->dsa_k, HD, HD}, {f->dsa_v, HD, HD}};
    ok = mv_joint(dt->q->type, j_dsa, D, x_in, D, n, outs, 3u, f->st);
  }
  else
    ok = m5_mat_pair(f, dt->q, HQ * HD, f->dsa_q, dt->k, HD, f->dsa_k, x_in, D, n, read, &ready) &&
         m5_mat_on(f, dt->v, HD, f->dsa_v, x_in, D, n, read, &ready);
  ok = ok && m5_mat_on(f, dt->ix_k, ID, f->dsa_ik, x_in, D, n, read, &ready);
  const M5DsaBatch db = {n_seqs, n, KV_PAGE_SHIFT, kv_page_stride, f->ix_page_stride, kv_base, ix_base,
                         f->seq_of, f->pos_of, f->d_pages};
  ok = ok && m5_dsa_kv_store(&db, f->dsa_k, f->dsa_v, HD, fp8_kv, f->st) &&
       m5_dsa_ix_k_store(&db, f->dsa_ik, ix_knw, ix_knb, g->ix_eps, ID, f->st);

  /* 2. Indexer Q + sparse top-K selection ONLY when at least one token has pos + 1 > topk */
  const bool sparse = max_pos + 1u > TOPK;
  if (ok && sparse)
  {
    const bool iqn_side = read && n <= f->x16_tokens && m5_mm_known(dt->ix_q->type) && mm_fits(dt->ix_q->type, IH * ID, D);
    const Q4xX16 s_iqn = {f->x16_dsa, f->overflow, D, 0};
    bool iqn_ready = iqn_side;
    ok = m5_mat(f, dt->ix_w, IH, D, x_in, n, f->dsa_iw, read) &&
         m5_layernorm(x_in, ix_qnw, ix_qnb, g->ix_eps, n, D, false, f->dsa_iqn, iqn_side ? &s_iqn : NULL, f->st) &&
         m5_mat_on(f, dt->ix_q, IH * ID, f->dsa_iq, f->dsa_iqn, D, n, read, &iqn_ready) &&
         m5_dsa_ix_q_prep(f->dsa_iq, f->dsa_iw, n, IH, ID, f->dsa_iq_deq, f->dsa_iw_sc, f->st);
    const uint32_t max_ctx_step = max_pos + 1u;
    const uint64_t row_b = (uint64_t)max_ctx_step * M5_F + 2304u;
    uint64_t dyn_c = f->dsa_ix_scr_bytes / (row_b ? row_b : 1u);
    if (dyn_c > n)
      dyn_c = n;
    if (read && dyn_c > 64u && dyn_c < n)
      dyn_c &= ~63ull;
    if (dyn_c < 1u)
      dyn_c = 1u;
    uint32_t chunk = (uint32_t)dyn_c;
    while (chunk > 1u && m5_dsa_ix_scratch(chunk, max_ctx_step) > f->dsa_ix_scr_bytes)
      chunk = chunk > 64u ? (chunk - 64u) : (chunk >> 1);
    for (uint32_t a = 0; ok && a < n; a += chunk)
    {
      const uint32_t c = n - a < chunk ? n - a : chunk;
      const M5DsaBatch sub = {n_seqs, c, KV_PAGE_SHIFT, kv_page_stride, f->ix_page_stride, kv_base, ix_base,
                              f->seq_of + a, f->pos_of + a, f->d_pages};
      ok = m5_dsa_ix_select(&sub, f->dsa_iq_deq + (uint64_t)a * IH * ID, f->dsa_iw_sc + (uint64_t)a * IH, IH, ID, TOPK,
                            max_ctx_step, read, f->dsa_sel + (uint64_t)a * TOPK, f->dsa_npick + a, f->dsa_ix_scr, f->st);
    }
  }

  /* 3. Split-K sparse MQA attention + output projection */
  const bool ao_side = read && n <= f->x16_tokens && m5_mm_known(dt->out->type) && mm_fits(dt->out->type, D, HQ * HD);
  const Q4xX16 s_ao = {f->x16_dsa, f->overflow, HQ * HD, 0};
  bool ao_ready = ao_side;
  ok = ok &&
       m5_dsa_attn(&db, f->dsa_q, sparse ? f->dsa_sel : NULL, sparse ? f->dsa_npick : NULL, HQ, HD, TOPK, fp8_kv,
                   f->dsa_ao, ao_side ? &s_ao : NULL, f->dsa_attn_scr, f->st) &&
       m5_seen(f, "dsa_ao", layer_id, f->dsa_ao, (uint64_t)n * HQ * HD, false) &&
       m5_mat_on(f, dt->out, D, out, f->dsa_ao, HQ * HD, n, read, &ao_ready);
  return ok;
}

static bool gdp_run(M5Forward *f, int l, uint32_t n_seqs, uint32_t n, bool read)
{
  const M5Geometry *g = &f->w->geo;
  const M5Layer *L = &f->w->layer[l];
  const M5LayerF32 *F = &f->lf[l];
  const uint32_t D = (uint32_t)g->n_embd;
  const uint32_t H = (uint32_t)g->gdp_v_heads, K = (uint32_t)g->gdp_qk_dim, V = (uint32_t)g->gdp_v_dim;
  const uint32_t P = (uint32_t)g->gdp_householder, HV = H * V;
  const int gi = g->gdp_idx[l];
  f->x16 = f->x16_gdp;

  bool ok;
  if (!read && f->j_gdp[gi])
  {
    const MvOut outs[4] = {{f->gdp_qkv_in, f->d_conv, f->d_conv},
                           {f->gdp_z, HV, HV},
                           {f->gdp_decay, H, H},
                           {f->gdp_beta, H * P, H * P}};
    ok = mv_joint(L->gdp_qkv->type, f->j_gdp[gi], D, f->xn, D, n, outs, 4u, f->st);
  }
  else
  {
    bool ready = false;
    ok = m5_mat_pair(f, L->gdp_qkv, f->d_conv, f->gdp_qkv_in, L->gdp_o_gate, HV, f->gdp_z, f->xn, D, n, read,
                     &ready) &&
         m5_mat(f, L->gdp_decay, H, D, f->xn, n, f->gdp_decay, read) &&
         m5_mat(f, L->gdp_beta, H * P, D, f->xn, n, f->gdp_beta, read);
  }

  const M5GdpBatch gb = {n_seqs, f->tok_off, f->tok_len, f->pos0, M5_RING_SLOTS,
                         f->d_conv_ptrs + (uint64_t)gi * M5_MAX_RUNS, f->d_ssm_ptrs + (uint64_t)gi * M5_MAX_RUNS};
  const bool og_side = read && n <= f->x16_tokens && m5_mm_known(L->gdp_out->type) && mm_fits(L->gdp_out->type, D, HV);
  const Q4xX16 s_og = {f->x16_gdp, f->overflow, HV, 0};
  bool og_ready = og_side;
  ok = ok && m5_gdp_conv_silu(&gb, f->gdp_qkv_in, F->gdp_qkv_conv, f->d_conv, (uint32_t)g->gdp_conv, f->gdp_qkv_out,
                              f->st) &&
       m5_gdp_recur(&gb, f->gdp_qkv_out, f->gdp_decay, f->gdp_beta, F->gdp_a_log, F->gdp_dt_bias, H, K, V, P,
                    f->gdp_o, f->st) &&
       m5_gdp_o_gate_norm(f->gdp_o, f->gdp_z, F->gdp_o_norm, g->rms_eps, n, H, V, f->gdp_og, og_side ? &s_og : NULL,
                          f->st) &&
       m5_seen(f, "gdp_og", l, f->gdp_og, (uint64_t)n * HV, false) &&
       m5_mat_on(f, L->gdp_out, D, f->gdp_out, f->gdp_og, HV, n, read, &og_ready);
  return ok;
}

static bool write_next(M5Forward *f, int l, uint32_t n, const float *u, const float *extra_u, const float *wl,
                       const float *rl)
{
  const M5Geometry *g = &f->w->geo;
  const uint32_t D = (uint32_t)g->n_embd, S = (uint32_t)g->n_streams;
  if (l + 1 < g->n_layers)
  {
    const M5LayerF32 *N = &f->lf[l + 1];
    const bool n_moe = g->ffn_kind[l + 1] == M5_FFN_MOE;
    return m5_wide_write_read_norm(f->R, u, extra_u, wl, rl, g->max_forget, N->attn_res_read, N->attn_norm,
                                   n_moe ? N->sc_res_read : NULL, n_moe ? N->sc_norm : NULL, g->rms_eps, n, S, D, f->xn,
                                   NULL, n_moe ? f->x_sc : NULL, NULL, f->st);
  }
  return m5_wide_write_read_norm(f->R, u, extra_u, wl, rl, g->max_forget, f->out_res_read_f, f->out_norm_f, NULL, NULL,
                                 g->rms_eps, n, S, D, f->h_out, NULL, NULL, NULL, f->st);
}

bool m5_layer_prep0(M5Forward *f, uint32_t n)
{
  const M5Geometry *g = &f->w->geo;
  const uint32_t D = (uint32_t)g->n_embd, S = (uint32_t)g->n_streams;
  if (!g->n_layers)
    return m5_wide_read_norm(f->R, f->out_res_read_f, f->out_norm_f, g->rms_eps, n, S, D, f->h_out, NULL, f->st);
  const M5LayerF32 *F = &f->lf[0];
  return (g->ffn_kind[0] == M5_FFN_MOE)
             ? m5_wide_read_norm2(f->R, F->attn_res_read, F->attn_norm, F->sc_res_read, F->sc_norm, g->rms_eps, n, S, D,
                                  f->xn, NULL, f->x_sc, NULL, f->st)
             : m5_wide_read_norm(f->R, F->attn_res_read, F->attn_norm, g->rms_eps, n, S, D, f->xn, NULL, f->st);
}

bool m5_layer(M5Forward *f, uint32_t n_seqs, uint32_t n, uint32_t max_pos, int l, bool read)
{
  const M5Geometry *g = &f->w->geo;
  const M5Layer *L = &f->w->layer[l];
  const M5LayerF32 *F = &f->lf[l];
  const uint32_t D = (uint32_t)g->n_embd, S = (uint32_t)g->n_streams, FF = (uint32_t)g->n_ff;
  const bool is_gdp = g->is_gdp[l];
  const uint8_t ffn = g->ffn_kind[l];

  /* 1. Run mixer (GDP or DSA) on pre-prepared f->xn */
  const float *mix_out = is_gdp ? f->gdp_out : f->dsa_out;
  bool ok = is_gdp ? gdp_run(f, l, n_seqs, n, read)
                   : m5_dsa_run(f, &L->dsa, F->ix_q_norm_w, F->ix_q_norm_b, F->ix_k_norm_w, F->ix_k_norm_b,
                                f->kv_pool_dev[g->dsa_idx[l]], f->ix_pool_dev[g->dsa_idx[l]], f->kv_page_stride,
                                g->fp8_kv_cache, n_seqs, n, max_pos, f->xn, false, read, f->dsa_out, l);
  if (!ok)
    return false;

  /* 2. Fused write-back + next read (either this block's FFN or next block's mixer / final readout) */
  if (ffn == M5_FFN_NONE)
    ok = write_next(f, l, n, mix_out, NULL, F->attn_res_write, F->attn_res_ret);
  else if (ffn == M5_FFN_DENSE)
  {
    f->x16 = f->x16_dense;
    const bool dn_side = read && n <= f->x16_tokens && m5_mm_known(L->ffn_down->type) && mm_fits(L->ffn_down->type, D, FF);
    const Q4xX16 s_act = {f->x16_dense, f->overflow, FF, 0};
    bool in_ready = false, act_ready = dn_side;
    ok = m5_wide_write_read_norm(f->R, mix_out, NULL, F->attn_res_write, F->attn_res_ret, g->max_forget,
                                 F->ffn_res_read, F->ffn_norm, NULL, NULL, g->rms_eps, n, S, D, f->xn, NULL, NULL, NULL,
                                 f->st) &&
         m5_mat_on(f, L->ffn_up, FF, f->ff_u, f->xn, D, n, read, &in_ready) &&
         m5_clamped_relu2(f->ff_u, n, FF, g->clamp_scale, NULL, f->ff_a, dn_side ? &s_act : NULL, f->st) &&
         m5_mat_on(f, L->ffn_down, D, f->ff_o, f->ff_a, FF, n, read, &act_ready) &&
         write_next(f, l, n, f->ff_o, NULL, F->ffn_res_write, F->ffn_res_ret);
  }
  else
  {
    ok = m5_wide_write_read_norm(f->R, mix_out, NULL, F->attn_res_write, F->attn_res_ret, g->max_forget,
                                 F->ffn_res_read, F->ffn_norm, NULL, NULL, g->rms_eps, n, S, D, f->xn, NULL, NULL, NULL,
                                 f->st) &&
         m5_moe_run(f, &L->moe, F->router_bias, F->lat_norm, (uint32_t)g->moe_idx[l], n, read, f->xn, false, f->x_sc,
                    false, f->out_moe, f->sh_o, l) &&
         write_next(f, l, n, f->out_moe, f->sh_o, F->ffn_res_write, F->ffn_res_ret);
  }
  return ok && m5_seen(f, "block_R", l, f->R, (uint64_t)n * S * D, false);
}
