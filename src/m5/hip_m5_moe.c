/* Mistral 5 Shortcut Latent MoE (2-part MXFP4 routed experts + clamped squared-ReLU + shared expert) */
#include "m5_impl.h"
#include "osmos/gpu/m5_ops.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/moe_stage_gpu.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/gpu/q8.h"
#include "osmos/gpu/route.h"

static MoeHostScratch host_scratch(M5Forward *f)
{
  return (MoeHostScratch){f->pin_idx, f->h_sidx, f->h_rgidx, f->h_rhidx, f->h_rcnt, f->pin_w, f->h_by, f->h_run,
                          f->h_estart, f->rkey, f->h_ent, f->moe_build, f->moe_pin, f->moe_dev, f->moe_cap, f->h_ex};
}

static bool stage_decode(M5Forward *f, uint32_t moe_slot, uint32_t n, uint32_t chunk, MoeDecTab *out)
{
  const M5Geometry *g = &f->w->geo;
  const uint32_t K = (uint32_t)g->n_used, E = (uint32_t)g->n_experts, nk = n * K;
  MoeHostScratch sc = host_scratch(f);
  MoeRoute rt;
  return moe_stage_picks(f->idx, f->wtok, nk, K, E, &sc, f->st, f->wait_ev, false, &rt, NULL) &&
         moe_stage_decode(f->ex.mem, f->whole, f->h_tab, moe_slot, E, nk, K, chunk, &rt, &sc, f->st, out, NULL);
}

static bool stage_read(M5Forward *f, uint32_t moe_slot, uint32_t n, uint32_t *entries, uint32_t *slots, MoeReadTab *out)
{
  const M5Geometry *g = &f->w->geo;
  const uint32_t K = (uint32_t)g->n_used, E = (uint32_t)g->n_experts, nk = n * K;
  MoeHostScratch sc = host_scratch(f);
  MoeRoute rt;
  if (!moe_stage_picks(f->idx, f->wtok, nk, K, E, &sc, f->st, f->wait_ev, true, &rt, NULL) ||
      !moe_stage_read(f->ex.mem, f->whole, f->h_tab, moe_slot, E, nk, (uint32_t)g->latent_dim, (uint32_t)g->ff_exp,
                      &rt, &sc, f->st, entries, out, NULL))
    return false;
  *slots = rt.slots;
  return true;
}

static bool routed_run(M5Forward *f, const M5MoeTensors *mt, const float *router_bias, uint32_t moe_slot, uint32_t n,
                       bool read, const float *logit, const float *rin, const int32_t **sidx_out)
{
  const M5Geometry *g = &f->w->geo;
  const uint32_t K = (uint32_t)g->n_used, E = (uint32_t)g->n_experts, nk = n * K;
  const uint32_t lat = (uint32_t)g->latent_dim, ffe = (uint32_t)g->ff_exp;

  /* 2-part (no_gate) expert pointers: slot 0 (wg/ptr[0]) = exp_up, slot 1 (wu/ptr[1]) = exp_down */
  if (!read)
  {
    const bool use_q8 = f->q8 && q8_enabled() && !(lat % 32u) && !(ffe % 32u) && q8_takes(mt->exp_up->type) &&
                        q8_takes(mt->exp_down->type);
    const uint32_t chunk = use_q8 ? q8_decode_chunk(n) : (n < MV_MAX_TOKENS ? n : MV_MAX_TOKENS);
    const void *const *tab = f->exp_tab + (uint64_t)moe_slot * 3u * E;
    MoeDecTab dt = {(const void **)f->wptr, (const void **)f->wptr + nk, (const void **)f->wptr + 2 * nk,
                    f->gidx, f->sidx, f->cnt, f->xrow, f->wsel, nk};
    const bool fused_route = f->whole && !f->probe;
    bool ok = fused_route
                  ? route_tok_scored_q8(logit, router_bias, n, K, E, g->routed_scale, OPS_SCORE_SIGMOID, chunk, tab,
                                        nk > ROUTE_MAX_EXPERTS ? f->idx : NULL, nk > ROUTE_MAX_EXPERTS ? f->wtok : NULL,
                                        f->gidx, f->sidx, f->wsel, f->cnt, f->xrow, dt.wg, f->fault, NULL,
                                        use_q8 ? rin : NULL, lat, f->xq, f->xqd, f->st)
                  : (ops_router_scored(logit, router_bias, E, K, g->routed_scale, OPS_SCORE_SIGMOID, n, f->idx, f->wtok,
                                       f->st) &&
                     (f->whole ? route_tok(f->idx, f->wtok, n, K, E, chunk, tab, f->gidx, f->sidx, f->wsel, f->cnt,
                                           f->xrow, dt.wg, f->fault, f->st)
                               : stage_decode(f, moe_slot, n, chunk, &dt)));
    *sidx_out = dt.sidx;
    if (use_q8)
    {
      const uint32_t max_e = f->whole ? route_tok_max_entries(nk, E, chunk) : 0u;
      const int32_t *h_cnt = f->whole ? NULL : f->h_rcnt;
      return ok && (fused_route || q8_round(rin, n, lat, lat, f->xq, f->xqd, f->st)) &&
             q8_group_by_count(mt->exp_up->type, dt.wg, h_cnt, dt.cnt, dt.xrow, dt.gidx, dt.ne, chunk, max_e, f->whole,
                               ffe, lat, f->xq, f->xqd, f->eg_u, ffe, f->st) &&
             m5_clamped_relu2_q8(f->eg_u, nk, ffe, ffe, g->clamp_scale, dt.wsel, f->hq, f->hqd, f->st) &&
             q8_group_by_count(mt->exp_down->type, dt.wu, h_cnt, dt.cnt, dt.xrow, NULL, dt.ne, chunk, max_e, f->whole,
                               lat, ffe, f->hq, f->hqd, f->eg_y, lat, f->st);
    }
    return ok && ops_gather_rows(f->xg, rin, dt.gidx, nk, lat, f->st) &&
           mv_group_tok(mt->exp_up->type, dt.wg, dt.cnt, dt.xrow, dt.ne, chunk, ffe, lat, f->xg, lat, f->eg_u, ffe,
                        f->st) &&
           m5_clamped_relu2(f->eg_u, nk, ffe, g->clamp_scale, dt.wsel, f->eg_h, NULL, f->st) &&
           mv_group_tok(mt->exp_down->type, dt.wu, dt.cnt, dt.xrow, dt.ne, chunk, lat, ffe, f->eg_h, ffe, f->eg_y, lat,
                        f->st);
  }

  /* Prefill (WMMA mm_group) */
  bool ok = ops_router_scored(logit, router_bias, E, K, g->routed_scale, OPS_SCORE_SIGMOID, n, f->idx, f->wtok, f->st);
  if (!ok)
    return false;
  if (f->whole)
  {
    Q4xExpertBounds bd;
    q4x_expert_bounds(nk, E, &bd);
    Q4xExpertTiles et = {.where = f->sidx, .fault = f->fault};
    for (int j = 0; j < Q4X_GROUP_TENSORS; j++)
      et.tab[j] = f->exp_tab + ((uint64_t)moe_slot * 3u + (uint64_t)j) * E;
    MoeStage st = {NULL, f->moe_dev, 0, f->moe_dev_cap};
    if (!moe_stage_carve_tiles(&st, &bd, E, &et))
      return false;
    *sidx_out = f->sidx;
    return q4x_expert_tiles(f->idx, nk, K, E, lat, ffe, &et, f->st) &&
           m5_scatter_f32(f->wsel, f->wtok, f->sidx, nk, f->st) &&
           mm_x16_rows(rin, lat, et.gidx, bd.slots, lat, f->xe16, f->overflow, f->st) &&
           mm_group_tile_runs(mt->exp_up->type, et.ptr[0], et.cnt, bd.first, bd.count, Q4X_TILE_RUNS, nk, ffe, lat,
                              f->xe16, et.xg, f->eg_u, et.yg, f->st) &&
           m5_clamped_relu2_x16_rows(f->eg_u, ffe, g->clamp_scale, f->wsel, et.hidx, bd.slots, f->xe16, f->overflow,
                                     f->st) &&
           mm_group_tile_runs(mt->exp_down->type, et.ptr[1], et.cnt, bd.first, bd.count, Q4X_TILE_RUNS, nk, lat, ffe,
                              f->xe16, et.xd, f->eg_y, et.yd, f->st);
  }
  uint32_t entries = 0, slots = 0;
  MoeReadTab rt = {0};
  if (!stage_read(f, moe_slot, n, &entries, &slots, &rt))
    return false;
  *sidx_out = rt.sidx;
  return mm_x16_rows(rin, lat, rt.rgidx, slots, lat, f->xe16, f->overflow, f->st) &&
         mm_group_runs(mt->exp_up->type, rt.wg, f->h_rcnt, rt.rcnt, entries, ffe, lat, f->xe16, rt.rx, f->eg_u, rt.ry,
                       ffe, f->st) &&
         m5_clamped_relu2_x16_rows(f->eg_u, ffe, g->clamp_scale, rt.wsel, rt.rhidx, slots, f->xe16, f->overflow,
                                   f->st) &&
         mm_group_runs(mt->exp_down->type, rt.wu, f->h_rcnt, rt.rcnt, entries, lat, ffe, f->xe16, rt.rxd, f->eg_y,
                       rt.ryd, lat, f->st);
}

bool m5_moe_run(M5Forward *f, const M5MoeTensors *mt, const float *router_bias, const float *lat_norm, uint32_t moe_slot,
                uint32_t n, bool read, const float *x_ffn, bool on_ffn, const float *x_sc, bool on_sc, float *out_moe,
                float *out_sh, int layer_id)
{
  const M5Geometry *g = &f->w->geo;
  const uint32_t D = (uint32_t)g->n_embd, E = (uint32_t)g->n_experts, K = (uint32_t)g->n_used;
  const uint32_t lat = (uint32_t)g->latent_dim, sh = (uint32_t)(g->ff_exp * g->n_shared);
  f->x16 = f->x16_moe;

  /* 1. Shared expert on post-mixer x_ffn */
  bool ffn_ready = on_ffn;
  const bool sh_dn_side =
      read && n <= f->x16_tokens && m5_mm_known(mt->sh_down->type) && mm_fits(mt->sh_down->type, D, sh);
  const Q4xX16 s_sha = {f->x16_moe, f->overflow, sh, 0};
  bool sha_ready = sh_dn_side;
  bool ok = m5_mat_on(f, mt->sh_up, sh, f->sh_u, x_ffn, D, n, read, &ffn_ready) &&
            m5_clamped_relu2(f->sh_u, n, sh, g->clamp_scale, NULL, f->sh_a, sh_dn_side ? &s_sha : NULL, f->st) &&
            m5_mat_on(f, mt->sh_down, D, out_sh, f->sh_a, sh, n, read, &sha_ready);

  /* 2. Routed Shortcut Latent MoE on pre-mixer x_sc */
  bool sc_ready = on_sc;
  const int32_t *sidx = f->sidx;
  const void *j_moe = layer_id >= 0 ? f->j_moe[g->moe_idx[layer_id]] : f->j_mtp_moe;
  const bool up_mm = read && n <= f->x16_tokens && !(lat % MM_TILE) && m5_mm_known(mt->lat_up->type) &&
                     mm_fits(mt->lat_up->type, D, lat);
  if (ok && !read && j_moe)
  {
    const MvOut outs[2] = {{f->logit_r, E, E}, {f->rin, lat, lat}};
    ok = mv_joint(mt->router->type, j_moe, D, x_sc, D, n, outs, 2u, f->st);
  }
  else
    ok = ok && m5_mat_pair(f, mt->router, E, f->logit_r, mt->lat_down, lat, f->rin, x_sc, D, n, read, &sc_ready);
  ok = ok && routed_run(f, mt, router_bias, moe_slot, n, read, f->logit_r, f->rin, &sidx) &&
       ops_gather_sum(f->rsum, f->eg_y, sidx, K, n, lat, f->st) &&
       (up_mm ? ops_rms_x16(f->rsum, lat, lat, lat_norm, g->rms_eps, n, f->rnorm, lat, f->x16_moe, f->overflow, f->st)
              : ops_rms(f->rsum, lat, lat, lat_norm, g->rms_eps, n, f->rnorm, lat, f->st)) &&
       (up_mm ? mm_tokens_x16(mt->lat_up->type, m5_dev(f, mt->lat_up), D, out_moe, D, NULL, 0, NULL, 0, lat, f->x16_moe,
                              n, f->st)
              : m5_mat(f, mt->lat_up, D, lat, f->rnorm, n, out_moe, read)) &&
       m5_seen(f, "moe_out", layer_id, out_moe, (uint64_t)n * D, false);
  return ok;
}
