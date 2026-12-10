/* DFlash2/DSpark buffer and ring lifecycle, tap validation, and seed bounds (osmos/dflash/dflash_core.h) */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include <hip/hip_runtime_api.h>

#include "dflash_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/run/gpu.h"

bool df_buffers(DfBuf *d, OsmosLedger *l, const Q4xDflashGeometry *g, uint32_t max_tokens, uint32_t max_ctx,
                uint32_t ring)
{
  memset(d, 0, sizeof *d);
  const uint64_t n = max_tokens, B = (uint64_t)g->block, D = (uint64_t)g->n_embd,
                 V = (uint64_t)(g->valid_vocab ? g->valid_vocab : g->n_vocab);
  const uint64_t kv = (uint64_t)g->n_kv_heads * g->head_dim, q = (uint64_t)g->n_heads * g->head_dim;
  const uint64_t rows = n > B ? n : B, dyn = g->conv_group ? 2ull * Q4X_DFLASH_CONV * (D / (uint64_t)g->conv_group) : 1;
  const uint64_t R = (uint64_t)g->sel_rank;
  const uint64_t ff = (uint64_t)g->ff, k = (uint64_t)g->sel_top_k, iota = (uint64_t)max_ctx + B;
  const uint64_t amax_b = ops_argmax_scratch((uint32_t)B), mk_b = q4x_df_markov_scratch((uint32_t)B);
  const uint64_t amax_bytes = amax_b > mk_b ? amax_b : mk_b;
  const GpuWant want[] = {
      {&d->th, rows * D * DF_F},  {&d->k, rows * kv * DF_F}, {&d->v, rows * kv * DF_F},  {&d->h, B * D * DF_F},
      {&d->x, B * D * DF_F},      {&d->q, B * q * DF_F},     {&d->att, B * q * DF_F},    {&d->a, B * D * DF_F},
      {&d->gate, B * ff * DF_F},  {&d->up, B * ff * DF_F},   {&d->hn, B * D * DF_F},     {&d->logits, B * V * DF_F},
      {&d->path, B * 4},          {&d->tok, B * 4},          {&d->iota, iota * 4},       {&d->spos, rows * 4},
  };
  const GpuWant conv_want[] = {
      {&d->xc, B * D * DF_F}, {&d->dyn, B * dyn * DF_F},
  };
  const GpuWant spark_want[] = {
      {&d->mrow, B * R * DF_F}, {&d->mlog, B * V * DF_F}, {&d->c1, B * DF_F}, {&d->c2, B * DF_F},
      {&d->amax, amax_bytes},   {&d->lpos, B * 4},        {&d->yl, B * 4},
  };
  const GpuWant dflash_want[] = {
      {&d->hp, B * R * DF_F},   {&d->val, B * k * DF_F}, {&d->idx, B * k * 4},
      {&d->top_p, B * DF_F},    {&d->top_part, q4x_top_scratch((uint32_t)B)}, {&d->top_id, B * 4},
  };
  d->seed_cap = (uint32_t)rows;
  d->mlog_floats = g->confidence ? B * V : 0;
  bool ok = gpu_bufs_alloc(&d->bufs, l, want, sizeof want / sizeof *want) &&
            (!g->conv_group || gpu_bufs_alloc(&d->bufs, l, conv_want, sizeof conv_want / sizeof *conv_want)) &&
            (g->confidence ? gpu_bufs_alloc(&d->bufs, l, spark_want, sizeof spark_want / sizeof *spark_want)
                           : gpu_bufs_alloc(&d->bufs, l, dflash_want, sizeof dflash_want / sizeof *dflash_want)) &&
            gpu_bufs_host(&d->bufs, l, &d->pin_tok, B * 4) && gpu_bufs_host(&d->bufs, l, &d->pin_path, B * 4) &&
            gpu_bufs_host(&d->bufs, l, &d->pin_spos, rows * 4) &&
            (g->confidence
                 ? gpu_bufs_host(&d->bufs, l, &d->pin_c1, B * DF_F) && gpu_bufs_host(&d->bufs, l, &d->pin_c2, B * DF_F) &&
                       gpu_bufs_host(&d->bufs, l, &d->pin_lpos, B * 4) && gpu_bufs_host(&d->bufs, l, &d->pin_yl, B * 4)
                 : gpu_bufs_host(&d->bufs, l, &d->pin_idx, B * k * 4) &&
                       gpu_bufs_host(&d->bufs, l, &d->pin_val, B * k * DF_F) &&
                       gpu_bufs_host(&d->bufs, l, &d->pin_p, B * DF_F));
  int32_t *h = ok ? malloc(iota * 4) : NULL;
  for (uint64_t i = 0; h && i < iota; i++)
    h[i] = (int32_t)i;
  for (uint64_t i = 1; h && i < B; i++) /* the block's tokens after its anchor: the mask */
    d->pin_tok[i] = g->mask_token;
  ok = h && hipMemcpy(d->iota, h, iota * 4, hipMemcpyHostToDevice) == hipSuccess &&
       hipMemcpy(d->tok, d->pin_tok, B * 4, hipMemcpyHostToDevice) == hipSuccess;
  free(h);
  const uint32_t ring_fmt = df_ring_f16(g) ? ATTN_ROWS_F16 : ATTN_ROWS_F32;
  const AttnCoreDesc ad = {.heads = (uint32_t)g->n_heads, .kv_heads = (uint32_t)g->n_kv_heads, .dk = (uint32_t)g->head_dim,
                           .dv = (uint32_t)g->head_dim, .k_rows = ring_fmt, .v_rows = ring_fmt,
                           .window = (uint32_t)g->window, .scaling = 1.0f / sqrtf((float)Q4X_DF_HEAD),
                           .term = ATTN_TERM_NONE, .sink = ATTN_SINK_NONE, .gate = ATTN_GATE_NONE,
                           .block = ATTN_BLOCK_DRAFT, .slots = ring, .max_tokens = (uint32_t)B,
                           .max_keys = ring + (uint32_t)B};
  const uint64_t sb = attn_core_scratch(&ad);
  if (ok && sb)
    ok = gpu_bufs_one(&d->bufs, l, &d->attn_scratch, sb);
  char err[OSMOS_ERR];
  ok = ok && (d->attn = attn_core_create(&ad, d->attn_scratch, sb, err)) != NULL &&
       (d->wait_ev = gpu_event_create()) != NULL && (d->seed_ev = gpu_event_create()) != NULL;
  if (!ok)
    df_buffers_free(d);
  return ok;
}

void df_buffers_free(DfBuf *d)
{
  gpu_event_destroy(d->seed_ev);
  gpu_event_destroy(d->wait_ev);
  attn_core_destroy(d->attn);
  gpu_bufs_free(&d->bufs); /* (its device and pinned buffers alike: the record's) */
  memset(d, 0, sizeof *d);
}

bool df_validate_taps(const Q4xDflashGeometry *dg, int n_layers, bool final_tap, int *tap_of, int tap_of_cap,
                      char *err)
{
  for (int l = 0; tap_of && l < tap_of_cap; l++)
    tap_of[l] = -1;
  if (!dg)
    return true;
  if (dg->n_taps < 1)
    return osmos_fail(err, "a drafter with no taps");
  for (int i = 0; i < dg->n_taps; i++)
  {
    const bool last_final = final_tap && i + 1 == dg->n_taps;
    if (last_final ? dg->taps[i] != n_layers : (dg->taps[i] < 0 || dg->taps[i] >= n_layers))
      return osmos_fail(err, "a drafter's tap past the model's layers");
    if (tap_of && !last_final && dg->taps[i] < tap_of_cap)
      tap_of[dg->taps[i]] = i;
  }
  return true;
}

bool df_rings_alloc(GpuBufs *bufs, OsmosLedger *l, const Q4xDflashGeometry *dg, uint32_t ring_rows, float **dk,
                    float **dv)
{
  if (!dg)
    return true;
  const uint64_t elem = df_ring_f16(dg) ? 2u : DF_F;
  const uint64_t bytes = (uint64_t)ring_rows * (uint64_t)dg->n_kv_heads * (uint64_t)dg->head_dim * elem;
  for (int i = 0; i < dg->n_layers; i++)
  {
    const bool ok = bufs ? gpu_bufs_one(bufs, l, &dk[i], bytes) && gpu_bufs_one(bufs, l, &dv[i], bytes)
                         : ledger_malloc(l, (void **)&dk[i], bytes) == hipSuccess &&
                               ledger_malloc(l, (void **)&dv[i], bytes) == hipSuccess;
    if (!ok)
    {
      if (!bufs)
        for (int j = 0; j <= i; j++)
        {
          if (dk[j])
            ledger_free(l, dk[j]), dk[j] = NULL;
          if (dv[j])
            ledger_free(l, dv[j]), dv[j] = NULL;
        }
      return false;
    }
  }
  return true;
}

void df_rings_free(OsmosLedger *l, float **dk, float **dv)
{
  for (int i = 0; i < Q4X_DFLASH_MAX_LAYERS; i++)
  {
    if (dk[i])
      ledger_free(l, dk[i]), dk[i] = NULL;
    if (dv[i])
      ledger_free(l, dv[i]), dv[i] = NULL;
  }
}

bool df_seed_bounds_ok(uint64_t step_id, uint64_t f_steps, uint32_t step_n, int32_t step_pos0, int32_t pos,
                       int32_t from, int32_t to, char *err)
{
  if (step_n && step_id != f_steps)
    return osmos_fail(err, "the drafter's taps another step's: seed right after the sequence's step");
  if (from >= to || !step_n || from < step_pos0 || to > step_pos0 + (int32_t)step_n || to > pos)
    return osmos_fail(err, "positions not of the sequence's last step, or past its position");
  return true;
}
