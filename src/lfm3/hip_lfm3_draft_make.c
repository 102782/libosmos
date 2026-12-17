/* LFM3 DFlash2 setup: strict geometry/codebook validation, weight upload, mm eligibility, dedicated overflow flag,
   and arena-borrowed multi-lane DfBuf (lfm3_impl.h) */
#include <stdlib.h>

#include "lfm3_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/upload.h"
#include "osmos/model/qtype.h"

#define READ_PIECE (64ull << 20)

static bool df_mm_fits(uint32_t type, uint32_t rows, uint32_t cols)
{
  return (mm_known(type) || type == QTYPE_BF16) && mm_fits(type, rows, cols);
}

bool lfm3_df_validate(Lfm3Forward *f, const Q4xDflash *df, Q4xDflashGeometry *gw_out, uint64_t *scratch_out, char *err)
{
  *scratch_out = 0;
  const Lfm3Geometry *g = &f->w->geo;
  if (!df_validate_taps(df ? &df->geo : NULL, g->n_layers, false, f->tap_of, LFM3_MAX_LAYERS, err))
    return false;
  if (!df)
    return true;
  const Q4xDflashGeometry *dg = &df->geo;
  if (dg->n_embd != g->n_embd || dg->n_vocab != g->n_vocab)
    return osmos_fail(err, "a drafter not of these weights (its width or vocabulary)");
  if (dg->confidence || !dg->conv_group || !dg->sel_rank || dg->final_tap)
    return osmos_fail(err, "LFM3 supports DFlash2 drafters only (not DSpark or final-tap)");
  if (!df->sel_pred || !df->sel_succ || df->sel_pred->type != QTYPE_Q8_0 || df->sel_succ->type != QTYPE_Q8_0)
    return osmos_fail(err, "DFlash2 selector codebooks must be Q8_0");
  f->df_ring = df_ring_size((uint32_t)dg->window, LFM3_CONV_SLOTS, f->max_ctx);
  *gw_out = *dg;
  gw_out->block = dg->block * LFM3_DRAFT_LANES;
  *scratch_out = df_buffers_scratch_bytes(gw_out, f->max_tokens, f->max_ctx, f->df_ring);
  return *scratch_out > 0 || osmos_fail(err, "invalid drafter buffer geometry");
}

bool lfm3_df_make(Lfm3Forward *f, const Q4xDflash *df, const Q4xDflashGeometry *gw, char *err)
{
  if (!df)
    return true;
  f->df = df;
  const Q4xDflashGeometry *dg = &df->geo;
  const uint32_t D = (uint32_t)dg->n_embd, q = (uint32_t)(dg->n_heads * dg->head_dim), ff = (uint32_t)dg->ff;
  const uint32_t kv = (uint32_t)(dg->n_kv_heads * dg->head_dim), R = (uint32_t)dg->sel_rank;
  const uint32_t dyn = 2u * Q4X_DFLASH_CONV * (D / (uint32_t)dg->conv_group);
  const uint64_t T = (uint64_t)dg->n_taps * D;
  bool all_mm = dg->n_layers > 0 && df->fc && df_mm_fits(df->fc->type, D, (uint32_t)T) && df->sel_proj &&
                df_mm_fits(df->sel_proj->type, R, D);
  for (int l = 0; all_mm && l < dg->n_layers; l++)
  {
    const Q4xDflashLayer *L = &df->layer[l];
    all_mm = df_mm_fits(L->q->type, q, D) && df_mm_fits(L->k->type, kv, D) && df_mm_fits(L->v->type, kv, D) &&
             df_mm_fits(L->out->type, D, q) && df_mm_fits(L->gate->type, ff, D) && df_mm_fits(L->up->type, ff, D) &&
             df_mm_fits(L->down->type, D, ff) &&
             (!L->attn_conv_proj || df_mm_fits(L->attn_conv_proj->type, dyn, D)) &&
             (!L->ffn_conv_proj || df_mm_fits(L->ffn_conv_proj->type, dyn, D));
  }
  f->df_all_mm = all_mm;
  if (!gpu_upload_table(f->ledger, df->model, READ_PIECE, NULL, NULL, &f->df_dev, err))
    return false;
  if (!lfm3_alloc(&f->bufs, &f->taps, (uint64_t)f->max_tokens * T * F) ||
      !lfm3_mapped(&f->bufs, &f->df_pin_overflow, &f->df_overflow, 4) ||
      !df_buffers_on(&f->d, f->ledger, gw, f->max_tokens, f->max_ctx, f->df_ring, f->scratch, f->scratch_bytes))
    return lfm3_fail_alloc(f, err, "GPU memory refused (the drafter's buffers)");
  *f->df_pin_overflow = 0;
  f->df_ovf = (OverflowFlag){f->df_overflow, 4, false, NULL};
  /* the drafter's Q4_0 head: a speed-up alone - refused, the drafter reads the Q8_0 head (h_head_ready) */
  const uint32_t V = (uint32_t)f->w->geo.n_vocab;
  if (f->head_type == QTYPE_Q8_0 && D % 32u == 0 && df_mm_fits(QTYPE_Q4_0, V & ~15u, D))
  {
    const uint64_t q4_bytes = (uint64_t)V * (D / 32u) * 18u;
    if (!gpu_q4_rows(f->ledger, f->head_type, f->head, q4x_kv_row_bytes(D), V, D, &f->df_head))
      (void)hipGetLastError(); /* a refused hipMalloc's error not left for the next launch's check */
    else if (!gpu_bufs_adopt(&f->bufs, f->ledger, &f->df_head, q4_bytes))
      ledger_free(f->ledger, f->df_head), f->df_head = NULL;
  }
  return overflow_reset(&f->df_ovf, err);
}
