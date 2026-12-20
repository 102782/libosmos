/* Muse-Glimmer-1.5 DFlash-2 (B=16) drafter setup: tap/geometry validation, GPU upload, uniform-Q4_K -> FQ4 repack,
   K+V/gate+up joint concat for non-repacked tensors, coherent mapped overflow control, and DfBuf borrowing f->scratch */
#include <stdlib.h>

#include "mg_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/upload.h"
#include "osmos/model/qtype.h"

#define MG_DF_READ_PIECE (64ull << 20)

bool mg_df_validate(MgForward *f, const Q4xDflash *df, uint32_t window, Q4xDflashGeometry *gw_out,
                    uint64_t *scratch_out, char *err)
{
  *scratch_out = 0;
  const MgGeometry *g = &f->w->geo;
  if (!df_validate_taps(df ? &df->geo : NULL, g->n_layers, false, f->tap_of, MG_MAX_LAYERS, err))
    return false;
  if (!df)
    return true;
  const Q4xDflashGeometry *dg = &df->geo;
  if (dg->n_embd != g->n_embd || dg->n_vocab != g->n_vocab || dg->confidence || !dg->conv_group)
    return osmos_fail(err, "mg: drafter does not match model geometry or is not DFlash2");
  if (window && (window < (uint32_t)dg->block || window > Q4X_DFLASH_WINDOW_MAX))
    return osmos_fail(err, "mg: dflash_window below block size or past Q4X_DFLASH_WINDOW_MAX");
  Q4xDflashGeometry gw = *dg;
  gw.window = window ? (int)window : dg->window;
  gw.block = dg->block * MG_DRAFT_LANES;
  f->df_window = (uint32_t)gw.window < f->max_ctx ? (uint32_t)gw.window : f->max_ctx;
  f->df_ring = df_ring_size((uint32_t)gw.window, MG_MAX_BACK + 1u, f->max_ctx);
  *gw_out = gw;
  *scratch_out = df_buffers_scratch_bytes(&gw, f->max_tokens, f->max_ctx, f->df_ring);
  return *scratch_out > 0 || osmos_fail(err, "mg: invalid drafter buffer geometry");
}

static bool df_mm_takes_init(void *ctx, uint32_t type, uint32_t rows, uint32_t cols)
{
  (void)ctx;
  return (type == QTYPE_BF16 || mm_known(type)) && mm_fits(type, rows, cols);
}

static bool try_repack_df_one(MgForward *f, const GgufTensor *t, uint32_t rows, uint32_t cols, int32_t *d_unif,
                              int32_t *h_unif, bool *repacked, char *err)
{
  *repacked = false;
  if (!t || t->type != QTYPE_Q4_K || (rows % FQ4_TILE_ROWS) || (cols % FQ4_GROUP))
    return true;
  const size_t idx = (size_t)(t - f->df->model->tensors);
  if (!f->df_dev[idx])
    return true;
  *h_unif = 1;
  if (!fq4_check_q4k(f->df_dev[idx], rows, cols, d_unif, f->st) || !gpu_stream_drain(f->st))
    return osmos_fail(err, "mg: drafter FQ4 uniformity check failed on %s", t->name);
  if (*h_unif == 0)
    return true;
  if (!mg_alloc(&f->bufs, &f->df_fq4[idx], FQ4_MAT_BYTES(rows, cols)))
    return gpu_fail_alloc(f->ledger, err, "GPU memory refused (drafter FQ4 repack)");
  if (!fq4_repack_q4k(f->df_dev[idx], rows, cols, f->df_fq4[idx], f->st) || !gpu_stream_drain(f->st))
    return osmos_fail(err, "mg: drafter FQ4 repack failed on %s", t->name);
  ledger_free(f->ledger, f->df_dev[idx]);
  f->df_dev[idx] = NULL;
  f->df_in_joint[idx] = true;
  *repacked = true;
  return true;
}

static bool repack_df_weights(MgForward *f, const Q4xDflash *df, char *err)
{
  const Q4xDflashGeometry *dg = &df->geo;
  const size_t nt = df->model->n_tensors ? df->model->n_tensors : 1;
  if (!(f->df_fq4 = calloc(nt, sizeof *f->df_fq4)))
    return osmos_fail(err, "out of memory (drafter FQ4 table)");
  int32_t *h_unif = NULL, *d_unif = NULL;
  if (ledger_host_malloc(f->ledger, (void **)&h_unif, 4u, hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess ||
      hipHostGetDevicePointer((void **)&d_unif, h_unif, 0) != hipSuccess)
  {
    if (h_unif)
      ledger_host_free(f->ledger, h_unif);
    return gpu_fail_alloc(f->ledger, err, "mapped host memory refused (drafter FQ4 check)");
  }

  const uint32_t D = (uint32_t)dg->n_embd, T = (uint32_t)dg->n_taps * D, ff = (uint32_t)dg->ff;
  const uint32_t qdim = (uint32_t)(dg->n_heads * dg->head_dim), kvdim = (uint32_t)(dg->n_kv_heads * dg->head_dim);
  bool any_fq4 = false, all_layers = dg->n_layers > 0, ok = true;

  bool fc_rep = false;
  ok = try_repack_df_one(f, df->fc, D, T, d_unif, h_unif, &fc_rep, err);
  if (fc_rep)
    any_fq4 = true;

  for (int l = 0; ok && l < dg->n_layers; l++)
  {
    const Q4xDflashLayer *L = &df->layer[l];
    const struct
    {
      const GgufTensor *t;
      uint32_t r, c;
    } mats[] = {
        {L->q, qdim, D},   {L->k, kvdim, D},  {L->v, kvdim, D},  {L->out, D, qdim},
        {L->gate, ff, D},  {L->up, ff, D},    {L->down, D, ff},
    };
    for (size_t i = 0; ok && i < sizeof mats / sizeof *mats; i++)
    {
      bool rep = false;
      ok = try_repack_df_one(f, mats[i].t, mats[i].r, mats[i].c, d_unif, h_unif, &rep, err);
      if (rep)
        any_fq4 = true;
      else
        all_layers = false;
    }
  }
  ledger_host_free(f->ledger, h_unif);
  if (!ok)
    return false;
  f->df_w4a8 = any_fq4;
  f->df_all_fq4_layers = all_layers && fc_rep;
  return true;
}

bool mg_df_make(MgForward *f, const Q4xDflash *df, const Q4xDflashGeometry *gw, bool want_w4a8, char *err)
{
  if (!df)
    return true;
  const Q4xDflashGeometry *dg = &df->geo;
  f->df = df;
  const uint64_t T = (uint64_t)dg->n_taps * (uint64_t)dg->n_embd;
  if (!(f->df_in_joint = calloc(df->model->n_tensors ? df->model->n_tensors : 1, sizeof *f->df_in_joint)))
    return osmos_fail(err, "out of memory");
  if (!gpu_upload_table(f->ledger, df->model, MG_DF_READ_PIECE, NULL, NULL, &f->df_dev, err))
    return false;
  if (want_w4a8 && !repack_df_weights(f, df, err))
    return false;
  f->df_all_mm = df_all_mm_ok(df, NULL, df_mm_takes_init, NULL);
  if (!df_join_kv(&f->bufs, f->ledger, df, f->df_dev, NULL, f->df_in_joint, f->df_joints, 2 * Q4X_DFLASH_MAX_LAYERS,
                  err))
    return false;
  f->df_bytes = gpu_table_bytes(df->model, f->df_dev, f->df_in_joint);
  if (!mg_alloc(&f->bufs, &f->taps, (uint64_t)f->max_tokens * T * MG_F) ||
      !mg_mapped(&f->bufs, &f->df_pin_overflow, &f->df_overflow, 4u) ||
      !df_buffers_on(&f->d, f->ledger, gw, f->max_tokens, f->max_ctx, f->df_ring, f->scratch, f->scratch_bytes))
  {
    if (!err || !err[0])
      gpu_fail_alloc(f->ledger, err, "GPU memory refused (drafter buffers)");
    return false;
  }
  *f->df_pin_overflow = 0;
  f->df_ovf = (OverflowFlag){f->df_overflow, 4u, false, NULL};
  return overflow_reset(&f->df_ovf, err);
}
