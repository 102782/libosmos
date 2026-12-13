/* MiniCPM5 DSpark setup: tap/geometry validation, chunked BF16->Q8_0 conversion via gpu_q8_rows, coherent mapped
   overflow control, and DfBuf borrowing f->scratch (mc5_impl.h) */
#include <stdlib.h>

#include "mc5_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/upload.h"
#include "osmos/model/qtype.h"

#define READ_PIECE (64ull << 20)

/* convert the drafter's BF16 2D weight/markov matrices to Q8_0 in 4096-row chunks via gpu_q8_rows (cuts load VRAM peak
   by ~123.5 MiB and drains before freeing temp memory); confidence head stays BF16 */
static bool to_q8(Mc5Forward *f, const Q4xDflash *df)
{
  const Gguf *g = df->model;
  for (size_t i = 0; i < g->n_tensors; i++)
  {
    const GgufTensor *t = &g->tensors[i];
    if (t->type != QTYPE_BF16 || t->n_dims != 2 || t == df->conf_proj || t->dims[0] % Q4X_KV_BLOCK)
      continue;
    const uint64_t rows = t->dims[1], cols = t->dims[0];
    if (rows > UINT32_MAX || cols > UINT32_MAX)
      return false;
    void *q = NULL;
    if (!gpu_q8_rows(f->ledger, QTYPE_BF16, f->df_dev[i], cols * 2, (uint32_t)rows, (uint32_t)cols, &q))
      return false;
    ledger_free(f->ledger, f->df_dev[i]);
    f->df_dev[i] = q;
    f->df_type[i] = QTYPE_Q8_0;
  }
  return true;
}

bool mc5_df_validate(Mc5Forward *f, const Q4xDflash *df, uint32_t window, Q4xDflashGeometry *gw_out,
                     uint64_t *scratch_out, char *err)
{
  *scratch_out = 0;
  const Mc5Geometry *g = &f->w->geo;
  if (!df_validate_taps(df ? &df->geo : NULL, g->n_layers, false, f->tap_of, MC5_MAX_LAYERS, err))
    return false;
  if (!df)
    return true;
  const Q4xDflashGeometry *dg = &df->geo;
  if (dg->n_embd != g->n_embd || dg->n_vocab != g->n_vocab || !dg->confidence || dg->conv_group)
    return osmos_fail(err, "a drafter not of these weights (its width, its vocabulary) or not DSpark");
  if (window && (window < (uint32_t)dg->block || window > Q4X_DFLASH_WINDOW_MAX))
    return osmos_fail(err, "the drafter's window below its block or past Q4X_DFLASH_WINDOW_MAX");
  Q4xDflashGeometry gw = *dg; /* (the window the forward's: the core's attention made for it) */
  gw.window = window ? (int)window : dg->window;
  gw.block = dg->block * MC5_DRAFT_LANES; /* (the buffers' block rows: MC5_DRAFT_LANES lanes' blocks, df_draft_lanes) */
  f->df_window = (uint32_t)gw.window < f->max_ctx ? (uint32_t)gw.window : f->max_ctx;
  f->df_ring = df_ring_size((uint32_t)gw.window, MC5_MAX_BACK + 1, f->max_ctx);
  *gw_out = gw;
  *scratch_out = df_buffers_scratch_bytes(&gw, f->max_tokens, f->max_ctx, f->df_ring);
  return *scratch_out > 0 || osmos_fail(err, "invalid drafter buffer geometry");
}

static uint64_t df_tensor_bytes(const Mc5Forward *f, size_t i)
{
  const GgufTensor *t = &f->df->model->tensors[i];
  return f->df_type[i] == t->type ? t->bytes : t->dims[1] * q4x_kv_row_bytes((uint32_t)t->dims[0]);
}

/* concatenate each drafter layer's (k, v) into one contiguous buffer in f->bufs so F32 decode seeds run mv_joint (-5
   launches/seed, 0 extra steady-state VRAM, drains stream before freeing old buffers) */
static bool join_df_kv(Mc5Forward *f, const Q4xDflash *df)
{
  for (int l = 0; l < df->geo.n_layers; l++)
  {
    const GgufTensor *tk = df->layer[l].k, *tv = df->layer[l].v;
    const size_t ik = (size_t)(tk - df->model->tensors), iv = (size_t)(tv - df->model->tensors);
    if (ik == iv || f->df_type[ik] != f->df_type[iv] || f->df_in_joint[ik] || f->df_in_joint[iv])
      continue;
    const uint64_t bk = df_tensor_bytes(f, ik), bv = df_tensor_bytes(f, iv);
    if (!bk || !bv || bk % 32u)
      continue;
    if (!mc5_alloc(&f->bufs, &f->df_kv_joint[l], bk + bv))
      return false;
    void *kv_buf = f->df_kv_joint[l];
    if (hipMemcpyAsync(kv_buf, f->df_dev[ik], bk, hipMemcpyDeviceToDevice, (hipStream_t)f->st) != hipSuccess ||
        hipMemcpyAsync((uint8_t *)kv_buf + bk, f->df_dev[iv], bv, hipMemcpyDeviceToDevice, (hipStream_t)f->st) !=
            hipSuccess ||
        !gpu_stream_drain((void *)f->st))
      return false;
    ledger_free(f->ledger, f->df_dev[ik]);
    ledger_free(f->ledger, f->df_dev[iv]);
    f->df_dev[ik] = kv_buf;
    f->df_dev[iv] = (uint8_t *)kv_buf + bk;
    f->df_in_joint[ik] = f->df_in_joint[iv] = true;
  }
  return true;
}

bool mc5_df_make(Mc5Forward *f, const Q4xDflash *df, const Q4xDflashGeometry *gw, bool q8, char *err)
{
  if (!df)
    return true;
  const Q4xDflashGeometry *dg = &df->geo;
  f->df = df;
  const uint64_t T = (uint64_t)dg->n_taps * (uint64_t)dg->n_embd;
  if (!(f->df_type = malloc((size_t)df->model->n_tensors * sizeof *f->df_type)) ||
      !(f->df_in_joint = calloc((size_t)df->model->n_tensors, sizeof *f->df_in_joint)))
    return osmos_fail(err, "out of memory");
  for (size_t i = 0; i < df->model->n_tensors; i++)
    f->df_type[i] = df->model->tensors[i].type;
  if (!gpu_upload_table(f->ledger, df->model, READ_PIECE, NULL, NULL, &f->df_dev, err))
    return false;
  if (q8 && !to_q8(f, df))
  {
    const char *why = ledger_why(f->ledger);
    return osmos_fail(err, "%s", why ? why : "the drafter's Q8_0 copy not made (GPU memory)");
  }
  if (!join_df_kv(f, df))
  {
    const char *why = ledger_why(f->ledger);
    return osmos_fail(err, "%s", why ? why : "the drafter's joint kv matrices not made (GPU memory)");
  }
  f->df_bytes = 0;
  for (size_t i = 0; i < df->model->n_tensors; i++)
    if (!f->df_in_joint[i])
      f->df_bytes += df_tensor_bytes(f, i);
  if (!mc5_alloc(&f->bufs, &f->taps, (uint64_t)f->max_tokens * T * F) ||
      !mc5_mapped(&f->bufs, &f->df_pin_overflow, &f->df_overflow, 4) ||
      !df_buffers_on(&f->d, f->ledger, gw, f->max_tokens, f->max_ctx, f->df_ring, f->scratch, f->scratch_bytes))
  {
    if (!err || !err[0])
    {
      const char *why = ledger_why(f->ledger);
      osmos_fail(err, "%s", why ? why : "GPU memory refused (the drafter's buffers)");
    }
    return false;
  }
  *f->df_pin_overflow = 0;
  f->df_ovf = (OverflowFlag){f->df_overflow, 4, false, NULL};
  return overflow_reset(&f->df_ovf, err);
}
