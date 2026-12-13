/* DFlash2 on Inkling-2 (osmos/dflash/dflash_core.h, osmos/ink2/forward.h): uploads drafter tensors, captures target
   taps, shares f->x16 (zero duplicate staging), coherent mapped overflow flag, and runs multi-lane seed/draft through
   DfHost (up to INK2_DRAFT_LANES concurrent sequences per pass) */
#include <hip/hip_runtime_api.h>
#include <string.h>

#include "ink2_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/upload.h"
#include "osmos/model/qtype.h"
#include "osmos/run/gpu.h"

#define DF_READ_PIECE (64ull << 20)

typedef struct DfCtx
{
  Ink2Forward *f;
  bool ovf_hit;
} DfCtx;

static const void *ddev(const Ink2Forward *f, const GgufTensor *t) { return f->df_dev[t - f->df->model->tensors]; }

static bool df_mat_type(Ink2Forward *f, uint32_t type, const void *w, uint32_t rows, uint32_t cols, const float *x,
                        uint32_t xs, uint32_t n, float *y, uint32_t ys, bool ready)
{
  if (!ink2_mm_takes(f, type, rows, cols))
    return mv_strided(type, w, rows, cols, x, xs, n, y, ys, f->st);
  if (ready && n <= f->x16_rows)
    return mm_tokens_x16(type, w, rows, y, ys, NULL, 0, NULL, 0, cols, f->x16, n, f->st);
  return mm_tokens(type, w, rows, y, ys, NULL, 0, NULL, 0, cols, x, xs, n, f->x16, f->df_overflow, false, f->st);
}

static bool df_mat(Ink2Forward *f, const GgufTensor *t, const void *w, uint32_t rows, uint32_t cols, const float *x,
                   uint32_t xs, uint32_t n, float *y, uint32_t ys)
{
  return df_mat_type(f, t->type, w, rows, cols, x, xs, n, y, ys, false);
}

static bool df_mat2(Ink2Forward *f, const GgufTensor *t0, const void *w0, uint32_t rows0, float *y0, uint32_t ys0,
                    const GgufTensor *t1, const void *w1, uint32_t rows1, float *y1, uint32_t ys1, uint32_t cols,
                    const float *x, uint32_t xs, uint32_t n, bool ready)
{
  const uint32_t type = t0->type;
  if (!ink2_mm_takes(f, type, rows0, cols) || t1->type != type || !ink2_mm_takes(f, type, rows1, cols))
  {
    const bool t0_mm = ink2_mm_takes(f, t0->type, rows0, cols);
    return df_mat_type(f, t0->type, w0, rows0, cols, x, xs, n, y0, ys0, ready) &&
           df_mat_type(f, t1->type, w1, rows1, cols, x, xs, n, y1, ys1, ready || (t0_mm && n <= MM_MAX_TOKENS));
  }
  if (ready && n <= f->x16_rows)
    return mm_tokens_x16(type, w0, rows0, y0, ys0, w1, rows1, y1, ys1, cols, f->x16, n, f->st);
  return mm_tokens(type, w0, rows0, y0, ys0, w1, rows1, y1, ys1, cols, x, xs, n, f->x16, f->df_overflow, false, f->st);
}

static const void *h_dev(void *c, const GgufTensor *t) { return ddev(((DfCtx *)c)->f, t); }

static bool h_mat(void *c, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t xs, uint32_t n,
                  float *y, uint32_t ys)
{
  Ink2Forward *f = ((DfCtx *)c)->f;
  return df_mat(f, t, ddev(f, t), rows, cols, x, xs, n, y, ys);
}

static bool h_mat2(void *c, const GgufTensor *t0, uint32_t rows0, float *y0, uint32_t ys0, const GgufTensor *t1,
                   uint32_t rows1, float *y1, uint32_t ys1, uint32_t cols, const float *x, uint32_t xs, uint32_t n)
{
  Ink2Forward *f = ((DfCtx *)c)->f;
  return df_mat2(f, t0, ddev(f, t0), rows0, y0, ys0, t1, ddev(f, t1), rows1, y1, ys1, cols, x, xs, n, false);
}

static bool h_mat_n(void *c, const GgufTensor *const *t, const uint32_t *rows, float *const *y, const uint32_t *ys,
                    uint32_t k, uint32_t cols, const float *x, uint32_t xs, uint32_t n, bool ready)
{
  Ink2Forward *f = ((DfCtx *)c)->f;
  if (k == 1)
    return df_mat_type(f, t[0]->type, ddev(f, t[0]), rows[0], cols, x, xs, n, y[0], ys[0], ready);
  if (k == 2)
    return df_mat2(f, t[0], ddev(f, t[0]), rows[0], y[0], ys[0], t[1], ddev(f, t[1]), rows[1], y[1], ys[1], cols, x, xs,
                   n, ready);
  const uint32_t type = t[0]->type;
  bool all_mm = k <= MM_BATCH_MAX && n <= MM_MAX_TOKENS && n <= f->x16_rows && ink2_mm_takes(f, type, rows[0], cols);
  for (uint32_t i = 1; all_mm && i < k; i++)
    all_mm = t[i]->type == type && ink2_mm_takes(f, type, rows[i], cols);
  if (all_mm)
  {
    MmPart parts[MM_BATCH_MAX];
    for (uint32_t i = 0; i < k; i++)
      parts[i] = (MmPart){ddev(f, t[i]), rows[i], f->x16, y[i], ys[i]};
    return (ready || mm_x16(x, xs, n, cols, f->x16, f->df_overflow, f->st)) &&
           mm_batch(type, cols, parts, k, n, f->st);
  }
  bool x16_ready = ready;
  for (uint32_t i = 0; i < k; i++)
  {
    const bool takes = ink2_mm_takes(f, t[i]->type, rows[i], cols);
    if (!df_mat_type(f, t[i]->type, ddev(f, t[i]), rows[i], cols, x, xs, n, y[i], ys[i], x16_ready))
      return false;
    x16_ready = x16_ready || (takes && n <= MM_MAX_TOKENS);
  }
  return true;
}

static bool h_embed(void *c, const int32_t *tok, uint32_t n, float *h)
{
  const Ink2Forward *f = ((DfCtx *)c)->f;
  const uint32_t C = (uint32_t)f->w->geo.n_embd;
  return ops_embed(f->w->embed->type, f->embed, C, tok, n, 1, h, f->st) &&
         ops_rms(h, C, C, f->embed_norm, f->w->geo.rms_eps, n, h, C, f->st);
}

static bool h_head_ready(void *c, const float *x, uint32_t xs, uint32_t n, float *logits, bool ready)
{
  Ink2Forward *f = ((DfCtx *)c)->f;
  const GgufTensor *t = f->w->output;
  const uint32_t type = ink2_type(t);
  const uint32_t C = (uint32_t)f->w->geo.n_embd, VR = (uint32_t)t->dims[1], V = f->vocab;
  const bool head_mm = ink2_mm_takes(f, type, VR, C);
  const bool need_slice = head_mm && (V % MM_TILE != 0);
  const uint32_t V16 = need_slice ? (V + MM_TILE - 1) / MM_TILE * MM_TILE : V;
  const bool can_x16 = ready && head_mm && n <= f->x16_rows;
  for (uint32_t a = 0; a < n; a += f->head_rows)
  {
    const uint32_t k = n - a < f->head_rows ? n - a : f->head_rows;
    float *dst = logits + (uint64_t)a * V;
    float *out_y = need_slice ? f->head : dst;
    bool ok;
    if (!head_mm)
      ok = mv_strided(type, f->output, V, C, x + (uint64_t)a * xs, xs, k, dst, V, f->st);
    else if (can_x16 && a % MM_TILE == 0)
      ok = mm_tokens_x16(type, f->output, V16, out_y, V16, NULL, 0, NULL, 0, C,
                         (const uint8_t *)f->x16 + (uint64_t)a * C * 2, k, f->st);
    else
      ok = mm_tokens(type, f->output, V16, out_y, V16, NULL, 0, NULL, 0, C, x + (uint64_t)a * xs, xs, k, f->x16,
                     f->df_overflow, false, f->st);
    if (!ok)
      return false;
    if (need_slice)
    {
      const bool copied = k == 1 ? ops_copy(dst, f->head, (uint64_t)V * 4, f->st)
                                 : hipMemcpy2DAsync(dst, (uint64_t)V * 4, f->head, (uint64_t)V16 * 4, (uint64_t)V * 4,
                                                    k, hipMemcpyDeviceToDevice, f->st) == hipSuccess;
      if (!copied)
        return false;
    }
  }
  return true;
}

static bool h_head(void *c, const float *x, uint32_t xs, uint32_t n, float *logits)
{
  return h_head_ready(c, x, xs, n, logits, false);
}

static bool h_after_sync(void *c, char *err)
{
  DfCtx *ctx = c;
  if (*ctx->f->df_pin_overflow)
  {
    ctx->ovf_hit = true;
    return false;
  }
  (void)err;
  return true;
}

static DfHost make_host(DfCtx *ctx)
{
  Ink2Forward *f = ctx->f;
  const bool all_mm = f->df_all_mm;
  return (DfHost){ctx,
                  f->st,
                  h_dev,
                  h_mat,
                  h_mat2,
                  h_embed,
                  h_head,
                  NULL,
                  NULL,
                  h_after_sync,
                  NULL,
                  all_mm ? f->x16 : NULL,
                  f->df_overflow, /* (always: the F16 rings' too) */
                  all_mm ? h_mat_n : NULL,
                  all_mm ? h_head_ready : NULL,
                  0u,
                  0u};
}

static DfRings make_rings(const Ink2Forward *f, Ink2Seq *s) { return (DfRings){s->dk, s->dv, f->df_ring}; }

bool ink2_df_make(Ink2Forward *f, char *err)
{
  const Q4xDflash *df = f->df;
  const Q4xDflashGeometry *dg = &df->geo;
  const Ink2Geometry *g = &f->w->geo;
  const int vr = (int)f->w->output->dims[1];
  if (dg->n_embd != g->n_embd || dg->n_vocab != vr || dg->valid_vocab != g->n_vocab || dg->n_taps < 1 || !dg->final_tap)
    return osmos_fail(err, "dflash2: not of these Inkling weights (width, vocab, or final_tap)");
  if (df->sel_pred->type != QTYPE_Q8_0 || df->sel_succ->type != QTYPE_Q8_0)
    return osmos_fail(err, "dflash2: selector codebooks must be Q8_0");
  if (!df_validate_taps(dg, g->n_slots, true, NULL, 0, err))
    return false;
  f->df_ring = df_ring_size((uint32_t)dg->window, INK2_MAX_BACK, f->max_ctx);
  if (!gpu_upload_table(f->ledger, df->model, DF_READ_PIECE, NULL, NULL, &f->df_dev, err))
    return false;

  const uint32_t D = (uint32_t)dg->n_embd, q = (uint32_t)(dg->n_heads * dg->head_dim), ff = (uint32_t)dg->ff,
                 kv = (uint32_t)(dg->n_kv_heads * dg->head_dim);
  bool all_mm = dg->n_layers > 0;
  for (int l = 0; all_mm && l < dg->n_layers; l++)
  {
    const Q4xDflashLayer *L = &df->layer[l];
    all_mm = ink2_mm_takes(f, L->q->type, q, D) && ink2_mm_takes(f, L->k->type, kv, D) &&
             ink2_mm_takes(f, L->v->type, kv, D) && ink2_mm_takes(f, L->out->type, D, q) &&
             ink2_mm_takes(f, L->gate->type, ff, D) && ink2_mm_takes(f, L->up->type, ff, D) &&
             ink2_mm_takes(f, L->down->type, D, ff);
  }
  f->df_all_mm = all_mm;

  Q4xDflashGeometry gw = *dg;
  gw.block = dg->block * INK2_DRAFT_LANES;
  const uint64_t T = (uint64_t)dg->n_taps * (uint64_t)dg->n_embd;
  if (!ink2_dalloc(f, (void **)&f->df_taps, (uint64_t)f->max_tokens * T * sizeof(float)) ||
      !ink2_mapped(f, &f->df_pin_overflow, &f->df_overflow, 4) ||
      !df_buffers(&f->df_buf, f->ledger, &gw, f->max_tokens, f->max_ctx, f->df_ring))
    return osmos_fail(err, "dflash2: GPU memory refused (buffers)");
  *f->df_pin_overflow = 0;
  f->df_ovf = (OverflowFlag){f->df_overflow, 4, false, NULL};
  return overflow_reset(&f->df_ovf, err);
}

void ink2_df_free(Ink2Forward *f)
{
  if (!f || !f->df)
    return;
  if (f->df_dev)
    gpu_free_table(f->ledger, f->df->model, f->df_dev, NULL), f->df_dev = NULL;
  df_buffers_free(&f->df_buf);
}

bool ink2_df_tap(Ink2Forward *f, int slot, const float *x, uint32_t n)
{
  const uint32_t C = (uint32_t)f->df->geo.n_embd, K = (uint32_t)f->df->geo.n_taps;
  return hipMemcpy2DAsync(f->df_taps + (uint64_t)(uint32_t)slot * C, (uint64_t)K * C * 4, x, (uint64_t)C * 4,
                          (uint64_t)C * 4, n, hipMemcpyDeviceToDevice, f->st) == hipSuccess;
}

bool ink2_df_seq_make(Ink2Seq *s)
{
  const Ink2Forward *f = s->f;
  if (!df_rings_alloc(NULL, f->ledger, &f->df->geo, f->df_ring, s->dk, s->dv))
    return false;
  s->df_lo = s->df_pos = 0;
  return true;
}

void ink2_df_seq_free(Ink2Seq *s) { df_rings_free(s->f->ledger, s->dk, s->dv); }

static bool df_seed_check_one(const Ink2Forward *f, const Ink2Seq *s, int32_t from, int32_t to, char err[OSMOS_ERR])
{
  if (!s || s->f != f)
    return osmos_fail(err, "no forward with a drafter, or a sequence of another forward");
  if (s->failed)
    return osmos_fail(err, "a sequence after a failed step: load it, or make another");
  if (from > to)
    return osmos_fail(err, "seed range inverted (from > to)");
  if (from == to)
    return true;
  if (from < s->tap_pos0 || to > s->pos || (uint32_t)(to - s->tap_pos0) > f->max_tokens)
    return osmos_fail(err, "positions not of the sequence's last step, or past its position");
  if (!s->tap_step || s->tap_step != f->steps)
    return osmos_fail(err, "a seed after another step, or a load: the taps are not this sequence's (step it first)");
  return true;
}

bool ink2_df_seed(Ink2Forward *f, Ink2Seq *s, int32_t from, int32_t to, char err[OSMOS_ERR])
{
  if (f)
    f->kv_full = false;
  if (!f || !f->df)
    return osmos_fail(err, "no forward with a drafter, or a sequence of another forward");
  if (!df_seed_check_one(f, s, from, to, err))
    return false;
  if (from == to)
    return true;
  if (!overflow_settle(&f->df_ovf, err))
    return false;
  const uint32_t T = (uint32_t)f->df->geo.n_taps * (uint32_t)f->df->geo.n_embd, n = (uint32_t)(to - from);
  const float *taps = f->df_taps + ((uint64_t)s->tap_row0 + (uint32_t)(from - s->tap_pos0)) * T;
  DfCtx ctx = {f, false};
  const DfHost h = make_host(&ctx);
  const DfRings r = make_rings(f, s);
  const bool ok = df_seed(&h, f->df, &f->df_buf, &r, taps, from, n) &&
                  gpu_stream_wait(f->df_buf.wait_ev, f->st, n <= MV_MAX_TOKENS);
  if (!ok || *f->df_pin_overflow)
  {
    const bool ovf = ok && *f->df_pin_overflow;
    if (!ok)
      (void)gpu_stream_drain((void *)f->st);
    char rerr[OSMOS_ERR] = "";
    overflow_reset(&f->df_ovf, rerr);
    s->df_lo = s->df_pos = 0;
    return osmos_fail(err, ovf ? "the drafter's context past f16's range" : "a GPU call failed (the drafter's context)");
  }
  df_cursor_advance(&s->df_lo, &s->df_pos, from, to);
  return true;
}

bool ink2_df_seed_all(Ink2Forward *f, Ink2Seq *const *s, const int32_t *from, const int32_t *to, uint32_t lanes,
                      char err[OSMOS_ERR])
{
  if (f)
    f->kv_full = false;
  if (!f || !f->df || !s || !from || !to || !lanes || lanes > INK2_MAX_RUNS)
    return osmos_fail(err, "no forward with a drafter, no sequences or bounds, or past INK2_MAX_RUNS");
  Ink2Seq *as[INK2_MAX_RUNS];
  int32_t af[INK2_MAX_RUNS], at_to[INK2_MAX_RUNS];
  uint32_t an[INK2_MAX_RUNS], active = 0;
  uint64_t total = 0;
  for (uint32_t i = 0; i < lanes; i++)
  {
    if (!df_seed_check_one(f, s[i], from[i], to[i], err))
      return false;
    for (uint32_t j = 0; j < i; j++)
      if (s[j] == s[i])
        return osmos_fail(err, "a sequence twice");
    if (from[i] < to[i])
    {
      as[active] = s[i], af[active] = from[i], at_to[active] = to[i];
      an[active] = (uint32_t)(to[i] - from[i]);
      total += an[active++];
    }
  }
  if (!active)
    return true;
  if (active == 1)
    return ink2_df_seed(f, as[0], af[0], at_to[0], err);
  if (total > f->df_buf.seed_cap)
  {
    for (uint32_t i = 0; i < active; i++)
      if (!ink2_df_seed(f, as[i], af[i], at_to[i], err))
        return false;
    return true;
  }
  const uint32_t T = (uint32_t)f->df->geo.n_taps * (uint32_t)f->df->geo.n_embd;
  DfRings r[INK2_MAX_RUNS];
  const float *src0 = f->df_taps + ((uint64_t)as[0]->tap_row0 + (uint32_t)(af[0] - as[0]->tap_pos0)) * T;
  bool contig = true;
  for (uint32_t i = 0, off = 0; i < active; i++)
  {
    r[i] = make_rings(f, as[i]);
    const float *srci = f->df_taps + ((uint64_t)as[i]->tap_row0 + (uint32_t)(af[i] - as[i]->tap_pos0)) * T;
    if (srci != src0 + (uint64_t)off * T)
      contig = false;
    off += an[i];
  }
  if (!contig && total * (uint64_t)T * sizeof(float) > f->scratch_bytes)
  {
    for (uint32_t i = 0; i < active; i++)
      if (!ink2_df_seed(f, as[i], af[i], at_to[i], err))
        return false;
    return true;
  }
  if (!overflow_settle(&f->df_ovf, err))
    return false;
  const float *taps = src0;
  if (!contig)
  {
    float *dst = (float *)f->scratch;
    for (uint32_t i = 0, off = 0; i < active; off += an[i], i++)
    {
      const float *srci = f->df_taps + ((uint64_t)as[i]->tap_row0 + (uint32_t)(af[i] - as[i]->tap_pos0)) * T;
      if (hipMemcpyAsync(dst + (uint64_t)off * T, srci, (uint64_t)an[i] * T * sizeof(float), hipMemcpyDeviceToDevice,
                         f->st) != hipSuccess)
      {
        (void)gpu_stream_drain((void *)f->st);
        return osmos_fail(err, "a GPU call failed (the drafter's taps)");
      }
    }
    taps = dst;
  }
  DfCtx ctx = {f, false};
  const DfHost h = make_host(&ctx);
  const bool ok = df_seed_lanes(&h, f->df, &f->df_buf, r, active, taps, af, an) &&
                  gpu_stream_wait(f->df_buf.wait_ev, f->st, total <= MV_MAX_TOKENS);
  if (!ok || *f->df_pin_overflow)
  {
    const bool ovf = ok && *f->df_pin_overflow;
    if (!ok)
      (void)gpu_stream_drain((void *)f->st);
    char rerr[OSMOS_ERR] = "";
    overflow_reset(&f->df_ovf, rerr);
    for (uint32_t i = 0; i < active; i++)
      as[i]->df_lo = as[i]->df_pos = 0;
    return osmos_fail(err, ovf ? "the drafter's context past f16's range" : "a GPU call failed (the drafter's context)");
  }
  for (uint32_t i = 0; i < active; i++)
    df_cursor_advance(&as[i]->df_lo, &as[i]->df_pos, af[i], at_to[i]);
  return true;
}

static int df_draft_plan(const Ink2Forward *f, const Ink2Seq *s, int32_t y, uint32_t max, int32_t *ctx_from,
                         char err[OSMOS_ERR])
{
  if (!s || s->f != f)
    return osmos_fail(err, "a sequence of another forward"), -1;
  if (s->failed)
    return osmos_fail(err, "a sequence after a failed step: load it, or make another"), -1;
  const Q4xDflashGeometry *g = &f->df->geo;
  if (y < 0 || y >= g->valid_vocab)
    return osmos_fail(err, "a token not of the vocabulary"), -1;
  if (s->df_pos != s->pos)
    return osmos_fail(err, "the drafter's context not seeded to the sequence's position"), -1;
  *ctx_from = df_ctx_from(s->pos, (uint32_t)g->window, s->df_lo);
  return (int)df_draft_count((uint32_t)g->block, f->max_ctx, s->pos, max, UINT32_MAX);
}

int ink2_df_draft(Ink2Forward *f, Ink2Seq *s, int32_t y, uint32_t max, float conf_min, float cum_min, int32_t *drafts,
                  float *conf, char err[OSMOS_ERR])
{
  if (f)
    f->kv_full = false;
  if (!f || !s || s->f != f || !f->df || (max && (!drafts || !conf)))
    return osmos_fail(err, "no forward with a drafter, a sequence of another forward, or no room"), -1;
  int32_t ctx_from = 0;
  const int n = df_draft_plan(f, s, y, max, &ctx_from, err);
  if (n <= 0)
    return n;
  if (!overflow_settle(&f->df_ovf, err))
    return -1;
  DfCtx ctx = {f, false};
  const DfHost h = make_host(&ctx);
  const DfRings r = make_rings(f, s);
  const int k = df_draft(&h, f->df, &f->df_buf, &r, y, s->pos, ctx_from, (uint32_t)n, conf_min, cum_min, drafts, conf,
                         err);
  if (ctx.ovf_hit)
    return overflow_reset(&f->df_ovf, err) ? 0 : -1;
  if (k < 0)
  {
    (void)gpu_stream_drain((void *)f->st);
    char rerr[OSMOS_ERR] = "";
    overflow_reset(&f->df_ovf, rerr);
  }
  return k;
}

bool ink2_df_draft_all(Ink2Forward *f, Ink2Seq *const *s, const int32_t *y, uint32_t lanes, uint32_t max,
                       float conf_min, float cum_min, int32_t *drafts, float *conf, uint32_t stride, int *counts,
                       char err[OSMOS_ERR])
{
  if (f)
    f->kv_full = false;
  if (!f || !f->df || !s || !y || !counts || !lanes || lanes > INK2_DRAFT_LANES ||
      (max && (!drafts || !conf || stride < max)))
    return osmos_fail(err, "no forward with a drafter, no sequences or room, or not 1 .. INK2_DRAFT_LANES of them");
  DfRings r[INK2_DRAFT_LANES];
  int32_t ly[INK2_DRAFT_LANES], pos0[INK2_DRAFT_LANES], from[INK2_DRAFT_LANES];
  uint32_t ln[INK2_DRAFT_LANES], at[INK2_DRAFT_LANES], k = 0;
  for (uint32_t i = 0; i < lanes; i++)
  {
    int32_t ctx_from = 0;
    const int n = df_draft_plan(f, s[i], y[i], max, &ctx_from, err);
    if (n < 0)
      return false;
    for (uint32_t j = 0; j < i; j++)
      if (s[j] == s[i])
        return osmos_fail(err, "a sequence twice");
    counts[i] = 0;
    if (n)
      r[k] = make_rings(f, s[i]), ly[k] = y[i], pos0[k] = s[i]->pos, from[k] = ctx_from, ln[k] = (uint32_t)n,
      at[k++] = i;
  }
  if (!k)
    return true;
  if (!overflow_settle(&f->df_ovf, err))
    return false;
  int32_t dr[INK2_DRAFT_LANES][Q4X_DFLASH_BLOCK_MAX];
  float cf[INK2_DRAFT_LANES][Q4X_DFLASH_BLOCK_MAX];
  int cn[INK2_DRAFT_LANES];
  DfCtx ctx = {f, false};
  const DfHost h = make_host(&ctx);
  const bool ok = df_draft_lanes(&h, f->df, &f->df_buf, r, k, ly, pos0, from, ln, conf_min, cum_min, &dr[0][0],
                                 &cf[0][0], Q4X_DFLASH_BLOCK_MAX, cn, err);
  if (!ok)
  {
    if (ctx.ovf_hit)
      return overflow_reset(&f->df_ovf, err);
    (void)gpu_stream_drain((void *)f->st);
    char rerr[OSMOS_ERR] = "";
    overflow_reset(&f->df_ovf, rerr);
    return false;
  }
  for (uint32_t j = 0; j < k; j++)
  {
    counts[at[j]] = cn[j];
    if (cn[j] > 0)
    {
      memcpy(drafts + (uint64_t)at[j] * stride, dr[j], (size_t)cn[j] * sizeof *drafts);
      memcpy(conf + (uint64_t)at[j] * stride, cf[j], (size_t)cn[j] * sizeof *conf);
    }
  }
  return true;
}
