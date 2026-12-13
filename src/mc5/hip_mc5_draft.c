/* DSpark on MiniCPM5 (osmos/mc5/forward.h: mc5_dspark_seed, mc5_dspark_seed_all, mc5_dspark_draft,
   mc5_dspark_draft_all): the shared DFlash core's math (osmos/dflash/dflash_core.h: DSpark mode - no convolutions,
   markov chain and confidence head) through MiniCPM5's calls. Drafter setup lives in hip_mc5_draft_make.c */
#include <stdlib.h>
#include <string.h>

#include <hip/hip_runtime_api.h>

#include "mc5_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/model/qtype.h"
#include "osmos/run/gpu.h"

typedef struct Mc5DfCtx
{
  Mc5Forward *f;
  bool mm;      /* matrices on matrix cores (f16 activations, f->df_overflow) where mm takes them, else matvec */
  bool ovf_hit; /* a draft's f16 past its range (its drafts none) */
} Mc5DfCtx;

static const void *ddev(const Mc5Forward *f, const GgufTensor *t) { return f->df_dev[t - f->df->model->tensors]; }
static const void *h_dev(void *c, const GgufTensor *t) { return ddev(((Mc5DfCtx *)c)->f, t); }

static uint32_t h_type(void *c, const GgufTensor *t)
{
  const Mc5Forward *f = ((Mc5DfCtx *)c)->f;
  return f->df_type[t - f->df->model->tensors];
}

static bool df_mm_takes(const void *c, uint32_t type, uint32_t rows, uint32_t cols)
{
  return ((const Mc5DfCtx *)c)->mm && (type == QTYPE_BF16 || mm_known(type)) && mm_fits(type, rows, cols);
}

static bool h_mat(void *c, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t xs, uint32_t n,
                  float *y, uint32_t ys)
{
  Mc5Forward *f = ((Mc5DfCtx *)c)->f;
  const uint32_t type = h_type(c, t);
  const void *w = ddev(f, t);
  if (df_mm_takes(c, type, rows, cols))
    return mm_tokens(type, w, rows, y, ys, NULL, 0, NULL, 0, cols, x, xs, n, f->x16, f->df_overflow, false, f->st);
  return mv_strided(type, w, rows, cols, x, xs, n, y, ys, f->st);
}

static uint64_t df_row_bytes(const Mc5Forward *f, const GgufTensor *t)
{
  const size_t idx = (size_t)(t - f->df->model->tensors);
  if (f->df_type[idx] == t->type)
    return t->dims[1] ? t->bytes / t->dims[1] : 0;
  return q4x_kv_row_bytes((uint32_t)t->dims[0]);
}

static bool h_mat2(void *c, const GgufTensor *t0, uint32_t rows0, float *y0, uint32_t ys0, const GgufTensor *t1,
                   uint32_t rows1, float *y1, uint32_t ys1, uint32_t cols, const float *x, uint32_t xs, uint32_t n)
{
  Mc5Forward *f = ((Mc5DfCtx *)c)->f;
  const uint32_t type = h_type(c, t0);
  if (h_type(c, t1) == type && df_mm_takes(c, type, rows0, cols) && df_mm_takes(c, type, rows1, cols))
    return mm_tokens(type, ddev(f, t0), rows0, y0, ys0, ddev(f, t1), rows1, y1, ys1, cols, x, xs, n, f->x16,
                     f->df_overflow, false, f->st);
  if (h_type(c, t1) == type && ys0 >= rows0 && ys1 >= rows1 && rows0 == t0->dims[1] && cols == t0->dims[0] &&
      (const uint8_t *)ddev(f, t1) == (const uint8_t *)ddev(f, t0) + (uint64_t)rows0 * df_row_bytes(f, t0))
  {
    const MvOut out[2] = {{y0, rows0, ys0}, {y1, rows1, ys1}};
    return mv_joint(type, ddev(f, t0), cols, x, xs, n, out, 2, f->st);
  }
  return h_mat(c, t0, rows0, cols, x, xs, n, y0, ys0) && h_mat(c, t1, rows1, cols, x, xs, n, y1, ys1);
}

static bool h_embed(void *c, const int32_t *tok, uint32_t n, float *h)
{
  const Mc5Forward *f = ((Mc5DfCtx *)c)->f;
  return ops_embed(f->w->embed->type, mc5_dev(f, f->w->embed), (uint32_t)f->w->geo.n_embd, tok, n, 1, h, f->st);
}

static bool h_mat_n(void *c, const GgufTensor *const *t, const uint32_t *rows, float *const *y, const uint32_t *ys,
                    uint32_t k, uint32_t cols, const float *x, uint32_t xs, uint32_t n, bool ready)
{
  Mc5Forward *f = ((Mc5DfCtx *)c)->f;
  if (k == 1)
  {
    const uint32_t type = h_type(c, t[0]);
    if (df_mm_takes(c, type, rows[0], cols))
      return ready ? mm_tokens_x16(type, ddev(f, t[0]), rows[0], y[0], ys[0], NULL, 0, NULL, 0, cols, f->x16, n, f->st)
                   : mm_tokens(type, ddev(f, t[0]), rows[0], y[0], ys[0], NULL, 0, NULL, 0, cols, x, xs, n, f->x16,
                               f->df_overflow, false, f->st);
    return mv_strided(type, ddev(f, t[0]), rows[0], cols, x, xs, n, y[0], ys[0], f->st);
  }
  if (k == 2)
  {
    const uint32_t type = h_type(c, t[0]);
    if (h_type(c, t[1]) == type && df_mm_takes(c, type, rows[0], cols) && df_mm_takes(c, type, rows[1], cols))
      return ready ? mm_tokens_x16(type, ddev(f, t[0]), rows[0], y[0], ys[0], ddev(f, t[1]), rows[1], y[1], ys[1], cols,
                                   f->x16, n, f->st)
                   : mm_tokens(type, ddev(f, t[0]), rows[0], y[0], ys[0], ddev(f, t[1]), rows[1], y[1], ys[1], cols, x,
                               xs, n, f->x16, f->df_overflow, false, f->st);
    for (uint32_t i = 0; i < 2; i++)
    {
      const uint32_t ti = h_type(c, t[i]);
      if (ready && df_mm_takes(c, ti, rows[i], cols))
      {
        if (!mm_tokens_x16(ti, ddev(f, t[i]), rows[i], y[i], ys[i], NULL, 0, NULL, 0, cols, f->x16, n, f->st))
          return false;
      }
      else if (!h_mat(c, t[i], rows[i], cols, x, xs, n, y[i], ys[i]))
        return false;
    }
    return true;
  }
  const uint32_t type = h_type(c, t[0]);
  bool all_mm = k <= MM_BATCH_MAX && n <= MM_MAX_TOKENS && df_mm_takes(c, type, rows[0], cols);
  for (uint32_t i = 1; all_mm && i < k; i++)
    all_mm = h_type(c, t[i]) == type && df_mm_takes(c, type, rows[i], cols);
  if (all_mm)
  {
    MmPart parts[MM_BATCH_MAX];
    for (uint32_t i = 0; i < k; i++)
      parts[i] = (MmPart){ddev(f, t[i]), rows[i], f->x16, y[i], ys[i]};
    return (ready || mm_x16(x, xs, n, cols, f->x16, f->df_overflow, f->st)) &&
           mm_batch(type, cols, parts, k, n, f->st);
  }
  for (uint32_t i = 0; i < k; i++)
  {
    const uint32_t ti = h_type(c, t[i]);
    if (ready && df_mm_takes(c, ti, rows[i], cols))
    {
      if (!mm_tokens_x16(ti, ddev(f, t[i]), rows[i], y[i], ys[i], NULL, 0, NULL, 0, cols, f->x16, n, f->st))
        return false;
    }
    else if (!h_mat(c, t[i], rows[i], cols, x, xs, n, y[i], ys[i]))
      return false;
  }
  return true;
}

static bool h_head_ready(void *c, const float *x, uint32_t xs, uint32_t n, float *logits, bool ready)
{
  Mc5Forward *f = ((Mc5DfCtx *)c)->f;
  const GgufTensor *t = f->w->output;
  const uint32_t V = (uint32_t)f->w->geo.n_vocab, D = (uint32_t)f->w->geo.n_embd;
  const uint32_t v16 = V & ~15u, rem = V - v16;
  if (v16 && (!rem || !(V % 8)) && df_mm_takes(c, t->type, v16, D))
  {
    const uint8_t *w = mc5_dev(f, t);
    if (!mm_tokens(t->type, w, v16, logits, V, NULL, 0, NULL, 0, D, x, xs, n, f->x16, f->df_overflow, ready, f->st))
      return false;
    return !rem || mv_strided(t->type, w + (uint64_t)v16 * (t->bytes / V), rem, D, x, xs, n, logits + v16, V, f->st);
  }
  return mv_strided(t->type, mc5_dev(f, t), V, D, x, xs, n, logits, V, f->st);
}

static bool h_head(void *c, const float *x, uint32_t xs, uint32_t n, float *logits)
{
  return h_head_ready(c, x, xs, n, logits, false);
}

static bool h_after_sync(void *c, char *err)
{
  Mc5DfCtx *ctx = c;
  if (*ctx->f->df_pin_overflow)
  {
    ctx->ovf_hit = true;
    return false;
  }
  (void)err;
  return true;
}

static DfHost host(Mc5DfCtx *ctx)
{
  Mc5Forward *f = ctx->f;
  const Q4xDflashGeometry *g = &f->df->geo;
  const uint32_t D = (uint32_t)g->n_embd, q = (uint32_t)(g->n_heads * g->head_dim), ff = (uint32_t)g->ff;
  const uint32_t kv = (uint32_t)(g->n_kv_heads * g->head_dim);
  bool all_mm = ctx->mm && g->n_layers > 0;
  for (int l = 0; all_mm && l < g->n_layers; l++)
  {
    const Q4xDflashLayer *L = &f->df->layer[l];
    all_mm = df_mm_takes(ctx, h_type(ctx, L->q), q, D) && df_mm_takes(ctx, h_type(ctx, L->k), kv, D) &&
             df_mm_takes(ctx, h_type(ctx, L->v), kv, D) && df_mm_takes(ctx, h_type(ctx, L->out), D, q) &&
             df_mm_takes(ctx, h_type(ctx, L->gate), ff, D) && df_mm_takes(ctx, h_type(ctx, L->up), ff, D) &&
             df_mm_takes(ctx, h_type(ctx, L->down), D, ff);
  }
  return (DfHost){ctx,
                  f->st,
                  h_dev,
                  h_mat,
                  h_mat2,
                  h_embed,
                  h_head,
                  NULL,
                  NULL, /* df_overflow is coherent mapped: no D2H overflow_read needed before sync */
                  h_after_sync,
                  h_type,
                  all_mm ? f->x16 : NULL,
                  f->df_overflow, /* (always: the F16 rings' too) */
                  all_mm ? h_mat_n : NULL,
                  all_mm ? h_head_ready : NULL,
                  all_mm ? f->x16_rows : 0u,
                  0u};
}

static DfRings rings(const Mc5Forward *f, Mc5Seq *s) { return (DfRings){s->dk, s->dv, f->df_ring}; }

static void df_cleanup_err(Mc5Forward *f)
{
  const bool drained = gpu_stream_drain((void *)f->st);
  if (drained)
  {
    f->st_busy = false;
    char rerr[OSMOS_ERR] = "";
    overflow_reset(&f->df_ovf, rerr);
  }
  else
  {
    f->df_ovf.owed = true;
  }
}

bool mc5_dspark_seed(Mc5Forward *f, Mc5Seq *s, int32_t from, int32_t to, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!f || !s || s->f != f || !f->df)
    return osmos_fail(err, "no forward with a drafter, or a sequence of another forward");
  if (s->broken)
    return osmos_fail(err, "a sequence after a failed step: load it, or make another");
  if (!overflow_settle(&f->df_ovf, err))
    return false;
  if (!df_seed_bounds_ok(s->step_id, f->steps, s->step_n, s->step_pos0, s->pos, from, to, err))
    return false;
  const uint32_t T = (uint32_t)f->df->geo.n_taps * (uint32_t)f->df->geo.n_embd, n = (uint32_t)(to - from);
  const float *taps = f->taps + (uint64_t)(s->step_t0 + (uint32_t)(from - s->step_pos0)) * T;
  const double t0 = f->pf.on > 0 ? mc5_now() : 0.0;
  /* a prompt's rows (past MV_MAX_TOKENS) on the matrix cores, their f16 checked here (past its range: the rows again on
     the matvec, F32, re-checked for F16 ring overflow); a round's few async on the matvec (any F16 ring overflow caught
     by h_after_sync on the next draft) */
  Mc5DfCtx ctx = {f, n > MV_MAX_TOKENS, false};
  DfHost h = host(&ctx);
  const DfRings r = rings(f, s);
  if (!df_seed(&h, f->df, &f->d, &r, taps, from, n))
    return s->df_lo = s->df_pos = 0, df_cleanup_err(f), osmos_fail(err, "a GPU call failed (the drafter's context)");
  f->st_busy = true;
  if (ctx.mm)
  {
    if (!gpu_stream_wait(f->d.wait_ev, f->st, false))
      return s->df_lo = s->df_pos = 0, df_cleanup_err(f), osmos_fail(err, "a GPU call failed (the drafter's context)");
    f->st_busy = false;
    if (*f->df_pin_overflow)
    {
      ctx.mm = false;
      h = host(&ctx); /* no x16 side: the rows again on F32 matvec (F16 ring overflow still sets df_overflow) */
      if (!overflow_reset(&f->df_ovf, err))
        return s->df_lo = s->df_pos = 0, false;
      if (!df_seed(&h, f->df, &f->d, &r, taps, from, n) || !gpu_stream_wait(f->d.wait_ev, f->st, false))
        return s->df_lo = s->df_pos = 0, df_cleanup_err(f), osmos_fail(err, "a GPU call failed (the drafter's context)");
      if (*f->df_pin_overflow)
      {
        char rerr[OSMOS_ERR] = "";
        overflow_reset(&f->df_ovf, rerr);
        s->df_lo = s->df_pos = 0;
        return osmos_fail(err, "the drafter's context past f16's range");
      }
    }
  }
  if (f->pf.on > 0)
  {
    if (f->pf.on > 1 && f->st_busy && gpu_stream_drain((void *)f->st))
      f->st_busy = false;
    f->pf.seed_calls++, f->pf.seed_wall_s += mc5_now() - t0;
  }
  df_cursor_advance(&s->df_lo, &s->df_pos, from, to);
  return true;
}

bool mc5_dspark_seed_all(Mc5Forward *f, Mc5Seq *const *s, const int32_t *from, const int32_t *to, uint32_t lanes,
                         char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!f || !f->df || !s || !from || !to || !lanes || lanes > MC5_MAX_RUNS)
    return osmos_fail(err, "no forward with a drafter, no sequences or bounds, or past MC5_MAX_RUNS");
  uint64_t total = 0;
  bool any_large = false;
  for (uint32_t i = 0; i < lanes; i++)
  {
    if (!s[i] || s[i]->f != f)
      return osmos_fail(err, "no sequence, or a sequence of another forward");
    if (s[i]->broken)
      return osmos_fail(err, "a sequence after a failed step: load it, or make another");
    for (uint32_t j = 0; j < i; j++)
      if (s[j] == s[i])
        return osmos_fail(err, "a sequence twice");
    if (!df_seed_bounds_ok(s[i]->step_id, f->steps, s[i]->step_n, s[i]->step_pos0, s[i]->pos, from[i], to[i], err))
      return false;
    const uint32_t ni = (uint32_t)(to[i] - from[i]);
    if (ni > MV_MAX_TOKENS)
      any_large = true;
    total += ni;
  }
  const uint32_t T = (uint32_t)f->df->geo.n_taps * (uint32_t)f->df->geo.n_embd;
  if (lanes == 1 || any_large || total > f->d.seed_cap || total * (uint64_t)T > f->d.mlog_floats)
  {
    for (uint32_t i = 0; i < lanes; i++)
      if (!mc5_dspark_seed(f, s[i], from[i], to[i], err))
        return false;
    return true;
  }
  if (!overflow_settle(&f->df_ovf, err))
    return false;
  const double t0 = f->pf.on > 0 ? mc5_now() : 0.0;
  DfRings r[MC5_MAX_RUNS];
  uint32_t ns[MC5_MAX_RUNS];
  const float *src0 = f->taps + (uint64_t)(s[0]->step_t0 + (uint32_t)(from[0] - s[0]->step_pos0)) * T;
  bool contig = true;
  for (uint32_t i = 0, off = 0; i < lanes; i++)
  {
    r[i] = rings(f, s[i]);
    ns[i] = (uint32_t)(to[i] - from[i]);
    const float *srci = f->taps + (uint64_t)(s[i]->step_t0 + (uint32_t)(from[i] - s[i]->step_pos0)) * T;
    if (srci != src0 + (uint64_t)off * T)
      contig = false;
    off += ns[i];
  }
  const float *taps = src0;
  if (!contig)
  {
    for (uint32_t i = 0, off = 0; i < lanes; off += ns[i], i++)
    {
      const float *srci = f->taps + (uint64_t)(s[i]->step_t0 + (uint32_t)(from[i] - s[i]->step_pos0)) * T;
      if (hipMemcpyAsync(f->d.mlog + (uint64_t)off * T, srci, (uint64_t)ns[i] * T * F, hipMemcpyDeviceToDevice,
                         (hipStream_t)f->st) != hipSuccess)
        return df_cleanup_err(f), osmos_fail(err, "a GPU call failed (the drafter's taps)");
    }
    taps = f->d.mlog;
  }
  /* every lane has <= MV_MAX_TOKENS rows: keep matvec math (ctx.mm = false) so rings are 0-ULP identical to
     mc5_dspark_seed per lane, reading fc and layer k/v weights once across all lanes */
  Mc5DfCtx ctx = {f, false, false};
  const DfHost h = host(&ctx);
  if (!df_seed_lanes(&h, f->df, &f->d, r, lanes, taps, from, ns))
  {
    for (uint32_t i = 0; i < lanes; i++)
      s[i]->df_lo = s[i]->df_pos = 0;
    return df_cleanup_err(f), osmos_fail(err, "a GPU call failed (the drafter's context)");
  }
  f->st_busy = true;
  if (f->pf.on > 0)
  {
    if (f->pf.on > 1 && gpu_stream_drain((void *)f->st))
      f->st_busy = false;
    f->pf.seed_calls++, f->pf.seed_wall_s += mc5_now() - t0;
  }
  for (uint32_t i = 0; i < lanes; i++)
    df_cursor_advance(&s[i]->df_lo, &s[i]->df_pos, from[i], to[i]);
  return true;
}

/* a sequence's draft checked: its drafts' count (0: none to make) and its context's start, or -1 with why */
static int draft_plan(Mc5Forward *f, Mc5Seq *s, int32_t y, uint32_t max, int32_t *ctx_from, char err[OSMOS_ERR])
{
  if (!f || !s || s->f != f || !f->df)
    return osmos_fail(err, "no forward with a drafter, or a sequence of another forward"), -1;
  if (s->broken)
    return osmos_fail(err, "a sequence after a failed step: load it, or make another"), -1;
  const Q4xDflashGeometry *g = &f->df->geo;
  if (y < 0 || y >= g->n_vocab)
    return osmos_fail(err, "a token not of the vocabulary"), -1;
  if (s->df_pos != s->pos)
    return osmos_fail(err, "the drafter's context not seeded to the sequence's position"), -1;
  /* the block's every place a draft (from the anchor's): block of them, each a verify's row past y - its tokens
     within the sequence's reach */
  const uint32_t most = (uint32_t)g->block < MC5_MAX_BACK ? (uint32_t)g->block : MC5_MAX_BACK - 1;
  *ctx_from = df_ctx_from(s->pos, f->df_window, s->df_lo);
  return (int)df_draft_count(most + 1, f->max_ctx, s->pos, max, UINT32_MAX);
}

int mc5_dspark_draft(Mc5Forward *f, Mc5Seq *s, int32_t y, uint32_t max, float conf_min, float cum_min,
                     int32_t *drafts, float *conf, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (f)
    f->kv_full = false;
  if (max && (!drafts || !conf))
    return osmos_fail(err, "no room for the drafts"), -1;
  int32_t ctx_from;
  const int n = draft_plan(f, s, y, max, &ctx_from, err);
  if (n <= 0)
    return n;
  if (!overflow_settle(&f->df_ovf, err))
    return -1;
  const double t0 = f->pf.on > 0 ? mc5_now() : 0.0;
  Mc5DfCtx ctx = {f, true, false};
  const DfHost h = host(&ctx);
  const DfRings r = rings(f, s);
  const int k = df_draft(&h, f->df, &f->d, &r, y, s->pos, ctx_from, (uint32_t)n, conf_min, cum_min, drafts, conf, err);
  if (ctx.ovf_hit)
    return overflow_reset(&f->df_ovf, err) ? 0 : -1;
  if (k < 0)
    return df_cleanup_err(f), -1;
  f->st_busy = false;
  if (f->pf.on > 0)
    f->pf.draft_calls++, f->pf.draft_wall_s += mc5_now() - t0;
  return k;
}

bool mc5_dspark_draft_all(Mc5Forward *f, Mc5Seq *const *s, const int32_t *y, uint32_t lanes, uint32_t max,
                          float conf_min, float cum_min, int32_t *drafts, float *conf, uint32_t stride, int *counts,
                          char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (f)
    f->kv_full = false;
  if (!f || !f->df || !s || !y || !counts || !lanes || lanes > MC5_DRAFT_LANES ||
      (max && (!drafts || !conf || stride < max)))
    return osmos_fail(err, "no forward with a drafter, sequences, tokens or counts, or past MC5_DRAFT_LANES lanes");
  /* each lane checked as alone (and no duplicate sequence); a refusal before any work drafts none */
  DfRings r[MC5_DRAFT_LANES];
  int32_t ly[MC5_DRAFT_LANES], pos0[MC5_DRAFT_LANES], from[MC5_DRAFT_LANES];
  uint32_t ln[MC5_DRAFT_LANES], at[MC5_DRAFT_LANES], k = 0;
  for (uint32_t i = 0; i < lanes; i++)
  {
    for (uint32_t j = 0; j < i; j++)
      if (s[j] == s[i])
        return osmos_fail(err, "a sequence twice in draft_all");
    int32_t ctx_from;
    const int n = draft_plan(f, s[i], y[i], max, &ctx_from, err);
    if (n < 0)
      return false;
    counts[i] = 0;
    if (n)
      r[k] = rings(f, s[i]), ly[k] = y[i], pos0[k] = s[i]->pos, from[k] = ctx_from, ln[k] = (uint32_t)n, at[k++] = i;
  }
  if (!k)
    return true;
  if (!overflow_settle(&f->df_ovf, err))
    return false;
  const double t0 = f->pf.on > 0 ? mc5_now() : 0.0;
  int32_t dr[MC5_DRAFT_LANES][Q4X_DFLASH_BLOCK_MAX];
  float cf[MC5_DRAFT_LANES][Q4X_DFLASH_BLOCK_MAX];
  int cn[MC5_DRAFT_LANES];
  Mc5DfCtx ctx = {f, true, false};
  const DfHost h = host(&ctx);
  if (!df_draft_lanes(&h, f->df, &f->d, r, k, ly, pos0, from, ln, conf_min, cum_min, &dr[0][0], &cf[0][0],
                      Q4X_DFLASH_BLOCK_MAX, cn, err))
  {
    if (ctx.ovf_hit)
      return overflow_reset(&f->df_ovf, err);
    return df_cleanup_err(f), false;
  }
  f->st_busy = false;
  if (f->pf.on > 0)
    f->pf.draft_calls++, f->pf.draft_wall_s += mc5_now() - t0;
  for (uint32_t j = 0; j < k; j++)
  {
    counts[at[j]] = cn[j];
    memcpy(drafts + (uint64_t)at[j] * stride, dr[j], (size_t)cn[j] * sizeof *drafts);
    memcpy(conf + (uint64_t)at[j] * stride, cf[j], (size_t)cn[j] * sizeof *conf);
  }
  return true;
}
