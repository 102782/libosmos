/* DFlash2 on LFM3 (osmos/lfm3/forward.h: lfm3_dflash_seed, lfm3_dflash_seed_all, lfm3_dflash_draft,
   lfm3_dflash_draft_all, lfm3_dflash_ready): full DfHost with shared x16, coherent mapped overflow, mm_batch/mm_tokens
   & batched multi-lane seed/draft (up to LFM3_DRAFT_LANES concurrent sequences per pass, bit-exact with 1 lane) */
#include <limits.h>
#include <string.h>

#include <hip/hip_runtime_api.h>

#include "lfm3_impl.h"
#include "osmos/dflash/dflash_core.h"
#include "osmos/err.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/model/qtype.h"
#include "osmos/run/gpu.h"

typedef struct Lfm3DfCtx
{
  Lfm3Forward *f;
  bool mm;      /* matrices on matrix cores (f16 activations, f->df_overflow) where mm takes them, else matvec */
  bool ovf_hit; /* a draft's f16 past its range (its drafts none) */
} Lfm3DfCtx;

static const void *ddev(const Lfm3Forward *f, const GgufTensor *t) { return f->df_dev[t - f->df->model->tensors]; }
static const void *h_dev(void *c, const GgufTensor *t) { return ddev(((Lfm3DfCtx *)c)->f, t); }

static bool df_mm_takes(const void *c, uint32_t type, uint32_t rows, uint32_t cols)
{
  return ((const Lfm3DfCtx *)c)->mm && (mm_known(type) || type == QTYPE_BF16) && mm_fits(type, rows, cols);
}

static bool h_mat(void *c, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t xs, uint32_t n,
                  float *y, uint32_t ys)
{
  Lfm3Forward *f = ((Lfm3DfCtx *)c)->f;
  const void *w = ddev(f, t);
  if (df_mm_takes(c, t->type, rows, cols))
    return mm_tokens(t->type, w, rows, y, ys, NULL, 0, NULL, 0, cols, x, xs, n, f->x16, f->df_overflow, false, f->st);
  return mv_strided(t->type, w, rows, cols, x, xs, n, y, ys, f->st);
}

static bool h_mat2(void *c, const GgufTensor *t0, uint32_t rows0, float *y0, uint32_t ys0, const GgufTensor *t1,
                   uint32_t rows1, float *y1, uint32_t ys1, uint32_t cols, const float *x, uint32_t xs, uint32_t n)
{
  Lfm3Forward *f = ((Lfm3DfCtx *)c)->f;
  const uint32_t type = t0->type;
  if (t1->type == type && df_mm_takes(c, type, rows0, cols) && df_mm_takes(c, type, rows1, cols))
    return mm_tokens(type, ddev(f, t0), rows0, y0, ys0, ddev(f, t1), rows1, y1, ys1, cols, x, xs, n, f->x16,
                     f->df_overflow, false, f->st);
  if (t1->type == type && ys0 >= rows0 && ys1 >= rows1 && rows0 == t0->dims[1] && cols == t0->dims[0] &&
      (const uint8_t *)ddev(f, t1) == (const uint8_t *)ddev(f, t0) + t0->bytes)
  {
    const MvOut out[2] = {{y0, rows0, ys0}, {y1, rows1, ys1}};
    return mv_joint(type, ddev(f, t0), cols, x, xs, n, out, 2, f->st);
  }
  return h_mat(c, t0, rows0, cols, x, xs, n, y0, ys0) && h_mat(c, t1, rows1, cols, x, xs, n, y1, ys1);
}

static bool h_mat_n(void *c, const GgufTensor *const *t, const uint32_t *rows, float *const *y, const uint32_t *ys,
                    uint32_t k, uint32_t cols, const float *x, uint32_t xs, uint32_t n, bool ready)
{
  Lfm3Forward *f = ((Lfm3DfCtx *)c)->f;
  if (k == 1)
  {
    const uint32_t type = t[0]->type;
    if (df_mm_takes(c, type, rows[0], cols))
      return ready && n <= f->x16_rows
                 ? mm_tokens_x16(type, ddev(f, t[0]), rows[0], y[0], ys[0], NULL, 0, NULL, 0, cols, f->x16, n, f->st)
                 : mm_tokens(type, ddev(f, t[0]), rows[0], y[0], ys[0], NULL, 0, NULL, 0, cols, x, xs, n, f->x16,
                             f->df_overflow, false, f->st);
    return mv_strided(type, ddev(f, t[0]), rows[0], cols, x, xs, n, y[0], ys[0], f->st);
  }
  if (k == 2)
  {
    const uint32_t type = t[0]->type;
    if (t[1]->type == type && df_mm_takes(c, type, rows[0], cols) && df_mm_takes(c, type, rows[1], cols))
      return ready && n <= f->x16_rows
                 ? mm_tokens_x16(type, ddev(f, t[0]), rows[0], y[0], ys[0], ddev(f, t[1]), rows[1], y[1], ys[1], cols,
                                 f->x16, n, f->st)
                 : mm_tokens(type, ddev(f, t[0]), rows[0], y[0], ys[0], ddev(f, t[1]), rows[1], y[1], ys[1], cols, x,
                             xs, n, f->x16, f->df_overflow, false, f->st);
    for (uint32_t i = 0; i < 2; i++)
    {
      if (ready && n <= f->x16_rows && df_mm_takes(c, t[i]->type, rows[i], cols))
      {
        if (!mm_tokens_x16(t[i]->type, ddev(f, t[i]), rows[i], y[i], ys[i], NULL, 0, NULL, 0, cols, f->x16, n, f->st))
          return false;
      }
      else if (!h_mat(c, t[i], rows[i], cols, x, xs, n, y[i], ys[i]))
        return false;
    }
    return true;
  }
  const uint32_t type = t[0]->type;
  bool all_mm = k <= MM_BATCH_MAX && n <= MM_BATCH_TOKENS && n <= f->x16_rows && df_mm_takes(c, type, rows[0], cols);
  for (uint32_t i = 1; all_mm && i < k; i++)
    all_mm = t[i]->type == type && df_mm_takes(c, type, rows[i], cols);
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
    if (ready && n <= f->x16_rows && df_mm_takes(c, t[i]->type, rows[i], cols))
    {
      if (!mm_tokens_x16(t[i]->type, ddev(f, t[i]), rows[i], y[i], ys[i], NULL, 0, NULL, 0, cols, f->x16, n, f->st))
        return false;
    }
    else if (!h_mat(c, t[i], rows[i], cols, x, xs, n, y[i], ys[i]))
      return false;
  }
  return true;
}

static bool h_embed(void *c, const int32_t *tok, uint32_t n, float *h)
{
  const Lfm3Forward *f = ((Lfm3DfCtx *)c)->f;
  return ops_embed(f->w->embd->type, lfm3_dev(f, f->w->embd), (uint32_t)f->w->geo.n_embd, tok, n, 1, h, f->st);
}

static bool h_head_ready(void *c, const float *x, uint32_t xs, uint32_t n, float *logits, bool ready)
{
  Lfm3Forward *f = ((Lfm3DfCtx *)c)->f;
  const uint32_t V = (uint32_t)f->w->geo.n_vocab, D = (uint32_t)f->w->geo.n_embd;
  const uint32_t v16 = V & ~15u, rem = V - v16;
  const uint32_t htype = f->df_head ? QTYPE_Q4_0 : f->head_type;
  const uint8_t *w = f->df_head ? (const uint8_t *)f->df_head : (const uint8_t *)f->head;
  if (v16 && (!rem || !(V % 8)) && df_mm_takes(c, htype, v16, D))
  {
    const bool ok = ready && n <= f->x16_rows
                        ? mm_tokens_x16(htype, w, v16, logits, V, NULL, 0, NULL, 0, D, f->x16, n, f->st)
                        : mm_tokens(htype, w, v16, logits, V, NULL, 0, NULL, 0, D, x, xs, n, f->x16,
                                    f->df_overflow, false, f->st);
    if (!ok)
      return false;
    if (!rem)
      return true;
    const uint64_t row_b = htype == QTYPE_Q4_0 ? (uint64_t)(D / 32u) * 18u
                           : htype == QTYPE_Q8_0 ? q4x_kv_row_bytes(D)
                                                 : (uint64_t)f->w->embd->bytes / V;
    return mv_strided(htype, w + (uint64_t)v16 * row_b, rem, D, x, xs, n, logits + v16, V, f->st);
  }
  return mv_strided(htype, w, V, D, x, xs, n, logits, V, f->st);
}

static bool h_head(void *c, const float *x, uint32_t xs, uint32_t n, float *logits)
{
  return h_head_ready(c, x, xs, n, logits, false);
}

static bool h_after_sync(void *c, char *err)
{
  Lfm3DfCtx *ctx = c;
  if (*ctx->f->df_pin_overflow)
  {
    ctx->ovf_hit = true;
    return false;
  }
  (void)err;
  return true;
}

static DfHost host(Lfm3DfCtx *ctx)
{
  Lfm3Forward *f = ctx->f;
  const bool use_mm = ctx->mm && f->df_all_mm;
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
                  NULL,
                  use_mm ? f->x16 : NULL,
                  f->df_overflow, /* (always: the F16 rings' too) */
                  use_mm ? h_mat_n : NULL,
                  use_mm ? h_head_ready : NULL,
                  use_mm ? f->x16_rows : 0u,
                  0u};
}

static DfRings rings(const Lfm3Forward *f, Lfm3Seq *s) { return (DfRings){s->dk, s->dv, f->df_ring}; }

static void df_cleanup_err(Lfm3Forward *f)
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

bool lfm3_dflash_ready(const Lfm3Seq *s)
{
  return s && !s->broken && s->f && s->f->df && s->df_pos == s->pos && s->pos < (int32_t)s->f->max_ctx;
}

static bool seed_exec(Lfm3Forward *f, const DfRings *r, uint32_t lanes, const float *taps, const int32_t *from,
                      const uint32_t *ns, uint32_t total, char err[OSMOS_ERR])
{
  /* Prompt / wide batches (> MV_MAX_TOKENS) use matrix cores with overflow check + F32 retry (re-checked for F16 ring
     overflow); small decode/verify batches (<= MV_MAX_TOKENS) run async on F32 matvec (any F16 ring overflow caught by
     h_after_sync on the next draft) */
  Lfm3DfCtx ctx = {f, f->df_all_mm && total > MV_MAX_TOKENS, false};
  DfHost h = host(&ctx);
  if (!df_seed_lanes(&h, f->df, &f->d, r, lanes, taps, from, ns))
    return df_cleanup_err(f), osmos_fail(err, "a GPU call failed (the drafter's context)");
  f->st_busy = true;
  if (ctx.mm)
  {
    if (!gpu_stream_wait(f->d.wait_ev, f->st, false))
      return df_cleanup_err(f), osmos_fail(err, "a GPU call failed (the drafter's context)");
    f->st_busy = false;
    if (*f->df_pin_overflow)
    {
      if (!overflow_reset(&f->df_ovf, err))
        return false;
      ctx.mm = false;
      h = host(&ctx);
      if (!df_seed_lanes(&h, f->df, &f->d, r, lanes, taps, from, ns) ||
          !gpu_stream_wait(f->d.wait_ev, f->st, false))
        return df_cleanup_err(f), osmos_fail(err, "a GPU call failed (the drafter's context)");
      if (*f->df_pin_overflow)
      {
        char rerr[OSMOS_ERR] = "";
        overflow_reset(&f->df_ovf, rerr);
        return osmos_fail(err, "the drafter's context past f16's range");
      }
    }
  }
  return true;
}

bool lfm3_dflash_seed(Lfm3Forward *f, Lfm3Seq *s, int32_t from, int32_t to, char err[OSMOS_ERR])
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
  const DfRings r = rings(f, s);
  if (!seed_exec(f, &r, 1, taps, &from, &n, n, err))
    return s->df_lo = s->df_pos = 0, false;
  df_cursor_advance(&s->df_lo, &s->df_pos, from, to);
  return true;
}

bool lfm3_dflash_seed_all(Lfm3Forward *f, Lfm3Seq *const *s, const int32_t *from, const int32_t *to, uint32_t lanes,
                          char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!f || !f->df || !s || !from || !to || !lanes || lanes > LFM3_MAX_RUNS)
    return osmos_fail(err, "no forward with a drafter, no sequences or bounds, or past LFM3_MAX_RUNS");
  uint64_t total = 0;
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
    total += (uint32_t)(to[i] - from[i]);
  }
  const uint32_t D = (uint32_t)f->df->geo.n_embd, T = (uint32_t)f->df->geo.n_taps * D;
  const uint64_t h_floats = (uint64_t)f->max_tokens * D;
  if (lanes == 1 || total > f->d.seed_cap)
  {
    for (uint32_t i = 0; i < lanes; i++)
      if (!lfm3_dflash_seed(f, s[i], from[i], to[i], err))
        return false;
    return true;
  }
  DfRings r[LFM3_MAX_RUNS];
  uint32_t ns[LFM3_MAX_RUNS];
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
  if (!contig && total * (uint64_t)T > h_floats)
  {
    for (uint32_t i = 0; i < lanes; i++)
      if (!lfm3_dflash_seed(f, s[i], from[i], to[i], err))
        return false;
    return true;
  }
  if (!overflow_settle(&f->df_ovf, err))
    return false;
  const float *taps = src0;
  if (!contig)
  {
    /* Gather non-contiguous taps into persistent f->h (disjoint from f->scratch / f->d, f->taps, f->x16, f->logits) */
    for (uint32_t i = 0, off = 0; i < lanes; off += ns[i], i++)
    {
      const float *srci = f->taps + (uint64_t)(s[i]->step_t0 + (uint32_t)(from[i] - s[i]->step_pos0)) * T;
      if (hipMemcpyAsync(f->h + (uint64_t)off * T, srci, (uint64_t)ns[i] * T * F, hipMemcpyDeviceToDevice,
                         (hipStream_t)f->st) != hipSuccess)
        return df_cleanup_err(f), osmos_fail(err, "a GPU call failed (the drafter's taps)");
    }
    taps = f->h;
  }
  if (!seed_exec(f, r, lanes, taps, from, ns, (uint32_t)total, err))
  {
    for (uint32_t i = 0; i < lanes; i++)
      s[i]->df_lo = s[i]->df_pos = 0;
    return false;
  }
  for (uint32_t i = 0; i < lanes; i++)
    df_cursor_advance(&s[i]->df_lo, &s[i]->df_pos, from[i], to[i]);
  return true;
}

/* a round's drafts at most: verify (y + drafts) must stay within max_tokens, never close an LSA block, and never cross
   a YaRN stage (rollbacks reach neither) */
static uint32_t round_room(const Lfm3Forward *f, const Lfm3Seq *s)
{
  int64_t room = f->max_tokens > 1 ? (int64_t)f->max_tokens - 1 : 0;
  if (f->lsa)
  {
    const int64_t end = ((int64_t)s->pos / LSA_WINDOW + 1) * LSA_WINDOW;
    const int64_t r = end - s->pos - 2;
    room = r < room ? r : room;
  }
  if (!f->yarn_static_ctx && s->stage + 1 < f->stages)
  {
    const int64_t r = (int64_t)f->stage[s->stage + 1].from - s->pos - 1;
    room = r < room ? r : room;
  }
  return room > 0 ? (uint32_t)room : 0;
}

static int draft_plan(Lfm3Forward *f, Lfm3Seq *s, int32_t y, uint32_t max, int32_t *ctx_from, char err[OSMOS_ERR])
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
  *ctx_from = df_ctx_from(s->pos, (uint32_t)g->window, s->df_lo);
  return (int)df_draft_count((uint32_t)g->block, f->max_ctx, s->pos, max, round_room(f, s));
}

bool lfm3_dflash_draft_all(Lfm3Forward *f, Lfm3Seq *const *s, const int32_t *y, uint32_t lanes, uint32_t max,
                           float conf_min, float cum_min, int32_t *drafts, float *conf, uint32_t stride, int *counts,
                           char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (f)
    f->kv_full = false;
  if (!f || !f->df || !s || !y || !counts || lanes > LFM3_DRAFT_LANES || (max && (!drafts || !conf || stride < max)))
    return osmos_fail(err, "no forward with a drafter, no sequences/tokens/counts, past LFM3_DRAFT_LANES, or no room");
  DfRings r[LFM3_DRAFT_LANES];
  int32_t ly[LFM3_DRAFT_LANES], pos0[LFM3_DRAFT_LANES], from[LFM3_DRAFT_LANES];
  uint32_t ln[LFM3_DRAFT_LANES], at[LFM3_DRAFT_LANES], k = 0;
  for (uint32_t i = 0; i < lanes; i++)
  {
    for (uint32_t j = 0; j < i; j++)
      if (s[j] == s[i])
        return osmos_fail(err, "a sequence twice");
    int32_t ctx_from = 0;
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
  int32_t dr[LFM3_DRAFT_LANES][Q4X_DFLASH_BLOCK_MAX];
  float cf[LFM3_DRAFT_LANES][Q4X_DFLASH_BLOCK_MAX];
  int cn[LFM3_DRAFT_LANES];
  /* Consistent mm math across 1..LFM3_DRAFT_LANES so multi-lane drafts are bit-for-bit identical to single-lane */
  Lfm3DfCtx ctx = {f, f->df_all_mm, false};
  const DfHost h = host(&ctx);
  const bool ok = df_draft_lanes(&h, f->df, &f->d, r, k, ly, pos0, from, ln, conf_min, cum_min, &dr[0][0], &cf[0][0],
                                 Q4X_DFLASH_BLOCK_MAX, cn, err);
  if (!ok)
  {
    if (ctx.ovf_hit)
    {
      f->st_busy = false;
      return overflow_reset(&f->df_ovf, err);
    }
    df_cleanup_err(f);
    return false;
  }
  f->st_busy = false;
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

int lfm3_dflash_draft(Lfm3Forward *f, Lfm3Seq *s, int32_t y, uint32_t max, float conf_min, float cum_min,
                      int32_t *drafts, float *conf, char err[OSMOS_ERR])
{
  int got = 0;
  return lfm3_dflash_draft_all(f, &s, &y, 1, max, conf_min, cum_min, drafts, conf, max, &got, err) ? got : -1;
}
