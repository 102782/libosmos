#include <string.h>

#include "osmos/dflash/dflash_core.h"
#include "osmos/gpu/mm.h"
#include "q4x_impl.h"
#include "osmos/err.h"

/* DFlash2's drafter on Qwen (osmos/q4x/forward.h, q4x_dflash_seed[_all] / q4x_dflash_draft[_all]): the core's math
   (dflash_core.h) through Qwen's calls - its matrices' path (q4x_mat, q4x_mat2, mm_batch), its embedding's rows, its
   output head, its probe and its f16 overflow check, the default stream */

typedef struct Q4xDfCtx
{
  Q4xForward *f;
  bool ovf_hit;
} Q4xDfCtx;

static const void *h_dev(void *c, const GgufTensor *t) { return q4x_dev(((Q4xDfCtx *)c)->f, t); }

static bool h_mat(void *c, const GgufTensor *t, uint32_t rows, uint32_t cols, const float *x, uint32_t xs, uint32_t n,
                  float *y, uint32_t ys)
{
  return q4x_mat(((Q4xDfCtx *)c)->f, t, rows, cols, x, xs, n, y, ys, false);
}

static bool h_mat2(void *c, const GgufTensor *t0, uint32_t rows0, float *y0, uint32_t ys0, const GgufTensor *t1,
                   uint32_t rows1, float *y1, uint32_t ys1, uint32_t cols, const float *x, uint32_t xs, uint32_t n)
{
  return q4x_mat2(((Q4xDfCtx *)c)->f, t0, rows0, y0, ys0, t1, rows1, y1, ys1, cols, x, xs, n, false);
}

static bool h_embed(void *c, const int32_t *tok, uint32_t n, float *h)
{
  return q4x_embed_rows(((Q4xDfCtx *)c)->f, tok, n, h);
}

static bool h_mat_n(void *c, const GgufTensor *const *t, const uint32_t *rows, float *const *y, const uint32_t *ys,
                    uint32_t k, uint32_t cols, const float *x, uint32_t xs, uint32_t n, bool ready)
{
  Q4xForward *f = ((Q4xDfCtx *)c)->f;
  if (k == 1)
    return q4x_mat(f, t[0], rows[0], cols, x, xs, n, y[0], ys[0], ready);
  if (k == 2)
    return q4x_mat2(f, t[0], rows[0], y[0], ys[0], t[1], rows[1], y[1], ys[1], cols, x, xs, n, ready);
  const uint32_t type = q4x_type(f, t[0]);
  bool all_mm = k <= MM_BATCH_MAX && n <= MM_MAX_TOKENS && q4x_mm_takes(f, t[0], rows[0], cols, xs, ys[0]);
  for (uint32_t i = 1; all_mm && i < k; i++)
    all_mm = q4x_type(f, t[i]) == type && q4x_mm_takes(f, t[i], rows[i], cols, xs, ys[i]);
  if (all_mm)
  {
    MmPart parts[MM_BATCH_MAX];
    for (uint32_t i = 0; i < k; i++)
      parts[i] = (MmPart){q4x_dev(f, t[i]), rows[i], f->b.x16, y[i], ys[i]};
    return (ready || mm_x16(x, xs, n, cols, f->b.x16, f->b.overflow, f->st)) &&
           mm_batch(type, cols, parts, k, n, f->st);
  }
  for (uint32_t i = 0; i < k; i++)
    if (!q4x_mat(f, t[i], rows[i], cols, x, xs, n, y[i], ys[i], ready && i == 0))
      return false;
  return true;
}

static bool h_head_ready(void *c, const float *x, uint32_t xs, uint32_t n, float *logits, bool ready)
{
  Q4xForward *f = ((Q4xDfCtx *)c)->f;
  const uint32_t V = f->df_vocab;
  return q4x_mat(f, f->w->output, V, (uint32_t)f->df->geo.n_embd, x, xs, n, logits, V, ready);
}

static bool h_head(void *c, const float *x, uint32_t xs, uint32_t n, float *logits)
{
  return h_head_ready(c, x, xs, n, logits, false);
}

static void h_seen(void *c, const float *hn, uint64_t n) { q4x_seen(((Q4xDfCtx *)c)->f, "df_out", -1, (float *)hn, n); }
static bool h_after(void *c, char *err)
{
  Q4xDfCtx *ctx = c;
  if (*ctx->f->df_pin_overflow)
  {
    ctx->ovf_hit = true;
    return false;
  }
  (void)err;
  return true;
}

static DfHost host(Q4xDfCtx *ctx)
{
  Q4xForward *f = ctx->f;
  const Q4xDflashGeometry *g = &f->df->geo;
  const uint32_t D = (uint32_t)g->n_embd, q = (uint32_t)(g->n_heads * g->head_dim), ff = (uint32_t)g->ff;
  const uint32_t kv = (uint32_t)(g->n_kv_heads * g->head_dim);
  bool all_mm = g->n_layers > 0;
  for (int l = 0; all_mm && l < g->n_layers; l++)
  {
    const Q4xDflashLayer *L = &f->df->layer[l];
    all_mm = q4x_mm_takes(f, L->q, q, D, D, q) && q4x_mm_takes(f, L->k, kv, D, D, kv) &&
             q4x_mm_takes(f, L->v, kv, D, D, kv) && q4x_mm_takes(f, L->out, D, q, q, D) &&
             q4x_mm_takes(f, L->gate, ff, D, D, ff) && q4x_mm_takes(f, L->up, ff, D, D, ff) &&
             q4x_mm_takes(f, L->down, D, ff, ff, D);
  }
  return (DfHost){ctx,
                  NULL,
                  h_dev,
                  h_mat,
                  h_mat2,
                  h_embed,
                  h_head,
                  f->probe ? h_seen : NULL,
                  NULL,
                  h_after,
                  NULL,
                  all_mm ? f->b.x16 : NULL,
                  all_mm ? f->df_overflow : NULL,
                  all_mm ? h_mat_n : NULL,
                  all_mm ? h_head_ready : NULL,
                  0u,
                  f->df_vocab};
}

static DfRings rings(const Q4xForward *f, Q4xSeq *s) { return (DfRings){s->dk, s->dv, f->df_ring}; }

bool q4x_dflash_seed(Q4xForward *f, Q4xSeq *s, int32_t from, int32_t to, char err[OSMOS_ERR])
{
  if (!f || !s || s->f != f || !f->df)
    return osmos_fail(err, "no forward with a drafter, or a sequence of another forward");
  if (s->broken)
    return osmos_fail(err, "a sequence after a failed step (its states part written): load it, or make another");
  if (!overflow_settle(&f->df_ovf, err))
    return false;
  if (!df_seed_bounds_ok(s->step_id, f->steps, s->step_n, s->step_pos0, s->pos, from, to, err))
    return false;
  /* clamp ranges wider than the KV ring: positions older than to - df_ring would wrap and be overwritten immediately */
  const int32_t seed_from = (int64_t)to - (int64_t)from > (int64_t)f->df_ring ? to - (int32_t)f->df_ring : from;
  const uint32_t T = (uint32_t)f->df->geo.n_taps * (uint32_t)f->df->geo.n_embd;
  const float *taps = f->b.taps + (uint64_t)(s->step_t0 + (uint32_t)(seed_from - s->step_pos0)) * T;
  Q4xDfCtx ctx = {f, false};
  const DfHost h = host(&ctx);
  const DfRings r = rings(f, s);
  int32_t *const saved_ovf = f->b.overflow;
  f->b.overflow = f->df_overflow;
  const bool ok = df_seed(&h, f->df, &f->d, &r, taps, seed_from, (uint32_t)(to - seed_from));
  f->b.overflow = saved_ovf;
  if (!ok)
  {
    (void)q4x_drain_streams(f);
    char rerr[OSMOS_ERR] = "";
    overflow_reset(&f->df_ovf, rerr);
    return osmos_fail(err, "a GPU call failed (the drafter's context)");
  }
  df_cursor_seed(&s->df, f->df_ring, seed_from, to);
  return true;
}

bool q4x_dflash_seed_all(Q4xForward *f, Q4xSeq *const *s, const int32_t *from, const int32_t *to, uint32_t lanes,
                         char err[OSMOS_ERR])
{
  if (!f || !f->df || !s || !from || !to || !lanes || lanes > Q4X_MAX_RUNS)
    return osmos_fail(err, "no forward with a drafter, no sequences or bounds, or past Q4X_MAX_RUNS");
  int32_t ef[Q4X_MAX_RUNS];
  uint64_t total = 0;
  for (uint32_t i = 0; i < lanes; i++)
  {
    if (!s[i] || s[i]->f != f)
      return osmos_fail(err, "no sequence, or a sequence of another forward");
    if (s[i]->broken)
      return osmos_fail(err, "a sequence after a failed step (its states part written): load it, or make another");
    for (uint32_t j = 0; j < i; j++)
      if (s[j] == s[i])
        return osmos_fail(err, "a sequence twice");
    if (!df_seed_bounds_ok(s[i]->step_id, f->steps, s[i]->step_n, s[i]->step_pos0, s[i]->pos, from[i], to[i], err))
      return false;
    ef[i] = (int64_t)to[i] - (int64_t)from[i] > (int64_t)f->df_ring ? to[i] - (int32_t)f->df_ring : from[i];
    total += (uint32_t)(to[i] - ef[i]);
  }
  const uint32_t T = (uint32_t)f->df->geo.n_taps * (uint32_t)f->df->geo.n_embd;
  const uint64_t ga_floats = (uint64_t)f->max_tokens * (uint64_t)f->w->geo.n_used * (uint64_t)f->w->geo.ff_exp;
  if (lanes == 1 || total > f->d.seed_cap)
  {
    for (uint32_t i = 0; i < lanes; i++)
      if (!q4x_dflash_seed(f, s[i], ef[i], to[i], err))
        return false;
    return true;
  }
  DfRings r[Q4X_MAX_RUNS];
  uint32_t ns[Q4X_MAX_RUNS];
  const float *src0 = f->b.taps + (uint64_t)(s[0]->step_t0 + (uint32_t)(ef[0] - s[0]->step_pos0)) * T;
  bool contig = true;
  for (uint32_t i = 0, off = 0; i < lanes; i++)
  {
    r[i] = rings(f, s[i]);
    ns[i] = (uint32_t)(to[i] - ef[i]);
    const float *srci = f->b.taps + (uint64_t)(s[i]->step_t0 + (uint32_t)(ef[i] - s[i]->step_pos0)) * T;
    if (srci != src0 + (uint64_t)off * T)
      contig = false;
    off += ns[i];
  }
  if (!contig && total * (uint64_t)T > ga_floats)
  {
    for (uint32_t i = 0; i < lanes; i++)
      if (!q4x_dflash_seed(f, s[i], ef[i], to[i], err))
        return false;
    return true;
  }
  if (!overflow_settle(&f->df_ovf, err))
    return false;
  const float *taps = src0;
  if (!contig)
  {
    for (uint32_t i = 0, off = 0; i < lanes; off += ns[i], i++)
    {
      const float *srci = f->b.taps + (uint64_t)(s[i]->step_t0 + (uint32_t)(ef[i] - s[i]->step_pos0)) * T;
      if (hipMemcpyAsync(f->b.ga + (uint64_t)off * T, srci, (uint64_t)ns[i] * T * sizeof(float),
                         hipMemcpyDeviceToDevice, NULL) != hipSuccess)
        return osmos_fail(err, "a GPU call failed (the drafter's taps)");
    }
    taps = f->b.ga;
  }
  Q4xDfCtx ctx = {f, false};
  const DfHost h = host(&ctx);
  int32_t *const saved_ovf = f->b.overflow;
  f->b.overflow = f->df_overflow;
  const bool ok = df_seed_lanes(&h, f->df, &f->d, r, lanes, taps, ef, ns);
  f->b.overflow = saved_ovf;
  if (!ok)
  {
    (void)q4x_drain_streams(f);
    char rerr[OSMOS_ERR] = "";
    overflow_reset(&f->df_ovf, rerr);
    return osmos_fail(err, "a GPU call failed (the drafter's context)");
  }
  for (uint32_t i = 0; i < lanes; i++)
    df_cursor_seed(&s[i]->df, f->df_ring, ef[i], to[i]);
  return true;
}

static int draft_plan(Q4xForward *f, Q4xSeq *s, int32_t y, uint32_t max, int32_t *ctx_from, char err[OSMOS_ERR])
{
  if (!f || !s || s->f != f || !f->df)
    return osmos_fail(err, "no forward with a drafter, or a sequence of another forward"), -1;
  if (s->broken)
    return osmos_fail(err, "a sequence after a failed step (its states part written): load it, or make another"), -1;
  const Q4xDflashGeometry *g = &f->df->geo;
  if (y < 0 || y >= g->valid_vocab)
    return osmos_fail(err, "a token not of the vocabulary"), -1;
  if (s->df.pos != s->pos)
    return osmos_fail(err, "the drafter's context not seeded to the sequence's position"), -1;
  *ctx_from = df_ctx_from(s->pos, (uint32_t)g->window, s->df.lo);
  return (int)df_draft_count((uint32_t)g->block, f->max_ctx, s->pos, max, UINT32_MAX);
}

int q4x_dflash_draft(Q4xForward *f, Q4xSeq *s, int32_t y, uint32_t max, float conf_min, float cum_min, int32_t *drafts,
                     float *conf, char err[OSMOS_ERR])
{
  if (f)
    f->kv_full = false;
  if (!f || !s || s->f != f || !f->df || (max && (!drafts || !conf)))
    return osmos_fail(err, "no forward with a drafter, a sequence of another forward, or no room"), -1;
  int32_t ctx_from;
  const int n = draft_plan(f, s, y, max, &ctx_from, err);
  if (n <= 0)
    return n;
  if (!overflow_settle(&f->df_ovf, err))
    return -1;
  Q4xDfCtx ctx = {f, false};
  const DfHost h = host(&ctx);
  const DfRings r = rings(f, s);
  int32_t *const saved_ovf = f->b.overflow;
  f->b.overflow = f->df_overflow;
  const int k = df_draft(&h, f->df, &f->d, &r, y, s->pos, ctx_from, (uint32_t)n, conf_min, cum_min, drafts, conf, err);
  f->b.overflow = saved_ovf;
  if (ctx.ovf_hit)
    return overflow_reset(&f->df_ovf, err) ? 0 : -1;
  if (k < 0)
  {
    (void)q4x_drain_streams(f);
    char rerr[OSMOS_ERR] = "";
    overflow_reset(&f->df_ovf, rerr);
  }
  return k;
}

bool q4x_dflash_draft_all(Q4xForward *f, Q4xSeq *const *s, const int32_t *y, uint32_t lanes, uint32_t max,
                          float conf_min, float cum_min, int32_t *drafts, float *conf, uint32_t stride, int *counts,
                          char err[OSMOS_ERR])
{
  if (f)
    f->kv_full = false;
  if (!f || !f->df || !s || !y || !counts || lanes > Q4X_DF_DRAFT_LANES ||
      (max && (!drafts || !conf || stride < max)))
    return osmos_fail(err, "no forward with a drafter, no sequences/tokens/counts, past Q4X_DF_DRAFT_LANES, or no room");
  DfRings r[Q4X_DF_DRAFT_LANES];
  int32_t ly[Q4X_DF_DRAFT_LANES], pos0[Q4X_DF_DRAFT_LANES], from[Q4X_DF_DRAFT_LANES];
  uint32_t ln[Q4X_DF_DRAFT_LANES], at[Q4X_DF_DRAFT_LANES], k = 0;
  for (uint32_t i = 0; i < lanes; i++)
  {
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
  int32_t dr[Q4X_DF_DRAFT_LANES][Q4X_DFLASH_BLOCK_MAX];
  float cf[Q4X_DF_DRAFT_LANES][Q4X_DFLASH_BLOCK_MAX];
  int cn[Q4X_DF_DRAFT_LANES];
  Q4xDfCtx ctx = {f, false};
  const DfHost h = host(&ctx);
  int32_t *const saved_ovf = f->b.overflow;
  f->b.overflow = f->df_overflow;
  const bool ok = df_draft_lanes(&h, f->df, &f->d, r, k, ly, pos0, from, ln, conf_min, cum_min, &dr[0][0], &cf[0][0],
                                 Q4X_DFLASH_BLOCK_MAX, cn, err);
  f->b.overflow = saved_ovf;
  if (!ok)
  {
    if (ctx.ovf_hit)
      return overflow_reset(&f->df_ovf, err);
    (void)q4x_drain_streams(f);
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
