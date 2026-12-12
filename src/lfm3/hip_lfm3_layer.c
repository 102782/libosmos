/* LFM3 per-layer execution: ShortConv, Full/Sliding Attention, paged KV put, LSA prefill/decode & block closing */
#include <math.h>
#include <stdatomic.h>
#include <time.h>

#include <hip/hip_runtime_api.h>

#include "lfm3_impl.h"
#include "osmos/cpu/par.h"
#include "osmos/gpu/lfm3_ops.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/run/gpu.h"

static double now_us(void)
{
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static void prof_mark(Lfm3Forward *f, double *acc, double *t0)
{
  if (f->prof.level >= 2)
  {
    (void)gpu_stream_drain((void *)f->st);
    const double t1 = now_us();
    *acc += t1 - *t0;
    *t0 = t1;
  }
}

static bool conv(Lfm3Forward *f, const Lfm3Run *run, uint32_t runs, int l, uint32_t n, bool read, bool have16)
{
  const Lfm3Geometry *g = &f->w->geo;
  const Lfm3Layer *L = &f->w->layer[l];
  const uint32_t D = (uint32_t)g->n_embd;
  const bool u_x16 = read && n <= f->x16_rows && lfm3_mm_takes(f, L->out_proj, D, D);
  const Q4xX16 side = {f->x16, f->overflow, D, 0};
  Lfm3ConvRun cr[LFM3_MAX_RUNS];
  for (uint32_t r = 0; r < runs; r++)
    cr[r] = (Lfm3ConvRun){f->bcx + (uint64_t)run[r].off * 3 * D, run[r].s->conv[l],
                          u_x16 ? NULL : f->u + (uint64_t)run[r].off * D, run[r].len, run[r].s->cur, run[r].off};
  return lfm3_mat16(f, L->in_proj, 3 * D, D, f->xn, n, f->bcx, read, have16) &&
         (u_x16 ? lfm3_shortconv_runs_x16(cr, runs, D, (uint32_t)g->conv_taps, lfm3_fv(f, L->conv), LFM3_CONV_SLOTS,
                                          &side, f->st)
                : lfm3_shortconv_runs(cr, runs, D, (uint32_t)g->conv_taps, lfm3_fv(f, L->conv), LFM3_CONV_SLOTS,
                                      f->st)) &&
         lfm3_mat16(f, L->out_proj, D, D, f->u, n, f->y, read, u_x16);
}

typedef struct
{
  const float *ik;
  float *cent;
  int32_t *mem;
  uint32_t b0;
  LsaWork *const *work;
  atomic_bool failed;
} Lfm3ClosePar;

static void lfm3_close_range(void *arg, uint64_t r0, uint64_t r1)
{
  Lfm3ClosePar *p = arg;
  LsaWork *w = p->work ? p->work[r0] : NULL;
  for (uint64_t i = r0; i < r1; i++)
    if (!lsa_block_with(p->ik + i * LSA_WINDOW * LSA_DIM, p->b0 + (uint32_t)i, p->cent + i * LSA_BUCKETS * LSA_DIM,
                        p->mem + i * LSA_BUCKETS * LSA_CAP, w))
      atomic_store_explicit(&p->failed, true, memory_order_relaxed);
}

static bool close_blocks(Lfm3Forward *f, Lfm3Seq *s, int l, uint32_t want, uint32_t from, bool defer)
{
  if (want <= from)
    return true;
  if (want > s->kv.n_pages)
    return false;
  for (uint32_t b0 = from; b0 < want; b0 += f->close_max)
  {
    const uint32_t k = want - b0 < f->close_max ? want - b0 : f->close_max;
    const int32_t *pg = s->kv.h_pages + b0;
    for (uint32_t i = 0; i < k; i++)
      if (pg[i] < 0)
        return false;
    if (defer && lsa_closer_queue(f->closer, f->ik_pool[l], b0, k, pg, f->cent_pool[l], f->mem_pool[l], &s->broken, f->st))
      continue;
    for (uint32_t i = 0; i < k; i++)
      if (hipMemcpyAsync(f->h_ik + (uint64_t)i * LSA_WINDOW * LSA_DIM,
                         f->ik_pool[l] + (uint64_t)(uint32_t)pg[i] * LSA_WINDOW * LSA_DIM,
                         (uint64_t)LSA_WINDOW * LSA_DIM * F, hipMemcpyDeviceToHost, f->st) != hipSuccess)
        return false;
    if (!gpu_stream_drain((void *)f->st))
      return false;
    if (k > 1)
    {
      Lfm3ClosePar p = {f->h_ik, f->h_cent, f->h_mem, b0, f->lsa_work, false};
      cpu_par_rows(k, 1, lfm3_close_range, &p);
      if (atomic_load_explicit(&p.failed, memory_order_relaxed))
        return false;
    }
    else
    {
      LsaWork *w = f->lsa_work ? f->lsa_work[0] : NULL;
      for (uint32_t i = 0; i < k; i++)
        if (!lsa_block_with(f->h_ik + (uint64_t)i * LSA_WINDOW * LSA_DIM, b0 + i,
                            f->h_cent + (uint64_t)i * LSA_BUCKETS * LSA_DIM,
                            f->h_mem + (uint64_t)i * LSA_BUCKETS * LSA_CAP, w))
          return false;
    }
    for (uint32_t i = 0; i < k; i++)
    {
      const uint64_t p = (uint32_t)pg[i];
      if (hipMemcpyAsync(f->cent_pool[l] + p * LSA_BUCKETS * LSA_DIM,
                         f->h_cent + (uint64_t)i * LSA_BUCKETS * LSA_DIM, (uint64_t)LSA_BUCKETS * LSA_DIM * F,
                         hipMemcpyHostToDevice, f->st) != hipSuccess ||
          hipMemcpyAsync(f->mem_pool[l] + p * LSA_BUCKETS * LSA_CAP, f->h_mem + (uint64_t)i * LSA_BUCKETS * LSA_CAP,
                         (uint64_t)LSA_BUCKETS * LSA_CAP * 4, hipMemcpyHostToDevice, f->st) != hipSuccess)
        return false;
    }
    if (!gpu_stream_drain((void *)f->st))
      return false;
  }
  return true;
}

/* Prompt-read LSA (read == true): fuses K+Q index launch when sparse, defers unread boundary block to LsaCloser,
   and runs batched sparse attention from sparse_from */
static bool lsa_read_attention(Lfm3Forward *f, const Lfm3Run *R, int l, const float *qf, const float *kf,
                               const float *gt, bool att_x16, uint32_t *dense)
{
  const Lfm3Geometry *g = &f->w->geo;
  const uint32_t H = (uint32_t)g->n_heads, KV = (uint32_t)g->n_kv_heads, hd = (uint32_t)g->head_dim;
  const uint32_t q = H * hd, kv = KV * hd, P = (uint32_t)R->s->pos, n = R->len;
  const LsaDims fd = lfm3_free_dims(g);
  Lfm3Seq *s = R->s;
  *dense = n;
  const uint32_t d = P >= f->sparse_from ? 0 : f->sparse_from - P < n ? f->sparse_from - P : n;
  const uint32_t m = n - d;
  if (m && !f->lsa_sparse_bufs)
    return false;
  const uint64_t at = (uint64_t)R->off + d;
  const LsaIndexRun kr = {kf + (uint64_t)R->off * kv, f->ik_pool[l], n, P, s->kv.d_pages, KV_PAGE_TOKENS};
  if (m)
  {
    const LsaIndexRun qr = {qf + at * q, f->iqb, m, 0, NULL, 0};
    if (!lsa_index_kq_runs_gpu(&kr, 1, kv, f->wk[l], &qr, 1, q, H / KV, f->wq[l], KV, hd, &fd, f->st))
      return false;
  }
  else if (!lsa_index_runs_gpu(&kr, 1, kv, KV, 1, hd, &fd, f->wk[l], true, f->st))
  {
    return false;
  }
  /* Only blocks strictly before the last token's window ((P + n - 1) / 512) are read this step; defer unread boundary */
  const uint32_t want_now = m ? (P + n - 1) / LSA_WINDOW : s->closed;
  if (!close_blocks(f, s, l, want_now, s->closed, false))
    return false;
  const uint32_t closed_now = want_now > s->closed ? want_now : s->closed;
  if (!close_blocks(f, s, l, (P + n) / LSA_WINDOW, closed_now, true))
    return false;
  *dense = d;
  if (!m)
    return true;
  const AttnStep st = {
      .q = qf + at * q,
      .n_tok = m,
      .pos0 = P + d,
      .keys = {.k = f->kc_pool[l], .v = f->vc_pool[l], .n_keys = P + n, .block_table = s->kv.d_pages,
               .lists = f->lists, .counts = f->counts, .stride = LSA_READ_MAX},
      .gate = gt + at * H,
      .out = att_x16 ? NULL : f->att + at * q,
      .x16 = att_x16 ? f->x16 : NULL,
      .overflow = att_x16 ? f->overflow : NULL,
      .x16_row0 = att_x16 ? (uint32_t)at : 0u,
      .read = true,
  };
  return lsa_read_batch_paged_gpu(f->iqb, m, P + d, f->cent_pool[l], f->mem_pool[l], want_now, s->kv.d_pages,
                                  f->lsa_sc, f->sub_n, f->max_buckets, f->lists, f->counts, f->st) &&
         attn_core_run(f->attn[0], &st, f->st);
}

/* Batched decode LSA (!read): splits any run crossing sparse_from into dense prefix [0, d) + sparse suffix [d, nr)
   to guarantee exact split-invariance across P < sparse_from < P + nr; fuses K+Q index when sparse runs exist */
static bool lsa_decode_runs(Lfm3Forward *f, const Lfm3Run *run, uint32_t runs, int l, const float *qf, const float *kf,
                            const float *gt, AttnStep *dsteps, uint32_t *n_dense)
{
  const Lfm3Geometry *g = &f->w->geo;
  const uint32_t H = (uint32_t)g->n_heads, KV = (uint32_t)g->n_kv_heads, hd = (uint32_t)g->head_dim;
  const uint32_t q = H * hd, kv = KV * hd;
  const LsaDims fd = lfm3_free_dims(g);
  LsaIndexRun kidx[LFM3_MAX_RUNS], qidx[LFM3_MAX_RUNS];
  uint32_t sparse_run[LFM3_MAX_RUNS], sparse_off[LFM3_MAX_RUNS], n_qidx = 0;
  for (uint32_t r = 0; r < runs; r++)
  {
    const Lfm3Run *R = &run[r];
    Lfm3Seq *s = R->s;
    const uint32_t P = (uint32_t)s->pos, nr = R->len;
    const uint64_t o = R->off;
    kidx[r] = (LsaIndexRun){.src = kf + o * kv, .out = f->ik_pool[l], .n = nr, .pos0 = P,
                            .block_table = s->kv.d_pages, .page_size = KV_PAGE_TOKENS};
    const uint32_t d = P >= f->sparse_from ? 0 : (f->sparse_from - P < nr ? f->sparse_from - P : nr);
    const uint32_t m = nr - d;
    if (m)
    {
      if (!f->lsa_sparse_bufs)
        return false;
      qidx[n_qidx] = (LsaIndexRun){.src = qf + (o + d) * q, .out = f->iqb + (o + d) * LSA_DIM, .n = m};
      sparse_run[n_qidx] = r;
      sparse_off[n_qidx] = d;
      n_qidx++;
    }
  }
  bool ok = n_qidx ? lsa_index_kq_runs_gpu(kidx, runs, kv, f->wk[l], qidx, n_qidx, q, H / KV, f->wq[l], KV, hd, &fd,
                                           f->st)
                   : lsa_index_runs_gpu(kidx, runs, kv, KV, 1, hd, &fd, f->wk[l], true, f->st);
  for (uint32_t r = 0; ok && r < runs; r++)
  {
    const Lfm3Run *R = &run[r];
    Lfm3Seq *s = R->s;
    const uint32_t P = (uint32_t)s->pos, nr = R->len;
    const uint64_t o = R->off;
    const uint32_t d = P >= f->sparse_from ? 0 : (f->sparse_from - P < nr ? f->sparse_from - P : nr);
    const uint32_t m = nr - d;
    if (d)
      dsteps[(*n_dense)++] = (AttnStep){.q = qf + o * q,
                                        .n_tok = d,
                                        .pos0 = P,
                                        .keys = {.k = f->kc_pool[l], .v = f->vc_pool[l], .n_keys = f->max_ctx,
                                                 .block_table = s->kv.d_pages},
                                        .gate = gt + o * H,
                                        .out = f->att + o * q};
    if (!m)
    {
      ok = close_blocks(f, s, l, (P + nr) / LSA_WINDOW, s->closed, true);
      continue;
    }
    const uint32_t want = (P + nr - 1) / LSA_WINDOW;
    ok = close_blocks(f, s, l, want, s->closed, false);
    const uint32_t closed = want > s->closed ? want : s->closed;
    ok = ok && close_blocks(f, s, l, (P + nr) / LSA_WINDOW, closed, true);
  }
  if (!ok || !n_qidx)
    return ok;
  uint64_t *ksc = (uint64_t *)f->lsa_sc;
  const uint32_t kcap = f->sub_n >= 2 ? f->sub_n / 2 : 1;
  LsaReadRun rb[LSA_RUNS_MAX];
  AttnStep ast[LSA_RUNS_MAX];
  uint32_t nb = 0;
  for (uint32_t si = 0; ok && si < n_qidx; si++)
  {
    const Lfm3Run *R = &run[sparse_run[si]];
    Lfm3Seq *s = R->s;
    const uint32_t P = (uint32_t)s->pos;
    for (uint32_t t = sparse_off[si]; ok && t < R->len; t++)
    {
      const uint64_t at = (uint64_t)R->off + t;
      rb[nb] = (LsaReadRun){.iq = f->iqb + at * LSA_DIM, .cent = f->cent_pool[l], .members = f->mem_pool[l],
                            .p = P + t, .blocks = (P + t) / LSA_WINDOW, .out = f->lists + at * LSA_READ_MAX,
                            .n = (uint32_t *)f->counts + at, .block_table = s->kv.d_pages};
      ast[nb] = (AttnStep){.q = qf + at * q,
                           .n_tok = 1,
                           .pos0 = P + t,
                           .keys = {.k = f->kc_pool[l], .v = f->vc_pool[l], .n_keys = P + t + 1,
                                    .block_table = s->kv.d_pages, .lists = f->lists + at * LSA_READ_MAX,
                                    .counts = f->counts + at, .stride = LSA_READ_MAX},
                           .gate = gt + at * H,
                           .out = f->att + at * q};
      if (++nb == LSA_RUNS_MAX)
      {
        ok = lsa_read_runs_gpu(rb, nb, ksc, kcap, f->max_buckets, f->st) &&
             attn_core_run_many(f->attn[0], ast, nb, f->st);
        nb = 0;
      }
    }
  }
  if (ok && nb)
    ok = lsa_read_runs_gpu(rb, nb, ksc, kcap, f->max_buckets, f->st) &&
         attn_core_run_many(f->attn[0], ast, nb, f->st);
  return ok;
}

static bool attention(Lfm3Forward *f, const Lfm3Run *run, uint32_t runs, int l, uint32_t n, bool read, bool have16)
{
  const Lfm3Geometry *g = &f->w->geo;
  const Lfm3Layer *L = &f->w->layer[l];
  const uint32_t D = (uint32_t)g->n_embd, H = (uint32_t)g->n_heads, KV = (uint32_t)g->n_kv_heads;
  const uint32_t hd = (uint32_t)g->head_dim, q = H * hd, kv = KV * hd;
  const bool sliding = g->kind[l] == LFM3_SLIDING;
  const bool joint = !read && f->j_attn[l];
  const bool joint1 = joint && n == 1;
  float *qf = joint1 ? f->jo : f->qf, *kf = joint1 ? f->jo + q : f->kf, *vf = joint1 ? f->jo + q + kv : f->vf;
  float *gt = joint1 ? f->jo + q + 2 * kv : f->g;
  const MvOut aout[4] = {{f->qf, q, q}, {f->kf, kv, kv}, {f->vf, kv, kv}, {f->g, H, H}};
  double t0 = f->prof.level >= 2 ? now_us() : 0.0;
  const bool xn16 = !joint && (have16 || lfm3_x16_once(f, L->q, q, D, f->xn, n, read));
  const bool batch4 = !joint && read && xn16 && n <= MM_BATCH_TOKENS && L->k->type == L->q->type &&
                      L->v->type == L->q->type && L->gate->type == L->q->type && lfm3_mm_takes(f, L->q, q, D) &&
                      lfm3_mm_takes(f, L->k, kv, D) && lfm3_mm_takes(f, L->v, kv, D) && lfm3_mm_takes(f, L->gate, H, D);
  const MmPart ap[4] = {{lfm3_dev(f, L->q), q, f->x16, f->qf, q},
                        {lfm3_dev(f, L->k), kv, f->x16, f->kf, kv},
                        {lfm3_dev(f, L->v), kv, f->x16, f->vf, kv},
                        {lfm3_dev(f, L->gate), H, f->x16, f->g, H}};
  bool ok = joint1  ? mv_strided(L->q->type, f->j_attn[l], q + 2 * kv + H, D, f->xn, D, 1, f->jo, q + 2 * kv + H, f->st)
            : joint ? mv_joint(L->q->type, f->j_attn[l], D, f->xn, D, n, aout, 4, f->st)
            : batch4 ? mm_batch(L->q->type, D, ap, 4, n, f->st)
                     : lfm3_mat2_16(f, L->q, q, f->qf, L->k, kv, f->kf, D, f->xn, n, read, xn16) &&
                           lfm3_mat2_16(f, L->v, kv, f->vf, L->gate, H, f->g, D, f->xn, n, read, xn16);
  prof_mark(f, &f->prof.t_attn_qkv, &t0);
  const float *qn = lfm3_fv(f, L->q_norm), *kn = lfm3_fv(f, L->k_norm);
  /* Fused in-place Q/K RMS norm + RoPE + Q8_0 K/V cache write (-11 launches/step; skips k_out write unless LSA) */
  if (ok && sliding)
  {
    const uint64_t row = q4x_kv_row_bytes(kv);
    Q4xQkKvRun qr[2 * LFM3_MAX_RUNS];
    uint32_t nr = 0;
    for (uint32_t r = 0; r < runs; r++)
    {
      const Lfm3Run *R = &run[r];
      const uint64_t o = R->off;
      const uint32_t p = (uint32_t)R->s->pos;
      const uint32_t at = p % f->ring;
      const uint32_t first = at + R->len > f->ring ? f->ring - at : R->len;
      uint8_t *kc = R->s->kc[l], *vc = R->s->vc[l];
      qr[nr++] = (Q4xQkKvRun){.qfull = qf + o * q,
                              .k = kf + o * kv,
                              .v = vf + o * kv,
                              .q = qf + o * q,
                              .gate = NULL,
                              .k_out = NULL,
                              .kc = kc + at * row,
                              .vc = vc + at * row,
                              .n_tok = first,
                              .pos0 = (int32_t)p};
      if (first < R->len)
      {
        const uint64_t o2 = o + first;
        qr[nr++] = (Q4xQkKvRun){.qfull = qf + o2 * q,
                                .k = kf + o2 * kv,
                                .v = vf + o2 * kv,
                                .q = qf + o2 * q,
                                .gate = NULL,
                                .k_out = NULL,
                                .kc = kc,
                                .vc = vc,
                                .n_tok = R->len - first,
                                .pos0 = (int32_t)(p + first)};
      }
    }
    ok = q4x_qk_kv_put_runs(qr, nr, H, KV, hd, &f->rope_swa, qn, kn, g->rms_eps, f->st);
  }
  else
  {
    for (uint32_t stg = 0; ok && stg < f->stages; stg++)
    {
      Q4xQkKvRun qr[LFM3_MAX_RUNS];
      uint32_t nr = 0;
      for (uint32_t r = 0; r < runs; r++)
        if (run[r].s->stage == stg)
        {
          const uint64_t o = run[r].off;
          qr[nr++] = (Q4xQkKvRun){.qfull = qf + o * q,
                                  .k = kf + o * kv,
                                  .v = vf + o * kv,
                                  .q = qf + o * q,
                                  .gate = NULL,
                                  .k_out = f->lsa ? kf + o * kv : NULL,
                                  .kc = f->kc_pool[l],
                                  .vc = f->vc_pool[l],
                                  .n_tok = run[r].len,
                                  .pos0 = run[r].s->pos,
                                  .block_table = run[r].s->kv.d_pages,
                                  .page_size = KV_PAGE_TOKENS};
        }
      if (nr)
        ok = q4x_qk_kv_put_runs(qr, nr, H, KV, hd, &f->rope_full[stg], qn, kn, g->rms_eps, f->st);
    }
  }
  prof_mark(f, &f->prof.t_attn_qk, &t0);
  const bool att_x16 = read && n <= f->x16_rows && lfm3_mm_takes(f, L->out, D, q);
  AttnStep dsteps[LFM3_MAX_RUNS];
  uint32_t n_dense = 0;
  if (ok && f->lsa && g->kind[l] == LFM3_FULL && !read)
  {
    ok = lsa_decode_runs(f, run, runs, l, qf, kf, gt, dsteps, &n_dense);
    prof_mark(f, &f->prof.t_attn_lsa, &t0);
  }
  else
  {
    for (uint32_t r = 0; ok && r < runs; r++)
    {
      const Lfm3Run *R = &run[r];
      const uint64_t o = R->off;
      uint32_t dense = R->len;
      if (f->lsa && g->kind[l] == LFM3_FULL)
      {
        ok = lsa_read_attention(f, R, l, qf, kf, gt, att_x16, &dense);
        prof_mark(f, &f->prof.t_attn_lsa, &t0);
      }
      if (ok && dense)
        dsteps[n_dense++] = (AttnStep){.q = qf + o * q,
                                       .n_tok = read ? dense : R->len,
                                       .pos0 = (uint32_t)R->s->pos,
                                       .keys = {.k = sliding ? R->s->kc[l] : f->kc_pool[l],
                                                .v = sliding ? R->s->vc[l] : f->vc_pool[l],
                                                .n_keys = sliding ? f->ring : f->max_ctx,
                                                .block_table = sliding ? NULL : R->s->kv.d_pages},
                                       .gate = gt + o * H,
                                       .out = att_x16 ? NULL : f->att + o * q,
                                       .x16 = att_x16 ? f->x16 : NULL,
                                       .overflow = att_x16 ? f->overflow : NULL,
                                       .x16_row0 = att_x16 ? (uint32_t)o : 0u,
                                       .read = read};
    }
  }
  if (ok && n_dense)
    ok = attn_core_run_many(f->attn[sliding], dsteps, n_dense, f->st);
  prof_mark(f, &f->prof.t_attn_core, &t0);
  ok = ok && lfm3_mat16(f, L->out, D, q, f->att, n, f->y, read, att_x16);
  prof_mark(f, &f->prof.t_attn_out, &t0);
  return ok;
}

bool lfm3_layer(Lfm3Forward *f, const Lfm3Run *run, uint32_t runs, int l, uint32_t n, bool read, bool fuse_out,
                bool *xn16, char *err)
{
  const Lfm3Geometry *g = &f->w->geo;
  const Lfm3Layer *L = &f->w->layer[l];
  const uint32_t D = (uint32_t)g->n_embd, ff = (uint32_t)g->n_ff;
  const bool last = l + 1 == g->n_layers;
  const float *next = !last ? lfm3_fv(f, f->w->layer[l + 1].attn_norm)
                            : (fuse_out ? lfm3_fv(f, f->w->out_norm) : NULL);
  float *next_xn = last && fuse_out ? f->xf : f->xn;
  const bool joint = !read && f->j_ffn[l];
  const bool joint1 = joint && n == 1;
  float *ga = joint1 ? f->jo : f->ga, *up = joint1 ? f->jo + ff : f->up;
  const MvOut fout[2] = {{f->ga, ff, ff}, {f->up, ff, ff}};
  const bool can_x16 = read && n <= f->x16_rows;
  const bool ffn16 = can_x16 && lfm3_mm_takes(f, L->ffn_gate, ff, D) && lfm3_mm_takes(f, L->ffn_up, ff, D);
  const bool dn16 = can_x16 && lfm3_mm_takes(f, L->ffn_down, D, ff);
  const bool next16 = !last && next && can_x16 && lfm3_op_takes(f, l + 1, D);
  const uint64_t n16 = ((uint64_t)n + MM_TILE - 1u) / MM_TILE * MM_TILE;
  const bool fused_ffn = !f->npu && read && ffn16 && dn16 && L->ffn_gate->type == L->ffn_up->type &&
                         mm_swiglu_x16_ok(L->ffn_gate->type, ff, D) && n16 * ff * 2u <= (uint64_t)f->max_tokens * ff * F;
  double t0 = f->prof.level >= 2 ? now_us() : 0.0;
  bool ok = g->kind[l] == LFM3_CONV ? conv(f, run, runs, l, n, read, *xn16)
                                    : attention(f, run, runs, l, n, read, *xn16);
  if (g->kind[l] == LFM3_CONV)
    prof_mark(f, &f->prof.t_conv, &t0);
  else if (f->prof.level >= 2)
    t0 = now_us();
  ok = ok && (ffn16 ? ops_rms_add_rms_x16(f->h, f->y, lfm3_fv(f, L->post_attn_norm), lfm3_fv(f, L->ffn_norm),
                                          g->rms_eps, D, n, f->npu ? f->xn : NULL, f->x16, f->overflow, f->st)
                    : ops_rms_add_rms(f->h, f->y, lfm3_fv(f, L->post_attn_norm), lfm3_fv(f, L->ffn_norm), g->rms_eps,
                                      D, n, f->xn, f->st));
  prof_mark(f, &f->prof.t_norm, &t0);
  if (ok && fused_ffn)
  {
    /* Fused gate + up + SwiGLU directly from f->x16 into disjoint f->ga (tiled f16), then ffn_down: 0 F32 ga/up traffic */
    ok = mm_tokens_swiglu_x16(L->ffn_gate->type, lfm3_dev(f, L->ffn_gate), lfm3_dev(f, L->ffn_up), ff, D, f->x16, n,
                              INFINITY, f->ga, f->overflow, f->st) &&
         mm_tokens_x16(L->ffn_down->type, lfm3_dev(f, L->ffn_down), D, f->y, D, NULL, 0, NULL, 0, ff, f->ga, n, f->st);
  }
  else
  {
    /* In-place SwiGLU into ga (eliminates f->act scratch buffer) */
    ok = ok &&
         (joint1  ? mv_strided(L->ffn_gate->type, f->j_ffn[l], 2 * ff, D, f->xn, D, 1, f->jo, 2 * ff, f->st)
          : joint ? mv_joint(L->ffn_gate->type, f->j_ffn[l], D, f->xn, D, n, fout, 2, f->st)
                  : lfm3_ffn_in(f, L, ff, D, n, ga, up, read, ffn16, err)) &&
         (dn16 ? ops_swiglu_x16(ga, up, ff, INFINITY, NULL, n, NULL, f->x16, f->overflow, f->st) &&
                     mm_tokens_x16(L->ffn_down->type, lfm3_dev(f, L->ffn_down), D, f->y, D, NULL, 0, NULL, 0, ff, f->x16,
                                   n, f->st)
               : ops_swiglu(ga, up, ff, INFINITY, NULL, n, ga, f->st) && lfm3_mat(f, L->ffn_down, D, ff, ga, n, f->y, read));
  }
  prof_mark(f, &f->prof.t_ffn, &t0);
  ok = ok && (next16 ? ops_rms_add_rms_x16(f->h, f->y, lfm3_fv(f, L->post_ffn_norm), next, g->rms_eps, D, n, NULL,
                                           f->x16, f->overflow, f->st)
                     : ops_rms_add_rms(f->h, f->y, lfm3_fv(f, L->post_ffn_norm), next, g->rms_eps, D, n, next_xn, f->st));
  prof_mark(f, &f->prof.t_norm, &t0);
  *xn16 = next16;
  return ok;
}
