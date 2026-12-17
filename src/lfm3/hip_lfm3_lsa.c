/* LFM3 Latent Sparse Attention (lfm3_impl.h): safetensors map load, block closing (sync & deferred LsaCloser),
   and prefill/decode sparse read dispatch */
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>

#include <hip/hip_runtime_api.h>

#include "lfm3_impl.h"
#include "osmos/cpu/par.h"
#include "osmos/err.h"
#include "osmos/model/fnv.h"
#include "osmos/model/qtype.h"
#include "osmos/model/safetensors.h"
#include "osmos/run/gpu.h"

/* LSA maps (safetensors): every full layer's layers.<l>.W_Q_idx and W_K_idx, F32 [lsa_in x LSA_DIM], all finite,
   no extra tensors, and hash computed directly from the loaded bytes (eliminates TOCTOU fnv_file re-stat) */
bool lfm3_lsa_load(Lfm3Forward *f, const char *path, char *err)
{
  const Lfm3Geometry *g = &f->w->geo;
  const LsaDims fd = lfm3_free_dims(g);
  const uint64_t free_d = (uint64_t)(fd.hi0 - fd.lo0) + (uint64_t)(fd.hi1 - fd.lo1);
  if (!free_d || (uint64_t)g->n_kv_heads * free_d > LSA_IN_MAX)
    return osmos_fail(err, "LSA: free dims invalid or past LSA_IN_MAX");
  f->lsa_in = (uint32_t)((uint64_t)g->n_kv_heads * free_d);
  char serr[OSMOS_ERR] = "";
  Gguf *st = st_create(path, serr);
  if (!st)
    return osmos_fail(err, "LSA: %s", serr[0] ? serr : "the maps file not read (a safetensors file)");
  FILE *fp = fopen(st->paths[0], "rb");
  const uint64_t m = (uint64_t)f->lsa_in * LSA_DIM;
  float *buf = malloc(m * F);
  bool ok = fp && buf;
  if (!ok)
    osmos_fail(err, "LSA: %s", fp ? "out of memory" : "the maps file not opened");
  uint64_t id_hash = FNV_SEED;
  size_t claimed = 0;
  uint32_t full = 0;
  for (int l = 0; ok && l < g->n_layers; l++)
  {
    if (g->kind[l] != LFM3_FULL)
      continue;
    full++;
    for (int w = 0; ok && w < 2; w++)
    {
      char name[64];
      snprintf(name, sizeof name, "layers.%d.W_%c_idx", l, w ? 'K' : 'Q');
      const GgufTensor *t = gguf_tensor(st, name);
      if (!t || t->type != QTYPE_F32 || t->n_dims != 2 || t->dims[0] != LSA_DIM || t->dims[1] != f->lsa_in)
      {
        ok = osmos_fail(err, "LSA: %s missing, or not F32 [%u x %u]", name, f->lsa_in, LSA_DIM);
        break;
      }
      claimed++;
      if (fseeko(fp, (off_t)t->offset, SEEK_SET) != 0 || fread(buf, F, m, fp) != m)
      {
        ok = osmos_fail(err, "LSA: %s not read", name);
        break;
      }
      for (uint64_t i = 0; i < m; i++)
      {
        if (!isfinite(buf[i]))
        {
          ok = osmos_fail(err, "LSA: %s contains non-finite value", name);
          break;
        }
      }
      if (!ok)
        break;
      id_hash = fnv(buf, (size_t)(m * F), id_hash);
      float **dst = w ? &f->wk[l] : &f->wq[l];
      ok = lfm3_alloc(&f->bufs, dst, m * F) && hipMemcpy(*dst, buf, m * F, hipMemcpyHostToDevice) == hipSuccess;
      if (!ok)
        gpu_fail_alloc(f->ledger, err, "LSA: a map not uploaded (GPU memory)");
    }
  }
  if (ok && claimed != st->n_tensors)
    ok = osmos_fail(err, "LSA: safetensors file contains %zu unexpected extra tensor(s)", st->n_tensors - claimed);
  if (fp)
    fclose(fp);
  free(buf), gguf_destroy(st);
  if (!ok)
    return false;
  f->lsa_id = id_hash;
  f->close_max = f->max_tokens / LSA_WINDOW + 2;
  const uint64_t rows = (uint64_t)f->max_tokens * (2 * (uint64_t)g->n_heads * g->head_dim +
                                                   2 * (uint64_t)g->n_kv_heads * g->head_dim);
  const uint32_t mb = f->max_ctx / LSA_WINDOW * LSA_BUCKETS;
  f->max_buckets = mb ? mb : 4u; /* multiple of 4 (64 when max_ctx >= 512) for aligned float4 batch_scores stores */
  f->sub_n = rows / f->max_buckets < f->max_tokens ? (uint32_t)(rows / f->max_buckets) : f->max_tokens;
  f->sub_n = f->sub_n ? f->sub_n : 1;
  f->lsa_sparse_bufs = f->max_ctx > f->sparse_from;
  ok = lfm3_pinned(&f->bufs, &f->h_ik, (uint64_t)f->close_max * LSA_WINDOW * LSA_DIM * F) &&
       lfm3_pinned(&f->bufs, &f->h_cent, (uint64_t)f->close_max * LSA_BUCKETS * LSA_DIM * F) &&
       lfm3_pinned(&f->bufs, &f->h_mem, (uint64_t)f->close_max * LSA_BUCKETS * LSA_CAP * 4) &&
       (f->lsa_work = calloc(f->close_max, sizeof *f->lsa_work)) != NULL &&
       (f->closer = lsa_closer_create(f->ledger, full ? full : 1, f->close_max)) != NULL;
  for (uint32_t i = 0; ok && i < f->close_max; i++)
    ok = (f->lsa_work[i] = lsa_work_create()) != NULL;
  return (f->lsa = ok) || gpu_fail_alloc(f->ledger, err, "LSA: out of memory (closer or pinned staging)");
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
    {
      f->closer_dirty = true;
      continue;
    }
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
bool lfm3_lsa_read_attention(Lfm3Forward *f, const Lfm3Run *R, int l, const float *qf, const float *kf,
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
bool lfm3_lsa_decode_runs(Lfm3Forward *f, const Lfm3Run *run, uint32_t runs, int l, const float *qf, const float *kf,
                          const float *gt, AttnStep *dsteps, uint32_t *n_dense)
{
  const Lfm3Geometry *g = &f->w->geo;
  const uint32_t H = (uint32_t)g->n_heads, KV = (uint32_t)g->n_kv_heads, hd = (uint32_t)g->head_dim;
  const uint32_t q = H * hd, kv = KV * hd;
  const LsaDims fd = lfm3_free_dims(g);
  LsaIndexRun kidx[LFM3_MAX_RUNS] = {0}, qidx[LFM3_MAX_RUNS] = {0};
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
