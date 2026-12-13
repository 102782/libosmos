/* LFM3 forward lifecycle (osmos/lfm3/forward.h): option validation, weight upload, joints, Q8_0 head, LSA maps,
   NPU registration, cached identity, and SCOPE.md-ordered teardown */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <hip/hip_runtime_api.h>

#include "lfm3_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/quant.h"
#include "osmos/gpu/upload.h"
#include "osmos/model/fnv.h"
#include "osmos/model/qtype.h"
#include "osmos/model/safetensors.h"
#include "osmos/run/gpu.h"

#define READ_PIECE (64ull << 20)
#define STATE_VERSION 2u

static const void *join(Lfm3Forward *f, const GgufTensor *const *t, int k, bool *ok)
{
  for (int i = 0; i < k; i++)
    if (!t[i] || t[i]->type != t[0]->type)
      return NULL;
  void *buf = gpu_joint_concat(&f->bufs, f->ledger, f->w->model, f->dev, f->in_joint, t, k, &f->joints[f->n_joints++]);
  if (!buf)
    *ok = false;
  return buf;
}

static bool joints(Lfm3Forward *f, char *err)
{
  const Lfm3Geometry *g = &f->w->geo;
  bool ok = (f->in_joint = calloc(f->w->model->n_tensors, sizeof *f->in_joint)) != NULL;
  for (int l = 0; ok && l < g->n_layers; l++)
  {
    const Lfm3Layer *L = &f->w->layer[l];
    const GgufTensor *ffn[2] = {L->ffn_gate, L->ffn_up}, *att[4] = {L->q, L->k, L->v, L->gate};
    f->j_ffn[l] = join(f, ffn, 2, &ok);
    if (ok && g->kind[l] != LFM3_CONV)
      f->j_attn[l] = join(f, att, 4, &ok);
  }
  return ok || lfm3_fail_alloc(f, err, "the joints not made (GPU memory)");
}

static bool head_q8(Lfm3Forward *f, char *err)
{
  const GgufTensor *t = f->w->embd;
  const uint32_t V = (uint32_t)f->w->geo.n_vocab, D = (uint32_t)f->w->geo.n_embd;
  if (t->type == QTYPE_Q8_0)
    return f->head = lfm3_dev(f, t), f->head_type = QTYPE_Q8_0, true;
  if (!gpu_q8_rows(f->ledger, t->type, lfm3_dev(f, t), t->bytes / V, V, D, &f->head_q8))
    return lfm3_fail_alloc(f, err, "the head's Q8_0 not made (GPU memory, or a launch)");
  const uint64_t q8_bytes = (uint64_t)V * q4x_kv_row_bytes(D);
  if (!gpu_bufs_adopt(&f->bufs, f->ledger, &f->head_q8, q8_bytes))
  {
    ledger_free(f->ledger, f->head_q8);
    f->head_q8 = NULL;
    return osmos_fail(err, "out of memory (tracking Q8_0 head)");
  }
  f->head = f->head_q8, f->head_type = QTYPE_Q8_0;
  return true;
}

/* LSA maps (safetensors): every full layer's layers.<l>.W_Q_idx and W_K_idx, F32 [lsa_in x LSA_DIM], all finite,
   no extra tensors, and hash computed directly from the loaded bytes (eliminates TOCTOU fnv_file re-stat) */
static bool lsa_load(Lfm3Forward *f, const char *path, char *err)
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
        lfm3_fail_alloc(f, err, "LSA: a map not uploaded (GPU memory)");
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
  return (f->lsa = ok) || lfm3_fail_alloc(f, err, "LSA: out of memory (closer or pinned staging)");
}

static uint64_t compute_identity(const Lfm3Forward *f)
{
  const Lfm3Geometry *g = &f->w->geo;
  uint64_t h = fnv_u64(STATE_VERSION, FNV_SEED);
  h = fnv_u64((uint64_t)g->n_layers, h);
  h = fnv_u64((uint64_t)g->n_embd, h);
  h = fnv_u64((uint64_t)g->n_ff, h);
  h = fnv_u64((uint64_t)g->n_vocab, h);
  h = fnv_u64((uint64_t)g->n_heads, h);
  h = fnv_u64((uint64_t)g->n_kv_heads, h);
  h = fnv_u64((uint64_t)g->head_dim, h);
  h = fnv_u64((uint64_t)g->conv_taps, h);
  h = fnv_u64((uint64_t)g->window, h);
  h = fnv_u64((uint64_t)g->rope_pairs, h);
  h = fnv_u64(g->native_ctx, h);
  uint32_t fb[3];
  memcpy(&fb[0], &g->rms_eps, 4);
  memcpy(&fb[1], &g->rope_base, 4);
  memcpy(&fb[2], &g->rope_base_swa, 4);
  h = fnv(fb, sizeof fb, h);
  for (int l = 0; l < g->n_layers; l++)
    h = fnv_u64((uint64_t)g->kind[l], h);
  h = fnv_u64(f->ring, h);
  h = fnv_u64(f->lsa ? 1u : 0u, h);
  h = fnv_u64(f->lsa_id, h);
  if (f->lsa)
    h = fnv_u64(f->sparse_from, h);
  h = fnv_u64(f->yarn_from, h);
  h = fnv_u64(f->stages, h);
  h = fnv_u64(f->yarn_static_ctx, h);
  for (uint32_t s = 0; s < f->stages; s++)
    h = fnv_u64(f->stage[s].from, h), h = fnv_u64(f->stage[s].factor, h);
  for (int i = 0; i < f->w->model->n_files; i++)
    h = fnv_file(f->w->model->paths[i], h);
  if (f->npu)
    h = fnv_u64(0x4e50553200000000ull | NPU_DENSE_LFM3_COLS, h);
  return h;
}

static bool stages_ok(const Lfm3Stage *t, uint32_t n)
{
  if (!t || !n || n > LFM3_MAX_STAGES || t[0].from)
    return false;
  for (uint32_t s = 0; s < n; s++)
    if (t[s].factor < 1 || t[s].factor > 64 || (s && t[s].from <= t[s - 1].from))
      return false;
  return true;
}

static bool npu_make(Lfm3Forward *f, const Lfm3Options *o, char *err)
{
  const Lfm3Geometry *g = &f->w->geo;
  if (!isfinite(o->npu_share) || o->npu_share < 0.0f || o->npu_share >= 1.0f)
    return osmos_fail(err, "the NPU: invalid npu_share (must be 0 or in (0, 1))");
  if (g->n_embd != 2048 || g->n_ff != 7680)
    return osmos_fail(err, "the NPU: dense Q8_0 kernels are osmos1.7b's (2048 -> 7680)");
  if (!f->w->layer[0].ffn_gate || f->w->layer[0].ffn_gate->type != QTYPE_Q8_0)
    return osmos_fail(err, "the NPU: dense Q8_0 kernels require Q8_0 model weights");
  const uint64_t n_ga = ((uint64_t)f->max_tokens + NPU_DENSE_TOKENS - 1) / NPU_DENSE_TOKENS * NPU_DENSE_TOKENS;
  const uint32_t slices = (uint32_t)(n_ga / NPU_DENSE_TOKENS);
  const uint64_t D = (uint64_t)g->n_embd, ff = (uint64_t)g->n_ff;
  char nerr[OSMOS_ERR] = "";
  if (!(f->npu = npu_open(f->ledger, o->npu, (uint32_t)D, (uint32_t)ff, slices, nerr)) ||
      !npu_has(f->npu, NPU_DENSE_GU, QTYPE_Q8_0) ||
      !npu_device(f->npu, f->ga, n_ga * ff * F, nerr) ||
      !npu_device(f->npu, f->up, n_ga * ff * F, nerr))
    return osmos_fail(err, "%s", nerr[0] ? nerr : "the NPU: no q8-dense-gu kernel found");
  for (int l = 0; l < g->n_layers; l++)
  {
    const Lfm3Layer *L = &f->w->layer[l];
    if (f->j_ffn[l])
    {
      if (!npu_device(f->npu, (void *)f->j_ffn[l], L->ffn_gate->bytes + L->ffn_up->bytes, nerr))
        return osmos_fail(err, "%s", nerr);
    }
    else if (!npu_device(f->npu, (void *)lfm3_dev(f, L->ffn_gate), L->ffn_gate->bytes, nerr) ||
             !npu_device(f->npu, (void *)lfm3_dev(f, L->ffn_up), L->ffn_up->bytes, nerr))
      return osmos_fail(err, "%s", nerr);
  }
  f->npu_slices = slices;
  if (!(f->npu_wg = malloc(slices * sizeof *f->npu_wg)) || !(f->npu_wu = malloc(slices * sizeof *f->npu_wu)) ||
      !(f->npu_c0 = malloc(slices * sizeof *f->npu_c0)) || !(f->npu_c1 = malloc(slices * sizeof *f->npu_c1)) ||
      hipStreamCreateWithFlags(&f->npu_st, hipStreamNonBlocking) != hipSuccess ||
      hipEventCreateWithFlags(&f->npu_ready, hipEventDisableTiming) != hipSuccess ||
      hipEventCreateWithFlags(&f->npu_packed, hipEventDisableTiming) != hipSuccess)
    return osmos_fail(err, "the NPU: out of memory");
  return true;
}

static void prof_dump(const Lfm3Forward *f)
{
  const Lfm3Prof *p = &f->prof;
  if (!p->level)
    return;
  if (p->dec_steps)
    fprintf(stderr, "[lfm3 prof] decode: %llu steps, %llu toks, %.2f ms (%.1f us/step, %.1f tok/s)\n",
            (unsigned long long)p->dec_steps, (unsigned long long)p->dec_toks, p->dec_us / 1e3,
            p->dec_us / (double)p->dec_steps, (double)p->dec_toks * 1e6 / (p->dec_us > 0 ? p->dec_us : 1.0));
  if (p->rd_steps)
    fprintf(stderr, "[lfm3 prof] read:   %llu steps, %llu toks, %.2f ms (%.1f ms/step, %.1f tok/s)\n",
            (unsigned long long)p->rd_steps, (unsigned long long)p->rd_toks, p->rd_us / 1e3,
            p->rd_us / 1e3 / (double)p->rd_steps, (double)p->rd_toks * 1e6 / (p->rd_us > 0 ? p->rd_us : 1.0));
  if (p->level >= 2)
    fprintf(stderr,
            "[lfm3 prof] parts (ms): emb=%.2f conv=%.2f qkv=%.2f qk=%.2f lsa=%.2f attn=%.2f out=%.2f ffn=%.2f "
            "norm=%.2f head=%.2f wait=%.2f\n",
            p->t_emb / 1e3, p->t_conv / 1e3, p->t_attn_qkv / 1e3, p->t_attn_qk / 1e3, p->t_attn_lsa / 1e3,
            p->t_attn_core / 1e3, p->t_attn_out / 1e3, p->t_ffn / 1e3, p->t_norm / 1e3, p->t_head / 1e3,
            p->t_wait / 1e3);
}

void lfm3_forward_destroy(Lfm3Forward *f)
{
  if (!f)
    return;
  prof_dump(f);
  /* SCOPE.md teardown order: drain ALL streams & background workers FIRST, before destroying events or buffers */
  if (f->npu_st)
    (void)gpu_stream_drain(f->npu_st);
  if (f->st)
    (void)gpu_stream_drain((void *)f->st);
  f->st_busy = false;
  lsa_closer_destroy(f->closer);
  for (uint32_t i = 0; f->lsa_work && i < f->close_max; i++)
    lsa_work_destroy(f->lsa_work[i]);
  free(f->lsa_work);
  if (f->npu_st)
    (void)hipStreamDestroy(f->npu_st), f->npu_st = NULL;
  npu_close(f->npu), f->npu = NULL;
  if (f->npu_ready)
    (void)hipEventDestroy(f->npu_ready), f->npu_ready = NULL;
  if (f->npu_packed)
    (void)hipEventDestroy(f->npu_packed), f->npu_packed = NULL;
  free(f->npu_wg), free(f->npu_wu), free(f->npu_c0), free(f->npu_c1);
  if (f->wait_ev)
    gpu_event_destroy(f->wait_ev);
  if (f->st)
    (void)hipStreamDestroy((hipStream_t)f->st);
  gpu_free_table(f->ledger, f->w->model, f->dev, f->in_joint);
  free(f->in_joint);
  attn_core_destroy(f->attn[0]), attn_core_destroy(f->attn[1]);
  kv_pool_destroy(f->kv_pool);
  df_buffers_free(&f->d); /* before gpu_bufs_free (f->d borrows f->scratch) */
  gpu_bufs_free(&f->bufs);
  free(f->slot);
  if (f->df)
    gpu_free_table(f->ledger, f->df->model, f->df_dev, NULL);
  free(f);
}

Lfm3Forward *lfm3_forward_create(const Lfm3Weights *w, const Lfm3Options *o, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!w || !o || !o->max_tokens || !o->max_ctx || o->max_tokens > o->max_ctx || o->max_ctx > LFM3_MAX_CTX)
    return osmos_fail(err, "no weights or options, a step past the context, or a context past LFM3_MAX_CTX"), NULL;
  if (o->yarn_static_ctx && (o->stages || o->n_stages))
    return osmos_fail(err, "yarn_static_ctx cannot be combined with stages"), NULL;
  const Lfm3Geometry *g = &w->geo;
  const uint64_t ring64 = (uint64_t)g->window + (uint64_t)o->max_tokens + LFM3_MAX_BACK;
  if (ring64 > OPS_ATTN_MAX_KEYS)
    return osmos_fail(err, "sliding window ring exceeds OPS_ATTN_MAX_KEYS"), NULL;

  Lfm3Forward *f = calloc(1, sizeof *f);
  if (!f)
    return osmos_fail(err, "out of memory"), NULL;
  const char *pe = getenv("LFM3_PROFILE");
  if (pe && *pe)
    f->prof.level = atoi(pe);

  f->bf16_mm = w->layer[0].ffn_gate && w->layer[0].ffn_gate->type == QTYPE_BF16;
  f->w = w, f->max_tokens = o->max_tokens, f->max_ctx = o->max_ctx, f->ledger = o->ledger, f->bufs.ledger = o->ledger;
  f->logit_rows = o->logit_rows && o->logit_rows < o->max_tokens ? o->logit_rows : o->max_tokens;
  f->ring = (uint32_t)ring64;
  f->yarn_from = o->yarn_from ? o->yarn_from : g->native_ctx;
  f->sparse_from = o->lsa_sparse_from ? o->lsa_sparse_from : LFM3_LSA_SPARSE_FROM;

  const Lfm3Stage *table = o->stages ? o->stages : lfm3_stages_default;
  const uint32_t nt = o->stages ? o->n_stages : lfm3_stages_default_n;
  bool ok = (o->yarn_static_ctx || stages_ok(table, nt) ||
             osmos_fail(err, "the YaRN stages: none, past LFM3_MAX_STAGES, not from 0, out of order, or a factor not 1-64"));
  f->yarn_static_ctx = o->yarn_static_ctx;
  if (ok && o->yarn_static_ctx)
    f->stages = 1, f->stage[0] = (Lfm3Stage){0, 0},
    ok = q4x_rope((uint32_t)g->head_dim, (uint32_t)g->rope_pairs, g->rope_base, f->yarn_from, o->yarn_static_ctx,
                  Q4X_THETA_HF, &f->rope_full[0]);
  for (uint32_t s = 0; ok && !o->yarn_static_ctx && s < nt; s++)
    f->stage[s] = table[s], f->stages = s + 1,
    ok = f->yarn_from <= UINT32_MAX / table[s].factor &&
         q4x_rope((uint32_t)g->head_dim, (uint32_t)g->rope_pairs, g->rope_base, f->yarn_from,
                  f->yarn_from * table[s].factor, Q4X_THETA_HF, &f->rope_full[s]);
  ok = ok && q4x_rope((uint32_t)g->head_dim, (uint32_t)g->head_dim / 2, g->rope_base_swa, g->native_ctx, g->native_ctx,
                      Q4X_THETA_HF, &f->rope_swa);
  if (!ok && (!err || !err[0]))
    osmos_fail(err, "the ropes refused (their shape, or a context past YaRN's reach)");

  Q4xDflashGeometry df_gw = {0};
  uint64_t df_scratch = 0;
  ok = ok && lfm3_df_validate(f, o->dflash, &df_gw, &df_scratch, err);
  ok = ok && (hipStreamCreate((hipStream_t *)&f->st) == hipSuccess || osmos_fail(err, "the step's stream not made"));
  ok = ok && ((f->wait_ev = gpu_event_create()) != NULL || osmos_fail(err, "the step's wait event not made"));
  ok = ok && gpu_upload_table(f->ledger, f->w->model, READ_PIECE, NULL, NULL, &f->dev, err);
  ok = ok && joints(f, err) && (!o->lsa || lsa_load(f, o->lsa, err)) && lfm3_kv_pool_make(f, o->kv_tokens, err);
  if (ok)
    f->head = lfm3_dev(f, w->embd), f->head_type = w->embd->type;
  ok = ok && (o->head == LFM3_HEAD_FILE || o->head == LFM3_HEAD_Q8_0 || osmos_fail(err, "a head this build does not make")) &&
       (o->head == LFM3_HEAD_FILE || head_q8(f, err));
  ok = ok && lfm3_bufs_make(f, o->dflash ? &df_gw : NULL, df_scratch, o->npu != NULL, err);
  ok = ok && lfm3_df_make(f, o->dflash, &df_gw, err);
  ok = ok && (!o->npu || npu_make(f, o, err));
  ok = ok && (hipDeviceSynchronize() == hipSuccess || osmos_fail(err, "GPU sync failed during forward create"));
  if (!ok)
    return lfm3_forward_destroy(f), (err && !*err ? osmos_fail(err, "the forward not made") : false), NULL;
  f->identity = compute_identity(f);
  return f;
}

uint64_t lfm3_identity(const Lfm3Forward *f) { return f ? f->identity : 0; }

void lfm3_forward_npu_stats(const Lfm3Forward *f, uint64_t *calls, uint64_t *parts, double *wait_us)
{
  const NpuStats st = npu_stats(f ? f->npu : NULL);
  if (calls) *calls = st.calls;
  if (parts) *parts = st.parts;
  if (wait_us) *wait_us = st.wait_us;
}

void lfm3_forward_tap(Lfm3Forward *f, lfm3_tap_fn fn, void *arg)
{
  if (f)
    f->tap = fn, f->tap_arg = arg;
}

uint64_t lfm3_forward_kv_bytes(const Lfm3Forward *f) { return f ? f->kv_bytes : 0; }
uint32_t lfm3_forward_kv_pages(const Lfm3Forward *f) { return f && f->kv_pool ? kv_pool_total(f->kv_pool) : 0; }
uint32_t lfm3_forward_kv_used(const Lfm3Forward *f) { return f && f->kv_pool ? kv_pool_used(f->kv_pool) : 0; }
bool lfm3_forward_kv_full(const Lfm3Forward *f) { return f ? f->kv_full : false; }
void lfm3_forward_kv_shuffle(Lfm3Forward *f, uint64_t seed)
{
  if (f && f->kv_pool)
    kv_pool_shuffle(f->kv_pool, seed);
}
