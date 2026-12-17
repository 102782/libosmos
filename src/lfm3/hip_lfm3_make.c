/* LFM3 forward lifecycle (osmos/lfm3/forward.h): option validation, weight upload, joints, Q8_0 head, LSA maps,
   NPU registration, cached identity, and SCOPE.md-ordered teardown */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <hip/hip_runtime_api.h>

#include "lfm3_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/mv.h"
#include "osmos/gpu/quant.h"
#include "osmos/gpu/upload.h"
#include "osmos/model/fnv.h"
#include "osmos/model/qtype.h"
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
    /* Skip FFN joint concat when fused mv_gate_up_swiglu takes separate gate & up directly */
    if (!(L->ffn_gate && L->ffn_up && L->ffn_gate->type == L->ffn_up->type && mv_gate_up_swiglu_ok(L->ffn_gate->type)))
      f->j_ffn[l] = join(f, ffn, 2, &ok);
    if (ok && g->kind[l] != LFM3_CONV)
      f->j_attn[l] = join(f, att, 4, &ok);
  }
  return ok || gpu_fail_alloc(f->ledger, err, "the joints not made (GPU memory)");
}

/* Transpose each ShortConv layer's conv weight from GGUF [D, TAPS] to [TAPS, D] once at load for coalesced warp reads */
static bool transpose_conv_weights(Lfm3Forward *f, char *err)
{
  const Lfm3Geometry *g = &f->w->geo;
  const uint32_t D = (uint32_t)g->n_embd, taps = (uint32_t)g->conv_taps;
  const uint64_t n = (uint64_t)D * taps;
  float *src = malloc(n * F), *dst = malloc(n * F);
  if (!src || !dst)
    return free(src), free(dst), osmos_fail(err, "out of memory (ShortConv weight transpose)");
  bool ok = true;
  for (int l = 0; ok && l < g->n_layers; l++)
  {
    if (g->kind[l] != LFM3_CONV)
      continue;
    void *dev = f->dev[f->w->layer[l].conv - f->w->model->tensors];
    if (hipMemcpy(src, dev, n * F, hipMemcpyDeviceToHost) != hipSuccess)
    {
      ok = osmos_fail(err, "GPU read failed (ShortConv weight transpose)");
      break;
    }
    for (uint32_t c = 0; c < D; c++)
      for (uint32_t k = 0; k < taps; k++)
        dst[(uint64_t)k * D + c] = src[(uint64_t)c * taps + k];
    if (hipMemcpy(dev, dst, n * F, hipMemcpyHostToDevice) != hipSuccess)
      ok = osmos_fail(err, "GPU upload failed (ShortConv weight transpose)");
  }
  free(src), free(dst);
  return ok;
}

static bool head_q8(Lfm3Forward *f, char *err)
{
  const GgufTensor *t = f->w->embd;
  const uint32_t V = (uint32_t)f->w->geo.n_vocab, D = (uint32_t)f->w->geo.n_embd;
  if (t->type == QTYPE_Q8_0)
    return f->head = lfm3_dev(f, t), f->head_type = QTYPE_Q8_0, true;
  if (!gpu_q8_rows(f->ledger, t->type, lfm3_dev(f, t), t->bytes / V, V, D, &f->head_q8))
    return gpu_fail_alloc(f->ledger, err, "the head's Q8_0 not made (GPU memory, or a launch)");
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
    if (t[s].factor < 1 || t[s].factor > LFM3_YARN_MAX_FACTOR || (s && t[s].from <= t[s - 1].from))
      return false;
  return true;
}

static bool npu_make(Lfm3Forward *f, const Lfm3Options *o, char *err)
{
  const Lfm3Geometry *g = &f->w->geo;
  if (!isfinite(o->npu_share) || o->npu_share < 0.0f || o->npu_share >= 1.0f)
    return osmos_fail(err, "the NPU: invalid npu_share (must be 0 or in (0, 1))");
  if (g->n_embd != LFM3_NPU_D || g->n_ff != LFM3_NPU_FF)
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
    gpu_free_table(f->ledger, f->df->model, f->df_dev, f->df_in_joint);
  free(f->df_in_joint);
  free(f);
}

Lfm3Forward *lfm3_forward_create(const Lfm3Weights *w, const Lfm3Options *o, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!w || !o || !o->max_tokens || !o->max_ctx || o->max_tokens > o->max_ctx || o->max_ctx > LFM3_MAX_CTX)
    return osmos_fail(err, "no weights or options, a step past the context, or a context past LFM3_MAX_CTX"), NULL;
  if (o->yarn_static_ctx && (o->stages || o->n_stages))
    return osmos_fail(err, "yarn_static_ctx cannot be combined with stages"), NULL;
  if (!o->yarn_static_ctx && !o->stages && o->n_stages != 0)
    return osmos_fail(err, "n_stages set without stages array"), NULL;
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
  ok = ok && transpose_conv_weights(f, err) && joints(f, err) && (!o->lsa || lfm3_lsa_load(f, o->lsa, err)) &&
       lfm3_kv_pool_make(f, o->kv_tokens, err);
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
