/* Self-contained synthetic GGUF & dspark_index host safety tests for MiniCPM5 (mc5) with zero external model files. */
#include <assert.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "gguf_writer.h"
#include "osmos/err.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/mc5/weights.h"
#include "osmos/model/dspark.h"
#include "osmos/model/gguf.h"
#include "osmos/model/qtype.h"

#define ARCH "minicpm5_moe."

static void kv_str(Buf *b, uint64_t *n, const char *k, const char *v)
{
  str(b, k);
  u32(b, GGUF_STRING);
  str(b, v);
  (*n)++;
}

static void kv_u32(Buf *b, uint64_t *n, const char *k, uint32_t v)
{
  str(b, k);
  u32(b, GGUF_UINT32);
  u32(b, v);
  (*n)++;
}

static void kv_f32(Buf *b, uint64_t *n, const char *k, float v)
{
  str(b, k);
  u32(b, GGUF_FLOAT32);
  put(b, &v, 4);
  (*n)++;
}

static void kv_bool(Buf *b, uint64_t *n, const char *k, bool v)
{
  str(b, k);
  u32(b, GGUF_BOOL);
  uint8_t x = v ? 1u : 0u;
  put(b, &x, 1);
  (*n)++;
}

typedef struct
{
  Spec *s;
  char **names;
  int n, cap;
} SpecList;

static uint64_t qbytes(uint32_t type, uint64_t d0, uint64_t d1, uint64_t d2)
{
  const uint64_t rows = (d1 ? d1 : 1) * (d2 ? d2 : 1);
  const QTypeInfo *q = qtype_info(type);
  assert(q && (d0 % q->values) == 0);
  return rows * (d0 / q->values) * q->bytes;
}

static void sl_add(SpecList *sl, const char *name, uint32_t type, uint32_t nd, uint64_t d0, uint64_t d1, uint64_t d2)
{
  if (sl->n == sl->cap)
  {
    sl->cap = sl->cap ? sl->cap * 2 : 128;
    sl->s = realloc(sl->s, (size_t)sl->cap * sizeof *sl->s);
    sl->names = realloc(sl->names, (size_t)sl->cap * sizeof *sl->names);
    assert(sl->s && sl->names);
  }
  sl->names[sl->n] = strdup(name);
  assert(sl->names[sl->n]);
  Spec sp = {0};
  sp.name = sl->names[sl->n];
  sp.type = type;
  sp.n_dims = nd;
  sp.dims[0] = d0;
  sp.dims[1] = d1;
  sp.dims[2] = d2;
  sp.bytes = qbytes(type, d0, d1, d2);
  sl->s[sl->n++] = sp;
}

static void sl_add_blk(SpecList *sl, int l, const char *suffix, uint32_t type, uint32_t nd, uint64_t d0, uint64_t d1,
                       uint64_t d2)
{
  char nm[96];
  snprintf(nm, sizeof nm, "blk.%d.%s", l, suffix);
  sl_add(sl, nm, type, nd, d0, d1, d2);
}

static void sl_free(SpecList *sl)
{
  for (int i = 0; i < sl->n; i++)
    free(sl->names[i]);
  free(sl->names);
  free(sl->s);
}

typedef struct
{
  uint32_t n_layers, n_dense, n_embd, n_ff, n_vocab, ctx;
  uint32_t n_heads, n_kv_heads, head_dim, rope_dim;
  uint32_t n_experts, n_used, ff_exp, n_shexp, gating;
  float rms_eps, rope_base, expert_scale;
  bool norm_weights;
  uint32_t mat_type;
  uint32_t exp_type;
} Mc5Synth;

static Mc5Synth default_synth(void)
{
  return (Mc5Synth){
      .n_layers = 2,
      .n_dense = 1,
      .n_embd = 64,
      .n_ff = 128,
      .n_vocab = 64,
      .ctx = 1024,
      .n_heads = 2,
      .n_kv_heads = 1,
      .head_dim = 128,
      .rope_dim = 128,
      .n_experts = 4,
      .n_used = 2,
      .ff_exp = 64,
      .n_shexp = 1,
      .gating = 2,
      .rms_eps = 1e-6f,
      .rope_base = 5e6f,
      .expert_scale = 3.66f,
      .norm_weights = true,
      .mat_type = QTYPE_Q8_0,
      .exp_type = QTYPE_Q8_0,
  };
}

static Gguf *make_synth(const Mc5Synth *p, char *path, size_t plen)
{
  Buf kvs = {0};
  uint64_t n_kv = 0;
  kv_str(&kvs, &n_kv, "general.architecture", "minicpm5_moe");
  kv_u32(&kvs, &n_kv, ARCH "block_count", p->n_layers);
  kv_u32(&kvs, &n_kv, ARCH "embedding_length", p->n_embd);
  kv_u32(&kvs, &n_kv, ARCH "feed_forward_length", p->n_ff);
  kv_u32(&kvs, &n_kv, ARCH "context_length", p->ctx);
  kv_f32(&kvs, &n_kv, ARCH "attention.layer_norm_rms_epsilon", p->rms_eps);
  kv_u32(&kvs, &n_kv, ARCH "attention.head_count", p->n_heads);
  kv_u32(&kvs, &n_kv, ARCH "attention.head_count_kv", p->n_kv_heads);
  kv_u32(&kvs, &n_kv, ARCH "attention.key_length", p->head_dim);
  kv_u32(&kvs, &n_kv, ARCH "attention.value_length", p->head_dim);
  kv_u32(&kvs, &n_kv, ARCH "rope.dimension_count", p->rope_dim);
  kv_f32(&kvs, &n_kv, ARCH "rope.freq_base", p->rope_base);
  kv_u32(&kvs, &n_kv, ARCH "leading_dense_block_count", p->n_dense);
  kv_u32(&kvs, &n_kv, ARCH "expert_count", p->n_experts);
  kv_u32(&kvs, &n_kv, ARCH "expert_used_count", p->n_used);
  kv_u32(&kvs, &n_kv, ARCH "expert_feed_forward_length", p->ff_exp);
  kv_u32(&kvs, &n_kv, ARCH "expert_shared_count", p->n_shexp);
  kv_u32(&kvs, &n_kv, ARCH "expert_gating_func", p->gating);
  kv_bool(&kvs, &n_kv, ARCH "expert_weights_norm", p->norm_weights);
  kv_f32(&kvs, &n_kv, ARCH "expert_weights_scale", p->expert_scale);

  SpecList sl = {0};
  const uint64_t D = p->n_embd, V = p->n_vocab, FF = p->n_ff;
  const uint64_t Q = (uint64_t)p->n_heads * p->head_dim, KV = (uint64_t)p->n_kv_heads * p->head_dim;
  const uint64_t E = p->n_experts, FFE = p->ff_exp, SH = (uint64_t)p->ff_exp * p->n_shexp;
  /* Note: use QTYPE_Q8_0 for token_embd unless testing mat_type, and only emit tensors when dims are modest */
  sl_add(&sl, "token_embd.weight", QTYPE_Q8_0, 2, D, V, 0);
  sl_add(&sl, "output_norm.weight", QTYPE_F32, 1, D, 0, 0);
  sl_add(&sl, "output.weight", p->mat_type, 2, D, V, 0);
  for (uint32_t l = 0; l < p->n_layers; l++)
  {
    sl_add_blk(&sl, (int)l, "attn_norm.weight", QTYPE_F32, 1, D, 0, 0);
    sl_add_blk(&sl, (int)l, "attn_q.weight", p->mat_type, 2, D, Q, 0);
    sl_add_blk(&sl, (int)l, "attn_gate.weight", p->mat_type, 2, D, Q, 0);
    sl_add_blk(&sl, (int)l, "attn_k.weight", p->mat_type, 2, D, KV, 0);
    sl_add_blk(&sl, (int)l, "attn_v.weight", p->mat_type, 2, D, KV, 0);
    sl_add_blk(&sl, (int)l, "attn_output.weight", p->mat_type, 2, Q, D, 0);
    sl_add_blk(&sl, (int)l, "ffn_norm.weight", QTYPE_F32, 1, D, 0, 0);
    if (l < p->n_dense)
    {
      sl_add_blk(&sl, (int)l, "ffn_gate.weight", p->mat_type, 2, D, FF, 0);
      sl_add_blk(&sl, (int)l, "ffn_up.weight", p->mat_type, 2, D, FF, 0);
      sl_add_blk(&sl, (int)l, "ffn_down.weight", p->mat_type, 2, FF, D, 0);
    }
    else
    {
      sl_add_blk(&sl, (int)l, "ffn_gate_inp.weight", QTYPE_F32, 2, D, E, 0);
      sl_add_blk(&sl, (int)l, "exp_probs_b.bias", QTYPE_F32, 1, E, 0, 0);
      sl_add_blk(&sl, (int)l, "ffn_gate_exps.weight", p->exp_type, 3, D, FFE, E);
      sl_add_blk(&sl, (int)l, "ffn_up_exps.weight", p->exp_type, 3, D, FFE, E);
      sl_add_blk(&sl, (int)l, "ffn_down_exps.weight", p->exp_type, 3, FFE, D, E);
      sl_add_blk(&sl, (int)l, "ffn_gate_shexp.weight", p->mat_type, 2, D, SH, 0);
      sl_add_blk(&sl, (int)l, "ffn_up_shexp.weight", p->mat_type, 2, D, SH, 0);
      sl_add_blk(&sl, (int)l, "ffn_down_shexp.weight", p->mat_type, 2, SH, D, 0);
    }
  }

  Buf f = model(sl.s, sl.n, 32, 0, 0, &kvs, n_kv);
  char fname[64];
  snprintf(fname, sizeof fname, "test_mc5_geo_%d.gguf", (int)getpid());
  const char *pstr = write_file(fname, &f);
  snprintf(path, plen, "%s", pstr);
  free(kvs.b);
  free(f.b);
  sl_free(&sl);

  char err[OSMOS_ERR] = "";
  Gguf *g = gguf_create(path, err);
  if (!g)
  {
    fprintf(stderr, "make_synth gguf_create failed: %s\n", err);
    unlink(path);
    exit(1);
  }
  return g;
}

static GgufKv *kv_mut(Gguf *m, const char *key)
{
  GgufKv *k = (GgufKv *)gguf_kv(m, key);
  assert(k);
  return k;
}

static void expect_geo_refused(const Gguf *m, const char *what)
{
  Mc5Geometry geo;
  char err[OSMOS_ERR];
  strcpy(err, "stale error");
  const bool ok = mc5_geometry(m, &geo, err);
  if (ok || !err[0] || !strcmp(err, "stale error"))
  {
    fprintf(stderr, "FAIL geo %s: ok=%d err=\"%s\"\n", what, ok, err);
    exit(1);
  }
}

static void test_null_and_stale_err(const Gguf *valid)
{
  Mc5Geometry geo;
  char err[OSMOS_ERR];
  strcpy(err, "stale");
  assert(!mc5_geometry(NULL, &geo, err) && err[0] && strcmp(err, "stale") != 0);
  strcpy(err, "stale");
  assert(!mc5_geometry(valid, NULL, err) && err[0] && strcmp(err, "stale") != 0);
  /* valid call must clear stale err */
  strcpy(err, "stale");
  assert(mc5_geometry(valid, &geo, err) && err[0] == '\0');
  strcpy(err, "stale");
  assert(!mc5_weights_create(NULL, err) && err[0] && strcmp(err, "stale") != 0);
  printf("  NULL guards & osmos_clear(err) ok\n");
}

static void test_geo_bounds(Gguf *m)
{
  /* n_embd > OPS_RMS_ADD_MAX_DIM */
  {
    GgufKv *k = kv_mut(m, ARCH "embedding_length");
    uint64_t was = k->v.u;
    k->v.u = OPS_RMS_ADD_MAX_DIM + 32;
    expect_geo_refused(m, "n_embd > OPS_RMS_ADD_MAX_DIM");
    k->v.u = 48; /* not multiple of 32 */
    expect_geo_refused(m, "n_embd % 32 != 0");
    k->v.u = was;
  }
  /* ff_exp alignment & overflow with n_shexp */
  {
    GgufKv *k = kv_mut(m, ARCH "expert_feed_forward_length");
    GgufKv *ks = kv_mut(m, ARCH "expert_shared_count");
    uint64_t was = k->v.u, wass = ks->v.u;
    k->v.u = 48;
    expect_geo_refused(m, "ff_exp % 32 != 0");
    k->v.u = 1u << 20;
    ks->v.u = 1u << 20;
    expect_geo_refused(m, "ff_exp * n_shexp overflow");
    k->v.u = was;
    ks->v.u = wass;
  }
  /* n_ff alignment when n_dense > 0 */
  {
    GgufKv *k = kv_mut(m, ARCH "feed_forward_length");
    uint64_t was = k->v.u;
    k->v.u = 100; /* not multiple of 16 */
    expect_geo_refused(m, "n_ff % 16 != 0");
    k->v.u = was;
  }
  /* n_heads * head_dim int overflow */
  {
    GgufKv *kh = kv_mut(m, ARCH "attention.head_count");
    GgufKv *kkv = kv_mut(m, ARCH "attention.head_count_kv");
    uint64_t wh = kh->v.u, wkv = kkv->v.u;
    kh->v.u = 1u << 24;
    kkv->v.u = 1u << 24;
    expect_geo_refused(m, "n_heads * head_dim overflow");
    kh->v.u = wh;
    kkv->v.u = wkv;
  }
  /* context_length > OPS_ATTN_MAX_KEYS */
  {
    GgufKv *k = kv_mut(m, ARCH "context_length");
    uint64_t was = k->v.u;
    k->v.u = OPS_ATTN_MAX_KEYS + 1u;
    expect_geo_refused(m, "context_length > OPS_ATTN_MAX_KEYS");
    k->v.u = was;
  }
  /* rope_base <= 1, subnormal, NaN, Inf */
  {
    GgufKv *k = kv_mut(m, ARCH "rope.freq_base");
    double was = k->v.f;
    k->v.f = 0.5;
    expect_geo_refused(m, "rope_base <= 1.0");
    k->v.f = 1.0;
    expect_geo_refused(m, "rope_base == 1.0");
    k->v.f = 1e-44;
    expect_geo_refused(m, "rope_base subnormal");
    k->v.f = NAN;
    expect_geo_refused(m, "rope_base NaN");
    k->v.f = INFINITY;
    expect_geo_refused(m, "rope_base Inf");
    k->v.f = was;
  }
  /* rms_eps <= 0, NaN, Inf */
  {
    GgufKv *k = kv_mut(m, ARCH "attention.layer_norm_rms_epsilon");
    double was = k->v.f;
    k->v.f = 0.0;
    expect_geo_refused(m, "rms_eps == 0");
    k->v.f = -1e-6;
    expect_geo_refused(m, "rms_eps < 0");
    k->v.f = NAN;
    expect_geo_refused(m, "rms_eps NaN");
    k->v.f = INFINITY;
    expect_geo_refused(m, "rms_eps Inf");
    k->v.f = was;
  }
  /* expert_weights_scale NaN, Inf */
  {
    GgufKv *k = kv_mut(m, ARCH "expert_weights_scale");
    double was = k->v.f;
    k->v.f = NAN;
    expect_geo_refused(m, "expert_scale NaN");
    k->v.f = INFINITY;
    expect_geo_refused(m, "expert_scale Inf");
    k->v.f = was;
  }
  printf("  geo bounds, alignments, overflows, and float checks ok\n");
}

static void test_nvfp4_refused(void)
{
  char path[512];
  Mc5Synth s = default_synth();
  s.exp_type = QTYPE_NVFP4;
  Gguf *m = make_synth(&s, path, sizeof path);
  char err[OSMOS_ERR] = "";
  Mc5Weights *w = mc5_weights_create(m, err);
  if (w)
  {
    mc5_weights_destroy(w);
    gguf_destroy(m);
    unlink(path);
    fprintf(stderr, "FAIL: MC5 accepted QTYPE_NVFP4 experts without tensor scales\n");
    exit(1);
  }
  gguf_destroy(m);
  unlink(path);
  printf("  QTYPE_NVFP4 refusal ok (%s)\n", err);
}

static void test_dspark_index_safety(void)
{
  char ddir[256], binp[300], jsonp[300];
  snprintf(ddir, sizeof ddir, "/tmp/test_mc5_dspark_%d", (int)getpid());
  assert(mkdir(ddir, 0700) == 0);
  snprintf(binp, sizeof binp, "%s/dspark.bin", ddir);
  snprintf(jsonp, sizeof jsonp, "%s/dspark.json", ddir);

  /* 1. directory masquerading as dspark.bin MUST be refused */
  assert(mkdir(binp, 0700) == 0);
  FILE *f = fopen(jsonp, "wb");
  assert(f);
  fputs("{\"tensors\":[]}", f);
  fclose(f);
  char err[OSMOS_ERR] = "";
  DsparkIndex *idx = dspark_index(ddir, err);
  if (idx)
  {
    dspark_index_destroy(idx);
    fprintf(stderr, "FAIL: dspark_index accepted directory as dspark.bin\n");
    exit(1);
  }
  rmdir(binp);

  /* 2. internal osmos-only QType F8_E4M3 MUST be refused */
  f = fopen(binp, "wb");
  assert(f);
  uint8_t zeros[128] = {0};
  fwrite(zeros, 1, sizeof zeros, f);
  fclose(f);
  f = fopen(jsonp, "wb");
  assert(f);
  fputs("{\"tensors\":[[\"w\",\"F8_E4M3\",0,34,[1,32]]]}", f);
  fclose(f);
  idx = dspark_index(ddir, err);
  if (idx)
  {
    dspark_index_destroy(idx);
    fprintf(stderr, "FAIL: dspark_index accepted internal F8_E4M3 qtype\n");
    exit(1);
  }

  unlink(binp);
  unlink(jsonp);
  rmdir(ddir);
  printf("  dspark_index S_ISREG & internal qtype refusal ok\n");
}

int main(void)
{
  printf("[test_mc5_geo_safety] start\n");
  assert(mkdtemp(dir) != NULL);
  char path[512];
  Mc5Synth s = default_synth();
  Gguf *m = make_synth(&s, path, sizeof path);

  char err[OSMOS_ERR] = "";
  Mc5Weights *w = mc5_weights_create(m, err);
  if (!w)
  {
    fprintf(stderr, "FAIL: valid synthetic MC5 GGUF refused: %s\n", err);
    gguf_destroy(m);
    unlink(path);
    rmdir(dir);
    return 1;
  }
  mc5_weights_destroy(w);
  printf("  valid synthetic MC5 GGUF accepted ok\n");

  test_null_and_stale_err(m);
  test_geo_bounds(m);
  gguf_destroy(m);
  unlink(path);

  test_nvfp4_refused();
  test_dspark_index_safety();
  rmdir(dir);
  printf("[test_mc5_geo_safety] ok\n");
  return 0;
}
