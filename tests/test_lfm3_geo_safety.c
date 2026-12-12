/* Self-contained synthetic GGUF host safety tests for LFM3 with zero external model files. */
#include <assert.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "gguf_writer.h"
#include "osmos/err.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/lfm3/forward.h"
#include "osmos/model/gguf.h"
#include "osmos/model/qtype.h"

#define ARCH "lfm3."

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

static void kv_i32_arr(Buf *b, uint64_t *n, const char *k, const int32_t *v, uint64_t cnt)
{
  str(b, k);
  u32(b, GGUF_ARRAY);
  u32(b, GGUF_INT32);
  u64(b, cnt);
  put(b, v, (size_t)cnt * 4);
  (*n)++;
}

static void kv_bool_arr(Buf *b, uint64_t *n, const char *k, const uint8_t *v, uint64_t cnt)
{
  str(b, k);
  u32(b, GGUF_ARRAY);
  u32(b, GGUF_BOOL);
  u64(b, cnt);
  put(b, v, (size_t)cnt);
  (*n)++;
}

typedef struct
{
  Spec *s;
  char **names;
  int n, cap;
} SpecList;

static uint64_t qbytes(uint32_t type, uint64_t d0, uint64_t d1)
{
  const uint64_t rows = d1 ? d1 : 1;
  const QTypeInfo *q = qtype_info(type);
  assert(q && (d0 % q->values) == 0);
  return rows * (d0 / q->values) * q->bytes;
}

static void sl_add(SpecList *sl, const char *name, uint32_t type, uint32_t nd, uint64_t d0, uint64_t d1)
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
  sp.bytes = qbytes(type, d0, d1);
  sl->s[sl->n++] = sp;
}

static void sl_add_blk(SpecList *sl, int l, const char *suffix, uint32_t type, uint32_t nd, uint64_t d0, uint64_t d1)
{
  char nm[96];
  snprintf(nm, sizeof nm, "blk.%d.%s", l, suffix);
  sl_add(sl, nm, type, nd, d0, d1);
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
  uint32_t n_layers, n_embd, n_ff, n_vocab, ctx;
  uint32_t n_heads, n_kv_heads, head_dim, window, conv_taps;
  float rms_eps, rope_base, rope_base_swa;
  uint32_t mat_type, mat_type_first;
  float rope_tail_val;
} Lfm3Synth;

static Lfm3Synth default_synth(void)
{
  return (Lfm3Synth){
      .n_layers = 3,
      .n_embd = 64,
      .n_ff = 128,
      .n_vocab = 64,
      .ctx = 1024,
      .n_heads = 2,
      .n_kv_heads = 1,
      .head_dim = LFM3_HEAD_DIM,
      .window = 16,
      .conv_taps = 4,
      .rms_eps = 1e-5f,
      .rope_base = 1e6f,
      .rope_base_swa = 1e4f,
      .mat_type = QTYPE_Q8_0,
      .mat_type_first = QTYPE_Q8_0,
      .rope_tail_val = 1e30f,
  };
}

static Gguf *make_synth(const Lfm3Synth *p, char *path, size_t plen)
{
  Buf kvs = {0};
  uint64_t n_kv = 0;
  kv_str(&kvs, &n_kv, "general.architecture", "lfm3");
  kv_u32(&kvs, &n_kv, ARCH "block_count", p->n_layers);
  kv_u32(&kvs, &n_kv, ARCH "embedding_length", p->n_embd);
  kv_u32(&kvs, &n_kv, ARCH "feed_forward_length", p->n_ff);
  kv_u32(&kvs, &n_kv, ARCH "context_length", p->ctx);
  kv_f32(&kvs, &n_kv, ARCH "attention.layer_norm_rms_epsilon", p->rms_eps);
  kv_u32(&kvs, &n_kv, ARCH "attention.head_count", p->n_heads);
  kv_u32(&kvs, &n_kv, ARCH "attention.key_length", p->head_dim);
  kv_u32(&kvs, &n_kv, ARCH "attention.value_length", p->head_dim);
  kv_u32(&kvs, &n_kv, ARCH "rope.dimension_count", p->head_dim);
  kv_f32(&kvs, &n_kv, ARCH "rope.freq_base", p->rope_base);
  kv_f32(&kvs, &n_kv, ARCH "rope.freq_base_swa", p->rope_base_swa);
  kv_u32(&kvs, &n_kv, ARCH "attention.sliding_window", p->window);
  kv_u32(&kvs, &n_kv, ARCH "shortconv.l_cache", p->conv_taps);

  /* Layer 0: CONV, Layer 1: FULL, Layer 2: SLIDING */
  int32_t kv_arr[3] = {0, (int32_t)p->n_kv_heads, (int32_t)p->n_kv_heads};
  uint8_t swa_arr[3] = {0, 0, 1};
  kv_i32_arr(&kvs, &n_kv, ARCH "attention.head_count_kv", kv_arr, p->n_layers);
  kv_bool_arr(&kvs, &n_kv, ARCH "attention.sliding_window_pattern", swa_arr, p->n_layers);

  SpecList sl = {0};
  const uint64_t D = p->n_embd, V = p->n_vocab, FF = p->n_ff, HD = p->head_dim;
  const uint64_t Q = (uint64_t)p->n_heads * HD, KV = (uint64_t)p->n_kv_heads * HD;

  sl_add(&sl, "token_embd.weight", QTYPE_BF16, 2, D, V);
  sl_add(&sl, "output_norm.weight", QTYPE_F32, 1, D, 0);
  sl_add(&sl, "rope_freqs.weight", QTYPE_F32, 1, HD / 2, 0);

  for (uint32_t l = 0; l < p->n_layers; l++)
  {
    const uint32_t mt0 = (l == 0) ? p->mat_type_first : p->mat_type;
    sl_add_blk(&sl, (int)l, "attn_norm.weight", QTYPE_F32, 1, D, 0);
    sl_add_blk(&sl, (int)l, "post_attention_norm.weight", QTYPE_F32, 1, D, 0);
    sl_add_blk(&sl, (int)l, "ffn_norm.weight", QTYPE_F32, 1, D, 0);
    sl_add_blk(&sl, (int)l, "post_ffw_norm.weight", QTYPE_F32, 1, D, 0);
    sl_add_blk(&sl, (int)l, "ffn_gate.weight", mt0, 2, D, FF);
    sl_add_blk(&sl, (int)l, "ffn_up.weight", p->mat_type, 2, D, FF);
    sl_add_blk(&sl, (int)l, "ffn_down.weight", p->mat_type, 2, FF, D);
    if (l == 0)
    {
      sl_add_blk(&sl, (int)l, "shortconv.in_proj.weight", p->mat_type, 2, D, 3 * D);
      sl_add_blk(&sl, (int)l, "shortconv.conv.weight", QTYPE_F32, 2, p->conv_taps, D);
      sl_add_blk(&sl, (int)l, "shortconv.out_proj.weight", p->mat_type, 2, D, D);
    }
    else
    {
      sl_add_blk(&sl, (int)l, "attn_q.weight", p->mat_type, 2, D, Q);
      sl_add_blk(&sl, (int)l, "attn_k.weight", p->mat_type, 2, D, KV);
      sl_add_blk(&sl, (int)l, "attn_v.weight", p->mat_type, 2, D, KV);
      sl_add_blk(&sl, (int)l, "attn_q_norm.weight", QTYPE_F32, 1, HD, 0);
      sl_add_blk(&sl, (int)l, "attn_k_norm.weight", QTYPE_F32, 1, HD, 0);
      sl_add_blk(&sl, (int)l, "attn_gate.weight", p->mat_type, 2, D, p->n_heads);
      sl_add_blk(&sl, (int)l, "attn_output.weight", p->mat_type, 2, Q, D);
    }
  }

  Buf f = model(sl.s, sl.n, 32, 0, 0, &kvs, n_kv);
  char fname[64];
  static int seq = 0;
  snprintf(fname, sizeof fname, "test_lfm3_geo_%d_%d.gguf", (int)getpid(), seq++);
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
  /* Populate rope_freqs.weight with real floats: 32 rotated (1.0f), 32 unrotated (rope_tail_val) */
  const GgufTensor *rf = gguf_tensor(g, "rope_freqs.weight");
  assert(rf);
  float vals[LFM3_HEAD_DIM / 2];
  for (int i = 0; i < 32; i++)
    vals[i] = 1.0f;
  for (int i = 32; i < LFM3_HEAD_DIM / 2; i++)
    vals[i] = p->rope_tail_val;
  FILE *fp = fopen(path, "r+b");
  assert(fp);
  assert(fseek(fp, (long)rf->offset, SEEK_SET) == 0);
  assert(fwrite(vals, sizeof(float), LFM3_HEAD_DIM / 2, fp) == LFM3_HEAD_DIM / 2);
  fclose(fp);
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
  Lfm3Geometry geo;
  char err[OSMOS_ERR];
  strcpy(err, "stale error");
  const bool ok = lfm3_geometry(m, &geo, err);
  if (ok || !err[0] || !strcmp(err, "stale error"))
  {
    fprintf(stderr, "FAIL geo %s: ok=%d err=\"%s\"\n", what, ok, err);
    exit(1);
  }
}

static void expect_weights_refused(const Gguf *m, const char *what)
{
  char err[OSMOS_ERR];
  strcpy(err, "stale error");
  Lfm3Weights *w = lfm3_weights_create(m, err);
  if (w || !err[0] || !strcmp(err, "stale error"))
  {
    if (w)
      lfm3_weights_destroy(w);
    fprintf(stderr, "FAIL weights %s: w=%p err=\"%s\"\n", what, (void *)w, err);
    exit(1);
  }
}

static void test_null_and_stale_err(const Gguf *valid)
{
  Lfm3Geometry geo;
  char err[OSMOS_ERR];
  strcpy(err, "stale");
  assert(!lfm3_geometry(NULL, &geo, err) && err[0] && strcmp(err, "stale") != 0);
  strcpy(err, "stale");
  assert(!lfm3_geometry(valid, NULL, err) && err[0] && strcmp(err, "stale") != 0);
  /* valid call must clear stale err */
  strcpy(err, "stale");
  assert(lfm3_geometry(valid, &geo, err) && err[0] == '\0');
  strcpy(err, "stale");
  assert(!lfm3_weights_create(NULL, err) && err[0] && strcmp(err, "stale") != 0);
  strcpy(err, "stale");
  Lfm3Weights *w = lfm3_weights_create(valid, err);
  assert(w && err[0] == '\0');
  lfm3_weights_destroy(w);
  printf("  NULL guards & osmos_clear(err) ok\n");
}

static void test_geo_bounds(Gguf *m)
{
  /* negative kv[l] MUST be refused (previously passed modulo/GQA checks and wrapped uint64_t!) */
  {
    GgufKv *k = kv_mut(m, ARCH "attention.head_count_kv");
    int32_t *items = k->v.items;
    int32_t w1 = items[1], w2 = items[2];
    items[1] = -1;
    items[2] = -1;
    expect_geo_refused(m, "negative head_count_kv");
    items[1] = w1;
    items[2] = w2;
  }
  /* GQA > 8 (apart=true kernel max is 8, not Q4X_GQA_MAX=16) MUST be refused */
  {
    GgufKv *kh = kv_mut(m, ARCH "attention.head_count");
    uint64_t wh = kh->v.u;
    kh->v.u = 16; /* kv=1 -> G=16 > 8 */
    expect_geo_refused(m, "GQA > 8 (apart max)");
    kh->v.u = 3; /* kv=1 -> G=3 not in {1,2,4,6,8} */
    expect_geo_refused(m, "unsupported GQA G=3");
    kh->v.u = wh;
  }
  /* n_heads * head_dim signed int overflow */
  {
    GgufKv *kh = kv_mut(m, ARCH "attention.head_count");
    GgufKv *kkv = kv_mut(m, ARCH "attention.head_count_kv");
    int32_t *items = kkv->v.items;
    uint64_t wh = kh->v.u;
    int32_t w1 = items[1], w2 = items[2];
    kh->v.u = 1u << 24;
    items[1] = 1 << 24;
    items[2] = 1 << 24;
    expect_geo_refused(m, "n_heads * head_dim int overflow");
    kh->v.u = wh;
    items[1] = w1;
    items[2] = w2;
  }
  /* n_embd > OPS_RMS_ADD_MAX_DIM and n_embd % 32 != 0 */
  {
    GgufKv *k = kv_mut(m, ARCH "embedding_length");
    uint64_t was = k->v.u;
    k->v.u = OPS_RMS_ADD_MAX_DIM + 32;
    expect_geo_refused(m, "n_embd > OPS_RMS_ADD_MAX_DIM");
    k->v.u = 48;
    expect_geo_refused(m, "n_embd % 32 != 0");
    k->v.u = was;
  }
  /* n_ff % 32 != 0 (ffn_down has cols == n_ff; Q4_0/Q8_0/mm require % 32) */
  {
    GgufKv *k = kv_mut(m, ARCH "feed_forward_length");
    uint64_t was = k->v.u;
    k->v.u = 100;
    expect_geo_refused(m, "n_ff % 32 != 0");
    k->v.u = was;
  }
  /* conv_taps == 1 MUST be refused (kernel rejects taps < 2) */
  {
    GgufKv *k = kv_mut(m, ARCH "shortconv.l_cache");
    uint64_t was = k->v.u;
    k->v.u = 1;
    expect_geo_refused(m, "conv_taps == 1");
    k->v.u = was;
  }
  /* context_length > OPS_ATTN_MAX_KEYS */
  {
    GgufKv *k = kv_mut(m, ARCH "context_length");
    uint64_t was = k->v.u;
    k->v.u = OPS_ATTN_MAX_KEYS + 1u;
    expect_geo_refused(m, "context_length > OPS_ATTN_MAX_KEYS");
    k->v.u = was;
  }
  /* rope_base & rope_base_swa <= 1, subnormal, NaN, Inf */
  {
    const char *keys[2] = {ARCH "rope.freq_base", ARCH "rope.freq_base_swa"};
    for (int i = 0; i < 2; i++)
    {
      GgufKv *k = kv_mut(m, keys[i]);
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
  }
  /* rms_eps <= 0, NaN, Inf */
  {
    GgufKv *k = kv_mut(m, ARCH "attention.layer_norm_rms_epsilon");
    double was = k->v.f;
    k->v.f = 0.0;
    expect_geo_refused(m, "rms_eps == 0");
    k->v.f = -1e-5;
    expect_geo_refused(m, "rms_eps < 0");
    k->v.f = NAN;
    expect_geo_refused(m, "rms_eps NaN");
    k->v.f = INFINITY;
    expect_geo_refused(m, "rms_eps Inf");
    k->v.f = was;
  }
  /* token_embd.weight bad dims must refuse WITH non-empty err */
  {
    GgufTensor *e = (GgufTensor *)gguf_tensor(m, "token_embd.weight");
    assert(e);
    uint32_t old_nd = e->n_dims;
    uint64_t old_d0 = e->dims[0], old_d1 = e->dims[1];
    e->n_dims = 1;
    expect_weights_refused(m, "token_embd n_dims != 2");
    e->n_dims = old_nd;
    e->dims[0] = old_d0 / 2;
    expect_weights_refused(m, "token_embd dims[0] != D");
    e->dims[0] = old_d0;
    e->dims[1] = (uint64_t)INT32_MAX + 1ull;
    expect_weights_refused(m, "token_embd dims[1] > INT32_MAX");
    e->dims[1] = old_d1;
  }
  printf("  geo bounds, GQA, overflows, float & token_embd checks ok\n");
}

static void test_matrix_and_rope_safety(void)
{
  char path[512];
  /* 1. QTYPE_F32 == 0 heterogeneous matrix trick: first matrix F32, rest Q8_0 MUST be refused */
  {
    Lfm3Synth s = default_synth();
    s.mat_type_first = QTYPE_F32;
    s.mat_type = QTYPE_Q8_0;
    Gguf *m = make_synth(&s, path, sizeof path);
    expect_weights_refused(m, "F32 first matrix mixed with Q8_0");
    gguf_destroy(m);
    unlink(path);
  }
  /* 2. QTYPE_NVFP4 without scales MUST be refused */
  {
    Lfm3Synth s = default_synth();
    s.mat_type_first = QTYPE_NVFP4;
    s.mat_type = QTYPE_NVFP4;
    Gguf *m = make_synth(&s, path, sizeof path);
    expect_weights_refused(m, "QTYPE_NVFP4 without scales");
    gguf_destroy(m);
    unlink(path);
  }
  /* 3. rope_freqs.weight containing INFINITY or NaN in unrotated tail MUST be refused */
  {
    Lfm3Synth s = default_synth();
    s.rope_tail_val = INFINITY;
    Gguf *m = make_synth(&s, path, sizeof path);
    expect_weights_refused(m, "rope_freqs INFINITY tail");
    gguf_destroy(m);
    unlink(path);
  }
  {
    Lfm3Synth s = default_synth();
    s.rope_tail_val = NAN;
    Gguf *m = make_synth(&s, path, sizeof path);
    expect_weights_refused(m, "rope_freqs NaN tail");
    gguf_destroy(m);
    unlink(path);
  }
  printf("  heterogeneous F32, NVFP4, and rope_freqs Inf/NaN refusal ok\n");
}

static void test_stages_parse(void)
{
  Lfm3Stage t[LFM3_MAX_STAGES];
  uint32_t n = 0;
  assert(lfm3_stages_parse("0:1,4096:2,8192:4", t, &n) && n == 3);
  assert(t[0].from == 0 && t[0].factor == 1 && t[2].from == 8192 && t[2].factor == 4);
  assert(!lfm3_stages_parse("", t, &n));
  assert(!lfm3_stages_parse(NULL, t, &n));
  assert(!lfm3_stages_parse("0:1,", t, &n));
  assert(!lfm3_stages_parse("0:1,abc:2", t, &n));
  assert(!lfm3_stages_parse("4294967296:1", t, &n));
  assert(!lfm3_stages_parse("0:1,1:1,2:1,3:1,4:1,5:1,6:1,7:1,8:1", t, &n));
  printf("  lfm3_stages_parse boundary checks ok\n");
}

int main(void)
{
  printf("[test_lfm3_geo_safety] start\n");
  assert(mkdtemp(dir) != NULL);
  char path[512];
  Lfm3Synth s = default_synth();
  Gguf *m = make_synth(&s, path, sizeof path);

  char err[OSMOS_ERR] = "";
  Lfm3Weights *w = lfm3_weights_create(m, err);
  if (!w)
  {
    fprintf(stderr, "FAIL: valid synthetic LFM3 GGUF refused: %s\n", err);
    gguf_destroy(m);
    unlink(path);
    rmdir(dir);
    return 1;
  }
  assert(w->geo.rope_pairs == 32);
  lfm3_weights_destroy(w);
  printf("  valid synthetic LFM3 GGUF accepted ok\n");

  test_null_and_stale_err(m);
  test_geo_bounds(m);
  gguf_destroy(m);
  unlink(path);

  test_matrix_and_rope_safety();
  test_stages_parse();
  rmdir(dir);
  printf("[test_lfm3_geo_safety] ok\n");
  return 0;
}
