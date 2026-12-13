// Qwen4 (q4x) + shared dflash boundary safety, input validation, and SCOPE.md regression tests (H1-H11, K1-K8).
#include <hip/hip_runtime.h>
#include <unistd.h>

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

extern "C" {
#include "osmos/dflash/dflash_core.h"
#include "osmos/err.h"
#include "osmos/gpu/mm.h"
#include "osmos/mem/kv_pool.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/model/gguf.h"
#include "osmos/q4x/forward.h"
#include "osmos/q4x/weights.h"
#include "osmos/run/engine.h"
#include "../../src/q4x/q4x_impl.h"
void* oseq_impl(const OsmosSeq* s);
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

static void check_null_guards() {
  // H10 & H11h: NULL API guards must never crash
  CHECK(q4x_forward_recur_line(nullptr) != nullptr && q4x_forward_recur_line(nullptr)[0] == 0);
  CHECK(!q4x_vision(nullptr, nullptr));
  MropePos mp[2] = {};
  q4x_seq_positions(nullptr, 0, 2, mp);
  q4x_seq_positions(nullptr, 0, 2, nullptr);
  uint64_t a = 99, b = 99, c = 99, d = 99;
  double w = 99.0;
  q4x_forward_npu_stats(nullptr, &a, &b, &w, &c, &d);
  CHECK(a == 0 && b == 0 && w == 0.0 && c == 0 && d == 0);
  q4x_forward_npu_stats(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
  df_buffers_free(nullptr);
  std::printf("  H10/H11h NULL API guards: ok\n");
}

static void check_side_validation() {
  // K1: unvalidated Q4xX16 *side (cols==0, overflow==NULL, cols%16!=0) must be rejected before launching
  float* df = nullptr;
  void* dx16 = nullptr;
  int32_t* dovf = nullptr;
  CHECK(hipMalloc(&df, 4096 * sizeof(float)) == hipSuccess);
  CHECK(hipMalloc(&dx16, 4096 * 2) == hipSuccess);
  CHECK(hipMalloc(&dovf, sizeof(int32_t)) == hipSuccess);
  CHECK(hipMemset(df, 0, 4096 * sizeof(float)) == hipSuccess);
  CHECK(hipMemset(dovf, 0, sizeof(int32_t)) == hipSuccess);

  const Q4xX16 bad_cases[3] = {
      {dx16, dovf, 0, 0},     // cols == 0 (caused div0 / infinite loop)
      {dx16, nullptr, 64, 0}, // overflow == NULL
      {dx16, dovf, 20, 0},    // cols % 16 != 0
  };
  for (const Q4xX16& bad : bad_cases) {
    CHECK(!q4x_hc_norm(df, df, 1, 2, 32, 1e-6f, df, &bad, nullptr));
    CHECK(!q4x_scale_silu(df, 64, 0.5f, &bad, nullptr));
    CHECK(!q4x_hc_gated_mean(df, df, 1, 2, 32, df, &bad, nullptr));
    CHECK(!q4x_hc_combine_norm(df, df, df, 1, 2, 32, 0.5f, df, 1e-6f, df, &bad, nullptr));
    CHECK(!q4x_hc_norm_inject_t(df, df, df, 1, 2, 32, 0.5f, df, 1e-6f, df, &bad, 0, df, df, false, nullptr));
    CHECK(!q4x_gated_norm(df, df, df, 1, 1, 128, 1e-6f, df, &bad, nullptr));
    CHECK(!q4x_swiglu(df, df, 64, df, &bad, nullptr));
    Q4xDeltaNormRun dr = {df, df, df, df, df, df, df, 1, 0, 0};
    CHECK(!q4x_delta_fused_runs(&dr, 1, 1, 1, 128, 1e-6f, 2, true, df, &bad, nullptr));
  }
  CHECK(hipDeviceSynchronize() == hipSuccess);
  CHECK(hipFree(dovf) == hipSuccess);
  CHECK(hipFree(dx16) == hipSuccess);
  CHECK(hipFree(df) == hipSuccess);
  std::printf("  K1 Q4xX16 side validation: ok\n");
}

static void check_moe_tiles_fail_closed() {
  // K2: moe_tiles must fail-closed (zero cnt[] & set gidx[] = -1) on OOB expert ID even when t.fault == NULL
  const uint32_t n_tok = 2, k = 2, n = n_tok * k, n_exp = 8, dim = 64, ff = 64;
  Q4xExpertBounds bd{};
  q4x_expert_bounds(n, n_exp, &bd);
  int32_t *d_ids = nullptr, *d_cnt = nullptr, *d_gidx = nullptr, *d_hidx = nullptr, *d_where = nullptr,
          *d_off = nullptr;
  uint32_t *d_xg = nullptr, *d_yg = nullptr, *d_xd = nullptr, *d_yd = nullptr;
  const void** d_ptr = nullptr;
  void* dummy = nullptr;
  CHECK(hipMalloc(&d_ids, n * sizeof(int32_t)) == hipSuccess);
  CHECK(hipMalloc(&d_cnt, bd.entries * sizeof(int32_t)) == hipSuccess);
  CHECK(hipMalloc(&d_gidx, bd.slots * sizeof(int32_t)) == hipSuccess);
  CHECK(hipMalloc(&d_hidx, bd.slots * sizeof(int32_t)) == hipSuccess);
  CHECK(hipMalloc(&d_where, n * sizeof(int32_t)) == hipSuccess);
  CHECK(hipMalloc(&d_off, 3 * n_exp * sizeof(int32_t)) == hipSuccess);
  CHECK(hipMalloc(&d_xg, bd.entries * sizeof(uint32_t)) == hipSuccess);
  CHECK(hipMalloc(&d_yg, bd.entries * sizeof(uint32_t)) == hipSuccess);
  CHECK(hipMalloc(&d_xd, bd.entries * sizeof(uint32_t)) == hipSuccess);
  CHECK(hipMalloc(&d_yd, bd.entries * sizeof(uint32_t)) == hipSuccess);
  CHECK(hipMalloc(&d_ptr, Q4X_GROUP_TENSORS * bd.entries * sizeof(void*)) == hipSuccess);
  CHECK(hipMalloc(&dummy, 1024) == hipSuccess);

  // Mix one valid expert ID (0) with an OOB expert ID (999)
  const int32_t h_ids[4] = {0, 999, 1, -1};
  std::vector<int32_t> dirty_cnt(bd.entries, 77);
  std::vector<int32_t> dirty_gidx(bd.slots, 77);
  CHECK(hipMemcpy(d_ids, h_ids, sizeof(h_ids), hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemcpy(d_cnt, dirty_cnt.data(), bd.entries * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemcpy(d_gidx, dirty_gidx.data(), bd.slots * sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess);

  Q4xExpertTiles et{};
  for (int i = 0; i < Q4X_GROUP_TENSORS; i++) {
    et.base[i] = dummy;
    et.bytes[i] = 64;
    et.ptr[i] = d_ptr + (uint64_t) i * bd.entries;
  }
  et.cnt = d_cnt, et.gidx = d_gidx, et.hidx = d_hidx, et.where = d_where, et.off = d_off;
  et.xg = d_xg, et.yg = d_yg, et.xd = d_xd, et.yd = d_yd;
  et.fault = nullptr;  // critical: NULL fault must still trigger fail_zero()!

  CHECK(q4x_expert_tiles(d_ids, n, k, n_exp, dim, ff, &et, nullptr));
  CHECK(hipDeviceSynchronize() == hipSuccess);

  std::vector<int32_t> out_cnt(bd.entries), out_gidx(bd.slots);
  CHECK(hipMemcpy(out_cnt.data(), d_cnt, bd.entries * sizeof(int32_t), hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(hipMemcpy(out_gidx.data(), d_gidx, bd.slots * sizeof(int32_t), hipMemcpyDeviceToHost) == hipSuccess);
  for (int32_t v : out_cnt) CHECK(v == 0);
  for (int32_t v : out_gidx) CHECK(v == -1);

  CHECK(hipFree(dummy) == hipSuccess);
  CHECK(hipFree(d_ptr) == hipSuccess);
  CHECK(hipFree(d_yd) == hipSuccess);
  CHECK(hipFree(d_xd) == hipSuccess);
  CHECK(hipFree(d_yg) == hipSuccess);
  CHECK(hipFree(d_xg) == hipSuccess);
  CHECK(hipFree(d_off) == hipSuccess);
  CHECK(hipFree(d_where) == hipSuccess);
  CHECK(hipFree(d_hidx) == hipSuccess);
  CHECK(hipFree(d_gidx) == hipSuccess);
  CHECK(hipFree(d_cnt) == hipSuccess);
  CHECK(hipFree(d_ids) == hipSuccess);
  std::printf("  K2 moe_tiles fail-closed (fault == NULL): ok\n");
}

static void check_kernel_bounds_and_edge_cases() {
  float* df = nullptr;
  int32_t* di = nullptr;
  uint8_t* dk = nullptr;
  CHECK(hipMalloc(&df, 4096 * sizeof(float)) == hipSuccess);
  CHECK(hipMalloc(&di, 256 * sizeof(int32_t)) == hipSuccess);
  CHECK(hipMalloc(&dk, 4096) == hipSuccess);
  CHECK(hipMemset(df, 0, 4096 * sizeof(float)) == hipSuccess);
  CHECK(hipMemset(di, 0, 256 * sizeof(int32_t)) == hipSuccess);

  // K4: dim * 4 wrap in q4x_hc_norm_inject_t
  CHECK(!q4x_hc_norm_inject_t(df, df, df, 1, 2, 0x40000000u, 0.5f, df, 1e-6f, df, nullptr, 0, df, df, false, nullptr));

  // K4: q4x_df_conv missing !dim check
  CHECK(!q4x_df_conv(df, 1, 0, 16, df, df, 4, df, nullptr));

  // K4: q4x_df_topk missing vocab <= INT32_MAX check
  CHECK(!q4x_df_topk(df, 1, 0x80000001u, 4, df, di, nullptr));

  // K4 & K6: pos0 + n_tok overflow & +Inf base / post_softcap & bad rope axis
  Q4xRope rope{};
  CHECK(!q4x_rope(64, 32, (float) INFINITY, 1024, 1024, Q4X_THETA_GGML, &rope));
  CHECK(q4x_rope(64, 32, 10000.0f, 1024, 1024, Q4X_THETA_GGML, &rope));
  CHECK(!q4x_df_rope(df, 1, 1, 128, di, (float) INFINITY, nullptr));
  CHECK(!q4x_df_rope_from(df, 4, 1, 128, INT32_MAX - 1, 10000.0f, nullptr));
  CHECK(!q4x_df_select(df, di, 1, 4, df, 32, dk, dk, 16, 0, (float) INFINITY, di, nullptr));

  Q4xQkRun qkr = {df, df, df, nullptr, df, 4, INT32_MAX - 1, nullptr};
  CHECK(!q4x_qk_runs(&qkr, 1, 1, 1, Q4X_HEAD_DIM, &rope, nullptr, nullptr, 1e-6f, nullptr));

  Q4xRope bad_axis = rope;
  bad_axis.axis[0] = 3;  // OOB axis for mpos != NULL
  Q4xQkRun qkr_m = {df, df, df, nullptr, df, 1, 0, di};
  CHECK(!q4x_qk_runs(&qkr_m, 1, 1, 1, Q4X_HEAD_DIM, &bad_axis, nullptr, nullptr, 1e-6f, nullptr));

  Q4xIxQRun ixr = {df, df, 4, INT32_MAX - 1, nullptr};
  CHECK(!q4x_ix_q_runs(&ixr, 1, 1, &rope, df, 1e-6f, nullptr));

  // K7: q8_0_wave_store all-NaN parity with q8_0_block (both propagate NaN as f16 NaN scale, never swallowing NaN)
  {
    std::vector<float> nans(Q4X_HEAD_DIM, (float) NAN);
    CHECK(hipMemcpy(df, nans.data(), nans.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
    uint8_t *kc_wave = nullptr, *kc_blk = nullptr;
    const size_t rb = q4x_kv_row_bytes(Q4X_HEAD_DIM);
    CHECK(hipMalloc(&kc_wave, rb) == hipSuccess);
    CHECK(hipMalloc(&kc_blk, rb) == hipSuccess);
    CHECK(hipMemset(kc_wave, 0xaa, rb) == hipSuccess);
    CHECK(hipMemset(kc_blk, 0xaa, rb) == hipSuccess);
    Q4xQkKvRun run = {nullptr, df, nullptr, nullptr, nullptr, nullptr, kc_wave, nullptr, 1, 0, nullptr, 0, nullptr};
    CHECK(q4x_qk_kv_put_runs(&run, 1, 0, 1, Q4X_HEAD_DIM, &rope, nullptr, nullptr, 0.0f, nullptr));
    CHECK(q4x_kv_put(df, nullptr, 1, Q4X_HEAD_DIM, kc_blk, nullptr, nullptr));
    CHECK(hipDeviceSynchronize() == hipSuccess);
    std::vector<uint8_t> hw(rb), hb(rb);
    CHECK(hipMemcpy(hw.data(), kc_wave, rb, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(hb.data(), kc_blk, rb, hipMemcpyDeviceToHost) == hipSuccess);
    // Check every Q8_0 block header (2-byte f16 scale d) is NaN and matches q8_0_block bit-for-bit
    for (uint32_t b = 0; b < Q4X_HEAD_DIM / Q4X_KV_BLOCK; b++) {
      const uint16_t dw = (uint16_t) hw[b * Q4X_KV_BLOCK_BYTES] | ((uint16_t) hw[b * Q4X_KV_BLOCK_BYTES + 1] << 8);
      const uint16_t db = (uint16_t) hb[b * Q4X_KV_BLOCK_BYTES] | ((uint16_t) hb[b * Q4X_KV_BLOCK_BYTES + 1] << 8);
      CHECK((dw & 0x7FFFu) > 0x7C00u && dw == db);
    }
    CHECK(hipFree(kc_blk) == hipSuccess);
    CHECK(hipFree(kc_wave) == hipSuccess);
  }

  // H11a: ops_embed with negative token ID (-1 from NaN argmax) must NOT GPU-fault and must zero the row
  {
    const uint32_t dim = 256;
    uint8_t* tbl = nullptr;
    float* out = nullptr;
    CHECK(hipMalloc(&tbl, 4 * (dim / 32) * 34) == hipSuccess);
    CHECK(hipMalloc(&out, dim * sizeof(float)) == hipSuccess);
    CHECK(hipMemset(tbl, 0, 4 * (dim / 32) * 34) == hipSuccess);
    std::vector<float> sentinel(dim, 42.0f);
    CHECK(hipMemcpy(out, sentinel.data(), dim * sizeof(float), hipMemcpyHostToDevice) == hipSuccess);
    const int32_t neg_id = -1;
    CHECK(hipMemcpy(di, &neg_id, sizeof(int32_t), hipMemcpyHostToDevice) == hipSuccess);
    CHECK(ops_embed(8 /* Q8_0 */, tbl, dim, di, 1, 1, out, nullptr));
    CHECK(hipDeviceSynchronize() == hipSuccess);
    std::vector<float> got(dim);
    CHECK(hipMemcpy(got.data(), out, dim * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess);
    for (float v : got) CHECK(v == 0.0f);
    CHECK(hipFree(out) == hipSuccess);
    CHECK(hipFree(tbl) == hipSuccess);
  }

  CHECK(hipFree(dk) == hipSuccess);
  CHECK(hipFree(di) == hipSuccess);
  CHECK(hipFree(df) == hipSuccess);
  std::printf("  K4/K6/K7/H11a kernel bounds, all-NaN Q8_0, and negative ops_embed: ok\n");
}

static void check_model_backed() {
  const char* home = std::getenv("HOME");
  if (!home) return;
  const std::string model_path =
      std::string(home) + "/Models/qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf";
  const std::string engram_path =
      std::string(home) + "/Models/qwen4-35b-a3b/engram/Qwen4-35B-A3B-engram-BF16.gguf_file";
  if (access(model_path.c_str(), R_OK) || access(engram_path.c_str(), R_OK)) {
    std::printf("  model-backed checks skipped (no Qwen4 IQ3_XXS)\n");
    return;
  }
  char err[OSMOS_ERR] = "";
  Gguf* g = gguf_header(model_path.c_str(), err);
  CHECK(g);
  Gguf* tab = gguf_create(engram_path.c_str(), err);
  CHECK(tab);
  Q4xWeights* w = q4x_weights_create_with(g, tab, nullptr, err);
  CHECK(w);

  // H5: orphan recur.prompt_split with path == NULL refused
  {
    Q4xOptions o{};
    o.max_ctx = 512, o.max_tokens = 32, o.stream_ngram = true;
    o.recur.prompt_split = true;
    osmos_clear(err);
    CHECK(!q4x_forward_create_with(w, nullptr, &o, err) && std::strstr(err, "recur"));
  }
  // H6: specifying both kv_tokens and kv_bytes refused
  {
    Q4xOptions o{};
    o.max_ctx = 512, o.max_tokens = 32, o.stream_ngram = true;
    o.kv_tokens = 512, o.kv_bytes = 64ull << 20;
    osmos_clear(err);
    CHECK(!q4x_forward_create_with(w, nullptr, &o, err) && std::strstr(err, "kv"));
  }
  q4x_weights_destroy(w);
  gguf_destroy(tab);
  gguf_destroy(g);

  // H10: negative / NaN npu_share through Osmos engine must fail with "share", not silently default
  {
    OsmosFiles files = {model_path.c_str(), engram_path.c_str(), nullptr, nullptr};
    osmos_clear(err);
    OsmosModel* m = osmos_open(&files, err);
    CHECK(m);
    for (float bad_share : {-0.25f, (float) NAN}) {
      OsmosOptions o{};
      o.max_ctx = 512, o.max_tokens = 32, o.stream_ngram = true, o.budget = 0;
      o.npu = "/nonexistent_npu_dir", o.npu_share = bad_share;
      osmos_clear(err);
      CHECK(!osmos_create(m, &o, err) && std::strstr(err, "share"));
    }
    osmos_close(m);
  }
  std::printf("  H5/H6/H10 model-backed option validation: ok\n");
}

// q4x_mat_n over matrices of more than one type with b.x16 already holding x (ready: the DFlash2 core's fused conv
// leaves the f32 x stale): every matrix reads x16 - the same bits as from x itself
static void check_mat_n_mixed(Q4xForward* f) {
  const Gguf* g = f->w->model;
  const uint32_t D = (uint32_t)f->w->geo.n_embd, n = 8;
  const GgufTensor* t[3] = {};
  uint32_t rows[3] = {};
  int k = 0;
  for (uint64_t i = 0; i < g->n_tensors && k < 3; i++) {
    const GgufTensor* c = &g->tensors[i];
    const uint32_t r = (uint32_t)c->dims[1];
    if (c->n_dims != 2 || c->dims[0] != D || r > 4 * D || !q4x_dev(f, c) || !q4x_mm_takes(f, c, r, D, D, r)) continue;
    if (k == 1 && q4x_type(f, c) == q4x_type(f, t[0])) continue;
    t[k] = c, rows[k++] = r;
  }
  if (k < 3) {
    std::printf("  q4x_mat_n mixed types skipped (no three mm matrices of two types)\n");
    return;
  }
  std::vector<float> hx((size_t)n * D);
  for (size_t i = 0; i < hx.size(); i++) hx[i] = (float)((int)(i * 2654435761u % 2001) - 1000) / 1000.0f;
  float *x = nullptr, *stale = nullptr, *y[2][3] = {};
  CHECK(hipMalloc(&x, hx.size() * 4) == hipSuccess && hipMalloc(&stale, hx.size() * 4) == hipSuccess);
  CHECK(hipMemcpy(x, hx.data(), hx.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(hipMemset(stale, 0x7f, hx.size() * 4) == hipSuccess);
  for (int r = 0; r < 2; r++)
    for (int i = 0; i < 3; i++) CHECK(hipMalloc(&y[r][i], (size_t)n * rows[i] * 4) == hipSuccess);
  CHECK(q4x_mat_n(f, t, rows, y[0], rows, 3, D, x, D, n, false));
  CHECK(mm_x16(x, D, n, D, f->b.x16, f->b.overflow, f->st));
  CHECK(q4x_mat_n(f, t, rows, y[1], rows, 3, D, stale, D, n, true));
  CHECK(hipDeviceSynchronize() == hipSuccess);
  for (int i = 0; i < 3; i++) {
    std::vector<float> a((size_t)n * rows[i]), b(a.size());
    CHECK(hipMemcpy(a.data(), y[0][i], a.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(hipMemcpy(b.data(), y[1][i], b.size() * 4, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(std::memcmp(a.data(), b.data(), a.size() * 4) == 0);
    CHECK(hipFree(y[0][i]) == hipSuccess && hipFree(y[1][i]) == hipSuccess);
  }
  CHECK(hipFree(x) == hipSuccess && hipFree(stale) == hipSuccess);
  std::printf("  q4x_mat_n ready over types %u/%u/%u (%s ..): the x16's bits, not the stale x's: ok\n",
              q4x_type(f, t[0]), q4x_type(f, t[1]), q4x_type(f, t[2]), t[0]->name);
}

// Q4X_DF_DRAFT_LANES sequences drafted in one pass (N = 16 x 8 rows: the fused SwiGLU, the shortlist head's rows
// lane-major) each the bits of its draft alone
static void check_draft_lanes(Osmos* e) {
  constexpr uint32_t L = Q4X_DF_DRAFT_LANES, P = 64;
  char err[OSMOS_ERR] = "";
  OsmosSeq* s[L] = {};
  int32_t y[L] = {};
  std::vector<int32_t> prompt(P);
  for (uint32_t l = 0; l < L; l++) {
    CHECK((s[l] = oseq_create(e, err)));
    for (uint32_t i = 0; i < P; i++) prompt[i] = (int32_t)(1000 + (i * 73 + l * 977) % 50000);
    std::vector<OsmosSeq*> sv(P, s[l]);
    CHECK(osmos_read(e, sv.data(), prompt.data(), P, err) && oseq_seed(s[l], 0, (int32_t)P, err));
    CHECK(osmos_greedy(e, P - 1, 1, &y[l], err));
  }
  int32_t d_all[L][OSMOS_MAX_BLOCK] = {}, d_one[OSMOS_MAX_BLOCK] = {};
  float c_all[L][OSMOS_MAX_BLOCK] = {}, c_one[OSMOS_MAX_BLOCK] = {};
  int n_all[L] = {}, n_one = 0, differ = 0;
  CHECK(oseq_draft_all(s, y, L, 0.0f, 0.0f, d_all, c_all, n_all, err));
  for (uint32_t l = 0; l < L; l++) {
    CHECK(oseq_draft_all(&s[l], &y[l], 1, 0.0f, 0.0f, &d_one, &c_one, &n_one, err));
    CHECK(n_one == n_all[l] && n_one == (int)osmos_block(e));
    CHECK(std::memcmp(d_one, d_all[l], (size_t)n_one * 4) == 0 && std::memcmp(c_one, c_all[l], (size_t)n_one * 4) == 0);
    differ += l && std::memcmp(c_all[l], c_all[0], (size_t)n_one * 4) != 0;
  }
  CHECK(differ);  // the lanes' contexts differ, so a lane reading another's rows shows
  for (uint32_t l = 0; l < L; l++) oseq_destroy(s[l]);
  std::printf("  %u lanes drafted together == each alone (0-ULP): ok\n", L);
}

static void check_dflash_mark_ring() {
  const char* home = std::getenv("HOME");
  if (!home) return;
  const char* mv = std::getenv("OSMOS_TEST_QWEN4");
  const char* ev = std::getenv("OSMOS_TEST_QWEN4_ENGRAM");
  const char* dv = std::getenv("OSMOS_TEST_QWEN4_DFLASH2");
  std::string model_path = mv ? mv : std::string(home) + "/Models/qwen4/GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf";
  std::string engram_path = ev ? ev : std::string(home) + "/Models/osmos/qwen4-35b-a3b/Qwen4-35B-A3B-engram-BF16.gguf_file";
  std::string df_path = dv ? dv : std::string(home) + "/Models/qwen4-35b-a3b/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf";
  const char* engram_use = engram_path.c_str();
  if (access(model_path.c_str(), R_OK) || access(engram_path.c_str(), R_OK)) {
    model_path = std::string(home) + "/Models/qwen4-35b-a3b/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";
    engram_use = nullptr;
  }
  if (access(model_path.c_str(), R_OK) || access(df_path.c_str(), R_OK)) {
    std::printf("  DFlash2 mark_load ring preservation skipped (no Qwen4 + DFlash2)\n");
    return;
  }
  char err[OSMOS_ERR] = "";
  OsmosFiles files = {model_path.c_str(), engram_use, nullptr, nullptr};
  OsmosModel* m = osmos_open(&files, err);
  CHECK(m);
  OsmosOptions o{};
  o.max_ctx = 4096, o.max_tokens = 256, o.kv_tokens = 4096 + Q4X_DF_DRAFT_LANES * KV_PAGE_TOKENS, o.stream_ngram = true;
  o.budget = 24ull << 30;
  o.drafter = df_path.c_str();
  o.drafter_feature = "hc_mixed";
  Osmos* e = osmos_create(m, &o, err);
  if (!e) std::fprintf(stderr, "  dflash mark ring create: %s\n", err);
  CHECK(e && osmos_block(e) > 0);
  CHECK(osmos_seed_window(nullptr) == 0);
  CHECK(osmos_seed_window(e) == 2048);  // DFlash2's sliding window, not MTP's native_ctx (1M)
  OsmosSeq* s_ref = oseq_create(e, err);
  OsmosSeq* s_mk = oseq_create(e, err);
  CHECK(s_ref && s_mk);

  // Feed identical 128-token prompt into both sequences and seed [0, 128)
  const uint32_t P = 128;
  std::vector<int32_t> prompt(P);
  for (uint32_t i = 0; i < P; i++) prompt[i] = (int32_t)(1000 + (i * 73) % 50000);
  std::vector<OsmosSeq*> svec_ref(P, s_ref), svec_mk(P, s_mk);
  CHECK(osmos_read(e, svec_ref.data(), prompt.data(), P, err) && oseq_seed(s_ref, 0, (int32_t)P, err));
  int32_t y0 = -1;
  CHECK(osmos_greedy(e, P - 1, 1, &y0, err));
  CHECK(osmos_read(e, svec_mk.data(), prompt.data(), P, err) && oseq_seed(s_mk, 0, (int32_t)P, err));

  // Take mark at P=128 on s_mk, then advance & seed 16 tokens past the mark
  std::vector<uint8_t> mk(oseq_mark_bytes(s_mk));
  CHECK(!mk.empty() && oseq_mark_save(s_mk, mk.data(), mk.size(), err));
  int32_t cur = y0;
  for (int i = 0; i < 16; i++) {
    const int32_t at = oseq_position(s_mk);
    CHECK(osmos_batch(e, &s_mk, &cur, 1, err) && oseq_seed(s_mk, at, at + 1, err));
    CHECK(osmos_greedy(e, 0, 1, &cur, err));
  }
  CHECK(oseq_position(s_mk) == (int32_t)(P + 16));

  // Restore mark: DFlash2 ring slots [0, 128) must remain intact and yield 0-ULP identical drafts to s_ref
  CHECK(oseq_mark_load(s_mk, mk.data(), mk.size(), err));
  const Q4xSeq* q_mk = (const Q4xSeq*)oseq_impl(s_mk);
  CHECK(q_mk->df.lo == 0 && q_mk->df.pos == (int32_t)P && oseq_draft_ready(s_mk));

  int32_t d_ref[OSMOS_MAX_BLOCK] = {}, d_mk[OSMOS_MAX_BLOCK] = {}, d_wiped[OSMOS_MAX_BLOCK] = {};
  float c_ref[OSMOS_MAX_BLOCK] = {}, c_mk[OSMOS_MAX_BLOCK] = {}, c_wiped[OSMOS_MAX_BLOCK] = {};
  int n_ref = 0, n_mk = 0, n_wiped = 0;
  // Use 0.0 confidence floor so all 7 drafts & confidences are emitted and compared bit-for-bit
  CHECK(oseq_draft_all(&s_ref, &y0, 1, 0.0f, 0.0f, &d_ref, &c_ref, &n_ref, err));
  CHECK(oseq_draft_all(&s_mk, &y0, 1, 0.0f, 0.0f, &d_mk, &c_mk, &n_mk, err));
  CHECK(n_ref == (int)osmos_block(e) && n_mk == n_ref);
  CHECK(std::memcmp(d_ref, d_mk, (size_t)n_ref * sizeof(int32_t)) == 0);
  CHECK(std::memcmp(c_ref, c_mk, (size_t)n_ref * sizeof(float)) == 0);
  for (int i = 0; i < n_ref; i++) CHECK(d_ref[i] >= 0 && d_ref[i] < Q4X_DF_VOCAB);
  // High special-token anchor (>= Q4X_DF_VOCAB, e.g. </think> = 248069) must still index full selector table
  {
    const int32_t y_hi = 248069;
    int32_t d_hi[OSMOS_MAX_BLOCK] = {};
    float c_hi[OSMOS_MAX_BLOCK] = {};
    int n_hi = 0;
    CHECK(oseq_draft_all(&s_ref, &y_hi, 1, 0.0f, 0.0f, &d_hi, &c_hi, &n_hi, err));
    CHECK(n_hi == n_ref);
    for (int i = 0; i < n_hi; i++) CHECK(d_hi[i] >= 0 && d_hi[i] < Q4X_DF_VOCAB);
  }

  // Loading the same mark a second time (stale df_gen after prior rewind) must fail closed (reset ring)
  CHECK(oseq_mark_load(s_mk, mk.data(), mk.size(), err));
  CHECK(q_mk->df.lo == (int32_t)P && q_mk->df.pos == (int32_t)P);
  // Mutation check: with the ring wiped (no context), drafter confidences differ from the preserved-ring run
  CHECK(oseq_draft_all(&s_mk, &y0, 1, 0.0f, 0.0f, &d_wiped, &c_wiped, &n_wiped, err));
  CHECK(n_wiped == n_ref && std::memcmp(c_ref, c_wiped, (size_t)n_ref * sizeof(float)) != 0);

  // Explicit rollback past seeded tokens invalidates earlier marks taken before the rollback
  CHECK(oseq_reset(s_mk, err));
  std::vector<OsmosSeq*> svec64(64, s_mk);
  CHECK(osmos_read(e, svec64.data(), prompt.data(), 64, err) && oseq_seed(s_mk, 0, 64, err));
  CHECK(oseq_mark_save(s_mk, mk.data(), mk.size(), err));
  CHECK(oseq_rollback(s_mk, 4));
  std::vector<int32_t> alt(8, 2048);
  std::vector<OsmosSeq*> svec8(8, s_mk);
  CHECK(osmos_batch(e, svec8.data(), alt.data(), 8, err) && oseq_seed(s_mk, 60, 68, err));
  CHECK(oseq_mark_load(s_mk, mk.data(), mk.size(), err));
  CHECK(q_mk->df.lo == 64 && q_mk->df.pos == 64);

  check_mat_n_mixed(q_mk->f);
  oseq_destroy(s_mk);
  oseq_destroy(s_ref);
  check_draft_lanes(e);
  osmos_destroy(e);
  // Inline MTP keeps full native_ctx seed window; no drafter returns 0
  {
    OsmosOptions om{};
    om.max_ctx = 512, om.max_tokens = 32, om.kv_tokens = 512, om.stream_ngram = true, om.budget = 24ull << 30;
    om.drafter = "inline";
    Osmos* em = osmos_create(m, &om, err);
    CHECK(em && osmos_seed_window(em) == osmos_facts(m).native_ctx);
    osmos_destroy(em);
  }
  osmos_close(m);
  std::printf("  DFlash2 mark_load ring preservation, seed_window (2048 vs MTP 1M), & stale-lineage: ok (%d drafts 0-ULP identical)\n", n_ref);
}

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::printf("[test_q4x_safety_gpu] start\n");
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || !ndev) {
    std::printf("[test_q4x_safety_gpu] skipped: no GPU\n");
    return 77;
  }
  check_null_guards();
  check_side_validation();
  check_moe_tiles_fail_closed();
  check_kernel_bounds_and_edge_cases();
  check_model_backed();
  check_dflash_mark_ring();
  std::printf("[test_q4x_safety_gpu] ok\n");
  return 0;
}
