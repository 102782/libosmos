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
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/model/gguf.h"
#include "osmos/q4x/forward.h"
#include "osmos/q4x/weights.h"
#include "osmos/run/engine.h"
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
  std::printf("[test_q4x_safety_gpu] ok\n");
  return 0;
}
