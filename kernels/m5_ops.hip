// Mistral 5 elementwise, Wide Residual, Clamped Squared-ReLU, LayerNorm, and Normalized-Sigmoid Router kernels
// (include/osmos/gpu/m5_ops.h): fixed tree reduction orders, -ffp-contract=off, <= 48 KB LDS
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

#include "block.h"
#include "lane.h"
#include "launch.h"
#include "port.h"
#include "round.h"
#include "x16side.h"

extern "C" {
#include "osmos/gpu/m5_ops.h"
}

namespace {

using launches::ok;
using launches::st;

constexpr uint32_t kThreads = 256;
constexpr uint32_t kMaxStreams = 8;
constexpr uint32_t kRegCols = 16;  // caches up to 16 * 256 = 4096 dims in registers (avoids 2nd DRAM pass over R!)

// ---- Wide Residual ----

__global__ __launch_bounds__(kThreads) void wide_init_kernel(const float* x, float* R, uint32_t n, uint32_t S,
                                                             uint32_t D) {
  const uint64_t total = (uint64_t) n * S * D;
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= total) return;
  const uint32_t d = (uint32_t) (i % D);
  const uint32_t t = (uint32_t) (i / ((uint64_t) S * D));
  R[i] = x[(uint64_t) t * D + d];
}

__global__ __launch_bounds__(kThreads) void wide_read_norm_kernel(const float* R, const float* r1, const float* g1,
                                                                  const float* r2, const float* g2, float eps,
                                                                  uint32_t S, uint32_t D, float* out1, Q4xX16 side1,
                                                                  float* out2, Q4xX16 side2) {
  __shared__ float lds[kThreads];
  __shared__ float a1[kMaxStreams], a2[kMaxStreams];
  const uint32_t t = blockIdx.x, tid = threadIdx.x;
  if (tid < S) {
    a1[tid] = sigmoid(r1[tid]);
    if (r2) a2[tid] = sigmoid(r2[tid]);
  }
  __syncthreads();

  const float* Rt = R + (uint64_t) t * S * D;
  float reg1[kRegCols], reg2[kRegCols];
  const bool cached = D <= kRegCols * kThreads;
  float ss1 = 0.0f, ss2 = 0.0f;
  for (uint32_t j = 0, d = tid; d < D; j++, d += kThreads) {
    float m1 = 0.0f, m2 = 0.0f;
    for (uint32_t s = 0; s < S; s++) {
      const float v = Rt[(uint64_t) s * D + d];
      m1 = fmaf(a1[s], v, m1);
      if (r2) m2 = fmaf(a2[s], v, m2);
    }
    if (cached) {
      reg1[j] = m1;
      if (r2) reg2[j] = m2;
    }
    ss1 = fmaf(m1, m1, ss1);
    if (r2) ss2 = fmaf(m2, m2, ss2);
  }
  const float inv1 = rsqrtf(block_sum<kThreads>(ss1, lds) / (float) D + eps);
  const float inv2 = r2 ? rsqrtf(block_sum<kThreads>(ss2, lds) / (float) D + eps) : 0.0f;
  for (uint32_t j = 0, d = tid; d < D; j++, d += kThreads) {
    float m1 = 0.0f, m2 = 0.0f;
    if (cached) {
      m1 = reg1[j];
      if (r2) m2 = reg2[j];
    } else {
      for (uint32_t s = 0; s < S; s++) {
        const float v = Rt[(uint64_t) s * D + d];
        m1 = fmaf(a1[s], v, m1);
        if (r2) m2 = fmaf(a2[s], v, m2);
      }
    }
    const float y1 = m1 * inv1 * g1[d];
    if (out1) out1[(uint64_t) t * D + d] = y1;
    x16_side_rc(side1, t, d, y1);
    if (r2) {
      const float y2 = m2 * inv2 * g2[d];
      if (out2) out2[(uint64_t) t * D + d] = y2;
      x16_side_rc(side2, t, d, y2);
    }
  }
}

__global__ __launch_bounds__(kThreads) void wide_write_read_norm_kernel(
    float* R, const float* u, const float* extra_u, const float* wl, const float* rl, float max_forget, const float* r1,
    const float* g1, const float* r2, const float* g2, float eps, uint32_t S, uint32_t D, float* out1, Q4xX16 side1,
    float* out2, Q4xX16 side2) {
  __shared__ float lds[kThreads];
  __shared__ float ws[kMaxStreams], rhos[kMaxStreams], a1[kMaxStreams], a2[kMaxStreams];
  const uint32_t t = blockIdx.x, tid = threadIdx.x;
  if (tid < S) {
    ws[tid] = 2.0f * sigmoid(wl[tid]);
    rhos[tid] = 1.0f - max_forget * sigmoid(-rl[tid]);
    a1[tid] = sigmoid(r1[tid]);
    if (r2) a2[tid] = sigmoid(r2[tid]);
  }
  __syncthreads();

  float* Rt = R + (uint64_t) t * S * D;
  const uint64_t ubase = (uint64_t) t * D;
  float reg1[kRegCols], reg2[kRegCols];
  const bool cached = D <= kRegCols * kThreads;
  float ss1 = 0.0f, ss2 = 0.0f;
  for (uint32_t j = 0, d = tid; d < D; j++, d += kThreads) {
    const float upd = extra_u ? (u[ubase + d] + extra_u[ubase + d]) : u[ubase + d];
    float m1 = 0.0f, m2 = 0.0f;
    for (uint32_t s = 0; s < S; s++) {
      const uint64_t off = (uint64_t) s * D + d;
      const float rn = fmaf(upd, ws[s], Rt[off] * rhos[s]);
      Rt[off] = rn;
      m1 = fmaf(a1[s], rn, m1);
      if (r2) m2 = fmaf(a2[s], rn, m2);
    }
    if (cached) {
      reg1[j] = m1;
      if (r2) reg2[j] = m2;
    }
    ss1 = fmaf(m1, m1, ss1);
    if (r2) ss2 = fmaf(m2, m2, ss2);
  }
  const float inv1 = rsqrtf(block_sum<kThreads>(ss1, lds) / (float) D + eps);
  const float inv2 = r2 ? rsqrtf(block_sum<kThreads>(ss2, lds) / (float) D + eps) : 0.0f;
  for (uint32_t j = 0, d = tid; d < D; j++, d += kThreads) {
    float m1 = 0.0f, m2 = 0.0f;
    if (cached) {
      m1 = reg1[j];
      if (r2) m2 = reg2[j];
    } else {
      for (uint32_t s = 0; s < S; s++) {
        const float rn = Rt[(uint64_t) s * D + d];
        m1 = fmaf(a1[s], rn, m1);
        if (r2) m2 = fmaf(a2[s], rn, m2);
      }
    }
    const float y1 = m1 * inv1 * g1[d];
    if (out1) out1[ubase + d] = y1;
    x16_side_rc(side1, t, d, y1);
    if (r2) {
      const float y2 = m2 * inv2 * g2[d];
      if (out2) out2[ubase + d] = y2;
      x16_side_rc(side2, t, d, y2);
    }
  }
}

__global__ __launch_bounds__(kThreads) void wide_write_kernel(float* R, const float* u, const float* extra_u,
                                                              const float* wl, const float* rl, float max_forget,
                                                              uint32_t n, uint32_t S, uint32_t D) {
  __shared__ float ws[kMaxStreams], rhos[kMaxStreams];
  const uint32_t tid = threadIdx.x;
  if (tid < S) {
    ws[tid] = 2.0f * sigmoid(wl[tid]);
    rhos[tid] = 1.0f - max_forget * sigmoid(-rl[tid]);
  }
  __syncthreads();
  const uint64_t idx = (uint64_t) blockIdx.x * kThreads + tid;
  const uint64_t total = (uint64_t) n * D;
  if (idx >= total) return;
  const uint32_t t = (uint32_t) (idx / D), d = (uint32_t) (idx % D);
  const float upd = extra_u ? (u[idx] + extra_u[idx]) : u[idx];
  float* Rt = R + (uint64_t) t * S * D;
  for (uint32_t s = 0; s < S; s++) {
    const uint64_t off = (uint64_t) s * D + d;
    Rt[off] = fmaf(upd, ws[s], Rt[off] * rhos[s]);
  }
}

// ---- Clamped Squared-ReLU ----

__device__ inline float clamped_relu2_val(float x, float clamp_scale, float inv_clamp) {
  const float c = clamp_scale * tanhf(x * inv_clamp);
  const float r = c > 0.0f ? c : 0.0f;
  return r * r;
}

__global__ __launch_bounds__(kThreads) void clamped_relu2_kernel(const float* x, uint32_t n, uint32_t cols,
                                                                 float clamp_scale, float inv_clamp, const float* scale,
                                                                 float* y, Q4xX16 side) {
  const uint64_t idx = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  const uint64_t total = (uint64_t) n * cols;
  if (idx >= total) return;
  const uint32_t r = (uint32_t) (idx / cols);
  float v = clamped_relu2_val(x[idx], clamp_scale, inv_clamp);
  if (scale) v *= scale[r];
  if (y) y[idx] = v;
  if (side.x16) x16_side_rc(side, r, (uint32_t) (idx % cols), v);
}

// Fused clamped_relu2 + Q8_0 block quantization (32 values per block = 1 warp = 32 lanes)
__global__ __launch_bounds__(kThreads) void clamped_relu2_q8_kernel(const float* x, uint32_t rows, uint32_t cols,
                                                                    uint32_t xs, float clamp_scale, float inv_clamp,
                                                                    const float* scale, int8_t* q, float* d) {
  const uint32_t nb = cols / LANE_Q8_VALUES;
  const uint32_t warp_id = (blockIdx.x * (kThreads / 32u)) + (threadIdx.x >> 5);
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t total_blocks = (uint64_t) rows * nb;
  if (warp_id >= total_blocks) return;
  const uint32_t r = warp_id / nb, b = warp_id % nb;
  const uint32_t col = b * LANE_Q8_VALUES + lane;
  float v = clamped_relu2_val(x[(uint64_t) r * xs + col], clamp_scale, inv_clamp);
  if (scale) v *= scale[r];
  const float amax = rnd::wave_amax(fabsf(v));
  const float inv = lane_q8_inv(amax);
  const float sc = inv > 0.0f ? amax / LANE_Q8_MAX : 0.0f;
  q[(uint64_t) r * cols + col] = (int8_t) (int) rintf(v * inv);
  if (lane == 0u) d[(uint64_t) r * nb + b] = sc;
}

// Fused clamped_relu2 * scale gathered by idx[0..slots) directly into tiled f16 x16 (prefill MXFP4 MoE)
__global__ __launch_bounds__(kThreads) void clamped_relu2_x16_rows_kernel(const float* __restrict__ u, uint32_t cols,
                                                                          float clamp_scale, float inv_clamp,
                                                                          const float* __restrict__ scale,
                                                                          const int32_t* __restrict__ idx,
                                                                          uint32_t slots, _Float16* __restrict__ x16,
                                                                          int32_t* overflow) {
  const uint64_t o = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  const uint64_t tile = (uint64_t) mm::kTile * cols;
  const uint32_t in = (uint32_t) (o % tile), frag = in % mm::kFrag;
  const uint32_t t = (uint32_t) (o / tile) * mm::kTile + frag / mm::kTile;
  const uint32_t pad = (slots + mm::kTile - 1u) / mm::kTile * mm::kTile;
  if (t >= pad) return;
  const uint32_t c = in / mm::kFrag * mm::kTile + frag % mm::kTile;
  const int32_t r = t < slots ? idx[t] : -1;
  float val = 0.0f;
  if (r >= 0) {
    val = clamped_relu2_val(u[(uint64_t) r * cols + c], clamp_scale, inv_clamp);
    if (scale) val *= scale[r];
  }
  if (!(fabsf(val) <= mm::kF16Max)) atomicOr(overflow, 1);
  osmos_keep(val);
  x16[o] = (_Float16) val;
}

// ---- LayerNorm ----

__global__ __launch_bounds__(kThreads) void layernorm_kernel(const float* x, const float* w, const float* b, float eps,
                                                             uint32_t D, bool bf16_round, float* y, Q4xX16 side) {
  __shared__ float lds[kThreads];
  const uint32_t t = blockIdx.x, tid = threadIdx.x;
  const float* row = x + (uint64_t) t * D;
  float sum = 0.0f;
  for (uint32_t d = tid; d < D; d += kThreads) sum += row[d];
  const float mean = block_sum<kThreads>(sum, lds) / (float) D;
  float var_s = 0.0f;
  for (uint32_t d = tid; d < D; d += kThreads) {
    const float diff = row[d] - mean;
    var_s = fmaf(diff, diff, var_s);
  }
  const float inv = rsqrtf(block_sum<kThreads>(var_s, lds) / (float) D + eps);
  for (uint32_t d = tid; d < D; d += kThreads) {
    float v = fmaf((row[d] - mean) * inv, w[d], b[d]);
    if (bf16_round) v = rnd::bf16_round(v);
    if (y) y[(uint64_t) t * D + d] = v;
    x16_side_rc(side, t, d, v);
  }
}

// ---- Normalized-Sigmoid Top-K Router (exact moe.py:sigmoid_bias_routing, tie-break lowest expert id) ----

__global__ __launch_bounds__(kThreads) void route_sigmoid_kernel(const float* logits, const float* bias, uint32_t E,
                                                                 uint32_t K, float scale, int32_t* out_ids,
                                                                 float* out_w) {
  __shared__ float ldv[kThreads];
  __shared__ int ldi[kThreads];
  __shared__ float top_scores[64];
  __shared__ int32_t top_ids[64];
  const uint32_t t = blockIdx.x, tid = threadIdx.x;
  const float* row = logits + (uint64_t) t * E;

  // Iterative argmax K times (K=10, E=512: only 2 elements per thread -> tiny registers, exact lowest-id tie-break)
  // Cache each thread's local keys/scores in registers (supports up to E <= 256 * 16 = 4096)
  float lkey[16], lscore[16];
  uint32_t cnt = 0;
  for (uint32_t e = tid; e < E; e += kThreads) {
    const float sc = sigmoid(row[e]);
    lscore[cnt] = sc;
    lkey[cnt] = pick_key(sc + bias[e]);
    cnt++;
  }
  for (uint32_t k = 0; k < K; k++) {
    float bv = -INFINITY;
    int bi = INT32_MAX;
    for (uint32_t j = 0; j < cnt; j++) {
      const float kv = lkey[j];
      const int eid = (int) (tid + j * kThreads);
      if (kv > bv || (kv == bv && eid < bi)) bv = kv, bi = eid;
    }
    const int best = block_argmax<kThreads>(&bv, bi, ldv, ldi);
    if (tid == 0) top_ids[k] = best;
    for (uint32_t j = 0; j < cnt; j++) {
      if ((int) (tid + j * kThreads) == best) {
        top_scores[k] = lscore[j];
        lkey[j] = -INFINITY;
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    float sum = 0.0f;
    for (uint32_t k = 0; k < K; k++) sum += top_scores[k];
    const float inv = sum > 0.0f ? scale / sum : 0.0f;
    for (uint32_t k = 0; k < K; k++) {
      out_ids[(uint64_t) t * K + k] = top_ids[k];
      out_w[(uint64_t) t * K + k] = top_scores[k] * inv;
    }
  }
}

__global__ __launch_bounds__(kThreads) void scatter_f32_kernel(float* dst, const float* src, const int32_t* idx,
                                                               uint32_t n) {
  const uint32_t i = blockIdx.x * kThreads + threadIdx.x;
  if (i < n) dst[idx[i]] = src[i];
}

__global__ __launch_bounds__(kThreads) void embed_overwrite_kernel(float* x, uint32_t t0, const float* rows,
                                                                   uint32_t n_rows, uint32_t D) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  const uint64_t total = (uint64_t) n_rows * D;
  if (i >= total) return;
  x[(uint64_t) t0 * D + i] = rows[i];
}

__global__ __launch_bounds__(kThreads) void concat2_kernel(const float* a, const float* b, uint32_t n, uint32_t D,
                                                           float* out, Q4xX16 side) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  const uint32_t D2 = 2u * D;
  const uint64_t total = (uint64_t) n * D2;
  if (i >= total) return;
  const uint32_t t = (uint32_t) (i / D2), c = (uint32_t) (i % D2);
  const float v = c < D ? a[(uint64_t) t * D + c] : b[(uint64_t) t * D + (c - D)];
  if (out) out[i] = v;
  if (side.x16) x16_side_rc(side, t, c, v);
}

}  // namespace

extern "C" bool m5_wide_init(const float* x, float* R, uint32_t n, uint32_t streams, uint32_t dim, void* stream) {
  if (!x || !R || !n || !streams || streams > kMaxStreams || !dim) return false;
  const uint64_t total = (uint64_t) n * streams * dim;
  wide_init_kernel<<<(uint32_t) ((total + kThreads - 1) / kThreads), kThreads, 0, st(stream)>>>(x, R, n, streams, dim);
  return ok();
}

extern "C" bool m5_wide_read_norm(const float* R, const float* read_logit, const float* gamma, float eps, uint32_t n,
                                  uint32_t streams, uint32_t dim, float* out, const Q4xX16* side, void* stream) {
  if (!R || !read_logit || !gamma || !n || !streams || streams > kMaxStreams || !dim ||
      (!out && (!side || !side->x16)) || !side_ok(side))
    return false;
  wide_read_norm_kernel<<<n, kThreads, 0, st(stream)>>>(R, read_logit, gamma, nullptr, nullptr, eps, streams, dim, out,
                                                        side_of(side), nullptr, side_of(nullptr));
  return ok();
}

extern "C" bool m5_wide_read_norm2(const float* R, const float* r1, const float* g1, const float* r2, const float* g2,
                                   float eps, uint32_t n, uint32_t streams, uint32_t dim, float* out1,
                                   const Q4xX16* side1, float* out2, const Q4xX16* side2, void* stream) {
  if (!R || !r1 || !g1 || !r2 || !g2 || !n || !streams || streams > kMaxStreams || !dim ||
      (!out1 && (!side1 || !side1->x16)) || (!out2 && (!side2 || !side2->x16)) || !side_ok(side1) || !side_ok(side2))
    return false;
  wide_read_norm_kernel<<<n, kThreads, 0, st(stream)>>>(R, r1, g1, r2, g2, eps, streams, dim, out1, side_of(side1),
                                                        out2, side_of(side2));
  return ok();
}

extern "C" bool m5_wide_write(float* R, const float* u, const float* extra_u, const float* write_logit,
                              const float* ret_logit, float max_forget, uint32_t n, uint32_t streams, uint32_t dim,
                              void* stream) {
  if (!R || !u || !write_logit || !ret_logit || !n || !streams || streams > kMaxStreams || !dim) return false;
  const uint64_t total = (uint64_t) n * dim;
  wide_write_kernel<<<(uint32_t) ((total + kThreads - 1) / kThreads), kThreads, 0, st(stream)>>>(
      R, u, extra_u, write_logit, ret_logit, max_forget, n, streams, dim);
  return ok();
}

extern "C" bool m5_wide_write_read_norm(float* R, const float* u, const float* extra_u, const float* write_logit,
                                        const float* ret_logit, float max_forget, const float* r1, const float* g1,
                                        const float* r2, const float* g2, float eps, uint32_t n, uint32_t streams,
                                        uint32_t dim, float* out1, const Q4xX16* side1, float* out2,
                                        const Q4xX16* side2, void* stream) {
  if (!R || !u || !write_logit || !ret_logit || !r1 || !g1 || !n || !streams || streams > kMaxStreams || !dim ||
      (!out1 && (!side1 || !side1->x16)) || !side_ok(side1) || !side_ok(side2))
    return false;
  if (r2 && (!g2 || (!out2 && (!side2 || !side2->x16)))) return false;
  wide_write_read_norm_kernel<<<n, kThreads, 0, st(stream)>>>(R, u, extra_u, write_logit, ret_logit, max_forget, r1, g1,
                                                              r2, g2, eps, streams, dim, out1, side_of(side1), out2,
                                                              side_of(side2));
  return ok();
}

extern "C" bool m5_clamped_relu2(const float* x, uint32_t n, uint32_t cols, float clamp_scale, const float* scale,
                                 float* y, const Q4xX16* side, void* stream) {
  if (!x || !n || !cols || !(clamp_scale > 0.0f) || (!y && (!side || !side->x16)) || !side_ok(side)) return false;
  const uint64_t total = (uint64_t) n * cols;
  clamped_relu2_kernel<<<(uint32_t) ((total + kThreads - 1) / kThreads), kThreads, 0, st(stream)>>>(
      x, n, cols, clamp_scale, 1.0f / clamp_scale, scale, y, side_of(side));
  return ok();
}

extern "C" bool m5_clamped_relu2_q8(const float* x, uint32_t rows, uint32_t cols, uint32_t xs, float clamp_scale,
                                    const float* scale, int8_t* q, float* d, void* stream) {
  if (!x || !q || !d || !rows || !cols || (cols % LANE_Q8_VALUES) != 0 || xs < cols || !(clamp_scale > 0.0f))
    return false;
  const uint64_t total_blocks = (uint64_t) rows * (cols / LANE_Q8_VALUES);
  const uint32_t warps_per_blk = kThreads / 32u;
  clamped_relu2_q8_kernel<<<(uint32_t) ((total_blocks + warps_per_blk - 1) / warps_per_blk), kThreads, 0, st(stream)>>>(
      x, rows, cols, xs, clamp_scale, 1.0f / clamp_scale, scale, q, d);
  return ok();
}

extern "C" bool m5_clamped_relu2_x16_rows(const float* u, uint32_t cols, float clamp_scale, const float* scale,
                                          const int32_t* idx, uint32_t slots, void* x16, int32_t* overflow,
                                          void* stream) {
  if (!u || !idx || !x16 || !overflow || !slots || !cols || (cols % mm::kTile) != 0 || !(clamp_scale > 0.0f))
    return false;
  const uint64_t pad = ((uint64_t) slots + mm::kTile - 1u) / mm::kTile * mm::kTile;
  const uint64_t total = pad * cols;
  if (!launches::grid_ok(total)) return false;
  clamped_relu2_x16_rows_kernel<<<(uint32_t) ((total + kThreads - 1u) / kThreads), kThreads, 0, st(stream)>>>(
      u, cols, clamp_scale, 1.0f / clamp_scale, scale, idx, slots, (_Float16*) x16, overflow);
  return ok();
}

extern "C" bool m5_layernorm(const float* x, const float* w, const float* b, float eps, uint32_t n, uint32_t dim,
                             bool bf16_round, float* y, const Q4xX16* side, void* stream) {
  if (!x || !w || !b || !n || !dim || (!y && (!side || !side->x16)) || !side_ok(side)) return false;
  layernorm_kernel<<<n, kThreads, 0, st(stream)>>>(x, w, b, eps, dim, bf16_round, y, side_of(side));
  return ok();
}

extern "C" bool m5_route_sigmoid(const float* logits, const float* bias, uint32_t n, uint32_t n_experts, uint32_t topk,
                                 float routed_scale, int32_t* out_ids, float* out_w, void* stream) {
  if (!logits || !bias || !out_ids || !out_w || !n || !n_experts || n_experts > 4096 || !topk || topk > 64 ||
      topk > n_experts)
    return false;
  route_sigmoid_kernel<<<n, kThreads, 0, st(stream)>>>(logits, bias, n_experts, topk, routed_scale, out_ids, out_w);
  return ok();
}

extern "C" bool m5_scatter_f32(float* dst, const float* src, const int32_t* idx, uint32_t n, void* stream) {
  if (!dst || !src || !idx || !n) return false;
  scatter_f32_kernel<<<(n + kThreads - 1u) / kThreads, kThreads, 0, st(stream)>>>(dst, src, idx, n);
  return ok();
}

extern "C" bool m5_embed_overwrite(float* x, uint32_t t0, const float* rows, uint32_t n_rows, uint32_t dim,
                                   void* stream) {
  if (!x || !rows || !n_rows || !dim) return false;
  const uint64_t total = (uint64_t) n_rows * dim;
  embed_overwrite_kernel<<<(uint32_t) ((total + kThreads - 1) / kThreads), kThreads, 0, st(stream)>>>(x, t0, rows,
                                                                                                      n_rows, dim);
  return ok();
}

extern "C" bool m5_concat2(const float* a, const float* b, uint32_t n, uint32_t dim, float* out, const Q4xX16* side,
                           void* stream) {
  if (!a || !b || !n || !dim || (!out && (!side || !side->x16)) || !side_ok(side)) return false;
  const uint64_t total = (uint64_t) n * (2u * dim);
  concat2_kernel<<<(uint32_t) ((total + kThreads - 1) / kThreads), kThreads, 0, st(stream)>>>(a, b, n, dim, out,
                                                                                              side_of(side));
  return ok();
}
