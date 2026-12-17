// LFM3's own steps (include/osmos/gpu/lfm3_ops.h)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

#include "block.h"
#include "launch.h"
#include "paged.h"
#include "port.h"
#include "rope.h"
#include "x16.h"

extern "C" {
#include "osmos/gpu/lfm3_ops.h"
#include "osmos/gpu/mm.h"
}

namespace {

using launches::ok;
using launches::st;

constexpr uint32_t kThreads = 256, kConvSmallThreads = 64, kRun = 8, kConvVecChunk = 32;

// Branchless 32-bit ring wrap for t < 0 (1 <= -t <= slots, cur < slots) — avoids software 64-bit div on RDNA3
__device__ inline uint32_t ring_back(uint32_t cur, uint32_t d, uint32_t slots) {
  return cur >= d ? cur - d : cur + (slots - d);
}

// u = B * x of token t (its in_proj row: B, C, x), or from the flat circular row ring (t < 0: row (cur + slots + t) % slots)
__device__ inline float u_at_ring(const float* bcx, const float* ring, uint32_t dim, int64_t t, uint32_t cur,
                                  uint32_t slots, uint32_t c) {
  if (t < 0) return ring[(uint64_t) ring_back(cur, (uint32_t) (-t), slots) * dim + c];
  const float* r = bcx + (uint64_t) t * 3 * dim;
  return r[c] * r[2 * dim + c];
}

__device__ inline float4 u_at4_ring(const float4* bcx4, const float4* ring4, uint32_t d4, int64_t t, uint32_t cur,
                                    uint32_t slots, uint32_t c4) {
  if (t < 0) return ring4[(uint64_t) ring_back(cur, (uint32_t) (-t), slots) * d4 + c4];
  const float4* r = bcx4 + (uint64_t) t * 3 * d4;
  const float4 b = r[c4], x = r[2u * d4 + c4];
  return make_float4(b.x * x.x, b.y * x.y, b.z * x.z, b.w * x.w);
}

template <uint32_t N>
struct ConvBatch {
  Lfm3ConvRun r[N];
};

// single-token decode across m sequences at once: 64 threads/block (32 blocks at D=2048 S=1 for high CU fill),
// reads h history rows + coalesced w[k * dim + c], computes conv output, and writes 1 new row u into ring[cur]
template <int TAPS, uint32_t N, bool HAS_X16>
__global__ __launch_bounds__(kConvSmallThreads) void conv1_runs_kernel(ConvBatch<N> b, uint32_t dim,
                                                                       const float* __restrict__ w, uint32_t slots,
                                                                       Q4xX16 side) {
  const uint32_t c = blockIdx.x * kConvSmallThreads + threadIdx.x;
  if (c >= dim) return;
  const Lfm3ConvRun& run = b.r[blockIdx.y];
  constexpr uint32_t h = TAPS - 1;
  float win[TAPS];
  uint32_t idx = ring_back(run.cur, h, slots);
#pragma unroll
  for (uint32_t k = 0; k < h; k++) {
    win[k] = run.ring[(uint64_t) idx * dim + c];
    if (++idx == slots) idx = 0u;
  }
  win[h] = run.bcx[c] * run.bcx[2 * dim + c];
  float s = 0.0f;
#pragma unroll
  for (int k = 0; k < TAPS; k++) s += w[(uint64_t) k * dim + c] * win[k];
  const float ov = run.bcx[dim + c] * s;
  if (run.out) run.out[c] = ov;
  if constexpr (HAS_X16) mm::x16_put((_Float16*) side.x16, side.row0 + run.x16_row0, c, side.cols, ov, side.overflow);
  run.ring[(uint64_t) run.cur * dim + c] = win[h];
}

// Multi-token verify / short runs (max_tok <= kRun): fuses flat ring writes directly using win[] already in registers
// (-13 launches per verify step, 1 row written per token instead of h, coalesced w[k * dim + c])
template <int TAPS, uint32_t N, bool HAS_X16>
__global__ __launch_bounds__(kConvSmallThreads) void conv_small_runs_kernel(ConvBatch<N> b, uint32_t dim,
                                                                            const float* __restrict__ w,
                                                                            uint32_t slots, Q4xX16 side) {
  const uint32_t c = blockIdx.x * kConvSmallThreads + threadIdx.x;
  if (c >= dim) return;
  const Lfm3ConvRun& run = b.r[blockIdx.y];
  constexpr uint32_t h = TAPS - 1;
  float wk[TAPS];
#pragma unroll
  for (int k = 0; k < TAPS; k++) wk[k] = w[(uint64_t) k * dim + c];
  float win[kRun + h];
#pragma unroll
  for (uint32_t i = 0; i < kRun + h; i++) {
    const int64_t t = (int64_t) i - (int64_t) h;
    win[i] = t < (int64_t) run.n_tok ? u_at_ring(run.bcx, run.ring, dim, t, run.cur, slots, c) : 0.0f;
  }
#pragma unroll
  for (uint32_t r = 0; r < kRun; r++) {
    if (r >= run.n_tok) break;
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < TAPS; k++) s += wk[k] * win[r + k];
    const float ov = run.bcx[(uint64_t) r * 3 * dim + dim + c] * s;
    if (run.out) run.out[(uint64_t) r * dim + c] = ov;
    if constexpr (HAS_X16)
      mm::x16_put((_Float16*) side.x16, side.row0 + run.x16_row0 + r, c, side.cols, ov, side.overflow);
  }
  const uint32_t keep = run.n_tok < slots ? run.n_tok : slots;
  const uint32_t t0 = run.n_tok - keep;
  uint32_t widx = run.cur + (t0 >= slots ? t0 % slots : t0);
  if (widx >= slots) widx -= slots;
  for (uint32_t t = t0; t < run.n_tok; t++) {
    run.ring[(uint64_t) widx * dim + c] = win[h + t];
    if (++widx == slots) widx = 0u;
  }
}

// Vectorized float4 prefill shortconv with sliding register window and coalesced float4 transposed weights w[k][c4]
template <int TAPS, uint32_t N, bool HAS_X16>
__global__ __launch_bounds__(kThreads) void conv_runs_vec4_kernel(ConvBatch<N> b, uint32_t dim,
                                                                  const float* __restrict__ w, uint32_t slots,
                                                                  Q4xX16 side) {
  const uint32_t d4 = dim >> 2;
  const uint32_t c4 = blockIdx.x * kThreads + threadIdx.x;
  if (c4 >= d4) return;
  const Lfm3ConvRun& run = b.r[blockIdx.z];
  constexpr uint32_t h = TAPS - 1;
  const uint32_t c0 = c4 << 2;
  const float4* __restrict__ bcx4 = (const float4*) run.bcx;
  const float4* __restrict__ ring4 = (const float4*) run.ring;
  const float4* __restrict__ w4 = (const float4*) w;
  float4* __restrict__ out4 = (float4*) run.out;
  float4 wk[TAPS];
#pragma unroll
  for (int k = 0; k < TAPS; k++) wk[k] = w4[(uint64_t) k * d4 + c4];
  const uint32_t xrow0 = HAS_X16 ? (side.row0 + run.x16_row0) : 0u;
  for (uint64_t t0 = (uint64_t) blockIdx.y * kConvVecChunk; t0 < run.n_tok;
       t0 += (uint64_t) gridDim.y * kConvVecChunk) {
    float4 win[TAPS];
#pragma unroll
    for (uint32_t k = 0; k < h; k++) {
      const int64_t src_t = (int64_t) t0 + (int64_t) k - (int64_t) h;
      win[k] = u_at4_ring(bcx4, ring4, d4, src_t, run.cur, slots, c4);
    }
    const uint64_t t1 = t0 + kConvVecChunk < run.n_tok ? t0 + kConvVecChunk : run.n_tok;
    for (uint64_t t = t0; t < t1; t++) {
      const float4* r4 = bcx4 + t * 3 * d4;
      const float4 bv = r4[c4], cv = r4[d4 + c4], xv = r4[2u * d4 + c4];
      win[h] = make_float4(bv.x * xv.x, bv.y * xv.y, bv.z * xv.z, bv.w * xv.w);
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
      for (int k = 0; k < TAPS; k++) {
        s0 += wk[k].x * win[k].x;
        s1 += wk[k].y * win[k].y;
        s2 += wk[k].z * win[k].z;
        s3 += wk[k].w * win[k].w;
      }
      const float4 ov = make_float4(cv.x * s0, cv.y * s1, cv.z * s2, cv.w * s3);
      if (out4) out4[t * d4 + c4] = ov;
      if constexpr (HAS_X16) mm::x16_put4((_Float16*) side.x16, xrow0 + (uint32_t) t, c0, side.cols, ov, side.overflow);
#pragma unroll
      for (uint32_t k = 0; k < h; k++) win[k] = win[k + 1u];
    }
  }
}

// a thread a channel over kRun tokens, across m runs in blockIdx.z (fallback for unaligned / dim % 4 != 0)
template <int TAPS, uint32_t N, bool HAS_X16>
__global__ void conv_runs_kernel(ConvBatch<N> b, uint32_t dim, const float* w, uint32_t slots, Q4xX16 side) {
  const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
  const Lfm3ConvRun& run = b.r[blockIdx.z];
  if (c >= dim) return;
  constexpr uint32_t h = TAPS - 1;
  float wk[TAPS];
#pragma unroll
  for (int k = 0; k < TAPS; k++) wk[k] = w[(uint64_t) k * dim + c];
  const uint32_t xrow0 = HAS_X16 ? (side.row0 + run.x16_row0) : 0u;
  for (uint64_t t0 = (uint64_t) blockIdx.y * kRun; t0 < run.n_tok; t0 += (uint64_t) gridDim.y * kRun) {
    float win[kRun + h];
#pragma unroll
    for (uint32_t i = 0; i < kRun + h; i++) {
      const int64_t t = (int64_t) (t0 + i) - (int64_t) h;
      win[i] = t < (int64_t) run.n_tok ? u_at_ring(run.bcx, run.ring, dim, t, run.cur, slots, c) : 0.0f;
    }
#pragma unroll
    for (uint32_t r = 0; r < kRun; r++) {
      if (t0 + r >= run.n_tok) break;
      float s = 0.0f;
#pragma unroll
      for (int k = 0; k < TAPS; k++) s += wk[k] * win[r + k];
      const float ov = run.bcx[(t0 + r) * 3 * dim + dim + c] * s;
      if (run.out) run.out[(t0 + r) * dim + c] = ov;
      if constexpr (HAS_X16)
        mm::x16_put((_Float16*) side.x16, xrow0 + (uint32_t) (t0 + r), c, side.cols, ov, side.overflow);
    }
  }
}

// Write only the last min(n_tok, slots) new u = B * x rows into the flat circular ring (zero ring reads, 6x fewer writes)
template <uint32_t N>
__global__ void state_runs_kernel(ConvBatch<N> b, uint32_t dim, uint32_t slots) {
  const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= dim) return;
  const Lfm3ConvRun& run = b.r[blockIdx.y];
  const uint32_t keep = run.n_tok < slots ? run.n_tok : slots;
  for (uint32_t t = run.n_tok - keep; t < run.n_tok; t++) {
    const float* r = run.bcx + (uint64_t) t * 3 * dim;
    run.ring[(((uint64_t) run.cur + t) % slots) * dim + c] = r[c] * r[2 * dim + c];
  }
}

template <uint32_t N>
__global__ void state_runs4_kernel(ConvBatch<N> b, uint32_t dim, uint32_t slots) {
  const uint32_t d4 = dim >> 2;
  const uint32_t c4 = blockIdx.x * kThreads + threadIdx.x;
  if (c4 >= d4) return;
  const Lfm3ConvRun& run = b.r[blockIdx.y];
  const uint32_t keep = run.n_tok < slots ? run.n_tok : slots;
  float4* ring4 = (float4*) run.ring;
  const float4* bcx4 = (const float4*) run.bcx;
  for (uint32_t t = run.n_tok - keep; t < run.n_tok; t++) {
    const float4* r = bcx4 + (uint64_t) t * 3 * d4;
    const float4 bv = r[c4], xv = r[2u * d4 + c4];
    ring4[(((uint64_t) run.cur + t) % slots) * d4 + c4] = make_float4(bv.x * xv.x, bv.y * xv.y, bv.z * xv.z, bv.w * xv.w);
  }
}

template <uint32_t N, bool HAS_X16>
bool launch_conv_n(const Lfm3ConvRun* runs, uint32_t m, uint32_t dim, uint32_t taps, const float* w, uint32_t slots,
                   Q4xX16 side, hipStream_t s) {
  ConvBatch<N> b{};
  uint32_t max_tok = 0;
  bool all1 = true;
  bool vec4 = (dim % 4u == 0) && ((uintptr_t) w % 16u == 0);
  for (uint32_t i = 0; i < m; i++) {
    b.r[i] = runs[i];
    if (b.r[i].n_tok > max_tok) max_tok = b.r[i].n_tok;
    if (b.r[i].n_tok != 1) all1 = false;
    if ((uintptr_t) b.r[i].bcx % 16u || (uintptr_t) b.r[i].ring % 16u || (b.r[i].out && (uintptr_t) b.r[i].out % 16u))
      vec4 = false;
  }
  const uint32_t small_bx = (dim + kConvSmallThreads - 1) / kConvSmallThreads;
  if (all1) {
    const dim3 grid(small_bx, m);
    switch (taps) {
#define TAPS1(n) \
  case n: conv1_runs_kernel<n, N, HAS_X16><<<grid, kConvSmallThreads, 0, s>>>(b, dim, w, slots, side); break;
      TAPS1(2) TAPS1(3) TAPS1(4) TAPS1(5) TAPS1(6) TAPS1(7) TAPS1(8)
#undef TAPS1
      default: return false;
    }
    return ok();
  }
  if (max_tok <= kRun) {
    const dim3 grid(small_bx, m);
    switch (taps) {
#define TAPSS(n) \
  case n: conv_small_runs_kernel<n, N, HAS_X16><<<grid, kConvSmallThreads, 0, s>>>(b, dim, w, slots, side); break;
      TAPSS(2) TAPSS(3) TAPSS(4) TAPSS(5) TAPSS(6) TAPSS(7) TAPSS(8)
#undef TAPSS
      default: return false;
    }
    return ok();
  }
  if (vec4) {
    const uint32_t d4 = dim >> 2;
    const uint32_t bx4 = (d4 + kThreads - 1u) / kThreads;
    const dim3 grid(bx4, launches::grid_y(((uint64_t) max_tok + kConvVecChunk - 1u) / kConvVecChunk), m);
    switch (taps) {
#define TAPSV(n) \
  case n: conv_runs_vec4_kernel<n, N, HAS_X16><<<grid, kThreads, 0, s>>>(b, dim, w, slots, side); break;
      TAPSV(2) TAPSV(3) TAPSV(4) TAPSV(5) TAPSV(6) TAPSV(7) TAPSV(8)
#undef TAPSV
      default: return false;
    }
    if (!ok()) return false;
    state_runs4_kernel<N><<<dim3(bx4, m), kThreads, 0, s>>>(b, dim, slots);
    return ok();
  }
  const uint32_t blocks_x = (dim + kThreads - 1) / kThreads;
  const dim3 grid(blocks_x, launches::grid_y(((uint64_t) max_tok + kRun - 1u) / kRun), m);
  switch (taps) {
#define TAPS(n) \
  case n: conv_runs_kernel<n, N, HAS_X16><<<grid, kThreads, 0, s>>>(b, dim, w, slots, side); break;
    TAPS(2) TAPS(3) TAPS(4) TAPS(5) TAPS(6) TAPS(7) TAPS(8)
#undef TAPS
    default: return false;
  }
  if (!ok()) return false;
  state_runs_kernel<N><<<dim3(blocks_x, m), kThreads, 0, s>>>(b, dim, slots);
  return ok();
}

}  // namespace

extern "C" bool lfm3_shortconv_runs_x16(const Lfm3ConvRun* runs, uint32_t n_runs, uint32_t dim, uint32_t taps,
                                        const float* w, uint32_t slots, const Q4xX16* side, void* stream) {
  if (!runs || !n_runs || !dim || taps < 2 || taps > LFM3_CONV_TAPS_MAX || !w || slots < taps - 1u) return false;
  const bool has_x16 = side && side->x16;
  if (has_x16 && (!side->overflow || side->cols != dim || dim % mm::kTile)) return false;
  for (uint32_t r = 0; r < n_runs; r++) {
    if (!runs[r].bcx || !runs[r].ring || (!runs[r].out && !has_x16) || !runs[r].n_tok || runs[r].cur >= slots)
      return false;
    if (has_x16 && (uint64_t) side->row0 + runs[r].x16_row0 + runs[r].n_tok > MM_X16_ROWS_MAX) return false;
  }
  const Q4xX16 sv = has_x16 ? *side : Q4xX16{nullptr, nullptr, 0, 0};
  const hipStream_t s = st(stream);
  for (uint32_t r0 = 0; r0 < n_runs; r0 += LFM3_CONV_RUNS_MAX) {
    const uint32_t m = n_runs - r0 < LFM3_CONV_RUNS_MAX ? n_runs - r0 : LFM3_CONV_RUNS_MAX;
    const bool launched = has_x16
                              ? (m == 1   ? launch_conv_n<1, true>(runs + r0, m, dim, taps, w, slots, sv, s)
                                 : m <= 8 ? launch_conv_n<8, true>(runs + r0, m, dim, taps, w, slots, sv, s)
                                          : launch_conv_n<LFM3_CONV_RUNS_MAX, true>(runs + r0, m, dim, taps, w, slots, sv, s))
                              : (m == 1   ? launch_conv_n<1, false>(runs + r0, m, dim, taps, w, slots, sv, s)
                                 : m <= 8 ? launch_conv_n<8, false>(runs + r0, m, dim, taps, w, slots, sv, s)
                                          : launch_conv_n<LFM3_CONV_RUNS_MAX, false>(runs + r0, m, dim, taps, w, slots, sv, s));
    if (!launched) return false;
  }
  return true;
}

extern "C" bool lfm3_shortconv_runs(const Lfm3ConvRun* runs, uint32_t n_runs, uint32_t dim, uint32_t taps,
                                    const float* w, uint32_t slots, void* stream) {
  return lfm3_shortconv_runs_x16(runs, n_runs, dim, taps, w, slots, nullptr, stream);
}

extern "C" bool lfm3_shortconv(const float* bcx, uint32_t n_tok, uint32_t dim, uint32_t taps, const float* w,
                               float* ring, uint32_t slots, uint32_t cur, float* out, void* stream) {
  const Lfm3ConvRun run = {bcx, ring, out, n_tok, cur};
  return lfm3_shortconv_runs(&run, 1, dim, taps, w, slots, stream);
}

namespace {

constexpr uint32_t kTurnDim = Q4X_QK_HEAD_NARROW;

// a block a row's head: a thread a value, then a thread each Q8_0 block's rounding
__global__ void __launch_bounds__(kTurnDim)
    kv_turn_kernel(uint8_t* kc, uint32_t kv_heads, Q4xRope from, Q4xRope to, const int32_t* bt, uint32_t page_shift) {
  __shared__ float x[kTurnDim];
  const uint32_t d = threadIdx.x, head = blockIdx.x % kv_heads, row = blockIdx.x / kv_heads;
  const uint64_t pr = paged::phys_row(row, bt, page_shift);
  constexpr uint32_t kBlocks = kTurnDim / Q4X_KV_BLOCK;
  uint8_t* rec = kc + (pr * kv_heads + head) * kBlocks * Q4X_KV_BLOCK_BYTES;
  {
    const uint8_t* b = rec + d / Q4X_KV_BLOCK * Q4X_KV_BLOCK_BYTES;
    const float scale = __half2float(*(const __half*) b);
    x[d] = scale * (float) (int8_t) b[2 + d % Q4X_KV_BLOCK];
  }
  __syncthreads();
  const uint32_t half = from.dim / 2, i = d % half;
  float v = x[d];
  if (d < from.dim && i < from.pairs) {
    float c0, s0, c1, s1;
    rope_cs(from, (float) row, i, &c0, &s0);
    rope_cs(to, (float) row, i, &c1, &s1);
    const float m2 = c0 * c0 + s0 * s0, a = x[i], b = x[i + half];
    const float u0 = (a * c0 + b * s0) / m2, u1 = (b * c0 - a * s0) / m2;  // the rotation undone
    v = d < half ? u0 * c1 - u1 * s1 : u0 * s1 + u1 * c1;
  } else if (d < from.dim) {
    v = x[d] / from.mscale * to.mscale;
  }
  // 4-wave parallel Q8_0 store (1 wave = 32 lanes = 1 Q8_0 block): NaN/Inf-safe + osmos_keep f16 rounding
  q8_0_wave_store(v, rec + (d / Q4X_KV_BLOCK) * Q4X_KV_BLOCK_BYTES, d % Q4X_KV_BLOCK);
}

bool turn_rope_ok(const Q4xRope* r, uint32_t dim) {
  if (!r || !r->dim || r->dim > dim || r->dim % 2 || !r->pairs || r->pairs > r->dim / 2 ||
      (r->theta != Q4X_THETA_GGML && r->theta != Q4X_THETA_HF) || !std::isfinite(r->theta_scale) ||
      !std::isfinite(r->freq_scale) || !std::isfinite(r->ext_factor) || !std::isfinite(r->corr_lo) ||
      !std::isfinite(r->corr_hi) || !std::isfinite(r->mscale) || !(r->mscale > 0.0f) ||
      !(r->mscale * r->mscale > 0.0f))
    return false;
  if (r->theta == Q4X_THETA_HF)
    for (uint32_t i = 0; i < r->pairs; i++)
      if (!std::isfinite(r->inv_freq[i])) return false;
  return true;
}

}  // namespace

extern "C" bool lfm3_kv_turn_paged(void* kc, uint32_t rows, uint32_t kv_heads, uint32_t dim, const Q4xRope* from,
                                   const Q4xRope* to, const int32_t* block_table, uint32_t page_size, void* stream) {
  if (!kc || !from || !to || !kv_heads || dim != kTurnDim || from->dim != to->dim || from->pairs != to->pairs ||
      !turn_rope_ok(from, dim) || !turn_rope_ok(to, dim))
    return false;
  if (block_table) {
    if (!paged::is_pow2(page_size)) return false;
  } else if (page_size) {
    return false;
  }
  if (!rows) return true;
  const uint64_t blocks = (uint64_t) rows * kv_heads;
  if (blocks > 0xffffffffu) return false;
  kv_turn_kernel<<<(uint32_t) blocks, kTurnDim, 0, st(stream)>>>(
      (uint8_t*) kc, kv_heads, *from, *to, block_table, block_table ? paged::ctz_u32(page_size) : 0u);
  return ok();
}

extern "C" bool lfm3_kv_turn(void* kc, uint32_t rows, uint32_t kv_heads, uint32_t dim, const Q4xRope* from,
                             const Q4xRope* to, void* stream) {
  return lfm3_kv_turn_paged(kc, rows, kv_heads, dim, from, to, nullptr, 0, stream);
}
