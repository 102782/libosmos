// DFlash2's drafter's own steps (include/osmos/gpu/q4x_ops.h's q4x_df_*), F32: its rope, its grouped dynamic
// convolution, its context ring, its windowed attention, its top-k and its candidate selector
#pragma clang fp contract(off) /* each sum in the order its contract writes: the references' bits */
#include <climits>
#include <cmath>
#include <hip/hip_fp16.h>

#include "block.h"
#include "launch.h"
#include "quant.h"

extern "C" {
#include "osmos/gpu/q4x_ops.h"
#include "osmos/model/qtype.h"
}

namespace {

using launches::kThreads;
using launches::grid;
using launches::st;
using launches::ok;

constexpr uint32_t kHalf = Q4X_DF_HEAD / 2;
constexpr uint32_t kRopeHeadsPerBlock = 4;

// 2D (tokens, head-groups): computes FP64 inv_freq and sin/cos once per kRopeHeadsPerBlock heads (4x fewer trig calls)
__global__ __launch_bounds__(kHalf) void rope_kernel(float* __restrict__ x, uint32_t n_tok, uint32_t heads,
                                                     uint32_t stride, const int32_t* __restrict__ pos, int32_t pos0,
                                                     float base) {
  const uint32_t d = threadIdx.x, h0 = blockIdx.x * kRopeHeadsPerBlock;
  const float inv = (float) (1.0 / pow((double) base, 2.0 * d / Q4X_DF_HEAD)); /* its frequency rounded once */
  for (uint32_t t = blockIdx.y; t < n_tok; t += gridDim.y) {
    const int32_t p = pos ? pos[t] : pos0 + (int32_t) t;
    const float a = (float) p * inv;
    const float c = cosf(a), s = sinf(a);
    float* row = x + (uint64_t) t * stride;
#pragma unroll
    for (uint32_t j = 0; j < kRopeHeadsPerBlock; j++) {
      const uint32_t h = h0 + j;
      if (h >= heads) break;
      float* v = row + (uint64_t) h * Q4X_DF_HEAD;
      const float x1 = v[d], x2 = v[d + kHalf];
      v[d] = x1 * c - x2 * s, v[d + kHalf] = x2 * c + x1 * s;
    }
  }
}

// 3D (dim, block_tok, lanes): resets causal history independently per lane, zero 64-bit div/mod
__global__ __launch_bounds__(kThreads) void conv_lanes_kernel(const float* __restrict__ x, uint32_t block, uint32_t dim,
                                                              uint32_t group, const float* __restrict__ base,
                                                              const float* __restrict__ dyn, uint32_t dyn_stride,
                                                              float* __restrict__ y) {
  const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= dim) return;
  const uint32_t t = blockIdx.y, ln = blockIdx.z;
  const uint32_t groups = dim / group, grp = c / group;
  const uint64_t row0 = (uint64_t) ln * block;
  const uint64_t row = row0 + t;
  const float* drow = dyn + row * dyn_stride;
  float z = 0.0f;
  for (uint32_t off = 0; off < 2; off++) {
    const float v = t >= off ? x[(row - off) * dim + c] : 0.0f;
    z = z + base[(uint64_t) off * dim + c] * v;
    z = z + drow[(uint64_t) off * groups + grp] * v;
  }
  y[row * dim + c] = z;
}

__global__ __launch_bounds__(kThreads) void ring_kernel(float* ring, uint32_t ring_rows, const float* x, uint32_t n,
                                                        uint32_t row, int32_t pos0) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= (uint64_t) n * row) return;
  const uint64_t t = i / row, d = i % row;
  if (n > ring_rows && t < n - ring_rows) return; /* its slot a newer row's: written once, by the newest */
  ring[(((uint64_t) pos0 + t) % ring_rows) * row + d] = x[i];
}

struct RingRuns {
  Q4xDfRingRun r[Q4X_DF_RING_RUNS];
};

__global__ __launch_bounds__(kThreads) void ring_runs_kernel(RingRuns rr, const float* k, const float* v,
                                                             uint32_t row) {
  const Q4xDfRingRun& rn = rr.r[blockIdx.y];
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= (uint64_t) rn.n * row) return;
  const uint64_t t = i / row, d = i % row;
  if (rn.n > rn.ring_rows && t < rn.n - rn.ring_rows) return;
  const uint64_t dst = (((uint64_t) rn.pos0 + t) % rn.ring_rows) * row + d;
  const uint64_t src = ((uint64_t) rn.t0 + t) * row + d;
  rn.rk[dst] = k[src];
  rn.rv[dst] = v[src];
}

__device__ inline float head_rms_inv(float x1, float x2, float eps, float* lds) {
  const uint32_t d = threadIdx.x;
  float ss = x1 * x1 + x2 * x2;  // exact s = 64 step of block_sum<256> on 128 values
  if (d >= 32) lds[d - 32] = ss;
  __syncthreads();
  if (d < 32) {
    ss += lds[d];  // exact s = 32 step
    ss += __shfl_down(ss, 16, 32);
    ss += __shfl_down(ss, 8, 32);
    ss += __shfl_down(ss, 4, 32);
    ss += __shfl_down(ss, 2, 32);
    ss += __shfl_down(ss, 1, 32);
    if (d == 0) lds[0] = 1.0f / sqrtf(ss / (float) Q4X_DF_HEAD + eps);
  }
  __syncthreads();
  const float r = lds[0];
  __syncthreads();
  return r;
}

constexpr uint32_t kQkHeadsPerBlock = 4;

__global__ __launch_bounds__(kHalf) void qk_rms_rope_kernel(float* q, float* k, uint32_t hq, uint32_t hk,
                                                            uint32_t q_stride, uint32_t k_stride, const float* wq,
                                                            const float* wk, float eps, const int32_t* pos,
                                                            int32_t pos0, float base) {
  __shared__ float lds[32];
  const uint32_t d = threadIdx.x, t = blockIdx.x, h0 = blockIdx.y * kQkHeadsPerBlock;
  const int32_t p = pos ? pos[t] : pos0 + (int32_t) t;
  const float a = (float) p * (float) (1.0 / pow((double) base, 2.0 * d / Q4X_DF_HEAD));
  const float c = cosf(a), s = sinf(a);
  const uint32_t total = hq + hk;
#pragma unroll
  for (uint32_t j = 0; j < kQkHeadsPerBlock; j++) {
    const uint32_t h = h0 + j;
    if (h >= total) break;
    const bool is_q = h < hq;
    float* v = is_q ? q + (uint64_t) t * q_stride + (uint64_t) h * Q4X_DF_HEAD
                    : k + (uint64_t) t * k_stride + (uint64_t) (h - hq) * Q4X_DF_HEAD;
    const float* w = is_q ? wq : wk;
    const float x1 = v[d], x2 = v[d + kHalf];
    const float r = head_rms_inv(x1, x2, eps, lds);
    const float nx1 = (x1 * r) * w[d], nx2 = (x2 * r) * w[d + kHalf];
    v[d] = nx1 * c - nx2 * s;
    v[d + kHalf] = nx2 * c + nx1 * s;
  }
}

constexpr uint32_t kSeedTokPerBlock = 8;

__global__ __launch_bounds__(kHalf) void k_rms_rope_ring_f16_kernel(RingRuns rr, const float* k, const float* v,
                                                                    uint32_t hk, uint32_t kv_stride, const float* wk,
                                                                    float eps, float base) {
  __shared__ float lds[32];
  const Q4xDfRingRun& rn = rr.r[blockIdx.y];
  const uint32_t d = threadIdx.x;
  const uint32_t t_base = blockIdx.x * kSeedTokPerBlock;
  if (t_base >= rn.n) return;
  const uint32_t skip = rn.n > rn.ring_rows ? rn.n - rn.ring_rows : 0u;
  if (t_base + kSeedTokPerBlock <= skip) return;
  const float inv = (float) (1.0 / pow((double) base, 2.0 * d / Q4X_DF_HEAD));
  const float wd0 = wk[d], wd1 = wk[d + kHalf];
  _Float16* rk = (_Float16*) rn.rk;
  _Float16* rv = (_Float16*) rn.rv;
  const uint32_t t_end = t_base + kSeedTokPerBlock < rn.n ? t_base + kSeedTokPerBlock : rn.n;
  const uint32_t t_start = t_base < skip ? skip : t_base;
  for (uint32_t t = t_start; t < t_end; t++) {
    const float a = (float) (rn.pos0 + (int32_t) t) * inv;
    const float c = cosf(a), s = sinf(a);
    const uint64_t src_row = ((uint64_t) rn.t0 + t) * kv_stride;
    const uint64_t dst_row = (((uint64_t) rn.pos0 + t) % rn.ring_rows) * kv_stride;
    for (uint32_t h = 0; h < hk; h++) {
      const uint64_t h_off = (uint64_t) h * Q4X_DF_HEAD;
      const float* ks = k + src_row + h_off;
      const float x1 = ks[d], x2 = ks[d + kHalf];
      const float r = head_rms_inv(x1, x2, eps, lds);
      const float nx1 = (x1 * r) * wd0, nx2 = (x2 * r) * wd1;
      rk[dst_row + h_off + d] = (_Float16) (nx1 * c - nx2 * s);
      rk[dst_row + h_off + d + kHalf] = (_Float16) (nx2 * c + nx1 * s);
      const float* vs = v + src_row + h_off;
      rv[dst_row + h_off + d] = (_Float16) vs[d];
      rv[dst_row + h_off + d + kHalf] = (_Float16) vs[d + kHalf];
    }
  }
}

// fused DSpark Markov head: half-wave (16 lanes, cols <= 128) or full-wave (32 lanes, 128 < cols <= 256) per
// vocabulary row, matching mv::rows_of<T> + ops_add_strided + ops_argmax bit for bit without writing mlog or logits.
constexpr int kMarkovThreads = 256;
constexpr int kMarkovTile = 64;    // 64 rows per coalesced logits tile
constexpr int kMarkovSplit = 160;  // 4 blocks/CU on 40-CU gfx1151
constexpr int kMarkovMerge = 256;  // power of 2 >= kMarkovSplit for block_argmax
constexpr int kMarkovNone = INT32_MAX;

template <quant::Type T, int WAVE_W>
__global__ __launch_bounds__(kMarkovThreads) void markov_part_kernel(const uint8_t* __restrict__ w,
                                                                     const float* __restrict__ x,
                                                                     const float* __restrict__ logits,
                                                                     uint32_t logits_stride, uint32_t rows,
                                                                     uint32_t cols, uint32_t n_tok,
                                                                     float* __restrict__ pv, int* __restrict__ pi) {
  constexpr int kRowsStep = kMarkovThreads / WAVE_W;
  constexpr int kUnroll = kMarkovTile / kRowsStep;
  __shared__ float xs[Q4X_DF_MARKOV_MAX_TOK][Q4X_DF_MARKOV_MAX_COLS];
  __shared__ float lg[Q4X_DF_MARKOV_MAX_TOK][kMarkovTile];
  __shared__ float sv[kRowsStep];
  __shared__ int si[kRowsStep];
  const uint32_t tid = threadIdx.x;
  const uint32_t hw = tid / WAVE_W, ll = tid % WAVE_W;
  const uint32_t chunks = cols / quant::kChunk;
  for (uint32_t i = tid; i < n_tok * cols; i += kMarkovThreads) xs[i / cols][i % cols] = x[i];
  const uint32_t per = (rows + kMarkovSplit - 1) / kMarkovSplit;
  const uint32_t lo = blockIdx.x * per, hi = lo + per < rows ? lo + per : rows;
  float bv[Q4X_DF_MARKOV_MAX_TOK];
  int bi[Q4X_DF_MARKOV_MAX_TOK];
#pragma unroll
  for (int t = 0; t < Q4X_DF_MARKOV_MAX_TOK; t++) bv[t] = -INFINITY, bi[t] = kMarkovNone;
  for (uint32_t r0 = lo; r0 < hi; r0 += kMarkovTile) {
    const uint32_t nr = hi - r0 < kMarkovTile ? hi - r0 : kMarkovTile;
    for (uint32_t i = tid; i < n_tok * kMarkovTile; i += kMarkovThreads) {
      const uint32_t t = i / kMarkovTile, off = i % kMarkovTile;
      if (off < nr) lg[t][off] = logits[(uint64_t) t * logits_stride + r0 + off];
    }
    __syncthreads();
    for (uint32_t u = 0; u < (uint32_t) kUnroll; u++) {
      if (u * kRowsStep >= nr) break;  // uniform across entire block: zero divergent wave shuffle
      const uint32_t off = u * kRowsStep + hw;
      const bool active = off < nr;
      const uint32_t r = r0 + off;
      float vv[quant::kChunk];
      if (active && ll < chunks) {
        const uint8_t* base = quant::row_base<T>(w, r, cols);
        int k;
        const uint8_t* b = quant::chunk_at<T>(base, r, ll, &k);
        quant::decode<T>(b, k, vv);
      }
      for (uint32_t t = 0; t < n_tok; t++) {
        float s = 0.0f;
        if (active && ll < chunks) {
          const float* xp = xs[t] + ll * quant::kChunk;
          s = fmaf(vv[0], xp[0], s);
          s = fmaf(vv[1], xp[1], s);
          s = fmaf(vv[2], xp[2], s);
          s = fmaf(vv[3], xp[3], s);
          s = fmaf(vv[4], xp[4], s);
          s = fmaf(vv[5], xp[5], s);
          s = fmaf(vv[6], xp[6], s);
          s = fmaf(vv[7], xp[7], s);
        }
        if constexpr (WAVE_W == 32) {
          s += __shfl_xor(s, 16, 32);
        } else {
          // exact parity with mv::rows_of's o=16 shuffle against idle lane (ll + 16)'s +0.0f (-0.0f -> +0.0f)
          s = s + 0.0f;
        }
        s += __shfl_xor(s, 8, 32);
        s += __shfl_xor(s, 4, 32);
        s += __shfl_xor(s, 2, 32);
        s += __shfl_xor(s, 1, 32);
        if (active && ll == 0) {
          const float c = lg[t][off] + s;
          if (c != c)
            bv[t] = INFINITY, bi[t] = -1;
          else if (bi[t] != -1 && (bi[t] == kMarkovNone || c > bv[t]))
            bv[t] = c, bi[t] = (int) r;
        }
      }
    }
    __syncthreads();
  }
  for (uint32_t t = 0; t < n_tok; t++) {
    if (ll == 0) sv[hw] = bv[t], si[hw] = bi[t];
    __syncthreads();
    if (tid < 32) {  // full wave 0 active: zero divergent shuffle under CUDA/ROCm
      float v = tid < (uint32_t) kRowsStep ? sv[tid] : -INFINITY;
      int idx = tid < (uint32_t) kRowsStep ? si[tid] : kMarkovNone;
      for (int o = kRowsStep / 2; o > 0; o >>= 1) {
        const float ov = __shfl_xor(v, o, 32);
        const int oi = __shfl_xor(idx, o, 32);
        if (ov > v || (ov == v && oi < idx)) v = ov, idx = oi;
      }
      if (tid == 0) pv[(uint64_t) t * kMarkovSplit + blockIdx.x] = v, pi[(uint64_t) t * kMarkovSplit + blockIdx.x] = idx;
    }
    __syncthreads();
  }
}

__global__ __launch_bounds__(kMarkovMerge) void markov_merge_kernel(const float* __restrict__ pv,
                                                                    const int* __restrict__ pi,
                                                                    int32_t* __restrict__ out) {
  __shared__ float lds[kMarkovMerge];
  __shared__ int ldi[kMarkovMerge];
  const uint32_t tid = threadIdx.x;
  float v = tid < kMarkovSplit ? pv[(uint64_t) blockIdx.x * kMarkovSplit + tid] : -INFINITY;
  const int idx = tid < kMarkovSplit ? pi[(uint64_t) blockIdx.x * kMarkovSplit + tid] : kMarkovNone;
  const int best = block_argmax<kMarkovMerge>(&v, idx, lds, ldi);
  if (!tid) out[blockIdx.x] = best;
}

template <quant::Type T, int WAVE_W>
bool launch_markov_w(const void* w, const float* x, const float* logits, uint32_t logits_stride, uint32_t rows,
                     uint32_t cols, uint32_t n_tok, int32_t* out, void* scratch, hipStream_t s) {
  float* pv = (float*) scratch;
  int* pi = (int*) (pv + (uint64_t) n_tok * kMarkovSplit);
  markov_part_kernel<T, WAVE_W><<<kMarkovSplit, kMarkovThreads, 0, s>>>((const uint8_t*) w, x, logits, logits_stride,
                                                                        rows, cols, n_tok, pv, pi);
  if (!ok()) return false;
  markov_merge_kernel<<<n_tok, kMarkovMerge, 0, s>>>(pv, pi, out);
  return ok();
}

template <quant::Type T>
bool launch_markov(const void* w, const float* x, const float* logits, uint32_t logits_stride, uint32_t rows,
                   uint32_t cols, uint32_t n_tok, int32_t* out, void* scratch, hipStream_t s) {
  if (cols <= 128) return launch_markov_w<T, 16>(w, x, logits, logits_stride, rows, cols, n_tok, out, scratch, s);
  return launch_markov_w<T, 32>(w, x, logits, logits_stride, rows, cols, n_tok, out, scratch, s);
}

__device__ inline bool better(float a, int32_t ia, float b, int32_t ib) { return a > b || (a == b && ia < ib); }

__device__ inline void topk_insert(float* v, int32_t* id, uint32_t k, float x, int32_t idx) {
  if (!better(x, idx, v[k - 1], id[k - 1])) return; /* a NaN never better: its compares false */
  uint32_t j = k - 1;
  for (; j > 0 && better(x, idx, v[j - 1], id[j - 1]); j--) v[j] = v[j - 1], id[j] = id[j - 1];
  v[j] = x, id[j] = idx;
}

__device__ inline void topk_scan_range(const float* row, uint32_t lo, uint32_t hi, uint32_t k, float* v, int32_t* id) {
  for (uint32_t j = 0; j < k; j++) v[j] = -INFINITY, id[j] = INT32_MAX;
  if ((((uintptr_t) row) & 15u) == 0 && (lo & 3u) == 0) {
    const uint32_t hi4 = lo + ((hi - lo) & ~3u);
    for (uint32_t i = lo + threadIdx.x * 4u; i < hi4; i += kThreads * 4u) {
      const float4 f = *reinterpret_cast<const float4*>(row + i);
      topk_insert(v, id, k, f.x, (int32_t) i);
      topk_insert(v, id, k, f.y, (int32_t) (i + 1u));
      topk_insert(v, id, k, f.z, (int32_t) (i + 2u));
      topk_insert(v, id, k, f.w, (int32_t) (i + 3u));
    }
    if (hi4 + threadIdx.x < hi) {
      const uint32_t i = hi4 + threadIdx.x;
      topk_insert(v, id, k, row[i], (int32_t) i);
    }
  } else {
    for (uint32_t i = lo + threadIdx.x; i < hi; i += kThreads) topk_insert(v, id, k, row[i], (int32_t) i);
  }
}

__device__ inline void topk_block_reduce(float* sv, int32_t* si, uint32_t k, float* v, int32_t* id, float* out_v,
                                         int32_t* out_i) {
  for (uint32_t j = 0; j < k; j++) sv[threadIdx.x * k + j] = v[j], si[threadIdx.x * k + j] = id[j];
  __syncthreads();
  auto merge_lists = [&](uint32_t first_list, uint32_t n_lists) {
    for (uint32_t j = 0; j < k; j++) v[j] = sv[first_list * k + j], id[j] = si[first_list * k + j];
    for (uint32_t l = 1; l < n_lists; l++) {
      const uint32_t base = (first_list + l) * k;
      for (uint32_t m = 0; m < k; m++) {
        const float x = sv[base + m];
        const int32_t ii = si[base + m];
        if (!better(x, ii, v[k - 1], id[k - 1])) break; /* sorted descending: rest cannot beat v[k - 1] */
        uint32_t j = k - 1;
        for (; j > 0 && better(x, ii, v[j - 1], id[j - 1]); j--) v[j] = v[j - 1], id[j] = id[j - 1];
        v[j] = x, id[j] = ii;
      }
    }
  };
  // Stage 1: 32 threads merge 8 sorted lists each (256 -> 32)
  if (threadIdx.x < 32) merge_lists(threadIdx.x * 8u, 8u);
  __syncthreads();
  if (threadIdx.x < 32)
    for (uint32_t j = 0; j < k; j++) sv[threadIdx.x * k + j] = v[j], si[threadIdx.x * k + j] = id[j];
  __syncthreads();
  // Stage 2: 4 threads merge 8 sorted lists each (32 -> 4)
  if (threadIdx.x < 4) merge_lists(threadIdx.x * 8u, 8u);
  __syncthreads();
  if (threadIdx.x < 4)
    for (uint32_t j = 0; j < k; j++) sv[threadIdx.x * k + j] = v[j], si[threadIdx.x * k + j] = id[j];
  __syncthreads();
  // Stage 3: thread 0 merges 4 sorted lists (4 -> 1)
  if (threadIdx.x) return;
  merge_lists(0u, 4u);
  for (uint32_t j = 0; j < k; j++) out_v[j] = v[j], out_i[j] = id[j];
}

// a block a row: float4 coalesced scan + 3-stage parallel tree merge (256 -> 32 -> 4 -> 1)
__global__ __launch_bounds__(kThreads) void topk_kernel(const float* __restrict__ logits, uint32_t vocab, uint32_t k,
                                                        float* __restrict__ val, int32_t* __restrict__ idx) {
  __shared__ float sv[kThreads * Q4X_DF_TOPK];
  __shared__ int32_t si[kThreads * Q4X_DF_TOPK];
  const float* row = logits + (uint64_t) blockIdx.x * vocab;
  float v[Q4X_DF_TOPK];
  int32_t id[Q4X_DF_TOPK];
  topk_scan_range(row, 0, vocab, k, v, id);
  topk_block_reduce(sv, si, k, v, id, val + (uint64_t) blockIdx.x * k, idx + (uint64_t) blockIdx.x * k);
}

// multi-block split topk for small row counts (e.g. 7 draft rows x 16 splits = 112 blocks saturating all 40 CUs)
constexpr uint32_t kTopkSplit = 16;
struct alignas(16) TopkRowScratch {
  float pv[kTopkSplit * Q4X_DF_TOPK];
  int32_t pi[kTopkSplit * Q4X_DF_TOPK];
};

__global__ __launch_bounds__(kThreads) void topk_part_kernel(const float* __restrict__ logits, uint32_t vocab,
                                                             uint32_t k, TopkRowScratch* sc) {
  __shared__ float sv[kThreads * Q4X_DF_TOPK];
  __shared__ int32_t si[kThreads * Q4X_DF_TOPK];
  const uint32_t r = blockIdx.x, b = blockIdx.y;
  const float* row = logits + (uint64_t) r * vocab;
  const uint32_t per = ((vocab + kTopkSplit - 1) / kTopkSplit + 3u) & ~3u;
  const uint32_t lo = (uint64_t) b * per < vocab ? b * per : vocab;
  const uint32_t hi = (uint64_t) lo + per < vocab ? lo + per : vocab;
  float v[Q4X_DF_TOPK];
  int32_t id[Q4X_DF_TOPK];
  topk_scan_range(row, lo, hi, k, v, id);
  topk_block_reduce(sv, si, k, v, id, sc[r].pv + (uint64_t) b * k, sc[r].pi + (uint64_t) b * k);
}

__global__ __launch_bounds__(32) void topk_merge_kernel(const TopkRowScratch* sc, uint32_t k, float* __restrict__ val,
                                                        int32_t* __restrict__ idx) {
  __shared__ float sv[4 * Q4X_DF_TOPK];
  __shared__ int32_t si[4 * Q4X_DF_TOPK];
  const uint32_t r = blockIdx.x, tid = threadIdx.x;
  float v[Q4X_DF_TOPK];
  int32_t id[Q4X_DF_TOPK];
  // 4 threads merge 4 split lists each (16 -> 4)
  if (tid < 4) {
    const uint32_t first = tid * 4u;
    for (uint32_t j = 0; j < k; j++) v[j] = sc[r].pv[first * k + j], id[j] = sc[r].pi[first * k + j];
    for (uint32_t l = 1; l < 4; l++) {
      const uint32_t base = (first + l) * k;
      for (uint32_t m = 0; m < k; m++) {
        const float x = sc[r].pv[base + m];
        const int32_t ii = sc[r].pi[base + m];
        if (!better(x, ii, v[k - 1], id[k - 1])) break;
        uint32_t j = k - 1;
        for (; j > 0 && better(x, ii, v[j - 1], id[j - 1]); j--) v[j] = v[j - 1], id[j] = id[j - 1];
        v[j] = x, id[j] = ii;
      }
    }
    for (uint32_t j = 0; j < k; j++) sv[tid * k + j] = v[j], si[tid * k + j] = id[j];
  }
  __syncthreads();
  if (tid != 0) return;
  for (uint32_t j = 0; j < k; j++) v[j] = sv[j], id[j] = si[j];
  for (uint32_t l = 1; l < 4; l++) {
    const uint32_t base = l * k;
    for (uint32_t m = 0; m < k; m++) {
      const float x = sv[base + m];
      const int32_t ii = si[base + m];
      if (!better(x, ii, v[k - 1], id[k - 1])) break;
      uint32_t j = k - 1;
      for (; j > 0 && better(x, ii, v[j - 1], id[j - 1]); j--) v[j] = v[j - 1], id[j] = id[j - 1];
      v[j] = x, id[j] = ii;
    }
  }
  for (uint32_t j = 0; j < k; j++) val[(uint64_t) r * k + j] = v[j], idx[(uint64_t) r * k + j] = id[j];
}

// 1 wave (32 threads) per lane: cooperatively precomputes ph[r] = q8(pred[prev][r]) * hp[j][r] into LDS in 256-float
// chunks (16x fewer pred/hp reads; exact left-associative (pred * hp) * succ -> 0-ULP), hoists succ Q8_0 block scale,
// and picks the winning candidate across the wave via shuffles (1 launch for all lanes)
constexpr uint32_t kSelWave = 32;
constexpr uint32_t kSelStage = 256;  // 8 Q8_0 blocks = 1 KB LDS

__global__ __launch_bounds__(kSelWave) void select_lanes_kernel(
    const float* __restrict__ val, const int32_t* __restrict__ idx, uint32_t rows, uint32_t k,
    const float* __restrict__ hp, uint32_t rank, const uint8_t* __restrict__ pred, const uint8_t* __restrict__ succ,
    uint32_t vocab, const int32_t* __restrict__ anchors, int32_t anchor0, float post_softcap,
    int32_t* __restrict__ path) {
  __shared__ float ph[kSelStage];
  const uint32_t ln = blockIdx.x, lane = threadIdx.x;
  const uint64_t rb = (uint64_t) (rank / Q4X_KV_BLOCK) * Q4X_KV_BLOCK_BYTES;
  const uint64_t row_off = (uint64_t) ln * rows;
  const float* lval = val + row_off * k;
  const int32_t* lidx = idx + row_off * k;
  const float* lhp = hp + row_off * rank;
  int32_t* lpath = path + row_off;
  int32_t prev = anchors ? anchors[ln] : anchor0;
  for (uint32_t j = 0; j < rows; j++) {
    const bool prev_ok = prev >= 0 && (uint32_t) prev < vocab;
    const int32_t cand = lane < k ? lidx[(uint64_t) j * k + lane] : -1;
    const bool cand_ok = prev_ok && lane < k && cand >= 0 && (uint32_t) cand < vocab;
    const uint8_t* p_row = prev_ok ? pred + (uint64_t) (uint32_t) prev * rb : nullptr;
    const uint8_t* s_row = cand_ok ? succ + (uint64_t) (uint32_t) cand * rb : nullptr;
    const float* hp_j = lhp + (uint64_t) j * rank;
    float s = 0.0f;
    if (prev_ok) {
      for (uint32_t r0 = 0; r0 < rank; r0 += kSelStage) {
        const uint32_t chunk = rank - r0 < kSelStage ? rank - r0 : kSelStage;
        const uint32_t nblk = chunk / Q4X_KV_BLOCK;
        for (uint32_t b = 0; b < nblk; b++) {
          const uint32_t off = b * Q4X_KV_BLOCK;
          const uint8_t* pb = p_row + (uint64_t) ((r0 + off) / Q4X_KV_BLOCK) * Q4X_KV_BLOCK_BYTES;
          const float ps = __half2float(*(const __half*) pb);
          ph[off + lane] = (ps * (float) (int8_t) pb[2 + lane]) * hp_j[r0 + off + lane];
        }
        __syncthreads();
        if (cand_ok) {
          for (uint32_t b = 0; b < nblk; b++) {
            const uint32_t off = b * Q4X_KV_BLOCK;
            const uint8_t* sb = s_row + (uint64_t) ((r0 + off) / Q4X_KV_BLOCK) * Q4X_KV_BLOCK_BYTES;
            const float ss = __half2float(*(const __half*) sb);
#pragma unroll 8
            for (uint32_t i = 0; i < Q4X_KV_BLOCK; i++) s = s + ph[off + i] * (ss * (float) (int8_t) sb[2 + i]);
          }
        }
        __syncthreads();
      }
    }
    float sc = -INFINITY;
    int32_t best_c = INT32_MAX;
    if (cand_ok) {
      float v = lval[(uint64_t) j * k + lane] + s;
      if (post_softcap > 0.0f) v = post_softcap * tanhf(v / post_softcap);
      if (!isnan(v)) sc = v, best_c = (int32_t) lane;
    }
    // wave-wide best (highest finite/inf score, lowest candidate index on ties; INT32_MAX means no valid candidate)
    for (int o = 16; o > 0; o >>= 1) {
      const float os = __shfl_xor(sc, o, 32);
      const int32_t oc = __shfl_xor(best_c, o, 32);
      if (oc != INT32_MAX && (best_c == INT32_MAX || os > sc || (os == sc && oc < best_c))) sc = os, best_c = oc;
    }
    const int32_t pick = best_c != INT32_MAX ? lidx[(uint64_t) j * k + (uint32_t) best_c] : -1;
    if (lane == 0) lpath[j] = pick;
    prev = pick;
  }
}

}  // namespace

extern "C" bool q4x_df_rope(float* x, uint32_t n_tok, uint32_t heads, uint32_t stride, const int32_t* pos, float base,
                            void* stream) {
  if (!x || !pos || !n_tok || !heads || stride < (uint64_t) heads * Q4X_DF_HEAD || !std::isfinite(base) ||
      !(base > 0.0f))
    return false;
  const uint32_t gx = (uint32_t) (((uint64_t) heads + kRopeHeadsPerBlock - 1) / kRopeHeadsPerBlock);
  rope_kernel<<<dim3(gx, launches::grid_y(n_tok)), kHalf, 0, st(stream)>>>(x, n_tok, heads, stride, pos, 0, base);
  return ok();
}

extern "C" bool q4x_df_rope_from(float* x, uint32_t n_tok, uint32_t heads, uint32_t stride, int32_t pos0, float base,
                                 void* stream) {
  if (!x || !n_tok || !heads || stride < (uint64_t) heads * Q4X_DF_HEAD || pos0 < 0 ||
      (uint64_t) pos0 + n_tok > (uint64_t) INT32_MAX || !std::isfinite(base) || !(base > 0.0f))
    return false;
  const uint32_t gx = (uint32_t) (((uint64_t) heads + kRopeHeadsPerBlock - 1) / kRopeHeadsPerBlock);
  rope_kernel<<<dim3(gx, launches::grid_y(n_tok)), kHalf, 0, st(stream)>>>(x, n_tok, heads, stride, nullptr, pos0, base);
  return ok();
}

extern "C" bool q4x_df_conv_lanes(const float* x, uint32_t lanes, uint32_t block, uint32_t dim, uint32_t group,
                                  const float* base, const float* dyn, uint32_t dyn_stride, float* y, void* stream) {
  if (!x || !base || !dyn || !y || !lanes || lanes > launches::kMaxGridY || !block || block > launches::kMaxGridY ||
      !dim || !group || dim % group || dyn_stride < 2ull * (dim / group))
    return false;
  conv_lanes_kernel<<<dim3(grid(dim), block, lanes), kThreads, 0, st(stream)>>>(x, block, dim, group, base, dyn,
                                                                                dyn_stride, y);
  return ok();
}

extern "C" bool q4x_df_conv(const float* x, uint32_t n_tok, uint32_t dim, uint32_t group, const float* base,
                            const float* dyn, uint32_t dyn_stride, float* y, void* stream) {
  return q4x_df_conv_lanes(x, 1, n_tok, dim, group, base, dyn, dyn_stride, y, stream);
}

extern "C" bool q4x_df_ring(float* ring, uint32_t ring_rows, const float* x, uint32_t n, uint32_t row, int32_t pos0,
                            void* stream) {
  if (!ring || !x || !ring_rows || !row || pos0 < 0) return false;
  if (!n) return true;
  const uint64_t work = (uint64_t) n * row;
  if (!launches::grid_ok(work)) return false;
  ring_kernel<<<grid(work), kThreads, 0, st(stream)>>>(ring, ring_rows, x, n, row, pos0);
  return ok();
}

extern "C" bool q4x_df_ring_runs(const Q4xDfRingRun* runs, uint32_t n_runs, const float* k, const float* v,
                                 uint32_t row, void* stream) {
  if (!runs || !k || !v || !n_runs || !row) return false;
  for (uint32_t i = 0; i < n_runs; i++)
    if (!runs[i].rk || !runs[i].rv || !runs[i].ring_rows || runs[i].pos0 < 0) return false;
  for (uint32_t at = 0; at < n_runs; at += Q4X_DF_RING_RUNS) {
    RingRuns rr = {};
    uint32_t max_n = 0;
    const uint32_t cnt = n_runs - at < Q4X_DF_RING_RUNS ? n_runs - at : Q4X_DF_RING_RUNS;
    for (uint32_t j = 0; j < cnt; j++) {
      rr.r[j] = runs[at + j];
      if (rr.r[j].n > max_n) max_n = rr.r[j].n;
    }
    if (!max_n) continue;
    const uint64_t work = (uint64_t) max_n * row;
    if (!launches::grid_ok(work)) return false;
    ring_runs_kernel<<<dim3(grid(work), cnt), kThreads, 0, st(stream)>>>(rr, k, v, row);
    if (!ok()) return false;
  }
  return true;
}

extern "C" bool q4x_df_qk_rms_rope(float* q, float* k, uint32_t n_tok, uint32_t hq, uint32_t hk, uint32_t q_stride,
                                   uint32_t k_stride, const float* wq, const float* wk, float eps, const int32_t* pos,
                                   int32_t pos0, float base, void* stream) {
  if (!q || !k || !wq || !wk || !n_tok || !hq || !hk || q_stride < (uint64_t) hq * Q4X_DF_HEAD ||
      k_stride < (uint64_t) hk * Q4X_DF_HEAD ||
      (!pos && (pos0 < 0 || (uint64_t) pos0 + n_tok > (uint64_t) INT32_MAX)) || !std::isfinite(base) || !(base > 0.0f))
    return false;
  const uint32_t groups = (uint32_t) (((uint64_t) hq + hk + kQkHeadsPerBlock - 1) / kQkHeadsPerBlock);
  qk_rms_rope_kernel<<<dim3(n_tok, groups), kHalf, 0, st(stream)>>>(q, k, hq, hk, q_stride, k_stride, wq, wk, eps, pos,
                                                                    pos0, base);
  return ok();
}

extern "C" bool q4x_df_k_rms_rope_ring_f16(const Q4xDfRingRun* runs, uint32_t n_runs, const float* k, const float* v,
                                           uint32_t hk, uint32_t kv_stride, const float* wk, float eps, float base,
                                           void* stream) {
  if (!runs || !k || !v || !wk || !n_runs || !hk || kv_stride < (uint64_t) hk * Q4X_DF_HEAD || !std::isfinite(base) ||
      !(base > 0.0f))
    return false;
  for (uint32_t i = 0; i < n_runs; i++)
    if (!runs[i].rk || !runs[i].rv || !runs[i].ring_rows || runs[i].pos0 < 0 ||
        (uint64_t) runs[i].pos0 + runs[i].n > (uint64_t) INT32_MAX)
      return false;
  for (uint32_t at = 0; at < n_runs; at += Q4X_DF_RING_RUNS) {
    RingRuns rr = {};
    uint32_t max_n = 0;
    const uint32_t cnt = n_runs - at < Q4X_DF_RING_RUNS ? n_runs - at : Q4X_DF_RING_RUNS;
    for (uint32_t j = 0; j < cnt; j++) {
      rr.r[j] = runs[at + j];
      if (rr.r[j].n > max_n) max_n = rr.r[j].n;
    }
    if (!max_n) continue;
    const uint32_t gx = (uint32_t) (((uint64_t) max_n + kSeedTokPerBlock - 1) / kSeedTokPerBlock);
    k_rms_rope_ring_f16_kernel<<<dim3(gx, cnt), kHalf, 0, st(stream)>>>(rr, k, v, hk, kv_stride, wk, eps, base);
    if (!ok()) return false;
  }
  return true;
}

extern "C" uint64_t q4x_df_markov_scratch(uint32_t n_tok) {
  return (uint64_t) n_tok * kMarkovSplit * (sizeof(float) + sizeof(int));
}

extern "C" bool q4x_df_markov_takes(uint32_t type, uint32_t cols, uint32_t n_tok) {
  return (type == QTYPE_Q8_0 || type == QTYPE_BF16) && cols && cols <= Q4X_DF_MARKOV_MAX_COLS && cols % 32 == 0 &&
         n_tok && n_tok <= Q4X_DF_MARKOV_MAX_TOK;
}

extern "C" bool q4x_df_markov_pick(uint32_t type, const void* w, const float* x, const float* logits,
                                   uint32_t logits_stride, uint32_t rows, uint32_t cols, uint32_t n_tok, int32_t* out,
                                   void* scratch, void* stream) {
  if (!q4x_df_markov_takes(type, cols, n_tok) || !w || !x || !logits || !out || !scratch || !rows ||
      rows >= (uint32_t) kMarkovNone || logits_stride < rows)
    return false;
  if (type == QTYPE_Q8_0)
    return launch_markov<quant::kQ8_0>(w, x, logits, logits_stride, rows, cols, n_tok, out, scratch, st(stream));
  return launch_markov<quant::kBF16>(w, x, logits, logits_stride, rows, cols, n_tok, out, scratch, st(stream));
}

extern "C" uint64_t q4x_df_topk_scratch(uint32_t rows) {
  return (uint64_t) (rows ? rows : 1) * sizeof(TopkRowScratch);
}

extern "C" bool q4x_df_topk(const float* logits, uint32_t rows, uint32_t vocab, uint32_t k, float* val, int32_t* idx,
                            void* stream) {
  if (!logits || !val || !idx || !rows || !k || k > Q4X_DF_TOPK || vocab < k || vocab > (uint32_t) INT32_MAX)
    return false;
  topk_kernel<<<rows, kThreads, 0, st(stream)>>>(logits, vocab, k, val, idx);
  return ok();
}

extern "C" bool q4x_df_topk_fast(const float* logits, uint32_t rows, uint32_t vocab, uint32_t k, float* val,
                                 int32_t* idx, void* scratch, void* stream) {
  if (!logits || !val || !idx || !rows || !k || k > Q4X_DF_TOPK || vocab < k || vocab > (uint32_t) INT32_MAX)
    return false;
  const hipStream_t ss = st(stream);
  if (!scratch || rows >= 32 || vocab < 4096) {
    topk_kernel<<<rows, kThreads, 0, ss>>>(logits, vocab, k, val, idx);
    return ok();
  }
  auto* sc = (TopkRowScratch*) scratch;
  topk_part_kernel<<<dim3(rows, kTopkSplit), kThreads, 0, ss>>>(logits, vocab, k, sc);
  if (!ok()) return false;
  topk_merge_kernel<<<rows, 32, 0, ss>>>(sc, k, val, idx);
  return ok();
}

extern "C" bool q4x_df_select(const float* val, const int32_t* idx, uint32_t rows, uint32_t k, const float* hp,
                              uint32_t rank, const void* pred, const void* succ, uint32_t vocab, int32_t anchor,
                              float post_softcap, int32_t* path, void* stream) {
  if (!val || !idx || !hp || !pred || !succ || !path || !rows || !k || k > Q4X_DF_TOPK || !rank ||
      rank % Q4X_KV_BLOCK || !vocab || anchor < 0 || (uint32_t) anchor >= vocab || !std::isfinite(post_softcap) ||
      !(post_softcap >= 0.0f))
    return false;
  select_lanes_kernel<<<1, kSelWave, 0, st(stream)>>>(val, idx, rows, k, hp, rank, (const uint8_t*) pred,
                                                      (const uint8_t*) succ, vocab, nullptr, anchor, post_softcap,
                                                      path);
  return ok();
}

extern "C" bool q4x_df_select_lanes(const float* val, const int32_t* idx, uint32_t lanes, uint32_t rows_per_lane,
                                    uint32_t k, const float* hp, uint32_t rank, const void* pred, const void* succ,
                                    uint32_t vocab, const int32_t* anchors, float post_softcap, int32_t* path,
                                    void* stream) {
  if (!val || !idx || !hp || !pred || !succ || !anchors || !path || !lanes || !rows_per_lane || !k ||
      k > Q4X_DF_TOPK || !rank || rank % Q4X_KV_BLOCK || !vocab || !std::isfinite(post_softcap) ||
      !(post_softcap >= 0.0f))
    return false;
  select_lanes_kernel<<<lanes, kSelWave, 0, st(stream)>>>(val, idx, rows_per_lane, k, hp, rank, (const uint8_t*) pred,
                                                          (const uint8_t*) succ, vocab, anchors, -1, post_softcap,
                                                          path);
  return ok();
}
