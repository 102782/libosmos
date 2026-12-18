// Mistral 5 DSA (Sparse MQA Attention + 4-Head FP8 Lightning Indexer) kernels (include/osmos/gpu/m5_ops.h):
//   - m5_dsa_kv_store: paged FP8 (528 B/tok) & BF16 (1024 B/tok) KV store
//   - m5_dsa_ix_k_store / m5_dsa_ix_q_prep / m5_dsa_ix_select: 4-head FP8 indexer + O(N) radix top-2048 selection
//   - m5_dsa_attn: split-K deterministic FP32 sparse MQA attention (HQ=16, HKV=1, HD=256, NoPE)
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

#include "block.h"
#include "launch.h"
#include "port.h"
#include "round.h"
#include "select.h"
#include "x16side.h"

extern "C" {
#include "osmos/gpu/m5_ops.h"
}

namespace {

using launches::ok;
using launches::st;

constexpr uint32_t kFp8RowBytes = 528u;
constexpr uint32_t kBf16RowBytes = 1024u;
constexpr uint32_t kIxRowBytes = 132u;
constexpr float kIxAmaxFloor = 1e-10f;

// Upward power-of-two UE8M0 scale matching indexer.py:_ue8m0_scale_from_amax & sparse_mqa_fp8_cache.py
__device__ inline void ue8m0_from_amax(float amax, float amax_floor, float* scale_out, float* qscale_out) {
  const float a = fmaxf(amax, amax_floor);
  const float raw = a * (1.0f / rnd::kFp8Max);
  const uint32_t sbits = (__float_as_uint(raw) + 0x007FFFFFu) & 0x7F800000u;
  const float sc = __uint_as_float(sbits);
  *scale_out = sc;
  *qscale_out = sc == 0.0f ? 0.0f : (1.0f / sc);
}

__device__ inline uint8_t f32_to_e4m3_byte(float x) {
  const float clamped = fminf(fmaxf(x, -rnd::kFp8Max), rnd::kFp8Max);
  return (uint8_t) rnd::e4m3_code(rnd::e4m3(clamped));
}

__device__ inline uint16_t f32_to_bf16_u16(float x) {
  uint32_t u = __float_as_uint(x);
  if ((u & 0x7fffffffu) <= 0x7f800000u) u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t) (u >> 16);
}

__device__ inline float bf16_u16_to_f32(uint16_t b) { return __uint_as_float((uint32_t) b << 16); }

__device__ inline uint64_t paged_off(const int32_t* const* pages, uint32_t seq, uint32_t pos, uint32_t page_shift,
                                     uint64_t page_stride, uint32_t row_bytes) {
  const uint32_t mask = (1u << page_shift) - 1u;
  const uint32_t pg = (uint32_t) pages[seq][pos >> page_shift];
  return (uint64_t) pg * page_stride + (uint64_t) (pos & mask) * row_bytes;
}

// ---- Paged KV Store (FP8 528 B/tok or BF16 1024 B/tok) ----

// 1 block (128 threads) per token; 4 groups of 128 values (K[0..127], K[128..255], V[0..127], V[128..255])
__global__ __launch_bounds__(128) void dsa_kv_store_fp8_kernel(const uint32_t* seq_of, const uint32_t* pos_of,
                                                               const int32_t* const* pages, uint32_t page_shift,
                                                               uint64_t page_stride, uint8_t* kv_base, const float* k,
                                                               const float* v) {
  __shared__ float lds[4];
  const uint32_t t = blockIdx.x, tid = threadIdx.x;
  const uint32_t wave = tid >> 5, lane = tid & 31u;
  uint8_t* row = kv_base + paged_off(pages, seq_of[t], pos_of[t], page_shift, page_stride, kFp8RowBytes);
  float* scales = (float*) (row + 512u);

  const float* srcs[2] = {k + (uint64_t) t * 256u, v + (uint64_t) t * 256u};
  for (uint32_t part = 0; part < 2u; part++) {
    for (uint32_t g = 0; g < 2u; g++) {
      const float val = srcs[part][g * 128u + tid];
      const float wm = rnd::wave_amax(fabsf(val));
      if (lane == 0u) lds[wave] = wm;
      __syncthreads();
      const float amax = fmaxf(fmaxf(lds[0], lds[1]), fmaxf(lds[2], lds[3]));
      float sc, qsc;
      ue8m0_from_amax(amax, 0.0f, &sc, &qsc);
      row[part * 256u + g * 128u + tid] = f32_to_e4m3_byte(val * qsc);
      if (tid == 0u) scales[part * 2u + g] = sc;
      __syncthreads();
    }
  }
}

__global__ __launch_bounds__(256) void dsa_kv_store_bf16_kernel(const uint32_t* seq_of, const uint32_t* pos_of,
                                                                const int32_t* const* pages, uint32_t page_shift,
                                                                uint64_t page_stride, uint8_t* kv_base, const float* k,
                                                                const float* v) {
  const uint32_t t = blockIdx.x, tid = threadIdx.x;
  uint16_t* row = (uint16_t*) (kv_base + paged_off(pages, seq_of[t], pos_of[t], page_shift, page_stride, kBf16RowBytes));
  row[tid] = f32_to_bf16_u16(k[(uint64_t) t * 256u + tid]);
  row[256u + tid] = f32_to_bf16_u16(v[(uint64_t) t * 256u + tid]);
}

// ---- Indexer K LayerNorm + BF16 round + FP8 UE8M0 paged store (132 B/tok) ----

__global__ __launch_bounds__(128) void dsa_ix_k_store_kernel(const uint32_t* seq_of, const uint32_t* pos_of,
                                                             const int32_t* const* pages, uint32_t page_shift,
                                                             uint64_t page_stride, uint8_t* ix_base,
                                                             const float* ik_raw, const float* kw, const float* kb,
                                                             float eps) {
  __shared__ float lds[128];
  const uint32_t t = blockIdx.x, tid = threadIdx.x;
  const float x = ik_raw[(uint64_t) t * 128u + tid];
  const float mean = block_sum<128>(x, lds) * (1.0f / 128.0f);
  const float diff = x - mean;
  const float var = block_sum<128>(diff * diff, lds) * (1.0f / 128.0f);
  const float normed = rnd::bf16_round(fmaf(diff * rsqrtf(var + eps), kw[tid], kb[tid]));

  // amax over 128 threads
  const float wm = rnd::wave_amax(fabsf(normed));
  if ((tid & 31u) == 0u) lds[tid >> 5] = wm;
  __syncthreads();
  const float amax = fmaxf(fmaxf(lds[0], lds[1]), fmaxf(lds[2], lds[3]));
  float sc, qsc;
  ue8m0_from_amax(amax, kIxAmaxFloor, &sc, &qsc);

  uint8_t* row = ix_base + paged_off(pages, seq_of[t], pos_of[t], page_shift, page_stride, kIxRowBytes);
  row[tid] = f32_to_e4m3_byte(normed * qsc);
  if (tid == 0u) *(float*) (row + 128u) = sc;
}

// ---- Indexer Q FP8 UE8M0 quant -> dequantized Q + scaled weights ----

__global__ __launch_bounds__(128) void dsa_ix_q_prep_kernel(const float* iq_raw, const float* iw_raw, uint32_t H,
                                                            float w_scale, float* iq_deq, float* iw_scaled) {
  __shared__ float lds[4];
  const uint32_t t = blockIdx.y, h = blockIdx.x, tid = threadIdx.x;
  const uint64_t base = ((uint64_t) t * H + h) * 128u;
  const float v = iq_raw[base + tid];
  const float wm = rnd::wave_amax(fabsf(v));
  if ((tid & 31u) == 0u) lds[tid >> 5] = wm;
  __syncthreads();
  const float amax = fmaxf(fmaxf(lds[0], lds[1]), fmaxf(lds[2], lds[3]));
  float sc, qsc;
  ue8m0_from_amax(amax, kIxAmaxFloor, &sc, &qsc);
  iq_deq[base + tid] = rnd::e4m3_value_finite(f32_to_e4m3_byte(v * qsc)) * sc;
  if (tid == 0u) iw_scaled[(uint64_t) t * H + h] = iw_raw[(uint64_t) t * H + h] * w_scale;
}

// ---- Indexer Score (Tiled WMMA Prefill + Register-Resident Persistent Decode) + select.h Top-K ----

constexpr uint32_t kIxDecThreads = 256u;  // 8 warps = 8 keys per tile step
constexpr uint32_t kIxDecMaxBlks = 160u;  // saturates GPU DRAM without redundant Q reload
constexpr uint32_t kIxDecGrp = 4u;        // grouped same-seq decode verify tokens sharing 1 key pass
constexpr uint32_t kIxMaxChunkK = 2048u;

// Exact FP8 E4M3FN byte -> IEEE 754 FP16 (all 256 codes 0-ULP exact with (_Float16)rnd::e4m3_value_finite(c))
__device__ inline _Float16 e4m3_to_f16(uint32_t c) {
  constexpr uint16_t kSub[8] = {0x0000u, 0x1800u, 0x1C00u, 0x1E00u, 0x2000u, 0x2100u, 0x2200u, 0x2300u};
  const uint32_t mag = c & 0x7Fu;
  const uint16_t bits = (uint16_t) (((c & 0x80u) << 8) | (mag >= 8u ? ((mag << 7) + 0x2000u) : kSub[mag]));
  return __builtin_bit_cast(_Float16, bits);
}

__device__ inline uint32_t flt_to_ord(float v) {
  if (isnan(v)) return 0u;
  const float cv = (v == 0.0f) ? 0.0f : v;
  const uint32_t u = __float_as_uint(cv);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Pack iq_deq[t, h, 128] -> unscaled exact _Float16 q_f16[h, t, 128] (head-major) + w_eff[t, h] = iw_scaled * q_sc
__global__ __launch_bounds__(128) void dsa_ix_q_pack_f16_kernel(const float* iq_deq, const float* iw_scaled, uint32_t H,
                                                                _Float16* q_f16, float* w_eff) {
  __shared__ float lds[4];
  const uint32_t t = blockIdx.y, h = blockIdx.x, tid = threadIdx.x;
  const uint64_t base = ((uint64_t) t * H + h) * 128u;
  const float v = iq_deq[base + tid];
  const float wm = rnd::wave_amax(fabsf(v));
  if ((tid & 31u) == 0u) lds[tid >> 5] = wm;
  __syncthreads();
  const float amax = fmaxf(fmaxf(lds[0], lds[1]), fmaxf(lds[2], lds[3]));
  float sc = 0.0f, qsc = 0.0f;
  if (amax > 0.0f) ue8m0_from_amax(amax, 0.0f, &sc, &qsc);
  q_f16[((uint64_t) h * gridDim.y + t) * 128u + tid] = (_Float16) (v * qsc);
  if (tid == 0u) w_eff[(uint64_t) t * H + h] = iw_scaled[(uint64_t) t * H + h] * sc;
}

// Tiled WMMA prefill indexer (read=true): 64 tokens x 64 keys per block (8 warps = 2x4, 32x16 per warp).
// Static LDS = 35.0 KB (<= 48 KB); exact FP8->FP16 inputs, FP32 WMMA accumulate, 0-ULP split & batch invariant!
constexpr uint32_t kWmTok = 64u, kWmKeys = 64u, kWmPad = 8u, kWmRow = 128u + kWmPad;
__global__ __launch_bounds__(256) void dsa_ix_score_wmma_kernel(const uint32_t* seq_of, const uint32_t* pos_of,
                                                                const int32_t* const* pages, uint32_t page_shift,
                                                                uint64_t page_stride, const uint8_t* ix_base,
                                                                const _Float16* q_f16, const float* w_eff,
                                                                uint32_t n_tokens, uint32_t H, uint32_t topk,
                                                                uint32_t max_ctx, float* scores) {
  __shared__ __attribute__((aligned(32))) _Float16 sh_k[kWmKeys * kWmRow];
  __shared__ __attribute__((aligned(32))) _Float16 sh_q[kWmTok * kWmRow];
  __shared__ float sh_ks[kWmKeys];
  __shared__ float sh_weff[kWmTok];
  __shared__ uint32_t sh_seq[kWmTok];
  __shared__ uint32_t sh_nctx[kWmTok];

  const uint32_t t0 = blockIdx.y * kWmTok, g0 = blockIdx.x * kWmKeys;
  const uint32_t nt = n_tokens - t0 < kWmTok ? n_tokens - t0 : kWmTok;
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
  const uint32_t wm = warp >> 2, wn = warp & 3u;

  if (tid < kWmTok) {
    sh_seq[tid] = tid < nt ? seq_of[t0 + tid] : 0u;
    sh_nctx[tid] = tid < nt ? (pos_of[t0 + tid] + 1u) : 0u;
  }
  __syncthreads();

  // Walk unique sequences present in [t0, t0 + nt) (1 pass for single-seq, handles batched multi-seq 0-ULP exact!)
  uint64_t rem = (nt == 64u) ? ~0ull : ((1ull << nt) - 1ull);
  while (rem) {
    const uint32_t first = (uint32_t) __ffsll((long long) rem) - 1u;
    const uint32_t seq = sh_seq[first];
    uint64_t mask = 0ull;
    uint32_t most = 0u;
    for (uint32_t t = first; t < nt; t++) {
      if (((rem >> t) & 1ull) && sh_seq[t] == seq) {
        mask |= (1ull << t);
        const uint32_t nc = sh_nctx[t];
        if (nc > topk && nc > most) most = nc;
      }
    }
    rem &= ~mask;
    if (g0 >= most) continue;

    const uint32_t ng = most - g0 < kWmKeys ? most - g0 : kWmKeys;
    const int32_t* pg_tbl = pages[seq];
    const uint32_t pg_mask = (1u << page_shift) - 1u;
    for (uint32_t r = warp; r < kWmKeys; r += 8u) {
      _Float16* dst = sh_k + r * kWmRow + lane * 4u;
      if (r < ng) {
        const uint32_t pos = g0 + r;
        const uint8_t* row = ix_base + (uint64_t) (uint32_t) pg_tbl[pos >> page_shift] * page_stride +
                             (uint64_t) (pos & pg_mask) * kIxRowBytes;
        uint32_t k4;
        __builtin_memcpy(&k4, row + lane * 4u, 4);
        dst[0] = e4m3_to_f16(k4 & 0xFFu);
        dst[1] = e4m3_to_f16((k4 >> 8) & 0xFFu);
        dst[2] = e4m3_to_f16((k4 >> 16) & 0xFFu);
        dst[3] = e4m3_to_f16(k4 >> 24);
        if (lane == 0u) sh_ks[r] = *(const float*) (row + 128u);
      } else {
        dst[0] = (_Float16) 0.0f;
        dst[1] = (_Float16) 0.0f;
        dst[2] = (_Float16) 0.0f;
        dst[3] = (_Float16) 0.0f;
        if (lane == 0u) sh_ks[r] = 0.0f;
      }
    }

    osmos_f8 sc[2] = {};
    for (uint32_t h = 0u; h < H; h++) {
      __syncthreads();
      if (tid < kWmTok) sh_weff[tid] = tid < nt ? w_eff[(uint64_t) (t0 + tid) * H + h] : 0.0f;
      const _Float16* qh_src = q_f16 + ((uint64_t) h * n_tokens + t0) * 128u;
      for (uint32_t r = warp; r < kWmTok; r += 8u) {
        uint2* dst2 = (uint2*) (sh_q + r * kWmRow + lane * 4u);
        *dst2 = r < nt ? *(const uint2*) (qh_src + (uint64_t) r * 128u + lane * 4u) : make_uint2(0u, 0u);
      }
      __syncthreads();

      osmos_f8 acc[2] = {};
#pragma unroll 2
      for (uint32_t kc = 0u; kc < 8u; kc++) {
        const osmos_fa a0 = osmos_load_a(sh_q + (wm * 32u + 0u) * kWmRow + kc * 16u, kWmRow);
        const osmos_fa a1 = osmos_load_a(sh_q + (wm * 32u + 16u) * kWmRow + kc * 16u, kWmRow);
        const osmos_fb b0 = osmos_load_b_s(sh_k + (wn * 16u) * kWmRow + kc * 16u, kWmRow);
        acc[0] = osmos_mma(a0, b0, acc[0]);
        acc[1] = osmos_mma(a1, b0, acc[1]);
      }
#pragma unroll
      for (int rm = 0; rm < 2; rm++) {
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const float wh = sh_weff[wm * 32u + (uint32_t) rm * 16u + (uint32_t) osmos_acc_row(j)];
          sc[rm][j] = fmaf(wh, fmaxf(acc[rm][j], 0.0f), sc[rm][j]);
        }
      }
    }

#pragma unroll
    for (int rm = 0; rm < 2; rm++) {
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const uint32_t r = wm * 32u + (uint32_t) rm * 16u + (uint32_t) osmos_acc_row(j);
        const uint32_t c = wn * 16u + (uint32_t) osmos_acc_col(j);
        const uint32_t g = g0 + c;
        if (r < nt && ((mask >> r) & 1ull) && sh_nctx[r] > topk && g < sh_nctx[r]) {
          scores[(uint64_t) (t0 + r) * max_ctx + g] = sc[rm][j] * sh_ks[c];
        }
      }
    }
    if (rem) __syncthreads();
  }
}

// Persistent register-resident decode indexer (read=false, 1 token/row): zero LDS, zero syncs, 0-ULP bit-exact!
template <uint32_t MAXH>
__global__ __launch_bounds__(kIxDecThreads) void dsa_ix_score_dec1_kernel(
    const uint32_t* seq_of, const uint32_t* pos_of, const int32_t* const* pages, uint32_t page_shift,
    uint64_t page_stride, const uint8_t* ix_base, const float* iq_deq, const float* iw_scaled, uint32_t H,
    uint32_t topk, uint32_t max_ctx, float* scores) {
  const uint32_t t = blockIdx.y;
  const uint32_t n_ctx = pos_of[t] + 1u;
  if (n_ctx <= topk) return;
  const uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t n_tiles = (n_ctx + 7u) >> 3;
  const uint32_t per = (n_tiles + gridDim.x - 1u) / gridDim.x;
  const uint32_t t_lo = blockIdx.x * per;
  if (t_lo >= n_tiles) return;
  const uint32_t t_hi = t_lo + per < n_tiles ? t_lo + per : n_tiles;

  float qreg[MAXH][4];
  float wreg[MAXH];
#pragma unroll
  for (uint32_t h = 0u; h < MAXH; h++) {
    if (MAXH == 4u || h < H) {
      const float4 qv = *(const float4*) (iq_deq + ((uint64_t) t * H + h) * 128u + lane * 4u);
      qreg[h][0] = qv.x, qreg[h][1] = qv.y, qreg[h][2] = qv.z, qreg[h][3] = qv.w;
      wreg[h] = iw_scaled[(uint64_t) t * H + h];
    }
  }

  const int32_t* pg_tbl = pages[seq_of[t]];
  const uint32_t pg_mask = (1u << page_shift) - 1u;
  float* out = scores + (uint64_t) t * max_ctx;

  for (uint32_t tile = t_lo; tile < t_hi; tile++) {
    const uint32_t j = tile * 8u + warp;
    if (j >= n_ctx) break;
    const uint8_t* row = ix_base + (uint64_t) (uint32_t) pg_tbl[j >> page_shift] * page_stride +
                         (uint64_t) (j & pg_mask) * kIxRowBytes;
    uint32_t k4;
    __builtin_memcpy(&k4, row + lane * 4u, 4);
    const float ks = *(const float*) (row + 128u);
    const float kv0 = rnd::e4m3_value_finite(k4 & 0xFFu) * ks;
    const float kv1 = rnd::e4m3_value_finite((k4 >> 8) & 0xFFu) * ks;
    const float kv2 = rnd::e4m3_value_finite((k4 >> 16) & 0xFFu) * ks;
    const float kv3 = rnd::e4m3_value_finite(k4 >> 24) * ks;

    float total = 0.0f;
#pragma unroll
    for (uint32_t h = 0u; h < MAXH; h++) {
      if (MAXH == 4u || h < H) {
        float d = fmaf(qreg[h][0], kv0, fmaf(qreg[h][1], kv1, fmaf(qreg[h][2], kv2, qreg[h][3] * kv3)));
        for (int off = 16; off > 0; off >>= 1) d += osmos_shfl_xor_f(d, off);
        if (d > 0.0f) total = fmaf(wreg[h], d, total);
      }
    }
    if (lane == 0u) out[j] = total;
  }
}

// Persistent grouped decode indexer (read=false, speculative verify with H=4): shares 1 key pass across up to 4 tokens!
__global__ __launch_bounds__(kIxDecThreads) void dsa_ix_score_dec_grp_kernel(
    const uint32_t* seq_of, const uint32_t* pos_of, const int32_t* const* pages, uint32_t page_shift,
    uint64_t page_stride, const uint8_t* ix_base, const float* iq_deq, const float* iw_scaled, uint32_t n_tokens,
    uint32_t topk, uint32_t max_ctx, float* scores) {
  __shared__ float sh_q[kIxDecGrp][4][128];
  __shared__ float sh_w[kIxDecGrp][4];
  const uint32_t t0 = blockIdx.y * kIxDecGrp;
  const uint32_t nt = n_tokens - t0 < kIxDecGrp ? n_tokens - t0 : kIxDecGrp;
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;

  uint32_t seqs[kIxDecGrp], nctx[kIxDecGrp];
  for (uint32_t ti = 0u; ti < kIxDecGrp; ti++) {
    seqs[ti] = ti < nt ? seq_of[t0 + ti] : 0u;
    nctx[ti] = ti < nt ? (pos_of[t0 + ti] + 1u) : 0u;
  }
  for (uint32_t i = tid; i < nt * 4u * 128u; i += kIxDecThreads) {
    const uint32_t ti = i >> 9, h = (i >> 7) & 3u, d = i & 127u;
    sh_q[ti][h][d] = iq_deq[(uint64_t) (t0 + ti) * 512u + h * 128u + d];
  }
  if (tid < nt * 4u) sh_w[tid >> 2][tid & 3u] = iw_scaled[(uint64_t) (t0 + (tid >> 2)) * 4u + (tid & 3u)];
  __syncthreads();

  uint32_t rem = (1u << nt) - 1u;
  const uint32_t pg_mask = (1u << page_shift) - 1u;
  while (rem) {
    const uint32_t first = (uint32_t) __ffs((int) rem) - 1u;
    const uint32_t seq = seqs[first];
    uint32_t mask = 0u, most = 0u;
    for (uint32_t ti = first; ti < nt; ti++) {
      if (((rem >> ti) & 1u) && seqs[ti] == seq) {
        mask |= (1u << ti);
        if (nctx[ti] > topk && nctx[ti] > most) most = nctx[ti];
      }
    }
    rem &= ~mask;
    if (!most) continue;

    const uint32_t n_tiles = (most + 7u) >> 3;
    const uint32_t per = (n_tiles + gridDim.x - 1u) / gridDim.x;
    const uint32_t t_lo = blockIdx.x * per;
    if (t_lo >= n_tiles) continue;
    const uint32_t t_hi = t_lo + per < n_tiles ? t_lo + per : n_tiles;
    const int32_t* pg_tbl = pages[seq];

    for (uint32_t tile = t_lo; tile < t_hi; tile++) {
      const uint32_t j = tile * 8u + warp;
      if (j >= most) break;
      const uint8_t* row = ix_base + (uint64_t) (uint32_t) pg_tbl[j >> page_shift] * page_stride +
                           (uint64_t) (j & pg_mask) * kIxRowBytes;
      uint32_t k4;
      __builtin_memcpy(&k4, row + lane * 4u, 4);
      const float ks = *(const float*) (row + 128u);
      const float kv0 = rnd::e4m3_value_finite(k4 & 0xFFu) * ks;
      const float kv1 = rnd::e4m3_value_finite((k4 >> 8) & 0xFFu) * ks;
      const float kv2 = rnd::e4m3_value_finite((k4 >> 16) & 0xFFu) * ks;
      const float kv3 = rnd::e4m3_value_finite(k4 >> 24) * ks;

      for (uint32_t ti = 0u; ti < nt; ti++) {
        if (!((mask >> ti) & 1u) || nctx[ti] <= topk || j >= nctx[ti]) continue;
        float total = 0.0f;
#pragma unroll
        for (uint32_t h = 0u; h < 4u; h++) {
          const float* qh = sh_q[ti][h] + lane * 4u;
          float d = fmaf(qh[0], kv0, fmaf(qh[1], kv1, fmaf(qh[2], kv2, qh[3] * kv3)));
          for (int off = 16; off > 0; off >>= 1) d += osmos_shfl_xor_f(d, off);
          if (d > 0.0f) total = fmaf(sh_w[ti][h], d, total);
        }
        if (lane == 0u) scores[(uint64_t) (t0 + ti) * max_ctx + j] = total;
      }
    }
  }
}

// Deterministic top-K selection reusing shared kernels/select.h (8-wave radix select + LDS candidate cache + ballots)
__global__ __launch_bounds__(sel::kSelectThreads) void dsa_ix_sel_single_kernel(
    const uint32_t* pos_of, const float* scores, uint32_t topk, uint32_t max_ctx, int32_t* sel_out, int32_t* npick) {
  const uint32_t t = blockIdx.x;
  const uint32_t n_ctx = pos_of[t] + 1u;
  if (n_ctx <= topk) {
    if (threadIdx.x == 0u) npick[t] = 0;
    return;
  }
  const float* sc = scores + (uint64_t) t * max_ctx;
  int32_t* dst = sel_out + (uint64_t) t * topk;
  sel::select_core(
      n_ctx, topk, [&](uint32_t c) { return flt_to_ord(sc[c]); },
      [&](uint32_t c, uint32_t slot) { dst[slot] = (int32_t) c; });
  if (threadIdx.x == 0u) npick[t] = (int32_t) topk;
}

__global__ __launch_bounds__(sel::kSelectThreads) void dsa_ix_sel_chunk_kernel(
    const uint32_t* pos_of, const float* scores, uint32_t topk, uint32_t max_ctx, uint32_t* ckey, uint32_t* citem,
    uint32_t* ccount) {
  const uint32_t m = blockIdx.x, t = blockIdx.y;
  const uint32_t n_ctx = pos_of[t] + 1u;
  if (n_ctx <= topk) {
    if (threadIdx.x == 0u) ccount[t * sel::kChunks + m] = 0u;
    return;
  }
  const float* sc = scores + (uint64_t) t * max_ctx;
  const uint32_t per = (n_ctx + sel::kChunks - 1u) / sel::kChunks;
  const uint32_t lo = min(n_ctx, m * per), hi = min(n_ctx, lo + per);
  uint32_t* ck = ckey + ((uint64_t) t * sel::kChunks + m) * topk;
  uint32_t* ci = citem + ((uint64_t) t * sel::kChunks + m) * topk;
  const uint32_t got = sel::select_core(
      hi - lo, topk, [&](uint32_t c) { return flt_to_ord(sc[lo + c]); },
      [&](uint32_t c, uint32_t slot) { ck[slot] = flt_to_ord(sc[lo + c]), ci[slot] = lo + c; });
  if (threadIdx.x == 0u) ccount[t * sel::kChunks + m] = got;
}

__global__ __launch_bounds__(sel::kSelectThreads) void dsa_ix_sel_merge_kernel(
    const uint32_t* pos_of, uint32_t topk, int32_t* sel_out, int32_t* npick, const uint32_t* ckey,
    const uint32_t* citem, const uint32_t* ccount) {
  __shared__ uint32_t off[sel::kChunks + 1u];
  const uint32_t tid = threadIdx.x, t = blockIdx.x;
  const uint32_t n_ctx = pos_of[t] + 1u;
  if (n_ctx <= topk) {
    if (tid == 0u) npick[t] = 0;
    return;
  }
  if (tid == 0u) {
    off[0] = 0u;
    for (uint32_t m = 0u; m < sel::kChunks; m++) off[m + 1u] = off[m] + ccount[t * sel::kChunks + m];
  }
  __syncthreads();
  const uint32_t* ck = ckey + (uint64_t) t * sel::kChunks * topk;
  const uint32_t* ci = citem + (uint64_t) t * sel::kChunks * topk;
  int32_t* dst = sel_out + (uint64_t) t * topk;
  const auto at = [&](uint32_t i) { return sel::chunk_slot(off, topk, i); };
  sel::select_core(
      off[sel::kChunks], topk, [&](uint32_t i) { return ck[at(i)]; },
      [&](uint32_t i, uint32_t slot) { dst[slot] = (int32_t) ci[at(i)]; });
  if (tid == 0u) npick[t] = (int32_t) topk;
}

inline uint64_t dsa_ix_meta_bytes(uint32_t n_tokens, uint32_t max_ctx) {
  const uint64_t q_b = (((uint64_t) n_tokens * 8u * 128u * sizeof(_Float16) + 255ull) & ~255ull) +
                       (((uint64_t) n_tokens * 8u * sizeof(float) + 255ull) & ~255ull);
  const uint32_t nt_c = n_tokens < sel::kChunkTok ? n_tokens : sel::kChunkTok;
  uint32_t max_k = max_ctx / (4u * sel::kChunks);
  if (max_k > kIxMaxChunkK) max_k = kIxMaxChunkK;
  const uint64_t ch_b = max_k ? ((sel::chunk_words(nt_c, max_k) * sizeof(uint32_t) + 255ull) & ~255ull) : 0ull;
  return q_b > ch_b ? q_b : ch_b;
}

// ---- Split-K Deterministic FP32 Sparse MQA Attention (HQ=16, HKV=1, HD=256, NoPE) ----
// Each block processes one (token t, chunk c of kAttnChunk=128 keys) for ALL 16 Q heads sharing 1 K/V vector!
// 256 threads = 16 Q heads x 16 lanes per Q head (2 sub-warps per wave -> 16 dims per thread in registers!).
// Reading K[256] and V[256] ONCE into 2 KB LDS serves all 16 Q heads simultaneously!

constexpr uint32_t kAttnChunk = 128u;
constexpr uint32_t kAttnMaxChunks = 16u;  // 16 * 128 = 2048 = max topk!

template <bool FP8_KV>
__global__ __launch_bounds__(256) void dsa_attn_split_kernel(const uint32_t* seq_of, const uint32_t* pos_of,
                                                             const int32_t* const* pages, uint32_t page_shift,
                                                             uint64_t kv_page_stride, const uint8_t* kv_base,
                                                             const float* q, const int32_t* sel, const int32_t* npick,
                                                             uint32_t topk, float scale, float* scratch) {
  constexpr uint32_t kHQ = 16u, kHD = 256u, kSub = 16u, kPer = kHD / kSub;  // 16 dims/thread
  __shared__ float sh_k[kHD];
  __shared__ float sh_v[kHD];

  const uint32_t t = blockIdx.y;
  const uint32_t c = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t h = tid >> 4;    // 0..15 (query head)
  const uint32_t sub = tid & 15u; // 0..15 (16-lane group inside a 32-lane wave!)

  const uint32_t np = npick ? (uint32_t) npick[t] : 0u;
  const uint32_t n_keys = np ? np : (pos_of[t] + 1u);
  const uint32_t k0 = c * kAttnChunk;
  const uint32_t k1 = k0 + kAttnChunk < n_keys ? (k0 + kAttnChunk) : n_keys;

  const uint64_t slot_stride = (uint64_t) kHQ * (kHD + 2u);
  float* out_slot = scratch + ((uint64_t) t * kAttnMaxChunks + c) * slot_stride + (uint64_t) h * (kHD + 2u);
  if (k0 >= k1) {
    if (sub == 0u) out_slot[kHD] = -INFINITY, out_slot[kHD + 1u] = 0.0f;
    return;
  }

  // Load this thread's 16 Q elements into registers ONCE
  const float* qh = q + ((uint64_t) t * kHQ + h) * kHD;
  float qreg[kPer], oreg[kPer];
#pragma unroll
  for (uint32_t j = 0; j < kPer; j++) {
    qreg[j] = qh[j * kSub + sub];
    oreg[j] = 0.0f;
  }
  float m = -INFINITY, l = 0.0f;

  const uint32_t seq = seq_of[t];
  const int32_t* tsel = np ? (sel + (uint64_t) t * topk) : nullptr;
  const uint32_t row_bytes = FP8_KV ? kFp8RowBytes : kBf16RowBytes;

  for (uint32_t ki = k0; ki < k1; ki++) {
    const uint32_t pos = tsel ? (uint32_t) tsel[ki] : ki;
    const uint8_t* row = kv_base + paged_off(pages, seq, pos, page_shift, kv_page_stride, row_bytes);
    if constexpr (FP8_KV) {
      const float* sc = (const float*) (row + 512u);
      const uint32_t g = tid >> 7;  // 0 or 1
      sh_k[tid] = rnd::e4m3_value_finite(row[tid]) * sc[g];
      sh_v[tid] = rnd::e4m3_value_finite(row[256u + tid]) * sc[2u + g];
    } else {
      const uint16_t* r16 = (const uint16_t*) row;
      sh_k[tid] = bf16_u16_to_f32(r16[tid]);
      sh_v[tid] = bf16_u16_to_f32(r16[256u + tid]);
    }
    __syncthreads();

    float dot = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < kPer; j++) dot = fmaf(qreg[j], sh_k[j * kSub + sub], dot);
    dot += osmos_shfl_xor_f(dot, 1);
    dot += osmos_shfl_xor_f(dot, 2);
    dot += osmos_shfl_xor_f(dot, 4);
    dot += osmos_shfl_xor_f(dot, 8);

    const float sc_dot = dot * scale;
    const float nm = fmaxf(m, sc_dot);
    const float alpha = m == -INFINITY ? 0.0f : expf(m - nm);
    const float p = expf(sc_dot - nm);
    l = fmaf(l, alpha, p);
#pragma unroll
    for (uint32_t j = 0; j < kPer; j++) oreg[j] = fmaf(p, sh_v[j * kSub + sub], oreg[j] * alpha);
    m = nm;
    __syncthreads();
  }

#pragma unroll
  for (uint32_t j = 0; j < kPer; j++) out_slot[j * kSub + sub] = oreg[j];
  if (sub == 0u) out_slot[kHD] = m, out_slot[kHD + 1u] = l;
}

// Merge chunks 0..n_chunks-1 in fixed ascending chunk order -> exact 0-ULP determinism!
__global__ __launch_bounds__(256) void dsa_attn_merge_kernel(const float* scratch, uint32_t n_chunks, float* out,
                                                             Q4xX16 side) {
  constexpr uint32_t kHQ = 16u, kHD = 256u;
  const uint32_t t = blockIdx.y;
  const uint32_t h = blockIdx.x;
  const uint32_t d = threadIdx.x;
  const uint64_t slot_stride = (uint64_t) kHQ * (kHD + 2u);
  const float* base = scratch + (uint64_t) t * kAttnMaxChunks * slot_stride + (uint64_t) h * (kHD + 2u);

  float m = -INFINITY;
  for (uint32_t c = 0; c < n_chunks; c++) {
    const float mc = base[(uint64_t) c * slot_stride + kHD];
    if (mc > m) m = mc;
  }
  float l = 0.0f, acc = 0.0f;
  for (uint32_t c = 0; c < n_chunks; c++) {
    const float* sl = base + (uint64_t) c * slot_stride;
    const float mc = sl[kHD], lc = sl[kHD + 1u];
    if (lc > 0.0f) {
      const float w = expf(mc - m);
      l = fmaf(lc, w, l);
      acc = fmaf(sl[d], w, acc);
    }
  }
  const float y = l > 0.0f ? (acc / l) : 0.0f;
  if (out) out[((uint64_t) t * kHQ + h) * kHD + d] = y;
  x16_side_rc(side, t, h * kHD + d, y);
}

}  // namespace

extern "C" bool m5_dsa_kv_store(const M5DsaBatch* b, const float* k, const float* v, uint32_t head_dim, bool fp8_kv,
                                void* stream) {
  if (!b || !b->n_tokens || !b->kv_base || !b->seq_of || !b->pos_of || !b->pages || !k || !v || head_dim != 256u)
    return false;
  if (fp8_kv)
    dsa_kv_store_fp8_kernel<<<b->n_tokens, 128, 0, st(stream)>>>(b->seq_of, b->pos_of, b->pages, b->page_shift,
                                                                 b->kv_page_stride, b->kv_base, k, v);
  else
    dsa_kv_store_bf16_kernel<<<b->n_tokens, 256, 0, st(stream)>>>(b->seq_of, b->pos_of, b->pages, b->page_shift,
                                                                  b->kv_page_stride, b->kv_base, k, v);
  return ok();
}

extern "C" bool m5_dsa_ix_k_store(const M5DsaBatch* b, const float* ik_raw, const float* kn_w, const float* kn_b,
                                  float ix_eps, uint32_t ix_dim, void* stream) {
  if (!b || !b->n_tokens || !b->ix_base || !b->seq_of || !b->pos_of || !b->pages || !ik_raw || !kn_w || !kn_b ||
      ix_dim != 128u)
    return false;
  dsa_ix_k_store_kernel<<<b->n_tokens, 128, 0, st(stream)>>>(b->seq_of, b->pos_of, b->pages, b->page_shift,
                                                             b->ix_page_stride, b->ix_base, ik_raw, kn_w, kn_b, ix_eps);
  return ok();
}

extern "C" bool m5_dsa_ix_q_prep(const float* iq_raw, const float* iw_raw, uint32_t n_tokens, uint32_t ix_heads,
                                 uint32_t ix_dim, float* iq_deq, float* iw_scaled, void* stream) {
  if (!iq_raw || !iw_raw || !iq_deq || !iw_scaled || !n_tokens || !ix_heads || ix_heads > 8u || ix_dim != 128u)
    return false;
  const float w_scale = 1.0f / sqrtf((float) (ix_heads * ix_dim));
  dsa_ix_q_prep_kernel<<<dim3(ix_heads, n_tokens), 128, 0, st(stream)>>>(iq_raw, iw_raw, ix_heads, w_scale, iq_deq,
                                                                         iw_scaled);
  return ok();
}

extern "C" uint64_t m5_dsa_ix_scratch(uint32_t max_tokens, uint32_t max_ctx) {
  return dsa_ix_meta_bytes(max_tokens, max_ctx) + (uint64_t) max_tokens * max_ctx * sizeof(float);
}

extern "C" bool m5_dsa_ix_select(const M5DsaBatch* b, const float* iq_deq, const float* iw_scaled, uint32_t ix_heads,
                                 uint32_t ix_dim, uint32_t topk, uint32_t max_ctx, bool read, int32_t* sel,
                                 int32_t* npick, void* scratch, void* stream) {
  if (!b || !b->n_tokens || !b->ix_base || !b->seq_of || !b->pos_of || !b->pages || !iq_deq || !iw_scaled || !sel ||
      !npick || !scratch || !ix_heads || ix_heads > 8u || ix_dim != 128u || !topk || !max_ctx)
    return false;
  const hipStream_t s = st(stream);
  const uint64_t meta_b = dsa_ix_meta_bytes(b->n_tokens, max_ctx);
  float* scores = (float*) ((uint8_t*) scratch + meta_b);

  if (read) {
    _Float16* q_f16 = (_Float16*) scratch;
    const uint64_t q_bytes = ((uint64_t) b->n_tokens * ix_heads * 128u * sizeof(_Float16) + 255ull) & ~255ull;
    float* w_eff = (float*) ((uint8_t*) scratch + q_bytes);
    dsa_ix_q_pack_f16_kernel<<<dim3(ix_heads, b->n_tokens), 128, 0, s>>>(iq_deq, iw_scaled, ix_heads, q_f16, w_eff);
    if (!ok()) return false;
    const dim3 wm_grid((max_ctx + kWmKeys - 1u) / kWmKeys, (b->n_tokens + kWmTok - 1u) / kWmTok);
    dsa_ix_score_wmma_kernel<<<wm_grid, 256, 0, s>>>(b->seq_of, b->pos_of, b->pages, b->page_shift, b->ix_page_stride,
                                                     b->ix_base, q_f16, w_eff, b->n_tokens, ix_heads, topk, max_ctx,
                                                     scores);
  } else {
    const uint32_t n_tiles = (max_ctx + 7u) >> 3;
    const uint32_t n_blks = n_tiles < kIxDecMaxBlks ? (n_tiles ? n_tiles : 1u) : kIxDecMaxBlks;
    if (ix_heads == 4u && b->n_tokens > b->n_seqs) {
      const dim3 g(n_blks, (b->n_tokens + kIxDecGrp - 1u) / kIxDecGrp);
      dsa_ix_score_dec_grp_kernel<<<g, kIxDecThreads, 0, s>>>(b->seq_of, b->pos_of, b->pages, b->page_shift,
                                                              b->ix_page_stride, b->ix_base, iq_deq, iw_scaled,
                                                              b->n_tokens, topk, max_ctx, scores);
    } else if (ix_heads == 4u) {
      dsa_ix_score_dec1_kernel<4u><<<dim3(n_blks, b->n_tokens), kIxDecThreads, 0, s>>>(
          b->seq_of, b->pos_of, b->pages, b->page_shift, b->ix_page_stride, b->ix_base, iq_deq, iw_scaled, ix_heads,
          topk, max_ctx, scores);
    } else {
      dsa_ix_score_dec1_kernel<8u><<<dim3(n_blks, b->n_tokens), kIxDecThreads, 0, s>>>(
          b->seq_of, b->pos_of, b->pages, b->page_shift, b->ix_page_stride, b->ix_base, iq_deq, iw_scaled, ix_heads,
          topk, max_ctx, scores);
    }
  }
  if (!ok()) return false;

  if (topk <= kIxMaxChunkK && b->n_tokens <= launches::kMaxGridY && sel::chunked(b->n_tokens, max_ctx, topk)) {
    uint32_t* ck = (uint32_t*) scratch;
    uint32_t* ci = ck + (uint64_t) b->n_tokens * sel::kChunks * topk;
    uint32_t* cc = ci + (uint64_t) b->n_tokens * sel::kChunks * topk;
    dsa_ix_sel_chunk_kernel<<<dim3(sel::kChunks, b->n_tokens), sel::kSelectThreads, 0, s>>>(
        b->pos_of, scores, topk, max_ctx, ck, ci, cc);
    if (!ok()) return false;
    dsa_ix_sel_merge_kernel<<<b->n_tokens, sel::kSelectThreads, 0, s>>>(b->pos_of, topk, sel, npick, ck, ci, cc);
    return ok();
  }
  dsa_ix_sel_single_kernel<<<b->n_tokens, sel::kSelectThreads, 0, s>>>(b->pos_of, scores, topk, max_ctx, sel, npick);
  return ok();
}

extern "C" uint64_t m5_dsa_attn_scratch(uint32_t max_tokens, uint32_t n_heads, uint32_t head_dim) {
  return (uint64_t) max_tokens * kAttnMaxChunks * n_heads * (head_dim + 2u) * sizeof(float);
}

extern "C" bool m5_dsa_attn(const M5DsaBatch* b, const float* q, const int32_t* sel, const int32_t* npick,
                            uint32_t n_heads, uint32_t head_dim, uint32_t topk, bool fp8_kv, float* out,
                            const Q4xX16* side, void* scratch, void* stream) {
  if (!b || !b->n_tokens || !b->kv_base || !b->seq_of || !b->pos_of || !b->pages || !q || !scratch ||
      (!out && (!side || !side->x16)) || !side_ok(side) || n_heads != 16u || head_dim != 256u || !topk ||
      topk > kAttnMaxChunks * kAttnChunk)
    return false;
  const uint32_t n_chunks = (topk + kAttnChunk - 1u) / kAttnChunk;
  const float scale = 1.0f / sqrtf((float) head_dim);
  const hipStream_t s = st(stream);
  if (fp8_kv)
    dsa_attn_split_kernel<true><<<dim3(n_chunks, b->n_tokens), 256, 0, s>>>(
        b->seq_of, b->pos_of, b->pages, b->page_shift, b->kv_page_stride, b->kv_base, q, sel, npick, topk, scale,
        (float*) scratch);
  else
    dsa_attn_split_kernel<false><<<dim3(n_chunks, b->n_tokens), 256, 0, s>>>(
        b->seq_of, b->pos_of, b->pages, b->page_shift, b->kv_page_stride, b->kv_base, q, sel, npick, topk, scale,
        (float*) scratch);
  if (!ok()) return false;
  dsa_attn_merge_kernel<<<dim3(n_heads, b->n_tokens), 256, 0, s>>>((const float*) scratch, n_chunks, out,
                                                                   side_of(side));
  return ok();
}
