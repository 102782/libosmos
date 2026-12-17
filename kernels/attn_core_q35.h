// the attention core's decode and LSA read for the reads-apart families (osmos1.7b, q35: attn_core.h's apart), as
// q35_attn.hip had it, moved whole. a decode step's attention (q35_attn_decode): flash decoding over the Q8_0 cache (q4x_kv_put's rows), every key a
// token's own position or before. a warp a run of keys of one KV head for one token - its lanes a key's 256 dims, 8
// each (a load's 8 int8 within one Q8_0 block, its f16 scale), the KV head's G query heads' scores summed across the
// warp, an online softmax a head and O's 8 dims a lane a head; each warp's (max, sum, O) to scratch, then a merge
// block a (token, query head): the warps in order, the gate's sigmoid on the result (q4x_attn's). F32 throughout
// (fa_kernel's f16 Q, K, V and P not taken): q35's own bits. q4x_attn's prefill unchanged
#pragma once
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

#include "block.h"
#include "launch.h"
#include "osmos/gpu/attn_core.h"
extern "C" {
#include "osmos/gpu/attn_shape.h"
#include "osmos/gpu/q4x_ops.h"
}

#define Q35_ATTN_DECODE_MAX 4
#define Q35_ATTN_PARTS 512
#define Q35_ATTN_GQA_MAX 8

namespace attn_q35 {


constexpr int kGMax = Q35_ATTN_GQA_MAX, kWarps = 4;
constexpr int kHeadWide = Q4X_HEAD_DIM, kHeadNarrow = Q4X_QK_HEAD_NARROW;  // Qwen's 256, LFM3's 128

// a lane's L values of a cache row's head kvh (cache_blk already offset by (c / 32) * 34, sub = 2 + c % 32):
// single 32-bit memcpy per 4 int8s (1 global_load_b32 on gfx1151, alignment-safe on CUDA), exact float products
template <int L>
__device__ inline void row_vals_blk(const uint8_t* cache_blk, uint64_t row, uint64_t at, uint32_t sub, float* v) {
  static_assert(L % 4 == 0 && Q4X_KV_BLOCK % L == 0, "a lane's dims 4 or 8 within one Q8_0 block");
  const uint8_t* b = cache_blk + at * row;
  const float d = (float) *(const _Float16*) b;
#pragma unroll
  for (int j = 0; j < L / 4; j++) {
    uint32_t w;
    __builtin_memcpy(&w, b + sub + (uint32_t) j * 4u, 4);
    v[4 * j + 0] = d * (float) (int8_t) (w & 0xFFu);
    v[4 * j + 1] = d * (float) (int8_t) ((w >> 8) & 0xFFu);
    v[4 * j + 2] = d * (float) (int8_t) ((w >> 16) & 0xFFu);
    v[4 * j + 3] = d * (float) (int8_t) (w >> 24);
  }
}

// Exact-order warp sum matching `for (off = 16; off > 0; off >>= 1) s += __shfl_xor(s, off)` via permlanex16 + DPP VALU
__device__ inline float warp_sum_exact(float s) {
  s += osmos_other_half(s);
  s += osmos_xor16<8>(s);
  s += osmos_xor16<4>(s);
  s += osmos_xor16<2>(s);
  s += osmos_xor16<1>(s);
  return s;
}

// a token's keys: positions lo .. its own (lo past 0 under a window), or (list: one token) the read's, entry k list[k]
struct Keys {
  uint32_t lo, n;
};
__device__ inline Keys keys_of(uint32_t pos, uint32_t window, const uint32_t* list_len, uint32_t list_max) {
  if (list_len) {
    const int32_t raw = (int32_t) *list_len;
    const uint32_t n = raw <= 0 ? 0u : ((uint32_t) raw > list_max ? list_max : (uint32_t) raw);
    return {0, n};
  }
  const uint32_t lo = window && pos + 1 > window ? pos + 1 - window : 0;
  return {lo, pos + 1 - lo};
}

// a token's keys a part (at least 16) and its parts (at most Q35_ATTN_PARTS) from its own key count - not the call's
// last token's: a token's split its own, its bits whatever the step. len_t: min(its position + 1, the window), or a
// list's length (a one-token call)
__device__ inline uint32_t part_keys(uint32_t len_t) {
  const uint32_t per = (len_t + Q35_ATTN_PARTS - 1) / Q35_ATTN_PARTS;
  return per < 16 ? 16 : per;
}
__device__ inline uint32_t token_len(uint32_t pos, uint32_t window, uint32_t list_len) {
  if (list_len) return list_len;
  return window && pos + 1 > window ? window : pos + 1;
}

template <int HD, int G>
__device__ inline void decode_part(const float* q_tok, const uint8_t* kc, const uint8_t* vc, uint32_t kv_heads,
                                   uint32_t kvh, const Keys& keys, uint32_t k0, uint32_t k1, uint32_t slots,
                                   const int32_t* pages, uint32_t page_shift, float scale, const uint32_t* list,
                                   float (&o)[G][HD / 32], float (&m)[G], float (&l)[G]) {
  constexpr int L = HD / 32;
  const uint32_t lane = threadIdx.x & 31u;
  const uint64_t row = (uint64_t) kv_heads * HD / Q4X_KV_BLOCK * Q4X_KV_BLOCK_BYTES;
  const uint32_t c = kvh * HD + lane * L;
  const uint64_t blk_off = (uint64_t) (c / Q4X_KV_BLOCK) * Q4X_KV_BLOCK_BYTES;
  const uint32_t sub = 2u + (c & (Q4X_KV_BLOCK - 1u));
  const uint8_t* kc_blk = kc + blk_off;
  const uint8_t* vc_blk = vc + blk_off;
  float qv[G][L];
#pragma unroll
  for (int h = 0; h < G; h++) {
    const float* qh = q_tok + (uint64_t) (kvh * G + h) * HD + lane * L;
#pragma unroll
    for (int j = 0; j < L; j++) qv[h][j] = qh[j] * scale, o[h][j] = 0.0f;
    m[h] = -INFINITY, l[h] = 0.0f;
  }
  const uint32_t page_mask = pages ? (1u << page_shift) - 1u : 0u;
  uint32_t ring_at = (!list && !pages && slots) ? (uint32_t) (((uint64_t) keys.lo + k0) % slots) : 0u;
  uint32_t cached_lp = ~0u;
  uint64_t cached_phys = 0u;
  for (uint32_t k = k0; k < k1; k++) {
    float kv[L], vv[L];
    uint64_t at;
    if (pages) {
      const uint32_t p = list ? list[k] : (keys.lo + k);
      const uint32_t lp = p >> page_shift;
      if (lp != cached_lp) {
        cached_lp = lp;
        cached_phys = (uint64_t) (uint32_t) osmos_readfirstlane(pages[lp]) << page_shift;
      }
      at = cached_phys + (p & page_mask);
    } else if (!list && slots) {
      at = ring_at;
      if (++ring_at == slots) ring_at = 0u;
    } else {
      const uint64_t p = list ? (uint64_t) list[k] : (uint64_t) keys.lo + k;
      at = slots ? p % slots : p;
    }
    row_vals_blk<L>(kc_blk, row, at, sub, kv);
    row_vals_blk<L>(vc_blk, row, at, sub, vv);
    if constexpr (G > 1 && 2 * G <= 32) {
      // Pack all 2*G uniform expf(m[h]-mn) / expf(s[h]-mn) inputs into lanes 0..2*G-1: 1 v_exp_f32 instead of 2*G (0-ULP exact)
      float s[G], mn[G];
#pragma unroll
      for (int h = 0; h < G; h++) {
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < L; j++) acc = __fmaf_rn(qv[h][j], kv[j], acc);
        s[h] = warp_sum_exact(acc);
        mn[h] = fmaxf(m[h], s[h]);
      }
      float arg = 0.0f;
#pragma unroll
      for (int h = 0; h < G; h++) {
        if (lane == (uint32_t) h) arg = m[h] - mn[h];
        if (lane == (uint32_t) (G + h)) arg = s[h] - mn[h];
      }
      const float ev = expf(arg);
#pragma unroll
      for (int h = 0; h < G; h++) {
        const float a = osmos_shfl_f(ev, h), pw = osmos_shfl_f(ev, G + h);
        l[h] = l[h] * a + pw, m[h] = mn[h];
#pragma unroll
        for (int j = 0; j < L; j++) o[h][j] = __fmaf_rn(pw, vv[j], o[h][j] * a);
      }
    } else {
#pragma unroll
      for (int h = 0; h < G; h++) {
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < L; j++) s = __fmaf_rn(qv[h][j], kv[j], s);
        s = warp_sum_exact(s);
        const float mn = fmaxf(m[h], s), a = expf(m[h] - mn), p = expf(s - mn);
        l[h] = l[h] * a + p, m[h] = mn;
#pragma unroll
        for (int j = 0; j < L; j++) o[h][j] = __fmaf_rn(p, vv[j], o[h][j] * a);
      }
    }
  }
}

template <int HD, int G>
__device__ inline void decode_body(const float* q_tok, const uint8_t* kc, const uint8_t* vc, uint32_t heads,
                                   uint32_t kv_heads, uint32_t pos, uint32_t window, uint32_t slots,
                                   const int32_t* pages, uint32_t page_shift, float scale, uint32_t list_max,
                                   uint32_t parts, const uint32_t* list, const uint32_t* list_len, uint32_t ti,
                                   float* ml, float* po) {
  constexpr int L = HD / 32;
  const uint32_t lane = threadIdx.x & 31u, kvh = blockIdx.x;
  const uint32_t part = blockIdx.y * kWarps + (threadIdx.x >> 5);
  const Keys keys = keys_of(pos, window, list ? list_len : nullptr, list_max);
  const uint32_t len_t = token_len(pos, window, list ? list_max : 0), per = part_keys(len_t);
  const uint32_t parts_t = (len_t + per - 1) / per;  // (parts: the stride, the call's most)
  if (part >= parts_t) return;
  const uint32_t k0 = part * per, k1 = k0 + per < keys.n ? k0 + per : keys.n;
  float o[G][L], m[G], l[G];
  decode_part<HD, G>(q_tok, kc, vc, kv_heads, kvh, keys, k0, k1, slots, pages, page_shift, scale, list, o, m, l);
  // a part past the keys (k0 >= its count) writes (-inf, 0): the merge weighs it 0
  const uint64_t base = ((uint64_t) ti * heads + kvh * G) * parts + part;
#pragma unroll
  for (int h = 0; h < G; h++) {
    const uint64_t at = base + (uint64_t) h * parts;
    if (lane == 0) ml[at * 2] = m[h], ml[at * 2 + 1] = l[h];
#pragma unroll
    for (int j = 0; j < L; j++) po[at * HD + lane * L + j] = o[h][j];
  }
}

// Single-block LDS fused decode+merge for small parts <= NW (NW in {4, 8, 16}, HD == 128, G <= 4):
// Eliminates ml/po scratch DRAM round-trip and second kernel launch while preserving exact 0-ULP arithmetic.
template <int HD, int G, uint32_t NW>
__device__ inline void decode_merge_body(const float* q_tok, const uint8_t* kc, const uint8_t* vc, uint32_t kv_heads,
                                         uint32_t pos, uint32_t window, uint32_t slots, const int32_t* pages,
                                         uint32_t page_shift, uint32_t gate_span, float scale, uint32_t list_max,
                                         const uint32_t* list, const uint32_t* list_len, const float* gate_tok,
                                         float* out_tok) {
  constexpr int L = HD / 32;
  __shared__ float s_m[G][NW];
  __shared__ float s_l[G][NW];
  __shared__ float s_w[G][NW];
  __shared__ float s_o[G][NW][HD];
  const uint32_t lane = threadIdx.x & 31u, part = threadIdx.x >> 5, kvh = blockIdx.x;
  const Keys keys = keys_of(pos, window, list ? list_len : nullptr, list_max);
  const uint32_t len_t = token_len(pos, window, list ? list_max : 0), per = part_keys(len_t);
  const uint32_t parts_t = (len_t + per - 1) / per;
  if (part < parts_t) {
    const uint32_t k0 = part * per, k1 = k0 + per < keys.n ? k0 + per : keys.n;
    float o[G][L], m[G], l[G];
    decode_part<HD, G>(q_tok, kc, vc, kv_heads, kvh, keys, k0, k1, slots, pages, page_shift, scale, list, o, m, l);
#pragma unroll
    for (int h = 0; h < G; h++) {
      if (lane == 0u) s_m[h][part] = m[h], s_l[h][part] = l[h];
#pragma unroll
      for (int j = 0; j < L; j++) s_o[h][part][lane * L + j] = o[h][j];
    }
  }
  __syncthreads();
  // One warp per query head in the KV group computes mx and expf(mp - mx) in parallel (G <= 4 <= NW)
  if (part < (uint32_t) G) {
    float mx = -INFINITY;
    if (lane == 0u) {
      for (uint32_t p = 0; p < parts_t; p++) mx = fmaxf(mx, s_m[part][p]);
    }
    mx = osmos_shfl_f(mx, 0);
    if (lane < parts_t) {
      const float mp = s_m[part][lane], lp = s_l[part][lane];
      s_w[part][lane] = (mp == -INFINITY && lp == 0.0f) ? -1.0f : expf(mp - mx);
    }
  }
  __syncthreads();
  for (uint32_t idx = threadIdx.x; idx < (uint32_t) G * HD; idx += NW * 32u) {
    const uint32_t h = idx / HD, d = idx % HD;
    float sum = 0.0f, acc = 0.0f;
    for (uint32_t p = 0; p < parts_t; p++) {
      const float w = s_w[h][p];
      if (w == -1.0f) continue;
      sum += s_l[h][p] * w;
      acc += s_o[h][p][d] * w;
    }
    const uint64_t oi = (uint64_t) (kvh * G + h) * HD + d;
    out_tok[oi] = sum == 0.0f ? 0.0f : acc / sum * sigmoid(gate_tok[oi / gate_span]);
  }
}

template <int HD, int G, uint32_t NW>
__global__ __launch_bounds__(32 * NW) void decode_merge_kernel(
    const float* q, const uint8_t* kc, const uint8_t* vc, uint32_t heads, uint32_t kv_heads, uint32_t pos0,
    uint32_t window, uint32_t slots, const int32_t* pages, uint32_t page_shift, uint32_t gate_span, float scale,
    uint32_t list_max, const uint32_t* list, const uint32_t* list_len, const float* gate, float* out) {
  const uint32_t t = blockIdx.y;
  decode_merge_body<HD, G, NW>(q + (uint64_t) t * heads * HD, kc, vc, kv_heads, pos0 + t, window, slots, pages,
                               page_shift, gate_span, scale, list_max, list, list_len,
                               gate + (uint64_t) t * heads * HD / gate_span, out + (uint64_t) t * heads * HD);
}

template <int HD, int G>
__global__ __launch_bounds__(32 * kWarps) void decode_kernel(const float* q, const uint8_t* kc, const uint8_t* vc,
                                                             uint32_t heads, uint32_t kv_heads, uint32_t pos0,
                                                             uint32_t window, uint32_t slots, const int32_t* pages,
                                                             uint32_t page_shift, float scale, uint32_t list_max,
                                                             uint32_t parts, const uint32_t* list,
                                                             const uint32_t* list_len, float* ml, float* po) {
  const uint32_t t = blockIdx.z;
  decode_body<HD, G>(q + (uint64_t) t * heads * HD, kc, vc, heads, kv_heads, pos0 + t, window, slots, pages,
                     page_shift, scale, list_max, parts, list, list_len, t, ml, po);
}

// a block a (token, query head), a thread a dim: cooperative parallel max + expf + active-part compaction in LDS
// (eliminates HD-fold redundant expf and ml loads), then exact sequential sum/acc order -> 0-ULP identical
template <int HD>
__device__ inline void merge_body(const float* ml, const float* po, const float* gate_tok, uint32_t th, uint32_t h_idx,
                                  uint32_t parts, uint32_t gate_span, uint32_t pos, uint32_t window, uint32_t list_max,
                                  float* out_tok) {
  __shared__ float s_w[Q35_ATTN_PARTS];
  __shared__ float s_lp[Q35_ATTN_PARTS];
  __shared__ uint16_t s_idx[Q35_ATTN_PARTS];
  __shared__ float s_lds[HD];
  __shared__ float s_sum;
  __shared__ uint32_t s_na;
  const uint32_t d = threadIdx.x;
  const uint32_t len_t = token_len(pos, window, list_max), per = part_keys(len_t);
  const uint32_t parts_t = (len_t + per - 1) / per;  // its own parts, at the call's stride
  const uint64_t base = (uint64_t) th * parts;
  float local_mx = -INFINITY;
  for (uint32_t p = d; p < parts_t; p += HD) local_mx = fmaxf(local_mx, ml[(base + p) * 2]);
  const float mx = block_max<HD>(local_mx, s_lds);
  for (uint32_t p = d; p < parts_t; p += HD) {
    const float mp = ml[(base + p) * 2];
    const float lp = ml[(base + p) * 2 + 1];
    s_lp[p] = lp;
    s_w[p] = (mp == -INFINITY && lp == 0.0f) ? -1.0f : expf(mp - mx);
  }
  __syncthreads();
  if (d == 0u) {
    float sum = 0.0f;
    uint32_t na = 0u;
    for (uint32_t p = 0; p < parts_t; p++) {
      const float w = s_w[p];
      if (w == -1.0f) continue;
      sum += s_lp[p] * w;
      s_idx[na] = (uint16_t) p;
      s_w[na] = w;
      na++;
    }
    s_sum = sum;
    s_na = na;
  }
  __syncthreads();
  const float sum = s_sum;
  const uint32_t na = s_na;
  float acc = 0.0f;
  for (uint32_t j = 0; j < na; j++) acc += po[(base + s_idx[j]) * HD + d] * s_w[j];
  const uint64_t i = (uint64_t) h_idx * HD + d;
  out_tok[i] = sum == 0.0f ? 0.0f : acc / sum * sigmoid(gate_tok[i / gate_span]);
}

template <int HD>
__global__ __launch_bounds__(HD) void merge_kernel(const float* ml, const float* po, const float* gate, uint32_t heads,
                                                   uint32_t parts, uint32_t gate_span, uint32_t pos0, uint32_t window,
                                                   uint32_t list_max, float* out) {
  const uint32_t th = blockIdx.x;  // th: token t's query head h, t heads + h
  merge_body<HD>(ml, po, gate, th, th, parts, gate_span, pos0 + th / heads, window, list_max, out);
}


// the scratch's floats (q35_attn_decode_scratch's): the widest head's parts for max_tokens tokens
inline uint64_t scratch_floats(uint32_t heads, uint32_t max_tokens) {
  return (uint64_t) max_tokens * heads * Q35_ATTN_PARTS * (kHeadWide + 2);
}

template <int HD>
inline bool launch(const float* q, const uint8_t* k8, const uint8_t* v8, uint32_t n_tok, uint32_t heads,
                   uint32_t kv_heads, uint32_t pos0, uint32_t window, uint32_t slots, const int32_t* pages,
                   uint32_t page_shift, uint32_t gate_span, float scale, const uint32_t* list, const uint32_t* list_len,
                   uint32_t len, const float* gate, float* scratch, float* out, hipStream_t s) {
  // keys a warp: at least 16, the parts at most Q35_ATTN_PARTS a (token, head) - each token's split its own
  // (part_keys), the grid the most parts any token of the call wants
  // (a shorter token may want more parts than the longest - 8,703 keys 512 of 17, 8,706 484 of 18: the most of any)
  const uint32_t list_max = list ? len : 0;
  uint32_t parts = 0;
  for (uint32_t t = 0; t < n_tok; t++) {
    const uint32_t len_t = list_max ? list_max : window && pos0 + t + 1 > window ? window : pos0 + t + 1;
    uint32_t per = (len_t + Q35_ATTN_PARTS - 1) / Q35_ATTN_PARTS;
    per = per < 16 ? 16 : per;
    parts = (len_t + per - 1) / per > parts ? (len_t + per - 1) / per : parts;
  }
  const uint32_t g = heads / kv_heads;
  if (g == 1u || g == 2u || g == 4u) {
    // static LDS: G * NW * (HD + 3) * 4 bytes; keep <= 48 KiB on both HIP and CUDA (HD=256 G=4 caps at NW=8)
    const uint32_t max_fused_parts = (HD == kHeadWide && g == 4u) ? 8u : 16u;
    if (parts <= max_fused_parts) {
      const dim3 fgrid(kv_heads, n_tok);
#define Q35_FUSED(G, NW)                                                                                          \
  decode_merge_kernel<HD, G, NW><<<fgrid, 32 * NW, 0, s>>>(q, k8, v8, heads, kv_heads, pos0, window, slots,       \
                                                           pages, page_shift, gate_span, scale, list_max, list,   \
                                                           list_len, gate, out)
#define Q35_FUSED_G(G)                                            \
  do {                                                            \
    if (parts <= 4u) Q35_FUSED(G, 4);                             \
    else if (parts <= 8u) Q35_FUSED(G, 8);                        \
    else if constexpr (!(HD == kHeadWide && G == 4))              \
      Q35_FUSED(G, 16);                                           \
  } while (0)
      if (g == 1u) Q35_FUSED_G(1);
      else if (g == 2u) Q35_FUSED_G(2);
      else Q35_FUSED_G(4);
#undef Q35_FUSED_G
#undef Q35_FUSED
      return launches::ok();
    }
  }
  const uint32_t blocks = (parts + kWarps - 1) / kWarps;
  float* ml = scratch;
  float* po = scratch + (uint64_t) n_tok * heads * parts * 2;
  const dim3 grid(kv_heads, blocks, n_tok);
#define Q35_DECODE(G)                                                                                              \
  decode_kernel<HD, G><<<grid, 32 * kWarps, 0, s>>>(q, k8, v8, heads, kv_heads, pos0, window, slots, pages,        \
                                                     page_shift, scale, list_max, parts, list, list_len, ml, po)
  switch (g) {
    case 1: Q35_DECODE(1); break;
    case 2: Q35_DECODE(2); break;
    case 4: Q35_DECODE(4); break;
    case 6: Q35_DECODE(6); break;
    case 8: Q35_DECODE(8); break;
    default: return false;
  }
#undef Q35_DECODE
  if (!launches::ok()) return false;
  merge_kernel<HD><<<n_tok * heads, HD, 0, s>>>(ml, po, gate, heads, parts, gate_span, pos0, window, list_max, out);
  return launches::ok();
}

inline bool run(const float* q, const void* kc, const void* vc, uint32_t n_tok, uint32_t heads, uint32_t kv_heads,
                uint32_t dim, const AttnShape* shape, uint32_t pos0, float scale, const uint32_t* list,
                const uint32_t* list_len, uint32_t list_max, const float* gate, float* scratch, float* out,
                void* stream, const int32_t* pages = nullptr, uint32_t page_shift = 0) {
  const AttnShape sh = shape ? *shape : AttnShape{1, 0, 0};
  if (!q || !kc || !vc || !gate || !scratch || !out || !n_tok || n_tok > Q35_ATTN_DECODE_MAX || !kv_heads ||
      heads % kv_heads || heads / kv_heads > kGMax || heads / kv_heads == 0 || !std::isfinite(scale) ||
      !(scale > 0.0f) || (list && (n_tok != 1 || !list_len || !list_max || sh.window || sh.slots)) ||
      (dim != (uint32_t) kHeadWide && dim != (uint32_t) kHeadNarrow) || (sh.gate_span != 1 && sh.gate_span != dim) ||
      (!list && (uint64_t) pos0 + n_tok > UINT32_MAX) ||
      (sh.slots && (!sh.window || (uint64_t) sh.slots < (uint64_t) sh.window + n_tok - 1u)))
    return false;
  // the longest key list: the last token's (a window's at most), or a read's bound
  uint32_t len = list ? list_max : pos0 + n_tok;
  len = sh.window && len > sh.window ? sh.window : len;
  const hipStream_t s = launches::st(stream);
  const uint8_t *k8 = (const uint8_t*) kc, *v8 = (const uint8_t*) vc;
  return dim == (uint32_t) kHeadWide
             ? launch<kHeadWide>(q, k8, v8, n_tok, heads, kv_heads, pos0, sh.window, sh.slots, pages, page_shift,
                                 sh.gate_span, scale, list, list_len, len, gate, scratch, out, s)
             : launch<kHeadNarrow>(q, k8, v8, n_tok, heads, kv_heads, pos0, sh.window, sh.slots, pages, page_shift,
                                   sh.gate_span, scale, list, list_len, len, gate, scratch, out, s);
}

constexpr uint32_t kManySmall = 8;    // common multi-lane decode batch (8 * 72B = 576B kernarg)
constexpr uint32_t kManyMaxTok = 32;  // flattened tokens per multi-sequence launch (32 * 72B = 2.3KB kernarg)

struct Q35Tok {
  const float* q;
  const uint8_t* kc;
  const uint8_t* vc;
  const float* gate;
  float* out;
  const uint32_t* list;
  const uint32_t* list_len;
  const int32_t* pages;
  uint32_t pos;
  uint32_t list_max;
};

template <uint32_t N>
struct Q35Batch {
  Q35Tok tok[N];
};

// multi-sequence flash decoding: each blockIdx.z is an independent token (possibly from different sequences/caches,
// different positions, or LSA lists), computing the exact same parts and fmaf order as decode_kernel
template <int HD, int G, uint32_t N>
__global__ __launch_bounds__(32 * kWarps) void decode_many_kernel(Q35Batch<N> b, uint32_t heads, uint32_t kv_heads,
                                                                  uint32_t window, uint32_t slots, uint32_t page_shift,
                                                                  float scale, uint32_t parts, float* ml, float* po) {
  const uint32_t ti = blockIdx.z;
  const Q35Tok& tk = b.tok[ti];
  decode_body<HD, G>(tk.q, tk.kc, tk.vc, heads, kv_heads, tk.pos, window, slots, tk.pages, page_shift, scale,
                     tk.list ? tk.list_max : 0, parts, tk.list, tk.list_len, ti, ml, po);
}

template <int HD, uint32_t N>
__global__ __launch_bounds__(HD) void merge_many_kernel(Q35Batch<N> b, const float* ml, const float* po, uint32_t heads,
                                                        uint32_t parts, uint32_t gate_span, uint32_t window) {
  const uint32_t th = blockIdx.x, ti = th / heads, h = th % heads;
  const Q35Tok& tk = b.tok[ti];
  merge_body<HD>(ml, po, tk.gate, th, h, parts, gate_span, tk.pos, window, tk.list ? tk.list_max : 0, tk.out);
}

template <int HD, int G, uint32_t N, uint32_t NW>
__global__ __launch_bounds__(32 * NW) void decode_merge_many_kernel(Q35Batch<N> b, uint32_t kv_heads, uint32_t window,
                                                                    uint32_t slots, uint32_t page_shift,
                                                                    uint32_t gate_span, float scale) {
  const uint32_t ti = blockIdx.y;
  const Q35Tok& tk = b.tok[ti];
  decode_merge_body<HD, G, NW>(tk.q, tk.kc, tk.vc, kv_heads, tk.pos, window, slots, tk.pages, page_shift, gate_span,
                               scale, tk.list ? tk.list_max : 0, tk.list, tk.list_len, tk.gate, tk.out);
}

template <int HD, uint32_t N>
inline bool launch_many_n(const Q35Batch<N>& b, uint32_t n_tok, uint32_t heads, uint32_t kv_heads, uint32_t window,
                          uint32_t slots, uint32_t page_shift, uint32_t gate_span, float scale, uint32_t parts,
                          float* scratch, hipStream_t s) {
  const uint32_t g = heads / kv_heads;
  if (g == 1u || g == 2u || g == 4u) {
    const uint32_t max_fused_parts = (HD == kHeadWide && g == 4u) ? 8u : 16u;
    if (parts <= max_fused_parts) {
      const dim3 fgrid(kv_heads, n_tok);
#define Q35_FUSED_MANY(G, NW)                                                                                     \
  decode_merge_many_kernel<HD, G, N, NW><<<fgrid, 32 * NW, 0, s>>>(b, kv_heads, window, slots, page_shift,        \
                                                                   gate_span, scale)
#define Q35_FUSED_MANY_G(G)                                       \
  do {                                                            \
    if (parts <= 4u) Q35_FUSED_MANY(G, 4);                        \
    else if (parts <= 8u) Q35_FUSED_MANY(G, 8);                   \
    else if constexpr (!(HD == kHeadWide && G == 4))              \
      Q35_FUSED_MANY(G, 16);                                      \
  } while (0)
      if (g == 1u) Q35_FUSED_MANY_G(1);
      else if (g == 2u) Q35_FUSED_MANY_G(2);
      else Q35_FUSED_MANY_G(4);
#undef Q35_FUSED_MANY_G
#undef Q35_FUSED_MANY
      return launches::ok();
    }
  }
  const uint32_t blocks = (parts + kWarps - 1) / kWarps;
  float* ml = scratch;
  float* po = scratch + (uint64_t) n_tok * heads * parts * 2;
  const dim3 grid(kv_heads, blocks, n_tok);
#define Q35_DECODE_MANY(G)                                                                                         \
  decode_many_kernel<HD, G, N><<<grid, 32 * kWarps, 0, s>>>(b, heads, kv_heads, window, slots, page_shift, scale,  \
                                                            parts, ml, po)
  switch (g) {
    case 1: Q35_DECODE_MANY(1); break;
    case 2: Q35_DECODE_MANY(2); break;
    case 4: Q35_DECODE_MANY(4); break;
    case 6: Q35_DECODE_MANY(6); break;
    case 8: Q35_DECODE_MANY(8); break;
    default: return false;
  }
#undef Q35_DECODE_MANY
  if (!launches::ok()) return false;
  merge_many_kernel<HD, N><<<n_tok * heads, HD, 0, s>>>(b, ml, po, heads, parts, gate_span, window);
  return launches::ok();
}

template <int HD>
inline bool launch_many(const Q35Batch<kManyMaxTok>& b, uint32_t n_tok, uint32_t heads, uint32_t kv_heads,
                        uint32_t window, uint32_t slots, uint32_t page_shift, uint32_t gate_span, float scale,
                        uint32_t parts, float* scratch, hipStream_t s) {
  if (n_tok <= kManySmall) {
    Q35Batch<kManySmall> bs{};
    for (uint32_t i = 0; i < n_tok; i++) bs.tok[i] = b.tok[i];
    return launch_many_n<HD, kManySmall>(bs, n_tok, heads, kv_heads, window, slots, page_shift, gate_span, scale, parts,
                                         scratch, s);
  }
  return launch_many_n<HD, kManyMaxTok>(b, n_tok, heads, kv_heads, window, slots, page_shift, gate_span, scale, parts,
                                        scratch, s);
}

inline bool run_many(const AttnCoreDesc& d, const AttnStep* steps, uint32_t n_steps, float* scratch,
                     uint64_t scratch_bytes, hipStream_t s) {
  const uint32_t span = d.gate == ATTN_GATE_HEAD ? d.dv : 1;
  const uint32_t page_shift = d.page_size ? (uint32_t) __builtin_ctz(d.page_size) : 0u;
  const uint64_t qs = (uint64_t) d.heads * d.dk, os = (uint64_t) d.heads * d.dv;
  const uint64_t gs = (uint64_t) d.heads * d.dv / span;
  const auto parts_of = [&](uint32_t pos, bool has_list, uint32_t list_max) -> uint32_t {
    const uint64_t len64 = has_list ? (uint64_t) list_max : (uint64_t) pos + 1ull;
    const uint32_t len_t = (uint32_t) (!has_list && d.window && len64 > d.window ? (uint64_t) d.window : len64);
    uint32_t per = (len_t + Q35_ATTN_PARTS - 1) / Q35_ATTN_PARTS;
    per = per < 16 ? 16 : per;
    return (len_t + per - 1) / per;
  };
  const auto fits = [&](uint32_t n_tok, uint32_t parts) -> bool {
    return (uint64_t) n_tok * d.heads * parts * (d.dk + 2) * sizeof(float) <= scratch_bytes;
  };
  for (uint32_t r = 0; r < n_steps; r++) {
    const AttnStep& st = steps[r];
    const bool has_list = st.keys.lists != nullptr;
    if (!has_list && (uint64_t) st.pos0 + st.n_tok > UINT32_MAX) return false;
    for (uint32_t t = 0; t < st.n_tok; t++)
      if (!fits(1, parts_of(has_list ? 0u : st.pos0 + t, has_list, has_list ? st.keys.stride : 0u))) return false;
  }
  const auto flush = [&](const Q35Batch<kManyMaxTok>& b, uint32_t m, uint32_t parts) -> bool {
    return d.dk == (uint32_t) kHeadWide
               ? launch_many<kHeadWide>(b, m, d.heads, d.kv_heads, d.window, d.slots, page_shift, span, d.scaling,
                                        parts, scratch, s)
               : launch_many<kHeadNarrow>(b, m, d.heads, d.kv_heads, d.window, d.slots, page_shift, span, d.scaling,
                                          parts, scratch, s);
  };
  Q35Batch<kManyMaxTok> b{};
  uint32_t m = 0, chunk_parts = 0;
  for (uint32_t r = 0; r < n_steps; r++) {
    const AttnStep& st = steps[r];
    const AttnKeys& k = st.keys;
    for (uint32_t t = 0; t < st.n_tok; t++) {
      const Q35Tok tk = {
          st.q + (uint64_t) t * qs,
          (const uint8_t*) k.k,
          (const uint8_t*) k.v,
          st.gate + (uint64_t) t * gs,
          st.out + (uint64_t) t * os,
          k.lists ? k.lists + (uint64_t) t * k.stride : nullptr,
          k.lists ? (const uint32_t*) k.counts + t : nullptr,
          k.block_table,
          k.lists ? 0u : st.pos0 + t,
          k.lists ? k.stride : 0u,
      };
      const uint32_t pt = parts_of(tk.pos, tk.list != nullptr, tk.list_max);
      const uint32_t next_parts = pt > chunk_parts ? pt : chunk_parts;
      if (m && (m == kManyMaxTok || !fits(m + 1, next_parts))) {
        if (!flush(b, m, chunk_parts)) return false;
        m = 0, chunk_parts = 0;
      }
      if (!fits(1, pt)) return false;
      b.tok[m++] = tk;
      chunk_parts = pt > chunk_parts ? pt : chunk_parts;
    }
  }
  return !m || flush(b, m, chunk_parts);
}


}  // namespace attn_q35
