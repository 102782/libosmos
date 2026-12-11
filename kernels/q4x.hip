// Qwen3.8-Flash-Next's own steps (include/osmos/gpu/q4x_ops.h), F32
#include "block.h"
#include "launch.h"
#include "quant.h"
#include "x16side.h"

extern "C" {
#include "osmos/gpu/q4x_ops.h"
}

namespace {

using launches::kThreads;
using launches::grid;
using launches::st;
using launches::ok;

constexpr uint32_t kMaxHc = 8;



// direct (row, col) side x16 write for (t, s, d) when side.cols == hc * dim (q4x_mix) or dim, avoiding 64-bit div/mod
__device__ inline void hc_side_put(const Q4xX16& side, uint32_t t, uint32_t s, uint32_t d, uint32_t hc, uint32_t dim,
                                   float v) {
  if (!side.x16) return;
  if (side.cols == hc * dim)
    x16_side_rc(side, t, s * dim + d, v);
  else if (side.cols == dim)
    x16_side_rc(side, t * hc + s, d, v);
  else
    x16_side(side, ((uint64_t) t * hc + s) * dim + d, v);
}

// the norms' loops: a thread's values dim / kThreads apart, their loads issued together (the buffers apart:
// __restrict__) - a decode step's block waits on DRAM once, not once a value. dims up to kNormCache * kThreads keep
// their values in scalarized registers across block_sum (zero scratch, h read once)
constexpr uint32_t kNormCache = 10;

// a block a (stream, token): optional combine_kernel's update, then hc_norm's sum of squares by block_sum's tree
template <bool COMBINE>
__global__ __launch_bounds__(kThreads) void hc_norm_base_kernel(float* __restrict__ h, const float* __restrict__ out,
                                                                const float* __restrict__ inject, uint32_t n_tok,
                                                                uint32_t hc, uint32_t dim, float inject_scale,
                                                                const float* __restrict__ w, float eps,
                                                                float* __restrict__ xn, Q4xX16 side) {
  __shared__ float lds[kThreads];
  const uint32_t s = blockIdx.x;
  const float* ws = w + (uint64_t) s * dim;
  for (uint32_t t = blockIdx.y; t < n_tok; t += gridDim.y) {
    float* x = h + ((uint64_t) t * hc + s) * dim;
    const float* o = COMBINE ? out + (uint64_t) t * dim : nullptr;
    float* y = xn + ((uint64_t) t * hc + s) * dim;
    const float g = COMBINE ? 2.0f * sigmoid(inject[(uint64_t) t * hc + s] * inject_scale) : 0.0f;
    float ss = 0;
    if (dim <= kNormCache * kThreads) {
      float xv[kNormCache];
#pragma unroll
      for (uint32_t i = 0; i < kNormCache; i++) {
        const uint32_t d = threadIdx.x + i * kThreads;
        if (d < dim) {
          float u = x[d];
          if constexpr (COMBINE) {
            u += g * o[d];
            x[d] = u;
          }
          xv[i] = u;
          ss += u * u;
        }
      }
      const float r = 1.0f / sqrtf(block_sum<kThreads>(ss, lds) / (float) dim + eps);
#pragma unroll
      for (uint32_t i = 0; i < kNormCache; i++) {
        const uint32_t d = threadIdx.x + i * kThreads;
        if (d < dim) {
          const float v = xv[i] * r * ws[d];
          y[d] = v;
          hc_side_put(side, t, s, d, hc, dim, v);
        }
      }
      continue;
    }
    for (uint32_t d = threadIdx.x; d < dim; d += kThreads) {
      if constexpr (COMBINE) x[d] += g * o[d];
      ss += x[d] * x[d];
    }
    const float r = 1.0f / sqrtf(block_sum<kThreads>(ss, lds) / (float) dim + eps);
    for (uint32_t d = threadIdx.x; d < dim; d += kThreads) {
      const float v = x[d] * r * ws[d];
      y[d] = v;
      hc_side_put(side, t, s, d, hc, dim, v);
    }
  }
}

// a block a token: its hc streams in turn, each combine_norm_kernel's update (COMBINE) or hc_norm_kernel's alone, its
// norm and its f16 - their expressions, their trees, so their bits - its normed values kept in LDS; then the inject
// (a WT hc x hc dim matrix: inj[t][q] = row q . the token's normed hc dim values) wave q's row q: lane l its 8-value
// chunks l, l + 32, ... of the token's row in order, 8 fmaf a chunk, the stream's chunks as each stream is done, then
// the tree - mv's sums (mv.h: any tile), so mv_strided's bits - without reading xn back (hc dim F32 a token)
template <bool COMBINE, quant::Type WT>
__global__ __launch_bounds__(kThreads) void hc_norm_inject_kernel(float* __restrict__ h, const float* __restrict__ out,
                                      const float* inject, uint32_t hc, uint32_t dim, float inject_scale,
                                      const float* __restrict__ w, float eps, float* __restrict__ xn, Q4xX16 side,
                                      const uint8_t* __restrict__ winj, float* inj) {  // inject, inj: one buffer
  extern __shared__ float ys[];  // a stream's normed values
  __shared__ float lds[kThreads];
  constexpr uint32_t kLanes = 32, kChunk = quant::kChunk;
  const uint32_t t = blockIdx.x, wave = threadIdx.x / kLanes, lane = threadIdx.x % kLanes, cpd = dim / kChunk;
  const uint32_t hd = hc * dim;
  const uint8_t* wr = wave < hc ? quant::row_base<WT>(winj, wave, hd) : nullptr;
  float acc = 0;  // wave q < hc: row q's lane partial
  for (uint32_t s = 0; s < hc; s++) {
    float* x = h + ((uint64_t) t * hc + s) * dim;
    const float* ws = w + (uint64_t) s * dim;
    float* y = xn + ((uint64_t) t * hc + s) * dim;
    float ss = 0;
    if (dim <= kNormCache * kThreads) {
      float xv[kNormCache];
      if constexpr (COMBINE) {
        const float g = 2.0f * sigmoid(inject[(uint64_t) t * hc + s] * inject_scale);
        const float* o = out + (uint64_t) t * dim;
#pragma unroll
        for (uint32_t i = 0; i < kNormCache; i++) {
          const uint32_t d = threadIdx.x + i * kThreads;
          if (d < dim) {
            const float u = x[d] + g * o[d];
            x[d] = u;
            xv[i] = u;
            ss += u * u;
          }
        }
      } else {
#pragma unroll
        for (uint32_t i = 0; i < kNormCache; i++) {
          const uint32_t d = threadIdx.x + i * kThreads;
          if (d < dim) {
            const float u = x[d];
            xv[i] = u;
            ss += u * u;
          }
        }
      }
      const float r = 1.0f / sqrtf(block_sum<kThreads>(ss, lds) / (float) dim + eps);
#pragma unroll
      for (uint32_t i = 0; i < kNormCache; i++) {
        const uint32_t d = threadIdx.x + i * kThreads;
        if (d < dim) {
          const float v = xv[i] * r * ws[d];
          y[d] = v;
          ys[d] = v;
          hc_side_put(side, t, s, d, hc, dim, v);
        }
      }
    } else {
      if constexpr (COMBINE) {
        const float g = 2.0f * sigmoid(inject[(uint64_t) t * hc + s] * inject_scale);
        const float* o = out + (uint64_t) t * dim;
        for (uint32_t d = threadIdx.x; d < dim; d += kThreads) {
          x[d] += g * o[d];
          ss += x[d] * x[d];
        }
      } else {
        for (uint32_t d = threadIdx.x; d < dim; d += kThreads) ss += x[d] * x[d];
      }
      const float r = 1.0f / sqrtf(block_sum<kThreads>(ss, lds) / (float) dim + eps);
      for (uint32_t d = threadIdx.x; d < dim; d += kThreads) {
        const float v = x[d] * r * ws[d];
        y[d] = v;
        ys[d] = v;
        hc_side_put(side, t, s, d, hc, dim, v);
      }
    }
    __syncthreads();  // the stream's values in LDS
    if (wave < hc) {
      const uint32_t c0 = s * cpd, first = c0 + (lane + kLanes - c0 % kLanes) % kLanes;  // this lane's first in it
      for (uint32_t c = first; c < c0 + cpd; c += kLanes) {
        int k;
        float vv[kChunk];
        quant::decode<WT>(quant::chunk_at<WT>(wr, wave, c, &k), k, vv);
        const float* a = ys + (c - c0) * kChunk;
        acc = fmaf(vv[0], a[0], acc), acc = fmaf(vv[1], a[1], acc), acc = fmaf(vv[2], a[2], acc);
        acc = fmaf(vv[3], a[3], acc), acc = fmaf(vv[4], a[4], acc), acc = fmaf(vv[5], a[5], acc);
        acc = fmaf(vv[6], a[6], acc), acc = fmaf(vv[7], a[7], acc);
      }
    }
    __syncthreads();  // LDS free for the next stream; every thread past this stream's inject read
  }
  if (wave >= hc) return;
  for (uint32_t o = kLanes / 2; o > 0; o >>= 1) acc += __shfl_xor(acc, o, kLanes);
  if (lane == 0) inj[(uint64_t) t * hc + wave] = acc;
}

__global__ __launch_bounds__(kThreads) void scale_silu_kernel(float* __restrict__ x, uint64_t n, float scale,
                                                              Q4xX16 side) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i < n) {
    const float v = silu(x[i] * scale);
    x[i] = v;
    x16_side(side, i, v);
  }
}

__global__ __launch_bounds__(kThreads) void scale_silu_2d_kernel(float* __restrict__ x, uint32_t rows, uint32_t cols,
                                                                 float scale, Q4xX16 side) {
  const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= cols) return;
  for (uint32_t r = blockIdx.y; r < rows; r += gridDim.y) {
    const uint64_t i = (uint64_t) r * cols + c;
    const float v = silu(x[i] * scale);
    x[i] = v;
    x16_side_rc(side, r, c, v);
  }
}

__global__ __launch_bounds__(kThreads) void gated_mean_kernel(const float* __restrict__ xn,
                                                              const float* __restrict__ gate, uint32_t n_tok,
                                                              uint32_t hc, uint32_t dim, float* __restrict__ out,
                                                              Q4xX16 side) {
  const uint32_t d = blockIdx.x * kThreads + threadIdx.x;
  if (d >= dim) return;
  const bool direct = side.cols == dim;
  for (uint32_t t = blockIdx.y; t < n_tok; t += gridDim.y) {
    float sum = 0;
    for (uint32_t s = 0; s < hc; s++) {
      const uint64_t at = ((uint64_t) t * hc + s) * dim + d;
      sum += xn[at] * sigmoid(gate[at]);
    }
    const float v = sum / (float) hc;
    const uint64_t i = (uint64_t) t * dim + d;
    out[i] = v;
    if (direct)
      x16_side_rc(side, t, d, v);
    else
      x16_side(side, i, v);
  }
}

__global__ __launch_bounds__(kThreads) void combine_kernel(float* __restrict__ h, const float* __restrict__ out,
                                                           const float* __restrict__ inject, uint32_t n_tok,
                                                           uint32_t hc, uint32_t dim, float inject_scale) {
  const uint32_t d = blockIdx.x * kThreads + threadIdx.x;
  if (d >= dim) return;
  for (uint32_t t = blockIdx.y; t < n_tok; t += gridDim.y) {
    const float od = out[(uint64_t) t * dim + d];
    for (uint32_t s = 0; s < hc; s++) {
      const uint64_t ts = (uint64_t) t * hc + s;
      h[ts * dim + d] += 2.0f * sigmoid(inject[ts] * inject_scale) * od;
    }
  }
}

bool shape(uint32_t n_tok, uint32_t hc, uint32_t dim) { return n_tok && hc && hc <= kMaxHc && dim; }

__global__ __launch_bounds__(kThreads) void tap_kernel(const float* __restrict__ h, uint32_t n_tok, uint32_t hc,
                                                       uint32_t dim, float* __restrict__ taps, uint32_t stride) {
  const uint32_t d = blockIdx.x * kThreads + threadIdx.x;
  if (d >= dim) return;
  const float inv = 1.0f / (float) hc;
  for (uint32_t t = blockIdx.y; t < n_tok; t += gridDim.y) {
    float s = 0.0f;
    for (uint32_t q = 0; q < hc; q++) s += h[((uint64_t) t * hc + q) * dim + d];
    taps[(uint64_t) t * stride + d] = s * inv;
  }
}

}  // namespace

extern "C" bool q4x_tap(const float* h, uint32_t n_tok, uint32_t hc, uint32_t dim, float* taps, uint32_t stride,
                        void* stream) {
  if (!shape(n_tok, hc, dim) || !h || !taps || stride < dim) return false;
  tap_kernel<<<dim3(grid(dim), launches::grid_y(n_tok)), kThreads, 0, st(stream)>>>(h, n_tok, hc, dim, taps, stride);
  return ok();
}

extern "C" bool q4x_hc_norm(const float* h, const float* w, uint32_t n_tok, uint32_t hc, uint32_t dim, float eps,
                            float* xn, const Q4xX16* side, void* stream) {
  if (!shape(n_tok, hc, dim) || !h || !w || !xn || !side_ok(side)) return false;
  hc_norm_base_kernel<false><<<dim3(hc, launches::grid_y(n_tok)), kThreads, 0, st(stream)>>>(
      const_cast<float*>(h), nullptr, nullptr, n_tok, hc, dim, 0.0f, w, eps, xn, side_of(side));
  return ok();
}

extern "C" bool q4x_scale_silu(float* x, uint64_t n, float scale, const Q4xX16* side, void* stream) {
  if (!x || !n || !side_ok(side)) return false;
  if (side && side->x16 && n % side->cols == 0 && n / side->cols <= UINT32_MAX) {
    const uint32_t rows = (uint32_t) (n / side->cols);
    scale_silu_2d_kernel<<<dim3(grid(side->cols), launches::grid_y(rows)), kThreads, 0, st(stream)>>>(
        x, rows, side->cols, scale, side_of(side));
    return ok();
  }
  if (!launches::grid_ok(n)) return false;
  scale_silu_kernel<<<grid(n), kThreads, 0, st(stream)>>>(x, n, scale, side_of(side));
  return ok();
}

extern "C" bool q4x_hc_gated_mean(const float* xn, const float* gate, uint32_t n_tok, uint32_t hc, uint32_t dim,
                                  float* out, const Q4xX16* side, void* stream) {
  if (!shape(n_tok, hc, dim) || !xn || !gate || !out || !side_ok(side)) return false;
  gated_mean_kernel<<<dim3(grid(dim), launches::grid_y(n_tok)), kThreads, 0, st(stream)>>>(xn, gate, n_tok, hc, dim,
                                                                                           out, side_of(side));
  return ok();
}

extern "C" bool q4x_hc_combine_norm(float* h, const float* out, const float* inject, uint32_t n_tok, uint32_t hc,
                                    uint32_t dim, float inject_scale, const float* w, float eps, float* xn,
                                    const Q4xX16* side, void* stream) {
  if (!shape(n_tok, hc, dim) || !h || !out || !inject || !w || !xn || !side_ok(side)) return false;
  hc_norm_base_kernel<true><<<dim3(hc, launches::grid_y(n_tok)), kThreads, 0, st(stream)>>>(
      h, out, inject, n_tok, hc, dim, inject_scale, w, eps, xn, side_of(side));
  return ok();
}

template <quant::Type WT>
static bool hc_norm_inject_launch(float* h, const float* out, const float* inject, uint32_t n_tok, uint32_t hc,
                                  uint32_t dim, float inject_scale, const float* w, float eps, float* xn,
                                  const Q4xX16* side, const void* winj, float* inj, bool combine, void* stream) {
  const size_t lds = (size_t) dim * 4;
  if (combine)
    hc_norm_inject_kernel<true, WT><<<n_tok, kThreads, lds, st(stream)>>>(h, out, inject, hc, dim, inject_scale, w, eps,
                                                                          xn, side_of(side), (const uint8_t*) winj, inj);
  else
    hc_norm_inject_kernel<false, WT><<<n_tok, kThreads, lds, st(stream)>>>(
        h, out, inject, hc, dim, inject_scale, w, eps, xn, side_of(side), (const uint8_t*) winj, inj);
  return ok();
}

extern "C" bool q4x_hc_norm_inject_t(float* h, const float* out, const float* inject, uint32_t n_tok, uint32_t hc,
                                     uint32_t dim, float inject_scale, const float* w, float eps, float* xn,
                                     const Q4xX16* side, uint32_t winj_type, const void* winj, float* inj, bool combine,
                                     void* stream) {
  constexpr uint32_t kChunk = quant::kChunk, kWaves = kThreads / 32, kMaxLds = 48 * 1024;
  if (!shape(n_tok, hc, dim) || hc > kWaves || dim % kChunk || dim > kMaxLds / 4 || !h || !w || !xn || !winj || !inj ||
      !side_ok(side) || (combine && (!out || !inject)))
    return false;
  if (winj_type == quant::kF32)
    return hc_norm_inject_launch<quant::kF32>(h, out, inject, n_tok, hc, dim, inject_scale, w, eps, xn, side, winj, inj,
                                              combine, stream);
  if (winj_type == quant::kBF16)
    return hc_norm_inject_launch<quant::kBF16>(h, out, inject, n_tok, hc, dim, inject_scale, w, eps, xn, side, winj,
                                               inj, combine, stream);
  if (winj_type == quant::kQ8_0 && dim % quant::Block<quant::kQ8_0>::values == 0)
    return hc_norm_inject_launch<quant::kQ8_0>(h, out, inject, n_tok, hc, dim, inject_scale, w, eps, xn, side, winj,
                                               inj, combine, stream);
  return false;
}

extern "C" bool q4x_hc_norm_inject(float* h, const float* out, const float* inject, uint32_t n_tok, uint32_t hc,
                                   uint32_t dim, float inject_scale, const float* w, float eps, float* xn,
                                   const Q4xX16* side, const float* winj, float* inj, bool combine, void* stream) {
  return q4x_hc_norm_inject_t(h, out, inject, n_tok, hc, dim, inject_scale, w, eps, xn, side, quant::kF32, winj, inj,
                              combine, stream);
}

extern "C" bool q4x_hc_combine(float* h, const float* out, const float* inject, uint32_t n_tok, uint32_t hc,
                               uint32_t dim, float inject_scale, void* stream) {
  if (!shape(n_tok, hc, dim) || !h || !out || !inject) return false;
  combine_kernel<<<dim3(grid(dim), launches::grid_y(n_tok)), kThreads, 0, st(stream)>>>(h, out, inject, n_tok, hc, dim,
                                                                                        inject_scale);
  return ok();
}
