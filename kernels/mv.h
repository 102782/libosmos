// the decode's matrix-vector products (mv.hip; include/osmos/gpu/mv.h): a wave R rows, a lane its 8-value chunks
// lane, lane + 32, lane + 64, ... of each, in that order, U of them loaded before any is summed. a row's sum is the
// same sequence of fmaf whatever R, U and NT - they only change what is in flight - so its bits are too.
#pragma once
#include <cmath>
#include "quant.h"

namespace mv {

constexpr int kWave = 32;
constexpr int kWavesPerBlock = 8;
constexpr int kJointMax = 6;

struct PlainOut {
  float* __restrict__ y;
  uint32_t ys;
  struct Row {
    float* p;
    uint32_t ys;
    __device__ inline void put(uint32_t t, float v) const { p[(uint64_t) t * ys] = v; }
  };
  __device__ inline Row at(uint32_t row) const { return {y + row, ys}; }
};

struct JointOut {
  float* y[kJointMax];
  uint32_t off[kJointMax];
  uint32_t end[kJointMax];
  uint32_t ys[kJointMax];
  uint32_t n;
  struct Row {
    float* p;
    uint32_t ys;
    __device__ inline void put(uint32_t t, float v) const { p[(uint64_t) t * ys] = v; }
  };
  __device__ inline Row at(uint32_t row) const {
    float* p = y[0];
    uint32_t s = ys[0];
#pragma unroll
    for (uint32_t i = 0; i < (uint32_t) kJointMax; i++)
      if (i < n && row >= off[i] && row < end[i]) p = y[i] + (row - off[i]), s = ys[i];
    return {p, s};
  }
};

// U chunks c0, c0 + 32, ... of R rows into acc, for NT tokens: x loaded, then the weights decoded, then summed.
// Past 4 tokens with U == 1, x is loaded in two halves (4, then NT - 4) across the decode to halve peak x registers
// while keeping the exact same fmaf order per (row, token).
template <quant::Type T, int NT, int R, int U>
__device__ inline void step(const uint8_t* const* base, const uint32_t* rid, uint32_t c0, uint32_t xs,
                            const float* __restrict__ x, float (&acc)[R][NT]) {
  if constexpr (NT > 4 && U == 1) {
    float4 xa0[4], xb0[4];
#pragma unroll
    for (int t = 0; t < 4; t++) {
      const float4* xp = (const float4*) (x + (uint64_t) t * xs + (uint64_t) c0 * quant::kChunk);
      xa0[t] = xp[0], xb0[t] = xp[1];
    }
    float v[R][quant::kChunk];
#pragma unroll
    for (int q = 0; q < R; q++) {
      int k;
      const uint8_t* b = quant::chunk_at<T>(base[q], rid[q], c0, &k);
      quant::decode<T>(b, k, v[q]);
    }
#pragma unroll
    for (int t = 0; t < 4; t++) {
      const float4 a = xa0[t], b = xb0[t];
      if constexpr (T == quant::kQ4_0 && R > 1) {
#pragma unroll
        for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][0], a.x, acc[q][t]);
#pragma unroll
        for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][1], a.y, acc[q][t]);
#pragma unroll
        for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][2], a.z, acc[q][t]);
#pragma unroll
        for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][3], a.w, acc[q][t]);
#pragma unroll
        for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][4], b.x, acc[q][t]);
#pragma unroll
        for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][5], b.y, acc[q][t]);
#pragma unroll
        for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][6], b.z, acc[q][t]);
#pragma unroll
        for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][7], b.w, acc[q][t]);
      } else {
#pragma unroll
        for (int q = 0; q < R; q++) {
          const float* vv = v[q];
          float s = acc[q][t];
          s = fmaf(vv[0], a.x, s), s = fmaf(vv[1], a.y, s), s = fmaf(vv[2], a.z, s), s = fmaf(vv[3], a.w, s);
          s = fmaf(vv[4], b.x, s), s = fmaf(vv[5], b.y, s), s = fmaf(vv[6], b.z, s), s = fmaf(vv[7], b.w, s);
          acc[q][t] = s;
        }
      }
    }
    float4 xa1[NT - 4], xb1[NT - 4];
#pragma unroll
    for (int t = 4; t < NT; t++) {
      const float4* xp = (const float4*) (x + (uint64_t) t * xs + (uint64_t) c0 * quant::kChunk);
      xa1[t - 4] = xp[0], xb1[t - 4] = xp[1];
    }
#pragma unroll
    for (int t = 4; t < NT; t++) {
      const float4 a = xa1[t - 4], b = xb1[t - 4];
      if constexpr (T == quant::kQ4_0 && R > 1) {
#pragma unroll
        for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][0], a.x, acc[q][t]);
#pragma unroll
        for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][1], a.y, acc[q][t]);
#pragma unroll
        for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][2], a.z, acc[q][t]);
#pragma unroll
        for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][3], a.w, acc[q][t]);
#pragma unroll
        for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][4], b.x, acc[q][t]);
#pragma unroll
        for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][5], b.y, acc[q][t]);
#pragma unroll
        for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][6], b.z, acc[q][t]);
#pragma unroll
        for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][7], b.w, acc[q][t]);
      } else {
#pragma unroll
        for (int q = 0; q < R; q++) {
          const float* vv = v[q];
          float s = acc[q][t];
          s = fmaf(vv[0], a.x, s), s = fmaf(vv[1], a.y, s), s = fmaf(vv[2], a.z, s), s = fmaf(vv[3], a.w, s);
          s = fmaf(vv[4], b.x, s), s = fmaf(vv[5], b.y, s), s = fmaf(vv[6], b.z, s), s = fmaf(vv[7], b.w, s);
          acc[q][t] = s;
        }
      }
    }
  } else if constexpr (osmos_cuda && U > 1 &&
                       (T == quant::kQ5_KR || T == quant::kQ5_K || T == quant::kQ4_K)) {
    // Compact load-then-decode on CUDA: hoist all U*R DRAM weight loads into compact packed registers (3..8 regs/chunk
    // instead of 8 floats + 8*U*NT x-regs), then decode & FMA one u at a time with L1-resident x loads.
    // Exact same (u, j=0..7) fmaf order per (row, token) -> 0-ULP bit-exact, higher occupancy & zero spills.
    const int lane = (int) (c0 & 31u);
    if constexpr (T == quant::kQ5_KR) {
      const int g = lane >> 2, half = lane & 1, gg = (lane & 3) >> 1;
      const int seg_off = quant::kQ5rHead + g * quant::kQ5rSeg;
      uint32_t dd[U][R], qs[U][R], qh_sm[U][R];
#pragma unroll
      for (int u = 0; u < U; u++) {
        const uint64_t boff = (uint64_t) ((c0 >> 5) + (uint32_t) u) * quant::kQ5rTile;
#pragma unroll
        for (int q = 0; q < R; q++) {
          const int r = (int) (rid[q] & 15u);
          const int slot = half * quant::kQ5rRows + r;
          const uint8_t* b = base[q] + boff;
          const uint8_t* seg = b + seg_off;
          dd[u][q] = *(const uint32_t*) (b + r * 4);
          qs[u][q] = *(const uint32_t*) (seg + slot * 8 + gg * 4);
          const uint32_t qh = seg[quant::kQ5rQh + slot * 2 + gg];
          const uint32_t sm = quant::ld16(seg + quant::kQ5rSm + r * 2);
          qh_sm[u][q] = qh | (sm << 8);
        }
      }
#pragma unroll
      for (int u = 0; u < U; u++) {
        float4 xa[NT], xb[NT];
#pragma unroll
        for (int t = 0; t < NT; t++) {
          const float4* xp = (const float4*) (x + (uint64_t) t * xs + (uint64_t) (c0 + u * kWave) * quant::kChunk);
          xa[t] = xp[0], xb[t] = xp[1];
        }
#pragma unroll
        for (int q = 0; q < R; q++) {
          const uint32_t ddv = dd[u][q], qsv = qs[u][q], p = qh_sm[u][q];
          const uint32_t qh = p & 0xFFu, sm = p >> 8;
          const float d = quant::mul(quant::f16(ddv & 0xFFFFu), (float) (sm & 0xFFu));
          const float ndm = -quant::mul(quant::f16(ddv >> 16), (float) (sm >> 8));
          float vv[quant::kChunk];
#pragma unroll
          for (int j = 0; j < quant::kChunk; j++) {
            const int qv = (int) ((qsv >> (4 * j)) & 0x0Fu) | (int) (((qh >> j) & 1u) << 4);
            vv[j] = fmaf(d, (float) qv, ndm);
          }
#pragma unroll
          for (int t = 0; t < NT; t++) {
            const float4 a = xa[t], b = xb[t];
            float s = acc[q][t];
            s = fmaf(vv[0], a.x, s), s = fmaf(vv[1], a.y, s), s = fmaf(vv[2], a.z, s), s = fmaf(vv[3], a.w, s);
            s = fmaf(vv[4], b.x, s), s = fmaf(vv[5], b.y, s), s = fmaf(vv[6], b.z, s), s = fmaf(vv[7], b.w, s);
            acc[q][t] = s;
          }
        }
      }
    } else if constexpr (T == quant::kQ5_K) {
      const int g = lane >> 2, l0 = (lane & 3) * quant::kChunk;
      const uint32_t sh = (uint32_t) ((g & 3) << 3);
      const int qh_off = 16 + l0, qs_off = 48 + (g >> 1) * 32 + l0, nsh = 4 * (g & 1);
      uint4 hdr[U][R];
      uint64_t qh_r[U][R], qs_r[U][R];
#pragma unroll
      for (int u = 0; u < U; u++) {
        const uint64_t boff = (uint64_t) ((c0 >> 5) + (uint32_t) u) * quant::Block<quant::kQ5_K>::bytes;
#pragma unroll
        for (int q = 0; q < R; q++) {
          const uint8_t* b = base[q] + boff;
          hdr[u][q] = *(const uint4*) b;
          qh_r[u][q] = *(const uint64_t*) (b + qh_off);
          qs_r[u][q] = *(const uint64_t*) (b + qs_off);
        }
      }
#pragma unroll
      for (int u = 0; u < U; u++) {
        float4 xa[NT], xb[NT];
#pragma unroll
        for (int t = 0; t < NT; t++) {
          const float4* xp = (const float4*) (x + (uint64_t) t * xs + (uint64_t) (c0 + u * kWave) * quant::kChunk);
          xa[t] = xp[0], xb[t] = xp[1];
        }
#pragma unroll
        for (int q = 0; q < R; q++) {
          const uint4 h = hdr[u][q];
          const int sc = g < 4 ? (int) ((h.y >> sh) & 0x3Fu) : (int) (((h.w >> sh) & 0x0Fu) | (((h.y >> sh) >> 2) & 0x30u));
          const int mn = g < 4 ? (int) ((h.z >> sh) & 0x3Fu) : (int) ((((h.w >> sh) >> 4) & 0x0Fu) | (((h.z >> sh) >> 2) & 0x30u));
          const float d = quant::mul(quant::f16(h.x & 0xFFFFu), (float) sc);
          const float ndm = -quant::mul(quant::f16(h.x >> 16), (float) mn);
          const uint64_t qh = qh_r[u][q] >> g;
          const uint64_t qs = qs_r[u][q] >> nsh;
          const uint32_t qs_lo = (uint32_t) qs, qs_hi = (uint32_t) (qs >> 32);
          const uint32_t qh_lo = (uint32_t) qh, qh_hi = (uint32_t) (qh >> 32);
          float vv[quant::kChunk];
#pragma unroll
          for (int j = 0; j < 4; j++) {
            const int q0 = (int) ((qs_lo >> (8 * j)) & 0x0Fu) | (int) (((qh_lo >> (8 * j)) & 1u) << 4);
            const int q1 = (int) ((qs_hi >> (8 * j)) & 0x0Fu) | (int) (((qh_hi >> (8 * j)) & 1u) << 4);
            vv[j] = fmaf(d, (float) q0, ndm);
            vv[4 + j] = fmaf(d, (float) q1, ndm);
          }
#pragma unroll
          for (int t = 0; t < NT; t++) {
            const float4 a = xa[t], b = xb[t];
            float s = acc[q][t];
            s = fmaf(vv[0], a.x, s), s = fmaf(vv[1], a.y, s), s = fmaf(vv[2], a.z, s), s = fmaf(vv[3], a.w, s);
            s = fmaf(vv[4], b.x, s), s = fmaf(vv[5], b.y, s), s = fmaf(vv[6], b.z, s), s = fmaf(vv[7], b.w, s);
            acc[q][t] = s;
          }
        }
      }
    } else {
      const int g = lane >> 2, l0 = (lane & 3) * quant::kChunk;
      const uint32_t sh = (uint32_t) ((g & 3) << 3);
      const int qs_off = 16 + (g >> 1) * 32 + l0, nsh = 4 * (g & 1);
      uint4 hdr[U][R];
      uint64_t qs_r[U][R];
#pragma unroll
      for (int u = 0; u < U; u++) {
        const uint64_t boff = (uint64_t) ((c0 >> 5) + (uint32_t) u) * quant::Block<quant::kQ4_K>::bytes;
#pragma unroll
        for (int q = 0; q < R; q++) {
          const uint8_t* b = base[q] + boff;
          hdr[u][q] = *(const uint4*) b;
          qs_r[u][q] = *(const uint64_t*) (b + qs_off);
        }
      }
#pragma unroll
      for (int u = 0; u < U; u++) {
        float4 xa[NT], xb[NT];
#pragma unroll
        for (int t = 0; t < NT; t++) {
          const float4* xp = (const float4*) (x + (uint64_t) t * xs + (uint64_t) (c0 + u * kWave) * quant::kChunk);
          xa[t] = xp[0], xb[t] = xp[1];
        }
#pragma unroll
        for (int q = 0; q < R; q++) {
          const uint4 h = hdr[u][q];
          const int sc = g < 4 ? (int) ((h.y >> sh) & 0x3Fu) : (int) (((h.w >> sh) & 0x0Fu) | (((h.y >> sh) >> 2) & 0x30u));
          const int mn = g < 4 ? (int) ((h.z >> sh) & 0x3Fu) : (int) ((((h.w >> sh) >> 4) & 0x0Fu) | (((h.z >> sh) >> 2) & 0x30u));
          const float d = quant::mul(quant::f16(h.x & 0xFFFFu), (float) sc);
          const float ndm = -quant::mul(quant::f16(h.x >> 16), (float) mn);
          const uint64_t qs = qs_r[u][q] >> nsh;
          const uint32_t qs_lo = (uint32_t) qs, qs_hi = (uint32_t) (qs >> 32);
          float vv[quant::kChunk];
#pragma unroll
          for (int j = 0; j < 4; j++) {
            vv[j] = fmaf(d, (float) ((qs_lo >> (8 * j)) & 0x0Fu), ndm);
            vv[4 + j] = fmaf(d, (float) ((qs_hi >> (8 * j)) & 0x0Fu), ndm);
          }
#pragma unroll
          for (int t = 0; t < NT; t++) {
            const float4 a = xa[t], b = xb[t];
            float s = acc[q][t];
            s = fmaf(vv[0], a.x, s), s = fmaf(vv[1], a.y, s), s = fmaf(vv[2], a.z, s), s = fmaf(vv[3], a.w, s);
            s = fmaf(vv[4], b.x, s), s = fmaf(vv[5], b.y, s), s = fmaf(vv[6], b.z, s), s = fmaf(vv[7], b.w, s);
            acc[q][t] = s;
          }
        }
      }
    }
  } else {
    float4 xa[U][NT], xb[U][NT];
#pragma unroll
    for (int u = 0; u < U; u++)
#pragma unroll
      for (int t = 0; t < NT; t++) {
        const float4* xp = (const float4*) (x + (uint64_t) t * xs + (uint64_t) (c0 + u * kWave) * quant::kChunk);
        xa[u][t] = xp[0], xb[u][t] = xp[1];
      }
    float v[U][R][quant::kChunk];
#pragma unroll
    for (int u = 0; u < U; u++) {
      const uint32_t c = c0 + u * kWave;
#pragma unroll
      for (int q = 0; q < R; q++) {
        int k;
        const uint8_t* b = quant::chunk_at<T>(base[q], rid[q], c, &k);
        quant::decode<T>(b, k, v[u][q]);
      }
    }
#pragma unroll
    for (int u = 0; u < U; u++)
#pragma unroll
      for (int t = 0; t < NT; t++) {
        const float4 a = xa[u][t], b = xb[u][t];
#pragma unroll
        for (int q = 0; q < R; q++) {
          const float* vv = v[u][q];
          float s = acc[q][t];
          s = fmaf(vv[0], a.x, s), s = fmaf(vv[1], a.y, s), s = fmaf(vv[2], a.z, s), s = fmaf(vv[3], a.w, s);
          s = fmaf(vv[4], b.x, s), s = fmaf(vv[5], b.y, s), s = fmaf(vv[6], b.z, s), s = fmaf(vv[7], b.w, s);
          acc[q][t] = s;
        }
      }
  }
}

// WPB: a block's waves (each its own R rows). always inlined: a second kernel calling one instance (group_tok_exact_kernel)
// otherwise moved its registers - Q3_K's one-token group kernel 122 -> 152 VGPRs, 123 -> 186 us
template <quant::Type T, int NT, int R, int U, int WPB = kWavesPerBlock, class Out = PlainOut>
__device__ inline __attribute__((always_inline)) void rows_of_out(const uint8_t* __restrict__ w, uint32_t rows,
                                                                  uint32_t cols, const float* __restrict__ x,
                                                                  uint32_t xs, Out out, uint32_t live = NT) {
  const uint32_t row0 = (blockIdx.x * WPB + threadIdx.x / kWave) * R;
  const int lane = threadIdx.x % kWave;
  if (row0 >= rows) return;  // the whole wave: no lane of it is left to a shuffle
  const uint8_t* base[R];
  uint32_t rid[R];
#pragma unroll
  for (int q = 0; q < R; q++)  // past the end: unused
    rid[q] = row0 + q < rows ? row0 + q : row0, base[q] = quant::row_base<T>(w, rid[q], cols);
  const uint32_t chunks = cols / quant::kChunk;
  float acc[R][NT];
#pragma unroll
  for (int q = 0; q < R; q++)
#pragma unroll
    for (int t = 0; t < NT; t++) acc[q][t] = 0.0f;
  // whole groups of U chunks, nothing branching inside one, so all U's loads (x's first: they depend on nothing) go
  // out before any is waited for; then the rest one chunk at a time. either way each row's chunks in order
  const uint32_t whole = chunks / (kWave * U) * (kWave * U);
  for (uint32_t c0 = lane; c0 < whole; c0 += kWave * U) step<T, NT, R, U>(base, rid, c0, xs, x, acc);
  for (uint32_t c0 = whole + lane; c0 < chunks; c0 += kWave) step<T, NT, R, 1>(base, rid, c0, xs, x, acc);
#pragma unroll
  for (int q = 0; q < R; q++) {
    const bool valid = row0 + q < rows;
    const auto dst = (lane == 0 && valid) ? out.at(row0 + q) : typename Out::Row{nullptr, 0};
#pragma unroll
    for (int t = 0; t < NT; t++) {
      float s = acc[q][t];
      for (int o = kWave / 2; o > 0; o >>= 1) s += __shfl_xor(s, o, kWave);  // a + b = b + a: every lane the same
      if (lane == 0 && valid && (uint32_t) t < live) dst.put((uint32_t) t, s);
    }
  }
}

template <quant::Type T, int NT, int R, int U, int WPB = kWavesPerBlock>
__device__ inline __attribute__((always_inline)) void rows_of(const uint8_t* __restrict__ w, uint32_t rows,
                                                              uint32_t cols, const float* __restrict__ x, uint32_t xs,
                                                              float* __restrict__ y, uint32_t ys, uint32_t live = NT) {
  rows_of_out<T, NT, R, U, WPB, PlainOut>(w, rows, cols, x, xs, PlainOut{y, ys}, live);
}

template <quant::Type T, int NT, int R, int U, int WPB = kWavesPerBlock>
__global__ __launch_bounds__(kWave* WPB) void kernel(const uint8_t* __restrict__ w, uint32_t rows, uint32_t cols,
                                                      const float* __restrict__ x, uint32_t xs, float* __restrict__ y,
                                                      uint32_t ys) {
  rows_of<T, NT, R, U, WPB>(w, rows, cols, x, xs, y, ys);
}

template <quant::Type T, int NT, int R, int U, int WPB = kWavesPerBlock>
__global__ __launch_bounds__(kWave* WPB) void joint_kernel(const uint8_t* __restrict__ w, uint32_t rows, uint32_t cols,
                                                            const float* __restrict__ x, uint32_t xs, JointOut out) {
  rows_of_out<T, NT, R, U, WPB, JointOut>(w, rows, cols, x, xs, out);
}

// many tokens at once (a prompt's): a wave R rows of NW tokens, the block's 8 waves 8 R rows of the same NW tokens,
// their x shared through LDS a step of 32 chunks at a time. lane l still sums its chunks l, l + 32, ... of each row in
// order, 8 fmaf a chunk, then the tree - rows_of's sums, so a token's bits are its own alone. blockIdx.y a tile of NW
// tokens; a tile past n_tok computes its last token again in the spare places and stores none of them
template <quant::Type T, int R, int NW, class Out>
__device__ inline __attribute__((always_inline)) void wide_body(const uint8_t* __restrict__ w, uint32_t rows,
                                                                uint32_t cols, const float* __restrict__ x,
                                                                uint32_t xs, uint32_t n_tok, Out out,
                                                                float4 (&xl)[NW][2][kWave]) {
  constexpr int threads = kWave * kWavesPerBlock;
  const uint32_t t0 = blockIdx.y * NW, row0 = (blockIdx.x * kWavesPerBlock + threadIdx.x / kWave) * R;
  const int lane = threadIdx.x % kWave;
  const uint8_t* base[R];  // a row past the end reads row 0 and stores nothing (the wave still joins the barriers)
  uint32_t rid[R];
  for (int q = 0; q < R; q++) rid[q] = row0 + q < rows ? row0 + q : 0, base[q] = quant::row_base<T>(w, rid[q], cols);
  const uint32_t chunks = cols / quant::kChunk;
  float acc[R][NW];
#pragma unroll
  for (int q = 0; q < R; q++)
#pragma unroll
    for (int t = 0; t < NW; t++) acc[q][t] = 0.0f;
  for (uint32_t s = 0; s < chunks; s += kWave) {
    for (int i = threadIdx.x; i < NW * 2 * kWave; i += threads) {
      const int t = i / (2 * kWave), c = (i / 2) % kWave, h = i % 2;
      const uint32_t tok = t0 + t < n_tok ? t0 + t : n_tok - 1;
      const float* xp = x + (uint64_t) tok * xs + (uint64_t) (s + c) * quant::kChunk;
      xl[t][h][c] = s + c < chunks ? ((const float4*) xp)[h] : float4{0, 0, 0, 0};
    }
    const uint32_t c = s + lane;
    // overlap Q8_0 / Q4_0 / MXFP8 / BF16 DRAM weight fetch with the xl LDS write + barrier (0-ULP identical FMA order)
    uint16_t qd[R];
    uint8_t qm[R];
    uint64_t qq[R];
    uint4 bf[R];
    if constexpr (T == quant::kQ8_0 || T == quant::kQ4_0) {
      if (c < chunks) {
        const uint32_t q_off = T == quant::kQ8_0 ? 2u + (uint32_t) (lane & 3) * quant::kChunk
                                                 : 2u + (uint32_t) (lane & 1) * quant::kChunk;
#pragma unroll
        for (int q = 0; q < R; q++) {
          int k;
          const uint8_t* b = quant::chunk_at<T>(base[q], rid[q], c, &k);
          __builtin_memcpy(&qd[q], b, sizeof qd[q]);
          __builtin_memcpy(&qq[q], b + q_off, sizeof qq[q]);
        }
      }
    } else if constexpr (T == quant::kMXFP8) {
      if (c < chunks) {
        const uint32_t q_off = 1u + (uint32_t) (lane & 3) * quant::kChunk;
#pragma unroll
        for (int q = 0; q < R; q++) {
          int k;
          const uint8_t* b = quant::chunk_at<T>(base[q], rid[q], c, &k);
          qm[q] = b[0];
          __builtin_memcpy(&qq[q], b + q_off, sizeof qq[q]);
        }
      }
    } else if constexpr (T == quant::kBF16) {
      if (c < chunks) {
#pragma unroll
        for (int q = 0; q < R; q++) {
          int k;
          const uint8_t* b = quant::chunk_at<T>(base[q], rid[q], c, &k);
          __builtin_memcpy(&bf[q], b, sizeof bf[q]);
        }
      }
    }
    __syncthreads();
    if (c < chunks) {
      float v[R][quant::kChunk];
      if constexpr (T == quant::kQ8_0) {
#pragma unroll
        for (int q = 0; q < R; q++) {
          const float d = quant::f16(qd[q]);
          const int8_t* qs = (const int8_t*) &qq[q];
#pragma unroll
          for (int j = 0; j < quant::kChunk; j++) v[q][j] = quant::mul((float) qs[j], d);
        }
      } else if constexpr (T == quant::kQ4_0) {
        const uint32_t sh = 4u * ((uint32_t) (lane & 3) >> 1);
#pragma unroll
        for (int q = 0; q < R; q++) {
          const float d = quant::f16(qd[q]);
          const uint32_t w0 = ((uint32_t) qq[q] >> sh) & 0x0F0F0F0Fu;
          const uint32_t w1 = ((uint32_t) (qq[q] >> 32) >> sh) & 0x0F0F0F0Fu;
#pragma unroll
          for (int j = 0; j < 4; j++) v[q][j] = quant::mul(d, (float) ((int) ((w0 >> (8 * j)) & 0x0Fu) - 8));
#pragma unroll
          for (int j = 0; j < 4; j++) v[q][4 + j] = quant::mul(d, (float) ((int) ((w1 >> (8 * j)) & 0x0Fu) - 8));
        }
      } else if constexpr (T == quant::kMXFP8) {
#pragma unroll
        for (int q = 0; q < R; q++) {
          const float d = quant::e8m0_m127(qm[q]);
          const uint32_t w0 = (uint32_t) qq[q], w1 = (uint32_t) (qq[q] >> 32);
#pragma unroll
          for (int j = 0; j < 4; j++) v[q][j] = quant::mul(d, rnd::e4m3_value((w0 >> (8 * j)) & 0xFFu));
#pragma unroll
          for (int j = 0; j < 4; j++) v[q][4 + j] = quant::mul(d, rnd::e4m3_value((w1 >> (8 * j)) & 0xFFu));
        }
      } else if constexpr (T == quant::kBF16) {
#pragma unroll
        for (int q = 0; q < R; q++) {
          v[q][0] = __uint_as_float(bf[q].x << 16);
          v[q][1] = __uint_as_float(bf[q].x & 0xFFFF0000u);
          v[q][2] = __uint_as_float(bf[q].y << 16);
          v[q][3] = __uint_as_float(bf[q].y & 0xFFFF0000u);
          v[q][4] = __uint_as_float(bf[q].z << 16);
          v[q][5] = __uint_as_float(bf[q].z & 0xFFFF0000u);
          v[q][6] = __uint_as_float(bf[q].w << 16);
          v[q][7] = __uint_as_float(bf[q].w & 0xFFFF0000u);
        }
      } else {
        for (int q = 0; q < R; q++) {
          int k;
          const uint8_t* b = quant::chunk_at<T>(base[q], rid[q], c, &k);
          quant::decode<T>(b, k, v[q]);
        }
      }
#pragma unroll
      for (int t = 0; t < NW; t++) {
        const float4 a = xl[t][0][lane], b = xl[t][1][lane];
        if constexpr (T == quant::kQ8_0 || T == quant::kQ4_0 || T == quant::kMXFP8 || T == quant::kBF16) {
          // j-outer q-inner interleaves R independent accumulator chains (enables RDNA3 VOPD dual-issue, 0-ULP exact)
#pragma unroll
          for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][0], a.x, acc[q][t]);
#pragma unroll
          for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][1], a.y, acc[q][t]);
#pragma unroll
          for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][2], a.z, acc[q][t]);
#pragma unroll
          for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][3], a.w, acc[q][t]);
#pragma unroll
          for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][4], b.x, acc[q][t]);
#pragma unroll
          for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][5], b.y, acc[q][t]);
#pragma unroll
          for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][6], b.z, acc[q][t]);
#pragma unroll
          for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][7], b.w, acc[q][t]);
        } else {
#pragma unroll
          for (int q = 0; q < R; q++) {
            const float* vv = v[q];
            float m = acc[q][t];
            m = fmaf(vv[0], a.x, m), m = fmaf(vv[1], a.y, m), m = fmaf(vv[2], a.z, m), m = fmaf(vv[3], a.w, m);
            m = fmaf(vv[4], b.x, m), m = fmaf(vv[5], b.y, m), m = fmaf(vv[6], b.z, m), m = fmaf(vv[7], b.w, m);
            acc[q][t] = m;
          }
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int q = 0; q < R; q++) {
    const bool valid = row0 + q < rows;
    const auto dst = (lane == 0 && valid) ? out.at(row0 + q) : typename Out::Row{nullptr, 0};
#pragma unroll
    for (int t = 0; t < NW; t++) {
      float m = acc[q][t];
      for (int o = kWave / 2; o > 0; o >>= 1) m += __shfl_xor(m, o, kWave);
      if (lane == 0 && valid && t0 + t < n_tok) dst.put(t0 + t, m);
    }
  }
}

template <quant::Type T, int R, int NW>
__global__ __launch_bounds__(kWave* kWavesPerBlock) void wide_kernel(const uint8_t* __restrict__ w, uint32_t rows,
                                                                      uint32_t cols, const float* __restrict__ x,
                                                                      uint32_t xs, uint32_t n_tok,
                                                                      float* __restrict__ y, uint32_t ys) {
  __shared__ float4 xl[NW][2][kWave];  // [token][half of a chunk][chunk of the step]: a lane's float4s side by side
  wide_body<T, R, NW, PlainOut>(w, rows, cols, x, xs, n_tok, PlainOut{y, ys}, xl);
}

template <quant::Type T, int R, int NW>
__global__ __launch_bounds__(kWave* kWavesPerBlock) void wide_joint_kernel(const uint8_t* __restrict__ w, uint32_t rows,
                                                                            uint32_t cols, const float* __restrict__ x,
                                                                            uint32_t xs, uint32_t n_tok, JointOut out) {
  __shared__ float4 xl[NW][2][kWave];
  wide_body<T, R, NW, JointOut>(w, rows, cols, x, xs, n_tok, out, xl);
}

// a prompt's matrix of at most R rows (the mixers' inject, the shared expert's gate): wide_kernel's 8 waves a block
// would be 8 R rows, all but R of them past the end, read and summed for nothing. here a wave all R rows for its own
// NW tokens, their x straight from memory (a wave's own: no LDS, no barrier). lane l sums its chunks l, l + 32, ...
// in order, 8 fmaf a chunk, then the tree - wide_kernel's sums, so its bits
template <quant::Type T, int R, int NW, int U = 1>
__global__ __launch_bounds__(kWave* kWavesPerBlock) void narrow_kernel(const uint8_t* __restrict__ w, uint32_t rows,
                                                                        uint32_t cols, const float* __restrict__ x,
                                                                        uint32_t xs, uint32_t n_tok,
                                                                        float* __restrict__ y, uint32_t ys) {
  const uint32_t t0 = (blockIdx.x * kWavesPerBlock + threadIdx.x / kWave) * NW;
  const int lane = threadIdx.x % kWave;
  if (t0 >= n_tok) return;  // the whole wave
  const uint8_t* base[R];  // a row past the end reads row 0 and stores nothing
  uint32_t rid[R];
  for (int q = 0; q < R; q++) rid[q] = (uint32_t) q < rows ? (uint32_t) q : 0, base[q] = quant::row_base<T>(w, rid[q], cols);
  const float* xt[NW];  // a tile past n_tok computes its last token again and stores none of it
  for (int t = 0; t < NW; t++) xt[t] = x + (uint64_t) (t0 + t < n_tok ? t0 + t : n_tok - 1) * xs;
  const uint32_t chunks = cols / quant::kChunk;
  float acc[R][NW];
  for (int q = 0; q < R; q++)
    for (int t = 0; t < NW; t++) acc[q][t] = 0.0f;
  uint32_t c = lane;
  if constexpr (NW == 1 && U > 1) {
    // Issue U chunks (2*U float4 = 32*U bytes/lane) in flight simultaneously per wave while keeping exact c order (0-ULP).
    for (; c + (uint32_t) (U - 1) * kWave < chunks; c += (uint32_t) U * kWave) {
      float4 xa[U], xb[U];
#pragma unroll
      for (int u = 0; u < U; u++) {
        const float4* xp = (const float4*) (xt[0] + (uint64_t) (c + (uint32_t) u * kWave) * quant::kChunk);
        xa[u] = xp[0], xb[u] = xp[1];
      }
#pragma unroll
      for (int u = 0; u < U; u++) {
        const uint32_t cu = c + (uint32_t) u * kWave;
#pragma unroll
        for (int q = 0; q < R; q++) {
          int k;
          float v[quant::kChunk];
          quant::decode<T>(quant::chunk_at<T>(base[q], rid[q], cu, &k), k, v);
          float m = acc[q][0];
          m = fmaf(v[0], xa[u].x, m), m = fmaf(v[1], xa[u].y, m), m = fmaf(v[2], xa[u].z, m), m = fmaf(v[3], xa[u].w, m);
          m = fmaf(v[4], xb[u].x, m), m = fmaf(v[5], xb[u].y, m), m = fmaf(v[6], xb[u].z, m), m = fmaf(v[7], xb[u].w, m);
          acc[q][0] = m;
        }
      }
    }
  }
  for (; c < chunks; c += kWave) {
    float v[R][quant::kChunk];
    for (int q = 0; q < R; q++) {
      int k;
      const uint8_t* b = quant::chunk_at<T>(base[q], rid[q], c, &k);
      quant::decode<T>(b, k, v[q]);
    }
    for (int t = 0; t < NW; t++) {
      const float4 a = ((const float4*) (xt[t] + (uint64_t) c * quant::kChunk))[0];
      const float4 b = ((const float4*) (xt[t] + (uint64_t) c * quant::kChunk))[1];
      for (int q = 0; q < R; q++) {
        const float* vv = v[q];
        float m = acc[q][t];
        m = fmaf(vv[0], a.x, m), m = fmaf(vv[1], a.y, m), m = fmaf(vv[2], a.z, m), m = fmaf(vv[3], a.w, m);
        m = fmaf(vv[4], b.x, m), m = fmaf(vv[5], b.y, m), m = fmaf(vv[6], b.z, m), m = fmaf(vv[7], b.w, m);
        acc[q][t] = m;
      }
    }
  }
  for (int q = 0; q < R; q++)
    for (int t = 0; t < NW; t++) {
      float m = acc[q][t];
      for (int o = kWave / 2; o > 0; o >>= 1) m += __shfl_xor(m, o, kWave);
      if (lane == 0 && (uint32_t) q < rows && t0 + t < n_tok) y[(uint64_t) (t0 + t) * ys + q] = m;
    }
}

template <quant::Type T, int R, int NW, int U = 1>
bool narrow_launch(const void* w, uint32_t rows, uint32_t cols, const float* x, uint32_t xs, uint32_t n_tok, float* y,
                   uint32_t ys, hipStream_t s) {
  const uint64_t per_block = (uint64_t) kWavesPerBlock * NW;
  const uint64_t gx = ((uint64_t) n_tok + per_block - 1u) / per_block;
  if (!gx || gx > 0xffffffffull) return false;
  narrow_kernel<T, R, NW, U><<<(uint32_t) gx, kWave * kWavesPerBlock, 0, s>>>(
      (const uint8_t*) w, rows, cols, x, xs, n_tok, y, ys);
  return hipGetLastError() == hipSuccess;
}

template <quant::Type T, int R, int NW>
bool wide_launch(const void* w, uint32_t rows, uint32_t cols, const float* x, uint32_t xs, uint32_t n_tok, float* y,
                 uint32_t ys, hipStream_t s) {
  const uint64_t per_block = (uint64_t) kWavesPerBlock * R;
  const uint64_t gx = ((uint64_t) rows + per_block - 1u) / per_block;
  const uint64_t gy = ((uint64_t) n_tok + NW - 1u) / NW;
  if (!gx || gx > 0xffffffffull || !gy || gy > 65535u) return false;
  wide_kernel<T, R, NW><<<dim3((uint32_t) gx, (uint32_t) gy), kWave * kWavesPerBlock, 0, s>>>(
      (const uint8_t*) w, rows, cols, x, xs, n_tok, y, ys);
  return hipGetLastError() == hipSuccess;
}

template <quant::Type T, int R, int NW>
bool wide_joint_launch(const void* w, uint32_t rows, uint32_t cols, const float* x, uint32_t xs, uint32_t n_tok,
                       const JointOut& out, hipStream_t s) {
  const uint64_t per_block = (uint64_t) kWavesPerBlock * R;
  const uint64_t gx = ((uint64_t) rows + per_block - 1u) / per_block;
  const uint64_t gy = ((uint64_t) n_tok + NW - 1u) / NW;
  if (!gx || gx > 0xffffffffull || !gy || gy > 65535u) return false;
  wide_joint_kernel<T, R, NW><<<dim3((uint32_t) gx, (uint32_t) gy), kWave * kWavesPerBlock, 0, s>>>(
      (const uint8_t*) w, rows, cols, x, xs, n_tok, out);
  return hipGetLastError() == hipSuccess;
}

// n matrices of the same shape and type at once (blockIdx.y the matrix): matrix m's w from the table, its x at
// x + (m / x_div) * x_mat (x_mat 0: one x for all), its y at y + m * rows; each row the sums of rows_of, so the bits
// of kernel's
template <quant::Type T, int R, int U>
__global__ __launch_bounds__(kWave* kWavesPerBlock) void group_kernel(const uint8_t* const* __restrict__ w,
                                                                       uint32_t rows, uint32_t cols,
                                                                       const float* __restrict__ x, uint32_t x_mat,
                                                                       uint32_t x_div, float* __restrict__ y) {
  const uint32_t m = blockIdx.y;
  rows_of<T, 1, R, U>(w[m], rows, cols, x + (uint64_t) (m / x_div) * x_mat, cols, y + (uint64_t) m * rows, rows);
}

// matrices of one shape, each with its own few tokens (blockIdx.y the matrix m): its first cnt[m] (<= NT) tokens'
// rows from row xrow[m] of x and of y - an expert once for every token that picked it (forward_lane's verify). its
// rows NT .. past cnt[m] are summed and not stored (x is read there: the caller's rows past the last are its own);
// each row the sums of rows_of, so the bits of a token alone
template <quant::Type T, int NT, int R, int U>
__global__ __launch_bounds__(kWave* kWavesPerBlock) void group_tok_kernel(const uint8_t* const* __restrict__ w,
                                                                           const int32_t* __restrict__ cnt,
                                                                           const int32_t* __restrict__ xrow,
                                                                           uint32_t rows, uint32_t cols,
                                                                           const float* __restrict__ x, uint32_t xs,
                                                                           float* __restrict__ y, uint32_t ys) {
  const uint32_t m = blockIdx.y;
  if (cnt[m] <= 0 || xrow[m] < 0) return;  // an entry past a table's live ones (q4x_expert_groups' bound)
  const uint64_t r0 = (uint64_t) xrow[m];
  rows_of<T, NT, R, U>(w[m], rows, cols, x + r0 * xs, xs, y + r0 * ys, ys, (uint32_t) cnt[m]);
}

// group_tok_kernel's matrices of exactly NT tokens alone (the rest another launch's: mv_group_tok splits a table by
// count, so a matrix of one token does not pay for the table's most) - a kernel of its own, group_tok_kernel's code
// untouched (its registers: a template parameter added there moved Q3_K's one-token kernel 122 -> 152 VGPRs, 123 ->
// 186 us)
template <quant::Type T, int NT, int R, int U>
__global__ __launch_bounds__(kWave* kWavesPerBlock) void group_tok_exact_kernel(const uint8_t* const* __restrict__ w,
                                                                                 const int32_t* __restrict__ cnt,
                                                                                 const int32_t* __restrict__ xrow,
                                                                                 uint32_t rows, uint32_t cols,
                                                                                 const float* __restrict__ x, uint32_t xs,
                                                                                 float* __restrict__ y, uint32_t ys) {
  const uint32_t m = blockIdx.y;
  if (cnt[m] != NT || xrow[m] < 0) return;
  const uint64_t r0 = (uint64_t) xrow[m];
  rows_of<T, NT, R, U>(w[m], rows, cols, x + r0 * xs, xs, y + r0 * ys, ys, (uint32_t) NT);
}

template <quant::Type T, int NT, int R, int U, int WPB = kWavesPerBlock>
bool launch(const void* w, uint32_t rows, uint32_t cols, const float* x, uint32_t xs, float* y, uint32_t ys,
            hipStream_t s) {
  const uint64_t per_block = (uint64_t) WPB * R;
  const uint64_t gx = ((uint64_t) rows + per_block - 1u) / per_block;
  if (!gx || gx > 0xffffffffull) return false;
  kernel<T, NT, R, U, WPB><<<(uint32_t) gx, kWave * WPB, 0, s>>>((const uint8_t*) w, rows, cols, x, xs, y, ys);
  return hipGetLastError() == hipSuccess;
}

template <quant::Type T, int NT, int R, int U, int WPB = kWavesPerBlock>
bool joint_launch(const void* w, uint32_t rows, uint32_t cols, const float* x, uint32_t xs, const JointOut& out,
                  hipStream_t s) {
  const uint64_t per_block = (uint64_t) WPB * R;
  const uint64_t gx = ((uint64_t) rows + per_block - 1u) / per_block;
  if (!gx || gx > 0xffffffffull) return false;
  joint_kernel<T, NT, R, U, WPB><<<(uint32_t) gx, kWave * WPB, 0, s>>>((const uint8_t*) w, rows, cols, x, xs, out);
  return hipGetLastError() == hipSuccess;
}

template <quant::Type T, int R, int U>
bool group_launch(const void* const* w, uint32_t n, uint32_t rows, uint32_t cols, const float* x, uint32_t x_mat,
                  uint32_t x_div, float* y, hipStream_t s) {
  if (!n || n > 65535u) return false;
  const uint32_t per_block = kWavesPerBlock * R;
  group_kernel<T, R, U><<<dim3((rows + per_block - 1) / per_block, n), kWave * kWavesPerBlock, 0, s>>>(
      (const uint8_t* const*) w, rows, cols, x, x_mat, x_div, y);
  return hipGetLastError() == hipSuccess;
}

// Fused gate + up + SwiGLU: one wave computes row r of wg and row r of wu on shared x in exact mv::step FMA order
// and writes silu(g) * u directly into y[t * ys + r] (0-ULP identical to mv_strided(wg) + mv_strided(wu) + ops_swiglu)
template <quant::Type T, int NT, int U>
__global__ __launch_bounds__(kWave* kWavesPerBlock) void gate_up_swiglu_kernel(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu, uint32_t rows, uint32_t cols,
    const float* __restrict__ x, uint32_t xs, float* __restrict__ y, uint32_t ys) {
  const uint32_t r = blockIdx.x * kWavesPerBlock + threadIdx.x / kWave;
  const int lane = threadIdx.x % kWave;
  if (r >= rows) return;
  const uint8_t* base[2] = {quant::row_base<T>(wg, r, cols), quant::row_base<T>(wu, r, cols)};
  const uint32_t rid[2] = {r, r};
  const uint32_t chunks = cols / quant::kChunk;
  float acc[2][NT];
#pragma unroll
  for (int q = 0; q < 2; q++)
#pragma unroll
    for (int t = 0; t < NT; t++) acc[q][t] = 0.0f;
  const uint32_t whole = chunks / (kWave * U) * (kWave * U);
  for (uint32_t c0 = lane; c0 < whole; c0 += kWave * U) step<T, NT, 2, U>(base, rid, c0, xs, x, acc);
  for (uint32_t c0 = whole + lane; c0 < chunks; c0 += kWave) step<T, NT, 2, 1>(base, rid, c0, xs, x, acc);
#pragma unroll
  for (int t = 0; t < NT; t++) {
    float g = acc[0][t], u = acc[1][t];
    for (int o = kWave / 2; o > 0; o >>= 1) {
      g += __shfl_xor(g, o, kWave);
      u += __shfl_xor(u, o, kWave);
    }
    if (lane == 0) y[(uint64_t) t * ys + r] = (g / (1.0f + expf(-g))) * u;
  }
}

template <quant::Type T, int P, int NW>
__global__ __launch_bounds__(kWave* kWavesPerBlock) void wide_gate_up_swiglu_kernel(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu, uint32_t rows, uint32_t cols,
    const float* __restrict__ x, uint32_t xs, uint32_t n_tok, float* __restrict__ y, uint32_t ys) {
  __shared__ float4 xl[NW][2][kWave];
  constexpr int R = 2 * P;
  constexpr int threads = kWave * kWavesPerBlock;
  const uint32_t t0 = blockIdx.y * NW, r0 = (blockIdx.x * kWavesPerBlock + threadIdx.x / kWave) * P;
  const int lane = threadIdx.x % kWave;
  const uint8_t* base[R];
  uint32_t rid[R];
#pragma unroll
  for (int p = 0; p < P; p++) {
    const uint32_t rr = r0 + p < rows ? r0 + p : 0u;
    rid[2 * p] = rr, rid[2 * p + 1] = rr;
    base[2 * p] = quant::row_base<T>(wg, rr, cols);
    base[2 * p + 1] = quant::row_base<T>(wu, rr, cols);
  }
  const uint32_t chunks = cols / quant::kChunk;
  float acc[R][NW];
#pragma unroll
  for (int q = 0; q < R; q++)
#pragma unroll
    for (int t = 0; t < NW; t++) acc[q][t] = 0.0f;
  for (uint32_t s = 0; s < chunks; s += kWave) {
    for (int i = threadIdx.x; i < NW * 2 * kWave; i += threads) {
      const int t = i / (2 * kWave), c = (i / 2) % kWave, h = i % 2;
      const uint32_t tok = t0 + t < n_tok ? t0 + t : n_tok - 1;
      const float* xp = x + (uint64_t) tok * xs + (uint64_t) (s + c) * quant::kChunk;
      xl[t][h][c] = s + c < chunks ? ((const float4*) xp)[h] : float4{0, 0, 0, 0};
    }
    const uint32_t c = s + lane;
    uint16_t qd[R];
    uint64_t qq[R];
    if constexpr (T == quant::kQ8_0 || T == quant::kQ4_0) {
      if (c < chunks) {
        const uint32_t q_off = T == quant::kQ8_0 ? 2u + (uint32_t) (lane & 3) * quant::kChunk
                                                 : 2u + (uint32_t) (lane & 1) * quant::kChunk;
#pragma unroll
        for (int q = 0; q < R; q++) {
          int k;
          const uint8_t* b = quant::chunk_at<T>(base[q], rid[q], c, &k);
          __builtin_memcpy(&qd[q], b, sizeof qd[q]);
          __builtin_memcpy(&qq[q], b + q_off, sizeof qq[q]);
        }
      }
    }
    __syncthreads();
    if (c < chunks) {
      float v[R][quant::kChunk];
      if constexpr (T == quant::kQ8_0) {
#pragma unroll
        for (int q = 0; q < R; q++) {
          const float d = quant::f16(qd[q]);
          const int8_t* qs = (const int8_t*) &qq[q];
#pragma unroll
          for (int j = 0; j < quant::kChunk; j++) v[q][j] = quant::mul((float) qs[j], d);
        }
      } else if constexpr (T == quant::kQ4_0) {
        const uint32_t sh = 4u * ((uint32_t) (lane & 3) >> 1);
#pragma unroll
        for (int q = 0; q < R; q++) {
          const float d = quant::f16(qd[q]);
          const uint32_t w0 = ((uint32_t) qq[q] >> sh) & 0x0F0F0F0Fu;
          const uint32_t w1 = ((uint32_t) (qq[q] >> 32) >> sh) & 0x0F0F0F0Fu;
#pragma unroll
          for (int j = 0; j < 4; j++) v[q][j] = quant::mul(d, (float) ((int) ((w0 >> (8 * j)) & 0x0Fu) - 8));
#pragma unroll
          for (int j = 0; j < 4; j++) v[q][4 + j] = quant::mul(d, (float) ((int) ((w1 >> (8 * j)) & 0x0Fu) - 8));
        }
      } else {
#pragma unroll
        for (int q = 0; q < R; q++) {
          int k;
          const uint8_t* b = quant::chunk_at<T>(base[q], rid[q], c, &k);
          quant::decode<T>(b, k, v[q]);
        }
      }
#pragma unroll
      for (int t = 0; t < NW; t++) {
        const float4 a = xl[t][0][lane], b = xl[t][1][lane];
        if constexpr (T == quant::kQ8_0 || T == quant::kQ4_0) {
#pragma unroll
          for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][0], a.x, acc[q][t]);
#pragma unroll
          for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][1], a.y, acc[q][t]);
#pragma unroll
          for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][2], a.z, acc[q][t]);
#pragma unroll
          for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][3], a.w, acc[q][t]);
#pragma unroll
          for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][4], b.x, acc[q][t]);
#pragma unroll
          for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][5], b.y, acc[q][t]);
#pragma unroll
          for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][6], b.z, acc[q][t]);
#pragma unroll
          for (int q = 0; q < R; q++) acc[q][t] = fmaf(v[q][7], b.w, acc[q][t]);
        } else {
#pragma unroll
          for (int q = 0; q < R; q++) {
            const float* vv = v[q];
            float m = acc[q][t];
            m = fmaf(vv[0], a.x, m), m = fmaf(vv[1], a.y, m), m = fmaf(vv[2], a.z, m), m = fmaf(vv[3], a.w, m);
            m = fmaf(vv[4], b.x, m), m = fmaf(vv[5], b.y, m), m = fmaf(vv[6], b.z, m), m = fmaf(vv[7], b.w, m);
            acc[q][t] = m;
          }
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int p = 0; p < P; p++) {
    const uint32_t r = r0 + p;
#pragma unroll
    for (int t = 0; t < NW; t++) {
      float g = acc[2 * p][t], u = acc[2 * p + 1][t];
      for (int o = kWave / 2; o > 0; o >>= 1) {
        g += __shfl_xor(g, o, kWave);
        u += __shfl_xor(u, o, kWave);
      }
      if (lane == 0 && r < rows && t0 + t < n_tok) y[(uint64_t) (t0 + t) * ys + r] = (g / (1.0f + expf(-g))) * u;
    }
  }
}

template <quant::Type T, int NT, int U>
bool gate_up_swiglu_launch(const void* wg, const void* wu, uint32_t rows, uint32_t cols, const float* x, uint32_t xs,
                           float* y, uint32_t ys, hipStream_t s) {
  const uint64_t gx = ((uint64_t) rows + kWavesPerBlock - 1u) / kWavesPerBlock;
  if (!gx || gx > 0xffffffffull) return false;
  gate_up_swiglu_kernel<T, NT, U><<<(uint32_t) gx, kWave * kWavesPerBlock, 0, s>>>(
      (const uint8_t*) wg, (const uint8_t*) wu, rows, cols, x, xs, y, ys);
  return hipGetLastError() == hipSuccess;
}

template <quant::Type T, int P, int NW>
bool wide_gate_up_swiglu_launch(const void* wg, const void* wu, uint32_t rows, uint32_t cols, const float* x,
                                uint32_t xs, uint32_t n_tok, float* y, uint32_t ys, hipStream_t s) {
  const uint64_t per_block = (uint64_t) kWavesPerBlock * P;
  const uint64_t gx = ((uint64_t) rows + per_block - 1u) / per_block;
  const uint64_t gy = ((uint64_t) n_tok + NW - 1u) / NW;
  if (!gx || gx > 0xffffffffull || !gy || gy > 65535u) return false;
  wide_gate_up_swiglu_kernel<T, P, NW><<<dim3((uint32_t) gx, (uint32_t) gy), kWave * kWavesPerBlock, 0, s>>>(
      (const uint8_t*) wg, (const uint8_t*) wu, rows, cols, x, xs, n_tok, y, ys);
  return hipGetLastError() == hipSuccess;
}

}  // namespace mv
