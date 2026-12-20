// Fused 2-part W4A4 up + clamped squared-ReLU -> W4a4Act (dense w4a4_mat_crelu2 & routed MoE w4a4_group_up_crelu2).
// 0-ULP bit-identical to w4a4_mat/w4a4_group + m5_clamped_relu2 + w4a4_quant_x; eliminates intermediate F32 DRAM traffic.
#pragma clang fp contract(off)
#include <hip/hip_fp16.h>

#include <climits>
#include <cmath>
#include <cstdint>

#include "launch.h"
#include "port.h"
#include "w4a4_common.h"

extern "C" {
#include "osmos/gpu/w4a4.h"
}

namespace {

using launches::ok;
using launches::st;
using namespace w4a4;

// ---- Dense w4a4_mat_crelu2 (shared expert & dense FFN up -> clamped_relu2 -> W4a4Act) ----

__global__ __launch_bounds__(256) void w4a4_mat_crelu2_decode1(
    const uint8_t* __restrict__ wu, uint32_t in_ng, uint32_t out_ng, const uint8_t* __restrict__ iaq,
    const float* __restrict__ iasx, float clamp_scale, float inv_clamp, uint8_t* __restrict__ oaq,
    float* __restrict__ oasx) {
  __shared__ float sw_lds[128];
  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t r = lane & 15u, hf = lane >> 4;
  const uint32_t gtile = blockIdx.x * 8u + wave;
  const uint32_t n_tiles = out_ng * 2u;
  if (gtile < n_tiles) {
    const uint8_t* wup = wu + (uint64_t) gtile * in_ng * kSubTileBytes;
    const float au = tile_dot1(wup, in_ng, iaq, iasx, r, hf);
    if (hf == 0u) sw_lds[wave * 16u + r] = crelu2_act(au, clamp_scale, inv_clamp, false, 1.0f);
  }
  __syncthreads();
  if (wave < 4u) {
    const uint32_t og = blockIdx.x * 4u + wave;
    if (og < out_ng) {
      const float v = rht32(sw_lds[wave * 32u + lane], lane, og * kGroup);
      float sx = 0.0f;
      quant_pack_wave_i4(v, lane, false, (uint32_t*) (oaq + og * 16u), sx);
      if (lane == 0u) oasx[og] = sx;
    }
  }
}

__global__ __launch_bounds__(256) void w4a4_mat_crelu2_small(
    const uint8_t* __restrict__ wu, uint32_t in_ng, uint32_t out_ng, uint32_t n_tok, const uint8_t* __restrict__ iaq,
    const float* __restrict__ iasx, float clamp_scale, float inv_clamp, uint8_t* __restrict__ oaq,
    float* __restrict__ oasx) {
  __shared__ float sw_lds[16][128];
  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t hf = lane >> 4, lr = lane & 15u;
  const uint32_t gtile = blockIdx.x * 8u + wave;
  const uint32_t n_tiles = out_ng * 2u;
  const uint32_t in_cols_b = in_ng * 16u, out_cols_b = out_ng * 16u;
  const bool tok_ok = lr < n_tok;
  const uint8_t* aqp = tok_ok ? (iaq + (uint64_t) lr * in_cols_b) : nullptr;
  const float* sxp = tok_ok ? (iasx + (uint64_t) lr * in_ng) : nullptr;

  if (gtile < n_tiles) {
    const uint8_t* wup = wu + (uint64_t) gtile * in_ng * kSubTileBytes;
    osmos_f8 au = {};
    uint32_t g = 0u;
    for (; g + 4u <= in_ng; g += 4u) {
      const uint8_t* su0 = wup + (uint64_t) g * kSubTileBytes;
      uint4 wuv[4], dwu[4], xv[4];
      float sx[4];
#pragma unroll
      for (uint32_t ch = 0u; ch < 4u; ch++) {
        wuv[ch] = *(const uint4*) (su0 + ch * kSubTileBytes + lr * 16u);
        dwu[ch] = *(const uint4*) (su0 + ch * kSubTileBytes + 256u + hf * 16u);
      }
      if (tok_ok) {
#pragma unroll
        for (uint32_t ch = 0u; ch < 4u; ch++) {
          xv[ch] = *(const uint4*) (aqp + (g + ch) * 16u);
          sx[ch] = sxp[g + ch];
        }
      } else {
#pragma unroll
        for (uint32_t ch = 0u; ch < 4u; ch++) {
          xv[ch] = make_uint4(0u, 0u, 0u, 0u);
          sx[ch] = 0.0f;
        }
      }
#pragma unroll
      for (uint32_t ch = 0u; ch < 4u; ch++) {
        osmos_i8 iu = {};
        iu = osmos_wmma_i4(osmos_i2{(int) wuv[ch].x, (int) wuv[ch].y}, osmos_i2{(int) xv[ch].x, (int) xv[ch].y}, iu);
        iu = osmos_wmma_i4(osmos_i2{(int) wuv[ch].z, (int) wuv[ch].w}, osmos_i2{(int) xv[ch].z, (int) xv[ch].w}, iu);
        float du[8];
        unpack_scales8(dwu[ch], du);
#pragma unroll
        for (int j = 0; j < 8; j++) au[j] = sub_accum(au[j], du[j], sx[ch], iu[j]);
      }
    }
    for (; g < in_ng; g++) {
      const uint8_t* su = wup + (uint64_t) g * kSubTileBytes;
      const uint4 wuv = *(const uint4*) (su + lr * 16u);
      const uint4 dwu = *(const uint4*) (su + 256u + hf * 16u);
      const uint4 xv = tok_ok ? *(const uint4*) (aqp + g * 16u) : make_uint4(0u, 0u, 0u, 0u);
      const float sx = tok_ok ? sxp[g] : 0.0f;
      osmos_i8 iu = {};
      iu = osmos_wmma_i4(osmos_i2{(int) wuv.x, (int) wuv.y}, osmos_i2{(int) xv.x, (int) xv.y}, iu);
      iu = osmos_wmma_i4(osmos_i2{(int) wuv.z, (int) wuv.w}, osmos_i2{(int) xv.z, (int) xv.w}, iu);
      float du[8];
      unpack_scales8(dwu, du);
#pragma unroll
      for (int j = 0; j < 8; j++) au[j] = sub_accum(au[j], du[j], sx, iu[j]);
    }
    if (tok_ok) {
#pragma unroll
      for (int j = 0; j < 8; j++)
        sw_lds[lr][wave * 16u + (uint32_t) (2 * j) + hf] = crelu2_act(au[j], clamp_scale, inv_clamp, false, 1.0f);
    }
  }
  __syncthreads();
  const uint32_t og_loc = wave & 3u, t_half = wave >> 2;
  const uint32_t og = blockIdx.x * 4u + og_loc;
  if (og < out_ng) {
    const uint32_t col_base = og * kGroup;
    for (uint32_t lt = t_half * 8u; lt < (t_half + 1u) * 8u && lt < n_tok; lt++) {
      const float v = rht32(sw_lds[lt][og_loc * 32u + lane], lane, col_base);
      float sx = 0.0f;
      quant_pack_wave_i4(v, lane, false, (uint32_t*) (oaq + (uint64_t) lt * out_cols_b + og * 16u), sx);
      if (lane == 0u) oasx[(uint64_t) lt * out_ng + og] = sx;
    }
  }
}

template <int RN, int CH, int SWIZ>
__global__ __launch_bounds__(256) void w4a4_mat_crelu2_wmma(
    const uint8_t* __restrict__ wu, uint32_t in_ng, uint32_t out_ng, uint32_t n_tok, const uint8_t* __restrict__ iaq,
    const float* __restrict__ iasx, float clamp_scale, float inv_clamp, uint8_t* __restrict__ oaq,
    float* __restrict__ oasx) {
  static_assert(RN % 2 == 0, "RN even");
  constexpr int BN = RN * 16;
  constexpr uint32_t kNVec = (uint32_t) (BN * CH + 255u) / 256u;
  constexpr uint32_t kNSx = (uint32_t) (BN * CH + 255u) / 256u;

  __shared__ union {
    struct {
      uint4 sB[2][CH][BN + 1];
      float sSx[2][CH][BN + 1];
    } k;
    float out[16][128];
  } sh;

  uint32_t bx = blockIdx.x, by = blockIdx.y;
  swizzle_cta<SWIZ>(bx, by);

  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t hf = lane >> 4, lr = lane & 15u;
  const uint32_t gtile = bx * 8u + wave;
  const uint32_t n_tiles = out_ng * 2u;
  const uint32_t tok_cta = by * (uint32_t) BN;
  const uint32_t in_cols_b = in_ng * 16u, out_cols_b = out_ng * 16u;
  const bool full_n = tok_cta + (uint32_t) BN <= n_tok;
  const uint8_t* wup = (gtile < n_tiles) ? (wu + (uint64_t) gtile * in_ng * kSubTileBytes) : nullptr;

  osmos_f8 au[RN] = {};
  const uint32_t n_stages = in_ng / (uint32_t) CH;

  if (n_stages > 0u) {
#pragma unroll
    for (uint32_t k = 0u; k < kNVec; k++) {
      const uint32_t idx = tid + k * 256u;
      if (idx < (uint32_t) (BN * CH)) {
        const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH, gt = tok_cta + t_cta;
        sh.k.sB[0][ch][t_cta] = (full_n || gt < n_tok) ? *(const uint4*) (iaq + (uint64_t) gt * in_cols_b + ch * 16u)
                                                       : make_uint4(0u, 0u, 0u, 0u);
      }
    }
#pragma unroll
    for (uint32_t k = 0u; k < kNSx; k++) {
      const uint32_t idx = tid + k * 256u;
      if (idx < (uint32_t) (BN * CH)) {
        const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH, gt = tok_cta + t_cta;
        sh.k.sSx[0][ch][t_cta] = (full_n || gt < n_tok) ? iasx[(uint64_t) gt * in_ng + ch] : 0.0f;
      }
    }
    __syncthreads();

    for (uint32_t st_i = 0u; st_i < n_stages; st_i++) {
      const int cur = (int) (st_i & 1u);
      const uint32_t g0 = st_i * (uint32_t) CH;

      uint4 wu_all[CH], dwu_all[CH];
      if (wup) {
        const uint8_t* su0 = wup + (uint64_t) g0 * kSubTileBytes;
#pragma unroll
        for (uint32_t ch = 0u; ch < (uint32_t) CH; ch++) {
          wu_all[ch] = *(const uint4*) (su0 + ch * kSubTileBytes + lr * 16u);
          dwu_all[ch] = *(const uint4*) (su0 + ch * kSubTileBytes + 256u + hf * 16u);
        }
      }

      uint4 p_xv[kNVec];
      float p_sx[kNSx];
      if (st_i + 1u < n_stages) {
        const uint32_t ng0 = (st_i + 1u) * (uint32_t) CH;
#pragma unroll
        for (uint32_t k = 0u; k < kNVec; k++) {
          const uint32_t idx = tid + k * 256u;
          if (idx < (uint32_t) (BN * CH)) {
            const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH, gt = tok_cta + t_cta;
            p_xv[k] = (full_n || gt < n_tok) ? *(const uint4*) (iaq + (uint64_t) gt * in_cols_b + (ng0 + ch) * 16u)
                                             : make_uint4(0u, 0u, 0u, 0u);
          }
        }
#pragma unroll
        for (uint32_t k = 0u; k < kNSx; k++) {
          const uint32_t idx = tid + k * 256u;
          if (idx < (uint32_t) (BN * CH)) {
            const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH, gt = tok_cta + t_cta;
            p_sx[k] = (full_n || gt < n_tok) ? iasx[(uint64_t) gt * in_ng + ng0 + ch] : 0.0f;
          }
        }
      }

      if (wup) {
#pragma unroll
        for (uint32_t ch = 0u; ch < (uint32_t) CH; ch++) {
          const uint4 wu4 = wu_all[ch];
          const osmos_i2 af0 = {(int) wu4.x, (int) wu4.y}, af1 = {(int) wu4.z, (int) wu4.w};
          float dv[8];
          unpack_scales8(dwu_all[ch], dv);
#pragma unroll
          for (int rn = 0; rn < RN; rn += 2) {
            const uint32_t tc0 = (uint32_t) rn * kTile + lr, tc1 = (uint32_t) (rn + 1) * kTile + lr;
            const uint4 b0 = sh.k.sB[cur][ch][tc0], b1 = sh.k.sB[cur][ch][tc1];
            const float s0 = sh.k.sSx[cur][ch][tc0], s1 = sh.k.sSx[cur][ch][tc1];
            osmos_i8 id0 = {}, id1 = {};
            id0 = osmos_wmma_i4(af0, osmos_i2{(int) b0.x, (int) b0.y}, id0);
            id1 = osmos_wmma_i4(af0, osmos_i2{(int) b1.x, (int) b1.y}, id1);
            id0 = osmos_wmma_i4(af1, osmos_i2{(int) b0.z, (int) b0.w}, id0);
            id1 = osmos_wmma_i4(af1, osmos_i2{(int) b1.z, (int) b1.w}, id1);
            float f0[8], f1[8], p0[8], p1[8];
#pragma unroll
            for (int j = 0; j < 8; j++) f0[j] = (float) id0[j], f1[j] = (float) id1[j];
#pragma unroll
            for (int j = 0; j < 8; j++) p0[j] = __fmul_rn(f0[j], s0), p1[j] = __fmul_rn(f1[j], s1);
#pragma unroll
            for (int j = 0; j < 8; j++) {
              au[rn][j] = fmaf(dv[j], p0[j], au[rn][j]);
              au[rn + 1][j] = fmaf(dv[j], p1[j], au[rn + 1][j]);
            }
          }
        }
      }

      if (st_i + 1u < n_stages) {
        const int nxt = cur ^ 1;
#pragma unroll
        for (uint32_t k = 0u; k < kNVec; k++) {
          const uint32_t idx = tid + k * 256u;
          if (idx < (uint32_t) (BN * CH)) sh.k.sB[nxt][idx % (uint32_t) CH][idx / (uint32_t) CH] = p_xv[k];
        }
#pragma unroll
        for (uint32_t k = 0u; k < kNSx; k++) {
          const uint32_t idx = tid + k * 256u;
          if (idx < (uint32_t) (BN * CH)) sh.k.sSx[nxt][idx % (uint32_t) CH][idx / (uint32_t) CH] = p_sx[k];
        }
        __syncthreads();
      }
    }
  }

  if (wup) {
    for (uint32_t g = n_stages * (uint32_t) CH; g < in_ng; g++) {
      const uint8_t* su = wup + (uint64_t) g * kSubTileBytes;
      const uint4 wu4 = *(const uint4*) (su + lr * 16u);
      float du[8];
      unpack_scales8(*(const uint4*) (su + 256u + hf * 16u), du);
      const osmos_i2 au0 = {(int) wu4.x, (int) wu4.y}, au1 = {(int) wu4.z, (int) wu4.w};
#pragma unroll
      for (int rn = 0; rn < RN; rn++) {
        const uint32_t gt = tok_cta + (uint32_t) rn * kTile + lr;
        const bool ok_t = full_n || gt < n_tok;
        const uint4 bv = ok_t ? *(const uint4*) (iaq + (uint64_t) gt * in_cols_b + g * 16u) : make_uint4(0u, 0u, 0u, 0u);
        const float sx = ok_t ? iasx[(uint64_t) gt * in_ng + g] : 0.0f;
        osmos_i8 iu = {};
        iu = osmos_wmma_i4(au0, osmos_i2{(int) bv.x, (int) bv.y}, iu);
        iu = osmos_wmma_i4(au1, osmos_i2{(int) bv.z, (int) bv.w}, iu);
        if (ok_t) {
#pragma unroll
          for (int j = 0; j < 8; j++) au[rn][j] = sub_accum(au[rn][j], du[j], sx, iu[j]);
        }
      }
    }
  }

  __syncthreads();
  const uint32_t og_loc = wave & 3u, t_half = wave >> 2;
  const uint32_t og = bx * 4u + og_loc;
  const uint32_t col_base = og * kGroup;
#pragma unroll 1
  for (int rn = 0; rn < RN; rn++) {
    const uint32_t t0 = tok_cta + (uint32_t) rn * kTile;
    if (t0 >= n_tok) break;
    if (wup && (full_n || t0 + lr < n_tok)) {
#pragma unroll
      for (int j = 0; j < 8; j++)
        sh.out[lr][wave * 16u + (uint32_t) (2 * j) + hf] = crelu2_act(au[rn][j], clamp_scale, inv_clamp, false, 1.0f);
    }
    __syncthreads();
    if (og < out_ng) {
      for (uint32_t lt = t_half * 8u; lt < (t_half + 1u) * 8u && (full_n || t0 + lt < n_tok); lt++) {
        const uint32_t gt = t0 + lt;
        const float v = rht32(sh.out[lt][og_loc * 32u + lane], lane, col_base);
        float sx = 0.0f;
        quant_pack_wave_i4(v, lane, false, (uint32_t*) (oaq + (uint64_t) gt * out_cols_b + og * 16u), sx);
        if (lane == 0u) oasx[(uint64_t) gt * out_ng + og] = sx;
      }
    }
    __syncthreads();
  }
}

// ---- Routed MoE w4a4_group_up_crelu2 (2-part MoE up + weighted clamped_relu2 -> W4a4Act) ----

__global__ __launch_bounds__(256) void w4a4_group_crelu2_decode1_kernel(
    const void* const* __restrict__ wu, const int32_t* __restrict__ cnt, const int32_t* __restrict__ xrow,
    const int32_t* __restrict__ xin, uint32_t in_ng, uint32_t out_ng, const uint8_t* __restrict__ iaq,
    const float* __restrict__ iasx, float clamp_scale, float inv_clamp, const float* __restrict__ scale,
    uint8_t* __restrict__ oaq, float* __restrict__ oasx) {
  const uint32_t m = blockIdx.y;
  if (cnt[m] <= 0) return;
  __shared__ float sw_lds[128];
  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t r = lane & 15u, hf = lane >> 4;
  const uint32_t gtile = blockIdx.x * 8u + wave;
  const uint32_t n_tiles = out_ng * 2u;
  const uint32_t out_row = (uint32_t) xrow[m];
  const uint32_t in_tok = xin ? (uint32_t) xin[out_row] : out_row;
  const uint32_t in_cols_b = in_ng * 16u, out_cols_b = out_ng * 16u;

  if (gtile < n_tiles) {
    const uint8_t* wup = (const uint8_t*) wu[m] + (uint64_t) gtile * in_ng * kSubTileBytes;
    const float au = tile_dot1(wup, in_ng, iaq + (uint64_t) in_tok * in_cols_b, iasx + (uint64_t) in_tok * in_ng, r, hf);
    if (hf == 0u) {
      const float sc = scale ? scale[out_row] : 1.0f;
      sw_lds[wave * 16u + r] = crelu2_act(au, clamp_scale, inv_clamp, scale != nullptr, sc);
    }
  }
  __syncthreads();
  if (wave < 4u) {
    const uint32_t og = blockIdx.x * 4u + wave;
    if (og < out_ng) {
      const float v = rht32(sw_lds[wave * 32u + lane], lane, og * kGroup);
      float sx = 0.0f;
      quant_pack_wave_i4(v, lane, false, (uint32_t*) (oaq + (uint64_t) out_row * out_cols_b + og * 16u), sx);
      if (lane == 0u) oasx[(uint64_t) out_row * out_ng + og] = sx;
    }
  }
}

__global__ __launch_bounds__(256) void w4a4_group_crelu2_small_kernel(
    const void* const* __restrict__ wu, const int32_t* __restrict__ cnt, const int32_t* __restrict__ xrow,
    const int32_t* __restrict__ xin, uint32_t in_ng, uint32_t out_ng, const uint8_t* __restrict__ iaq,
    const float* __restrict__ iasx, float clamp_scale, float inv_clamp, const float* __restrict__ scale,
    uint8_t* __restrict__ oaq, float* __restrict__ oasx, int32_t hi) {
  const uint32_t m = blockIdx.y;
  const int32_t cm_i = cnt[m];
  if (cm_i <= 0 || cm_i > hi) return;
  const uint32_t cm = (uint32_t) cm_i;
  __shared__ float sw_lds[16][128];

  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t hf = lane >> 4, lr = lane & 15u;
  const uint32_t gtile = blockIdx.x * 8u + wave;
  const uint32_t n_tiles = out_ng * 2u;
  const uint32_t base_row = (uint32_t) xrow[m];
  const uint32_t in_cols_b = in_ng * 16u, out_cols_b = out_ng * 16u;

  if (cm == 1u) {
    const uint32_t in_tok = xin ? (uint32_t) xin[base_row] : base_row;
    if (gtile < n_tiles) {
      const uint8_t* wup = (const uint8_t*) wu[m] + (uint64_t) gtile * in_ng * kSubTileBytes;
      const float au =
          tile_dot1(wup, in_ng, iaq + (uint64_t) in_tok * in_cols_b, iasx + (uint64_t) in_tok * in_ng, lr, hf);
      if (hf == 0u) {
        const float sc = scale ? scale[base_row] : 1.0f;
        sw_lds[0][wave * 16u + lr] = crelu2_act(au, clamp_scale, inv_clamp, scale != nullptr, sc);
      }
    }
    __syncthreads();
    if (wave < 4u) {
      const uint32_t og = blockIdx.x * 4u + wave;
      if (og < out_ng) {
        const float v = rht32(sw_lds[0][wave * 32u + lane], lane, og * kGroup);
        float sx = 0.0f;
        quant_pack_wave_i4(v, lane, false, (uint32_t*) (oaq + (uint64_t) base_row * out_cols_b + og * 16u), sx);
        if (lane == 0u) oasx[(uint64_t) base_row * out_ng + og] = sx;
      }
    }
    return;
  }

  const bool tok_ok = lr < cm;
  const uint32_t out_row = base_row + lr;
  const uint32_t in_tok = tok_ok ? (xin ? (uint32_t) xin[out_row] : out_row) : 0u;
  const uint8_t* aqp = tok_ok ? (iaq + (uint64_t) in_tok * in_cols_b) : nullptr;
  const float* sxp = tok_ok ? (iasx + (uint64_t) in_tok * in_ng) : nullptr;

  if (gtile < n_tiles) {
    const uint8_t* wup = (const uint8_t*) wu[m] + (uint64_t) gtile * in_ng * kSubTileBytes;
    osmos_f8 au = {};
    uint32_t g = 0u;
    for (; g + 4u <= in_ng; g += 4u) {
      const uint8_t* su0 = wup + (uint64_t) g * kSubTileBytes;
      uint4 wuv[4], dwu[4], xv[4];
      float sx[4];
#pragma unroll
      for (uint32_t ch = 0u; ch < 4u; ch++) {
        wuv[ch] = *(const uint4*) (su0 + ch * kSubTileBytes + lr * 16u);
        dwu[ch] = *(const uint4*) (su0 + ch * kSubTileBytes + 256u + hf * 16u);
      }
      if (tok_ok) {
#pragma unroll
        for (uint32_t ch = 0u; ch < 4u; ch++) {
          xv[ch] = *(const uint4*) (aqp + (g + ch) * 16u);
          sx[ch] = sxp[g + ch];
        }
      } else {
#pragma unroll
        for (uint32_t ch = 0u; ch < 4u; ch++) {
          xv[ch] = make_uint4(0u, 0u, 0u, 0u);
          sx[ch] = 0.0f;
        }
      }
#pragma unroll
      for (uint32_t ch = 0u; ch < 4u; ch++) {
        osmos_i8 iu = {};
        iu = osmos_wmma_i4(osmos_i2{(int) wuv[ch].x, (int) wuv[ch].y}, osmos_i2{(int) xv[ch].x, (int) xv[ch].y}, iu);
        iu = osmos_wmma_i4(osmos_i2{(int) wuv[ch].z, (int) wuv[ch].w}, osmos_i2{(int) xv[ch].z, (int) xv[ch].w}, iu);
        float du[8];
        unpack_scales8(dwu[ch], du);
#pragma unroll
        for (int j = 0; j < 8; j++) au[j] = sub_accum(au[j], du[j], sx[ch], iu[j]);
      }
    }
    for (; g < in_ng; g++) {
      const uint8_t* su = wup + (uint64_t) g * kSubTileBytes;
      const uint4 wuv = *(const uint4*) (su + lr * 16u);
      const uint4 dwu = *(const uint4*) (su + 256u + hf * 16u);
      const uint4 xv = tok_ok ? *(const uint4*) (aqp + g * 16u) : make_uint4(0u, 0u, 0u, 0u);
      const float sx = tok_ok ? sxp[g] : 0.0f;
      osmos_i8 iu = {};
      iu = osmos_wmma_i4(osmos_i2{(int) wuv.x, (int) wuv.y}, osmos_i2{(int) xv.x, (int) xv.y}, iu);
      iu = osmos_wmma_i4(osmos_i2{(int) wuv.z, (int) wuv.w}, osmos_i2{(int) xv.z, (int) xv.w}, iu);
      float du[8];
      unpack_scales8(dwu, du);
#pragma unroll
      for (int j = 0; j < 8; j++) au[j] = sub_accum(au[j], du[j], sx, iu[j]);
    }
    if (tok_ok) {
      const float sc = scale ? scale[out_row] : 1.0f;
#pragma unroll
      for (int j = 0; j < 8; j++)
        sw_lds[lr][wave * 16u + (uint32_t) (2 * j) + hf] = crelu2_act(au[j], clamp_scale, inv_clamp, scale != nullptr, sc);
    }
  }
  __syncthreads();
  const uint32_t og_loc = wave & 3u, t_half = wave >> 2;
  const uint32_t og = blockIdx.x * 4u + og_loc;
  if (og < out_ng) {
    const uint32_t col_base = og * kGroup;
    for (uint32_t lt = t_half * 8u; lt < (t_half + 1u) * 8u && lt < cm; lt++) {
      const uint32_t gt = base_row + lt;
      const float v = rht32(sw_lds[lt][og_loc * 32u + lane], lane, col_base);
      float sx = 0.0f;
      quant_pack_wave_i4(v, lane, false, (uint32_t*) (oaq + (uint64_t) gt * out_cols_b + og * 16u), sx);
      if (lane == 0u) oasx[(uint64_t) gt * out_ng + og] = sx;
    }
  }
}

template <int RN, int CH>
__global__ __launch_bounds__(256) void w4a4_group_crelu2_blds_kernel(
    const void* const* __restrict__ wu, const int32_t* __restrict__ cnt, const int32_t* __restrict__ xrow,
    const int32_t* __restrict__ xin, uint32_t in_ng, uint32_t out_ng, const uint8_t* __restrict__ iaq,
    const float* __restrict__ iasx, float clamp_scale, float inv_clamp, const float* __restrict__ scale,
    uint8_t* __restrict__ oaq, float* __restrict__ oasx, int32_t lo, int32_t hi) {
  static_assert(RN % 2 == 0, "RN even");
  constexpr int BN = RN * 16;
  constexpr uint32_t kNVec = (uint32_t) (BN * CH + 255u) / 256u;
  constexpr uint32_t kNSx = (uint32_t) (BN * CH + 255u) / 256u;

  const uint32_t m = blockIdx.z;
  const int32_t cm_i = cnt[m];
  const uint32_t tok_cta = blockIdx.y * (uint32_t) BN;
  if (cm_i < lo || cm_i > hi || tok_cta >= (uint32_t) cm_i) return;
  const uint32_t cm = (uint32_t) cm_i;

  __shared__ union {
    struct {
      uint4 sB[2][CH][BN + 1];
      float sSx[2][CH][BN + 1];
    } k;
    float out[16][128];
  } sh;
  __shared__ uint32_t sIn[BN];

  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t hf = lane >> 4, lr = lane & 15u;
  const uint32_t gtile = blockIdx.x * 8u + wave;
  const uint32_t n_tiles = out_ng * 2u;
  const uint32_t base_row = (uint32_t) xrow[m];
  const uint32_t in_cols_b = in_ng * 16u, out_cols_b = out_ng * 16u;
  const bool full_n = tok_cta + (uint32_t) BN <= cm;
  const uint8_t* wup = (gtile < n_tiles) ? ((const uint8_t*) wu[m] + (uint64_t) gtile * in_ng * kSubTileBytes) : nullptr;

  if (tid < (uint32_t) BN) {
    const uint32_t lt = tok_cta + tid;
    sIn[tid] = (lt < cm) ? (xin ? (uint32_t) xin[base_row + lt] : (base_row + lt)) : 0u;
  }
  __syncthreads();

  osmos_f8 au[RN] = {};
  const uint32_t n_stages = in_ng / (uint32_t) CH;

  if (n_stages > 0u) {
#pragma unroll
    for (uint32_t k = 0u; k < kNVec; k++) {
      const uint32_t idx = tid + k * 256u;
      if (idx < (uint32_t) (BN * CH)) {
        const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH;
        const bool ok_t = full_n || (tok_cta + t_cta < cm);
        sh.k.sB[0][ch][t_cta] =
            ok_t ? *(const uint4*) (iaq + (uint64_t) sIn[t_cta] * in_cols_b + ch * 16u) : make_uint4(0u, 0u, 0u, 0u);
      }
    }
#pragma unroll
    for (uint32_t k = 0u; k < kNSx; k++) {
      const uint32_t idx = tid + k * 256u;
      if (idx < (uint32_t) (BN * CH)) {
        const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH;
        const bool ok_t = full_n || (tok_cta + t_cta < cm);
        sh.k.sSx[0][ch][t_cta] = ok_t ? iasx[(uint64_t) sIn[t_cta] * in_ng + ch] : 0.0f;
      }
    }
    __syncthreads();

    for (uint32_t st_i = 0u; st_i < n_stages; st_i++) {
      const int cur = (int) (st_i & 1u);
      const uint32_t g0 = st_i * (uint32_t) CH;

      uint4 wu_all[CH], dwu_all[CH];
      if (wup) {
        const uint8_t* su0 = wup + (uint64_t) g0 * kSubTileBytes;
#pragma unroll
        for (uint32_t ch = 0u; ch < (uint32_t) CH; ch++) {
          wu_all[ch] = *(const uint4*) (su0 + ch * kSubTileBytes + lr * 16u);
          dwu_all[ch] = *(const uint4*) (su0 + ch * kSubTileBytes + 256u + hf * 16u);
        }
      }

      uint4 p_xv[kNVec];
      float p_sx[kNSx];
      if (st_i + 1u < n_stages) {
        const uint32_t ng0 = (st_i + 1u) * (uint32_t) CH;
#pragma unroll
        for (uint32_t k = 0u; k < kNVec; k++) {
          const uint32_t idx = tid + k * 256u;
          if (idx < (uint32_t) (BN * CH)) {
            const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH;
            const bool ok_t = full_n || (tok_cta + t_cta < cm);
            p_xv[k] = ok_t ? *(const uint4*) (iaq + (uint64_t) sIn[t_cta] * in_cols_b + (ng0 + ch) * 16u)
                           : make_uint4(0u, 0u, 0u, 0u);
          }
        }
#pragma unroll
        for (uint32_t k = 0u; k < kNSx; k++) {
          const uint32_t idx = tid + k * 256u;
          if (idx < (uint32_t) (BN * CH)) {
            const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH;
            const bool ok_t = full_n || (tok_cta + t_cta < cm);
            p_sx[k] = ok_t ? iasx[(uint64_t) sIn[t_cta] * in_ng + ng0 + ch] : 0.0f;
          }
        }
      }

      if (wup) {
#pragma unroll
        for (uint32_t ch = 0u; ch < (uint32_t) CH; ch++) {
          const uint4 wu4 = wu_all[ch];
          const osmos_i2 af0 = {(int) wu4.x, (int) wu4.y}, af1 = {(int) wu4.z, (int) wu4.w};
          float dv[8];
          unpack_scales8(dwu_all[ch], dv);
#pragma unroll
          for (int rn = 0; rn < RN; rn += 2) {
            const uint32_t tc0 = (uint32_t) rn * kTile + lr, tc1 = (uint32_t) (rn + 1) * kTile + lr;
            const uint4 b0 = sh.k.sB[cur][ch][tc0], b1 = sh.k.sB[cur][ch][tc1];
            const float s0 = sh.k.sSx[cur][ch][tc0], s1 = sh.k.sSx[cur][ch][tc1];
            osmos_i8 id0 = {}, id1 = {};
            id0 = osmos_wmma_i4(af0, osmos_i2{(int) b0.x, (int) b0.y}, id0);
            id1 = osmos_wmma_i4(af0, osmos_i2{(int) b1.x, (int) b1.y}, id1);
            id0 = osmos_wmma_i4(af1, osmos_i2{(int) b0.z, (int) b0.w}, id0);
            id1 = osmos_wmma_i4(af1, osmos_i2{(int) b1.z, (int) b1.w}, id1);
            float f0[8], f1[8], p0[8], p1[8];
#pragma unroll
            for (int j = 0; j < 8; j++) f0[j] = (float) id0[j], f1[j] = (float) id1[j];
#pragma unroll
            for (int j = 0; j < 8; j++) p0[j] = __fmul_rn(f0[j], s0), p1[j] = __fmul_rn(f1[j], s1);
#pragma unroll
            for (int j = 0; j < 8; j++) {
              au[rn][j] = fmaf(dv[j], p0[j], au[rn][j]);
              au[rn + 1][j] = fmaf(dv[j], p1[j], au[rn + 1][j]);
            }
          }
        }
      }

      if (st_i + 1u < n_stages) {
        const int nxt = cur ^ 1;
#pragma unroll
        for (uint32_t k = 0u; k < kNVec; k++) {
          const uint32_t idx = tid + k * 256u;
          if (idx < (uint32_t) (BN * CH)) sh.k.sB[nxt][idx % (uint32_t) CH][idx / (uint32_t) CH] = p_xv[k];
        }
#pragma unroll
        for (uint32_t k = 0u; k < kNSx; k++) {
          const uint32_t idx = tid + k * 256u;
          if (idx < (uint32_t) (BN * CH)) sh.k.sSx[nxt][idx % (uint32_t) CH][idx / (uint32_t) CH] = p_sx[k];
        }
        __syncthreads();
      }
    }
  }

  if (wup) {
    for (uint32_t g = n_stages * (uint32_t) CH; g < in_ng; g++) {
      const uint8_t* su = wup + (uint64_t) g * kSubTileBytes;
      const uint4 wu4 = *(const uint4*) (su + lr * 16u);
      float du[8];
      unpack_scales8(*(const uint4*) (su + 256u + hf * 16u), du);
      const osmos_i2 au0 = {(int) wu4.x, (int) wu4.y}, au1 = {(int) wu4.z, (int) wu4.w};
#pragma unroll
      for (int rn = 0; rn < RN; rn++) {
        const uint32_t t_cta = (uint32_t) rn * kTile + lr;
        const bool ok_t = full_n || (tok_cta + t_cta < cm);
        const uint4 bv = ok_t ? *(const uint4*) (iaq + (uint64_t) sIn[t_cta] * in_cols_b + g * 16u)
                              : make_uint4(0u, 0u, 0u, 0u);
        const float sx = ok_t ? iasx[(uint64_t) sIn[t_cta] * in_ng + g] : 0.0f;
        osmos_i8 iu = {};
        iu = osmos_wmma_i4(au0, osmos_i2{(int) bv.x, (int) bv.y}, iu);
        iu = osmos_wmma_i4(au1, osmos_i2{(int) bv.z, (int) bv.w}, iu);
        if (ok_t) {
#pragma unroll
          for (int j = 0; j < 8; j++) au[rn][j] = sub_accum(au[rn][j], du[j], sx, iu[j]);
        }
      }
    }
  }

  __syncthreads();
  const uint32_t og_loc = wave & 3u, t_half = wave >> 2;
  const uint32_t og = blockIdx.x * 4u + og_loc;
  const uint32_t col_base = og * kGroup;
#pragma unroll 1
  for (int rn = 0; rn < RN; rn++) {
    const uint32_t t0 = tok_cta + (uint32_t) rn * kTile;
    if (t0 >= cm) break;
    if (wup && (full_n || t0 + lr < cm)) {
      const uint32_t out_row = base_row + t0 + lr;
      const float sc = scale ? scale[out_row] : 1.0f;
#pragma unroll
      for (int j = 0; j < 8; j++)
        sh.out[lr][wave * 16u + (uint32_t) (2 * j) + hf] =
            crelu2_act(au[rn][j], clamp_scale, inv_clamp, scale != nullptr, sc);
    }
    __syncthreads();
    if (og < out_ng) {
      for (uint32_t lt = t_half * 8u; lt < (t_half + 1u) * 8u && (full_n || t0 + lt < cm); lt++) {
        const uint32_t gt = base_row + t0 + lt;
        const float v = rht32(sh.out[lt][og_loc * 32u + lane], lane, col_base);
        float sx = 0.0f;
        quant_pack_wave_i4(v, lane, false, (uint32_t*) (oaq + (uint64_t) gt * out_cols_b + og * 16u), sx);
        if (lane == 0u) oasx[(uint64_t) gt * out_ng + og] = sx;
      }
    }
    __syncthreads();
  }
}

}  // namespace

extern "C" {

bool w4a4_mat_crelu2(const void* wu, uint32_t rows, uint32_t cols, const W4a4Act* in_act, uint32_t n, float clamp_scale,
                     const W4a4Act* out_act, void* stream) {
  if (!wu || !a16(wu) || !rows || (rows % kGroup) || !cols || (cols % kGroup) || !n || !(clamp_scale > 0.0f) ||
      !in_act || !in_act->q || !in_act->sx || !a16(in_act->q) || in_act->cols != cols || n > in_act->cap_rows ||
      !out_act || !out_act->q || !out_act->sx || !a16(out_act->q) || out_act->cols != rows || n > out_act->cap_rows ||
      !apart(in_act->q, w4a4_act_q_bytes(in_act->cap_rows, cols), out_act->q, w4a4_act_q_bytes(out_act->cap_rows, rows)) ||
      !apart(in_act->sx, w4a4_act_sx_bytes(in_act->cap_rows, cols), out_act->sx,
             w4a4_act_sx_bytes(out_act->cap_rows, rows)))
    return false;
  const uint32_t in_ng = cols / kGroup, out_ng = rows / kGroup;
  const uint32_t gx = (out_ng + 3u) / 4u;
  const float inv_clamp = 1.0f / clamp_scale;
  if (n == 1u) {
    w4a4_mat_crelu2_decode1<<<dim3(gx), dim3(256), 0, st(stream)>>>(
        (const uint8_t*) wu, in_ng, out_ng, in_act->q, in_act->sx, clamp_scale, inv_clamp, out_act->q, out_act->sx);
    return ok();
  }
  if (n <= 16u) {
    w4a4_mat_crelu2_small<<<dim3(gx), dim3(256), 0, st(stream)>>>(
        (const uint8_t*) wu, in_ng, out_ng, n, in_act->q, in_act->sx, clamp_scale, inv_clamp, out_act->q, out_act->sx);
    return ok();
  }
  if (n <= 32u) {
    w4a4_mat_crelu2_wmma<2, 4, 4><<<dim3(gx, (n + 31u) / 32u), dim3(256), 0, st(stream)>>>(
        (const uint8_t*) wu, in_ng, out_ng, n, in_act->q, in_act->sx, clamp_scale, inv_clamp, out_act->q, out_act->sx);
    return ok();
  }
  w4a4_mat_crelu2_wmma<4, 4, 4><<<dim3(gx, (n + 63u) / 64u), dim3(256), 0, st(stream)>>>(
      (const uint8_t*) wu, in_ng, out_ng, n, in_act->q, in_act->sx, clamp_scale, inv_clamp, out_act->q, out_act->sx);
  return ok();
}

bool w4a4_group_up_crelu2(const void* const* wu, const int32_t* cnt, const int32_t* xrow, const int32_t* xin,
                          uint32_t n_mat, uint32_t max_cnt, uint32_t rows, uint32_t cols, const W4a4Act* in_act,
                          float clamp_scale, const float* scale, const W4a4Act* out_act, void* stream) {
  if (!wu || !cnt || !xrow || !n_mat || n_mat > 65535u || !max_cnt || !rows || (rows % kGroup) || !cols ||
      (cols % kGroup) || !(clamp_scale > 0.0f) || !in_act || !in_act->q || !in_act->sx || !a16(in_act->q) ||
      !in_act->cap_rows || in_act->cols != cols || !out_act || !out_act->q || !out_act->sx || !a16(out_act->q) ||
      !out_act->cap_rows || out_act->cols != rows ||
      !apart(in_act->q, w4a4_act_q_bytes(in_act->cap_rows, cols), out_act->q, w4a4_act_q_bytes(out_act->cap_rows, rows)) ||
      !apart(in_act->sx, w4a4_act_sx_bytes(in_act->cap_rows, cols), out_act->sx,
             w4a4_act_sx_bytes(out_act->cap_rows, rows)))
    return false;
  const uint32_t in_ng = cols / kGroup, out_ng = rows / kGroup;
  const uint32_t gx = (out_ng + 3u) / 4u;
  const float inv_clamp = 1.0f / clamp_scale;
  const hipStream_t s = st(stream);
  if (max_cnt == 1u) {
    w4a4_group_crelu2_decode1_kernel<<<dim3(gx, n_mat), dim3(256), 0, s>>>(
        wu, cnt, xrow, xin, in_ng, out_ng, in_act->q, in_act->sx, clamp_scale, inv_clamp, scale, out_act->q,
        out_act->sx);
    return ok();
  }
  if (max_cnt <= (uint32_t) kCntSmall) {
    w4a4_group_crelu2_small_kernel<<<dim3(gx, n_mat), dim3(256), 0, s>>>(
        wu, cnt, xrow, xin, in_ng, out_ng, in_act->q, in_act->sx, clamp_scale, inv_clamp, scale, out_act->q,
        out_act->sx, (int32_t) max_cnt);
    return ok();
  }
  w4a4_group_crelu2_small_kernel<<<dim3(gx, n_mat), dim3(256), 0, s>>>(
      wu, cnt, xrow, xin, in_ng, out_ng, in_act->q, in_act->sx, clamp_scale, inv_clamp, scale, out_act->q, out_act->sx,
      kCntSmall);
  if (!ok()) return false;
  w4a4_group_crelu2_blds_kernel<2, 4><<<dim3(gx, 1u, n_mat), dim3(256), 0, s>>>(
      wu, cnt, xrow, xin, in_ng, out_ng, in_act->q, in_act->sx, clamp_scale, inv_clamp, scale, out_act->q, out_act->sx,
      kCntSmall + 1, kCntMid);
  if (!ok()) return false;
  if (max_cnt > (uint32_t) kCntMid) {
    w4a4_group_crelu2_blds_kernel<4, 4><<<dim3(gx, (max_cnt + 63u) / 64u, n_mat), dim3(256), 0, s>>>(
        wu, cnt, xrow, xin, in_ng, out_ng, in_act->q, in_act->sx, clamp_scale, inv_clamp, scale, out_act->q,
        out_act->sx, kCntMid + 1, INT_MAX);
    return ok();
  }
  return true;
}

}  // extern "C"
