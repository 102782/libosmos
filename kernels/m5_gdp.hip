// Mistral 5 GDP (Gated DeltaProduct) Householder-3 linear attention kernels (include/osmos/gpu/m5_ops.h):
//   - m5_gdp_conv_silu: causal depthwise conv1d (k=4, raw pre-conv F32 ring state) + SiLU
//   - m5_gdp_recur: register-resident S[V=64, K=128] Householder-P recurrence (0-ULP identical prefill == decode)
//   - m5_gdp_o_gate_norm: Mamba2 gated per-head RMSNorm (SiLU gate BEFORE norm)
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

#include "block.h"
#include "launch.h"
#include "port.h"
#include "x16side.h"

extern "C" {
#include "osmos/gpu/m5_ops.h"
}

namespace {

using launches::ok;
using launches::st;

constexpr uint32_t kConvThreads = 256;
constexpr uint32_t kMaxConv = 8;
constexpr uint32_t kMaxHH = 8;

// ---- Causal depthwise conv1d + SiLU with ring-buffered pre-conv state ----
// conv_states[s] layout: [n_slots][d_conv][k_m1], where slot = (pos % n_slots) stores the state AFTER token `pos`
// (for pos0 < 0, initial state is zeros). Tap 0 is oldest, tap k_conv-1 is newest (current token).
__global__ __launch_bounds__(kConvThreads) void gdp_conv_silu_kernel(const uint32_t* tok_off, const uint32_t* tok_len,
                                                                     const int32_t* pos0_arr, uint32_t n_slots,
                                                                     float* const* conv_states, const float* qkv_in,
                                                                     const float* conv_w, uint32_t d_conv,
                                                                     uint32_t k_conv, float* qkv_out) {
  const uint32_t s = blockIdx.y;
  const uint32_t c = blockIdx.x * kConvThreads + threadIdx.x;
  if (c >= d_conv) return;

  const uint32_t off = tok_off[s];
  const uint32_t len = tok_len[s];
  if (!len) return;
  const int32_t pos0 = pos0_arr[s];
  const uint32_t km1 = k_conv - 1u;
  float* st_base = conv_states[s];

  float w[kMaxConv];
  for (uint32_t j = 0; j < k_conv; j++) w[j] = conv_w[(uint64_t) c * k_conv + j];

  // Load initial pre-conv window into registers
  float win[kMaxConv];
  if (pos0 >= 0) {
    const uint32_t slot0 = (uint32_t) pos0 % n_slots;
    const float* prev = st_base + ((uint64_t) slot0 * d_conv + c) * km1;
    for (uint32_t j = 0; j < km1; j++) win[j] = prev[j];
  } else {
    for (uint32_t j = 0; j < km1; j++) win[j] = 0.0f;
  }

  // Only persist ring checkpoints for the last min(len, n_slots) tokens (sufficient for rollback up to n_slots - 1)
  const uint32_t save_from = len > n_slots ? (len - n_slots) : 0u;
  for (uint32_t t = 0; t < len; t++) {
    const float cur = qkv_in[(uint64_t) (off + t) * d_conv + c];
    win[km1] = cur;
    float acc = 0.0f;
    for (uint32_t j = 0; j < k_conv; j++) acc = fmaf(win[j], w[j], acc);
    qkv_out[(uint64_t) (off + t) * d_conv + c] = silu(acc);
    // Shift window left by 1
    for (uint32_t j = 0; j < km1; j++) win[j] = win[j + 1u];
    if (t >= save_from) {
      const uint32_t pos = (uint32_t) (pos0 + 1 + (int32_t) t);
      const uint32_t slot = pos % n_slots;
      float* dst = st_base + ((uint64_t) slot * d_conv + c) * km1;
      for (uint32_t j = 0; j < km1; j++) dst[j] = win[j];
    }
  }
}

// ---- Register-resident GDP Householder-P recurrence ----
// Specialized for k_dim = 128, v_dim = 64 (NemoChonk Nano exact geometry):
//   blockDim = 256 = 64 V-rows x 4 threads per V-row (sub-warp of 4 consecutive lanes!)
//   Each thread owns 32 FP32 state elements S[v, tk + 4*j] in registers (zero global state traffic inside token loop!).
//   Exact 2-step __shfl_xor reduction across the 4 threads per V-row -> 0-ULP identical prefill == token-by-token decode!
template <uint32_t KDIM, uint32_t VDIM>
__global__ __launch_bounds__(256) void gdp_recur_reg_kernel(const uint32_t* tok_off, const uint32_t* tok_len,
                                                            const int32_t* pos0_arr, uint32_t n_slots,
                                                            float* const* ssm_states, const float* qkv,
                                                            const float* decay_raw, const float* beta_raw,
                                                            const float* a_log, const float* dt_bias, uint32_t H,
                                                            uint32_t P, float* out) {
  static_assert(KDIM == 128u && VDIM == 64u, "register specialization expects K=128, V=64");
  constexpr uint32_t kSub = 4u;
  constexpr uint32_t kPer = KDIM / kSub;  // 32 registers per thread

  const uint32_t s = blockIdx.y;
  const uint32_t h = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t v_row = tid >> 2;   // 0..63
  const uint32_t tk = tid & 3u;      // 0..3 (within 4-lane group of same wave!)

  const uint32_t off = tok_off[s];
  const uint32_t len = tok_len[s];
  if (!len) return;
  const int32_t pos0 = pos0_arr[s];

  // Shared buffers for current token's normalized q, k[P], v[P], decay & beta (~2.2 KB total LDS)
  __shared__ float sh_q[KDIM];
  __shared__ float sh_k[kMaxHH][KDIM];
  __shared__ float sh_v[kMaxHH][VDIM];
  __shared__ float sh_beta[kMaxHH];
  __shared__ float sh_decay;

  const uint32_t q_off = 0u;
  const uint32_t k_off = H * KDIM;
  const uint32_t v_off = H * KDIM + H * P * KDIM;
  const uint32_t d_conv = v_off + H * P * VDIM;
  const float a_exp = -expf(a_log[h]);
  const float dt_b = dt_bias[h];
  const float q_scale = rsqrtf((float) KDIM);

  // Load initial S[h, 64, 128] into 32 registers per thread
  float Sreg[kPer];
  float* st_base = ssm_states[s];
  const uint64_t head_elems = (uint64_t) VDIM * KDIM;
  const uint64_t slot_elems = (uint64_t) H * head_elems;
  if (pos0 >= 0) {
    const uint32_t slot0 = (uint32_t) pos0 % n_slots;
    const float* src = st_base + (uint64_t) slot0 * slot_elems + (uint64_t) h * head_elems + (uint64_t) v_row * KDIM;
#pragma unroll
    for (uint32_t j = 0; j < kPer; j++) Sreg[j] = src[j * kSub + tk];
  } else {
#pragma unroll
    for (uint32_t j = 0; j < kPer; j++) Sreg[j] = 0.0f;
  }

  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t save_from = len > n_slots ? (len - n_slots) : 0u;
  for (uint32_t t = 0; t < len; t++) {
    const uint32_t tok = off + t;
    const float* row = qkv + (uint64_t) tok * d_conv;

    // 1. Warp-parallel L2-norm of q (warp 0) and k[0..P-1] (warps 1..3) + v[0..P-1]/decay/beta (warps 4..7):
    //    ZERO barriers during L2 norms (cuts 37 __syncthreads()/tok -> 2 __syncthreads()/tok, 0-ULP deterministic!).
    if (warp == 0u) {
      const float* qp = row + q_off + h * KDIM + lane * 4u;
      const float q0 = qp[0], q1 = qp[1], q2 = qp[2], q3 = qp[3];
      float ss = fmaf(q0, q0, fmaf(q1, q1, fmaf(q2, q2, q3 * q3)));
      ss += osmos_shfl_xor_f(ss, 16);
      ss += osmos_shfl_xor_f(ss, 8);
      ss += osmos_shfl_xor_f(ss, 4);
      ss += osmos_shfl_xor_f(ss, 2);
      ss += osmos_shfl_xor_f(ss, 1);
      const float inv = rsqrtf(ss + 1e-6f) * q_scale;
      sh_q[lane * 4u + 0u] = q0 * inv;
      sh_q[lane * 4u + 1u] = q1 * inv;
      sh_q[lane * 4u + 2u] = q2 * inv;
      sh_q[lane * 4u + 3u] = q3 * inv;
    } else if (warp <= 3u) {
      for (uint32_t p = warp - 1u; p < P; p += 3u) {
        const float* kp = row + k_off + (h * P + p) * KDIM + lane * 4u;
        const float k0 = kp[0], k1 = kp[1], k2 = kp[2], k3 = kp[3];
        float ss = fmaf(k0, k0, fmaf(k1, k1, fmaf(k2, k2, k3 * k3)));
        ss += osmos_shfl_xor_f(ss, 16);
        ss += osmos_shfl_xor_f(ss, 8);
        ss += osmos_shfl_xor_f(ss, 4);
        ss += osmos_shfl_xor_f(ss, 2);
        ss += osmos_shfl_xor_f(ss, 1);
        const float inv = rsqrtf(ss + 1e-6f);
        sh_k[p][lane * 4u + 0u] = k0 * inv;
        sh_k[p][lane * 4u + 1u] = k1 * inv;
        sh_k[p][lane * 4u + 2u] = k2 * inv;
        sh_k[p][lane * 4u + 3u] = k3 * inv;
      }
    } else {
      const uint32_t lt = tid - 128u;
      for (uint32_t i = lt; i < P * VDIM; i += 128u) {
        const uint32_t p = i / VDIM, vr = i % VDIM;
        sh_v[p][vr] = row[v_off + (h * P + p) * VDIM + vr];
      }
      if (lt == 0u) {
        const float g = a_exp * softplus(decay_raw[(uint64_t) tok * H + h] + dt_b);
        sh_decay = expf(g);
      }
      if (lt < P) {
        sh_beta[lt] = sigmoid(beta_raw[(uint64_t) tok * (H * P) + h * P + lt]);
      }
    }
    __syncthreads();

    // 2. Apply decay ONCE per token before p=0
    const float dec = sh_decay;
#pragma unroll
    for (uint32_t j = 0; j < kPer; j++) Sreg[j] *= dec;

    // 3. Sequential Householder updates p = 0..P-1 (4-lane XOR shuffle within same wave, zero __syncthreads!)
    for (uint32_t p = 0; p < P; p++) {
      float proj = 0.0f;
#pragma unroll
      for (uint32_t j = 0; j < kPer; j++) proj = fmaf(Sreg[j], sh_k[p][j * kSub + tk], proj);
      proj += osmos_shfl_xor_f(proj, 1);
      proj += osmos_shfl_xor_f(proj, 2);
      const float delta = (sh_v[p][v_row] - proj) * sh_beta[p];
#pragma unroll
      for (uint32_t j = 0; j < kPer; j++) Sreg[j] = fmaf(delta, sh_k[p][j * kSub + tk], Sreg[j]);
    }

    // 4. Readout ONCE per token after p=P-1
    float o = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < kPer; j++) o = fmaf(Sreg[j], sh_q[j * kSub + tk], o);
    o += osmos_shfl_xor_f(o, 1);
    o += osmos_shfl_xor_f(o, 2);
    if (tk == 0u) out[(uint64_t) tok * (H * VDIM) + h * VDIM + v_row] = o;

    // 5. Persist ring checkpoint if within rollback window
    if (t >= save_from) {
      const uint32_t pos = (uint32_t) (pos0 + 1 + (int32_t) t);
      const uint32_t slot = pos % n_slots;
      float* dst = st_base + (uint64_t) slot * slot_elems + (uint64_t) h * head_elems + (uint64_t) v_row * KDIM;
#pragma unroll
      for (uint32_t j = 0; j < kPer; j++) dst[j * kSub + tk] = Sreg[j];
    }
    if (t + 1u < len) __syncthreads();
  }
}

// ---- Mamba2 Gated Per-Head RMSNorm: RMSNorm_{v_dim}(o * silu(z), eps) * w ----
__global__ __launch_bounds__(64) void gdp_o_gate_norm_kernel(const float* o, const float* z, const float* w, float eps,
                                                             uint32_t H, uint32_t V, float* out, Q4xX16 side) {
  __shared__ float lds[64];
  const uint32_t t = blockIdx.y;
  const uint32_t h = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t HV = H * V;
  const uint64_t base = (uint64_t) t * HV + (uint64_t) h * V;

  float ss = 0.0f;
  for (uint32_t d = tid; d < V; d += 64u) {
    const float g = o[base + d] * silu(z[base + d]);
    ss = fmaf(g, g, ss);
  }
  const float inv = rsqrtf(block_sum<64>(ss, lds) / (float) V + eps);
  for (uint32_t d = tid; d < V; d += 64u) {
    const float g = o[base + d] * silu(z[base + d]);
    const float y = g * inv * w[(uint64_t) h * V + d];
    if (out) out[base + d] = y;
    x16_side_rc(side, t, h * V + d, y);
  }
}

}  // namespace

extern "C" bool m5_gdp_conv_silu(const M5GdpBatch* b, const float* qkv_in, const float* conv_w, uint32_t d_conv,
                                 uint32_t k_conv, float* qkv_out, void* stream) {
  if (!b || !b->n_seqs || !b->tok_off || !b->tok_len || !b->pos0 || !b->n_slots || !b->conv_states || !qkv_in ||
      !conv_w || !qkv_out || !d_conv || k_conv < 2u || k_conv > kMaxConv)
    return false;
  const dim3 grid((d_conv + kConvThreads - 1u) / kConvThreads, b->n_seqs);
  gdp_conv_silu_kernel<<<grid, kConvThreads, 0, st(stream)>>>(b->tok_off, b->tok_len, b->pos0, b->n_slots,
                                                              b->conv_states, qkv_in, conv_w, d_conv, k_conv, qkv_out);
  return ok();
}

extern "C" bool m5_gdp_recur(const M5GdpBatch* b, const float* qkv, const float* decay_raw, const float* beta_raw,
                             const float* a_log, const float* dt_bias, uint32_t n_heads, uint32_t k_dim, uint32_t v_dim,
                             uint32_t n_hh, float* out, void* stream) {
  if (!b || !b->n_seqs || !b->tok_off || !b->tok_len || !b->pos0 || !b->n_slots || !b->ssm_states || !qkv ||
      !decay_raw || !beta_raw || !a_log || !dt_bias || !out || !n_heads || !n_hh || n_hh > kMaxHH)
    return false;
  if (k_dim != 128u || v_dim != 64u) return false;
  const dim3 grid(n_heads, b->n_seqs);
  gdp_recur_reg_kernel<128u, 64u><<<grid, 256, 0, st(stream)>>>(b->tok_off, b->tok_len, b->pos0, b->n_slots,
                                                                b->ssm_states, qkv, decay_raw, beta_raw, a_log, dt_bias,
                                                                n_heads, n_hh, out);
  return ok();
}

extern "C" bool m5_gdp_o_gate_norm(const float* o, const float* z, const float* w, float eps, uint32_t n,
                                   uint32_t n_heads, uint32_t v_dim, float* out, const Q4xX16* side, void* stream) {
  if (!o || !z || !w || !n || !n_heads || !v_dim || (!out && (!side || !side->x16)) || !side_ok(side)) return false;
  gdp_o_gate_norm_kernel<<<dim3(n_heads, n), 64, 0, st(stream)>>>(o, z, w, eps, n_heads, v_dim, out, side_of(side));
  return ok();
}
