// Unit & 0-ULP determinism tests for Mistral 5 elementwise, Wide Residual, Router & GDP kernels
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "lane.h"
#include "x16.h"

extern "C" {
#include "osmos/gpu/m5_ops.h"
}

static uint32_t g_rng = 0x12345678u;
static float frand(float lo = -2.0f, float hi = 2.0f) {
  g_rng ^= g_rng << 13;
  g_rng ^= g_rng >> 17;
  g_rng ^= g_rng << 5;
  return lo + (hi - lo) * ((float) (g_rng & 0xFFFFFFu) / 16777216.0f);
}

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);            \
      exit(1);                                                                   \
    }                                                                            \
  } while (0)

#define HIP_CHECK(x) CHECK((x) == hipSuccess)

static void d_free(void* p) { HIP_CHECK(hipFree(p)); }

template <class T>
static T* d_alloc(size_t n) {
  T* p = nullptr;
  HIP_CHECK(hipMalloc(&p, n * sizeof(T)));
  return p;
}
template <class T>
static T* d_up(const std::vector<T>& v) {
  T* p = d_alloc<T>(v.size());
  HIP_CHECK(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
  return p;
}
template <class T>
static std::vector<T> d_dn(const T* p, size_t n) {
  std::vector<T> v(n);
  HIP_CHECK(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
  return v;
}

static float h_sig(float x) { return 1.0f / (1.0f + expf(-x)); }
static float h_silu(float x) { return x / (1.0f + expf(-x)); }
static float h_softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }
static float h_bf16(float x) {
  uint32_t u;
  memcpy(&u, &x, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return x;
  u += 0x7fffu + ((u >> 16) & 1u);
  u &= 0xffff0000u;
  float y;
  memcpy(&y, &u, 4);
  return y;
}

static float max_abs(const std::vector<float>& a, const std::vector<float>& b) {
  CHECK(a.size() == b.size());
  float m = 0.0f;
  for (size_t i = 0; i < a.size(); i++) m = fmaxf(m, fabsf(a[i] - b[i]));
  return m;
}

static void check_bit_exact(const std::vector<float>& a, const std::vector<float>& b, const char* tag) {
  CHECK(a.size() == b.size());
  for (size_t i = 0; i < a.size(); i++) {
    uint32_t ua, ub;
    memcpy(&ua, &a[i], 4);
    memcpy(&ub, &b[i], 4);
    if (ua != ub) {
      fprintf(stderr, "FAIL bit-exact %s at %zu: %.9g (0x%08x) != %.9g (0x%08x)\n", tag, i, a[i], ua, b[i], ub);
      exit(1);
    }
  }
}

static void test_wide_residual() {
  const uint32_t N = 5, S = 3, D = 512;
  const float eps = 1e-5f, fmax_val = 0.1f;
  std::vector<float> x(N * D), r1(S), g1(D), r2(S), g2(D), u(N * D), eu(N * D), wl(S), rl(S);
  for (auto& v : x) v = frand(-3.0f, 3.0f);
  for (auto& v : r1) v = frand(-2.0f, 2.0f);
  for (auto& v : r2) v = frand(-2.0f, 2.0f);
  for (auto& v : g1) v = frand(0.5f, 1.5f);
  for (auto& v : g2) v = frand(0.5f, 1.5f);
  for (auto& v : u) v = frand(-1.0f, 1.0f);
  for (auto& v : eu) v = frand(-1.0f, 1.0f);
  for (auto& v : wl) v = frand(-2.0f, 2.0f);
  for (auto& v : rl) v = frand(-2.0f, 2.0f);

  // CPU reference
  std::vector<float> Rref(N * S * D);
  for (uint32_t t = 0; t < N; t++)
    for (uint32_t s = 0; s < S; s++)
      for (uint32_t d = 0; d < D; d++) Rref[(t * S + s) * D + d] = x[t * D + d];

  for (uint32_t t = 0; t < N; t++) {
    for (uint32_t s = 0; s < S; s++) {
      float ws = 2.0f * h_sig(wl[s]);
      float rho = 1.0f - fmax_val * h_sig(-rl[s]);
      for (uint32_t d = 0; d < D; d++) {
        float upd = u[t * D + d] + eu[t * D + d];
        Rref[(t * S + s) * D + d] = Rref[(t * S + s) * D + d] * rho + upd * ws;
      }
    }
  }
  std::vector<float> o1ref(N * D), o2ref(N * D);
  for (uint32_t t = 0; t < N; t++) {
    double ss1 = 0.0, ss2 = 0.0;
    std::vector<double> m1(D), m2(D);
    for (uint32_t d = 0; d < D; d++) {
      double a1 = 0.0, a2 = 0.0;
      for (uint32_t s = 0; s < S; s++) {
        double v = Rref[(t * S + s) * D + d];
        a1 += h_sig(r1[s]) * v;
        a2 += h_sig(r2[s]) * v;
      }
      m1[d] = a1, m2[d] = a2;
      ss1 += a1 * a1, ss2 += a2 * a2;
    }
    double inv1 = 1.0 / sqrt(ss1 / D + eps), inv2 = 1.0 / sqrt(ss2 / D + eps);
    for (uint32_t d = 0; d < D; d++) {
      o1ref[t * D + d] = (float) (m1[d] * inv1 * g1[d]);
      o2ref[t * D + d] = (float) (m2[d] * inv2 * g2[d]);
    }
  }

  float *dx = d_up(x), *dR = d_alloc<float>(N * S * D), *dr1 = d_up(r1), *dg1 = d_up(g1), *dr2 = d_up(r2),
        *dg2 = d_up(g2), *du = d_up(u), *deu = d_up(eu), *dwl = d_up(wl), *drl = d_up(rl);
  float *do1 = d_alloc<float>(N * D), *do2 = d_alloc<float>(N * D), *do1s = d_alloc<float>(N * D);
  int32_t* dov = d_alloc<int32_t>(1);
  HIP_CHECK(hipMemset(dov, 0, sizeof(int32_t)));
  const uint32_t rows16 = (N + 15u) & ~15u;
  _Float16* dx16 = d_alloc<_Float16>((size_t) rows16 * D);
  Q4xX16 side1 = {dx16, dov, D, 0};

  CHECK(m5_wide_init(dx, dR, N, S, D, nullptr));
  CHECK(m5_wide_write(dR, du, deu, dwl, drl, fmax_val, N, S, D, nullptr));
  CHECK(m5_wide_read_norm(dR, dr1, dg1, eps, N, S, D, do1s, nullptr, nullptr));
  CHECK(m5_wide_read_norm2(dR, dr1, dg1, dr2, dg2, eps, N, S, D, do1, &side1, do2, nullptr, nullptr));
  HIP_CHECK(hipDeviceSynchronize());

  auto Rgot = d_dn(dR, N * S * D);
  auto o1got = d_dn(do1, N * D), o2got = d_dn(do2, N * D), o1sgot = d_dn(do1s, N * D);
  CHECK(max_abs(Rgot, Rref) < 1e-5f);
  CHECK(max_abs(o1got, o1ref) < 1e-5f);
  CHECK(max_abs(o2got, o2ref) < 1e-5f);
  check_bit_exact(o1got, o1sgot, "wide_read_norm vs wide_read_norm2");

  // Verify fused m5_wide_write_read_norm is 0-ULP bit-exact with separate wide_write + wide_read_norm2
  CHECK(m5_wide_init(dx, dR, N, S, D, nullptr));
  CHECK(m5_wide_write_read_norm(dR, du, deu, dwl, drl, fmax_val, dr1, dg1, dr2, dg2, eps, N, S, D, do1s, nullptr, do2,
                                nullptr, nullptr));
  HIP_CHECK(hipDeviceSynchronize());
  check_bit_exact(d_dn(dR, N * S * D), Rgot, "wide_write_read_norm R");
  check_bit_exact(d_dn(do1s, N * D), o1got, "wide_write_read_norm out1");
  check_bit_exact(d_dn(do2, N * D), o2got, "wide_write_read_norm out2");

  // Verify tiled x16 side output matches o1got rounded to f16
  auto x16h = d_dn(dx16, (size_t) rows16 * D);
  for (uint32_t t = 0; t < N; t++) {
    for (uint32_t d = 0; d < D; d++) {
      const uint64_t idx = (uint64_t) (t / 16u) * (D / 16u) * 256u + (uint64_t) (d / 16u) * 256u +
                           (uint64_t) (t % 16u) * 16u + (d % 16u);
      CHECK((float) x16h[idx] == (float) (_Float16) o1got[t * D + d]);
    }
  }
  // Invalid args refused
  CHECK(!m5_wide_init(nullptr, dR, N, S, D, nullptr));
  CHECK(!m5_wide_read_norm(dR, dr1, dg1, eps, N, S, D, nullptr, nullptr, nullptr));
  CHECK(!m5_wide_write(dR, du, nullptr, dwl, drl, fmax_val, N, 9, D, nullptr));

  d_free(dx); d_free(dR); d_free(dr1); d_free(dg1); d_free(dr2); d_free(dg2);
  d_free(du); d_free(deu); d_free(dwl); d_free(drl); d_free(do1); d_free(do2);
  d_free(do1s); d_free(dov); d_free(dx16);
  printf("PASS wide_residual\n");
}

static void test_activations_ln_router() {
  // 1. Clamped squared-ReLU & fused Q8
  const uint32_t rows = 10, cols = 512, xs = 576;
  const float clamp_s = 16.0f;
  std::vector<float> x(rows * xs), yref(rows * cols);
  for (auto& v : x) v = frand(-30.0f, 30.0f);
  std::vector<int8_t> qref(rows * cols);
  std::vector<float> dref(rows * (cols / 32));
  for (uint32_t r = 0; r < rows; r++) {
    for (uint32_t b = 0; b < cols / 32; b++) {
      float amax = 0.0f;
      for (uint32_t l = 0; l < 32; l++) {
        float c = clamp_s * tanhf(x[r * xs + b * 32 + l] / clamp_s);
        float y = c > 0.0f ? c * c : 0.0f;
        yref[r * cols + b * 32 + l] = y;
        amax = fmaxf(amax, fabsf(y));
      }
      float inv = lane_q8_inv(amax);
      dref[r * (cols / 32) + b] = inv > 0.0f ? amax / LANE_Q8_MAX : 0.0f;
      for (uint32_t l = 0; l < 32; l++)
        qref[r * cols + b * 32 + l] = (int8_t) (int) rintf(yref[r * cols + b * 32 + l] * inv);
    }
  }
  std::vector<float> xtight(rows * cols);
  for (uint32_t r = 0; r < rows; r++) memcpy(&xtight[r * cols], &x[r * xs], cols * sizeof(float));
  float *dxt = d_up(xtight), *dy = d_alloc<float>(rows * cols);
  float *dx = d_up(x), *dd = d_alloc<float>(rows * (cols / 32));
  int8_t* dq = d_alloc<int8_t>(rows * cols);
  CHECK(m5_clamped_relu2(dxt, rows, cols, clamp_s, nullptr, dy, nullptr, nullptr));
  CHECK(m5_clamped_relu2_q8(dx, rows, cols, xs, clamp_s, nullptr, dq, dd, nullptr));
  HIP_CHECK(hipDeviceSynchronize());
  CHECK(max_abs(d_dn(dy, rows * cols), yref) < 1e-4f);
  CHECK(max_abs(d_dn(dd, dref.size()), dref) < 1e-4f);
  auto qgot = d_dn(dq, qref.size());
  for (size_t i = 0; i < qref.size(); i++) CHECK(abs((int) qgot[i] - (int) qref[i]) <= 1);
  d_free(dxt); d_free(dy); d_free(dx); d_free(dd); d_free(dq);

  // 2. LayerNorm (plain & bf16_round)
  const uint32_t ln_n = 4, ln_d = 128;
  std::vector<float> lx(ln_n * ln_d), lw(ln_d), lb(ln_d), lref(ln_n * ln_d), lref_bf(ln_n * ln_d);
  for (auto& v : lx) v = frand(-4.0f, 4.0f);
  for (auto& v : lw) v = frand(0.5f, 1.5f);
  for (auto& v : lb) v = frand(-0.5f, 0.5f);
  for (uint32_t t = 0; t < ln_n; t++) {
    double m = 0.0;
    for (uint32_t d = 0; d < ln_d; d++) m += lx[t * ln_d + d];
    m /= ln_d;
    double var = 0.0;
    for (uint32_t d = 0; d < ln_d; d++) { double df = lx[t * ln_d + d] - m; var += df * df; }
    double inv = 1.0 / sqrt(var / ln_d + 1e-6);
    for (uint32_t d = 0; d < ln_d; d++) {
      float v = (float) ((lx[t * ln_d + d] - m) * inv * lw[d] + lb[d]);
      lref[t * ln_d + d] = v;
      lref_bf[t * ln_d + d] = h_bf16(v);
    }
  }
  float *dlx = d_up(lx), *dlw = d_up(lw), *dlb = d_up(lb), *dly = d_alloc<float>(ln_n * ln_d);
  CHECK(m5_layernorm(dlx, dlw, dlb, 1e-6f, ln_n, ln_d, false, dly, nullptr, nullptr));
  HIP_CHECK(hipDeviceSynchronize());
  CHECK(max_abs(d_dn(dly, lref.size()), lref) < 1e-5f);
  CHECK(m5_layernorm(dlx, dlw, dlb, 1e-6f, ln_n, ln_d, true, dly, nullptr, nullptr));
  HIP_CHECK(hipDeviceSynchronize());
  CHECK(max_abs(d_dn(dly, lref_bf.size()), lref_bf) < 1e-2f);
  d_free(dlx); d_free(dlw); d_free(dlb); d_free(dly);

  // 3. Normalized-Sigmoid Router (E=512, K=10, scale=3.16, exact ties + NaN!)
  const uint32_t rn = 3, E = 512, K = 10;
  const float rscale = 3.16f;
  std::vector<float> rlog(rn * E), rbias(E);
  for (auto& v : rlog) v = frand(-3.0f, 3.0f);
  for (auto& v : rbias) v = frand(-0.1f, 0.1f);
  // Row 1: force exact ties among 15 experts (lowest ids must win!)
  for (uint32_t e = 0; e < E; e++) rlog[1 * E + e] = -10.0f;
  for (uint32_t e = 300; e < 315; e++) rlog[1 * E + e] = 2.0f, rbias[e] = 0.0f;
  // Row 2: inject NaNs (must still return K distinct valid expert ids in [0, E))
  rlog[2 * E + 7] = NAN;
  rlog[2 * E + 255] = NAN;

  float *drlog = d_up(rlog), *drbias = d_up(rbias), *drw = d_alloc<float>(rn * K);
  int32_t* drid = d_alloc<int32_t>(rn * K);
  CHECK(m5_route_sigmoid(drlog, drbias, rn, E, K, rscale, drid, drw, nullptr));
  HIP_CHECK(hipDeviceSynchronize());
  auto rids = d_dn(drid, rn * K);
  auto rws = d_dn(drw, rn * K);

  // Check Row 0 against CPU reference
  std::vector<int> ord(E);
  for (uint32_t e = 0; e < E; e++) ord[e] = (int) e;
  std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
    return (h_sig(rlog[a]) + rbias[a]) > (h_sig(rlog[b]) + rbias[b]);
  });
  double wsum = 0.0;
  for (uint32_t k = 0; k < K; k++) wsum += h_sig(rlog[ord[k]]);
  for (uint32_t k = 0; k < K; k++) {
    CHECK(rids[k] == ord[k]);
    float exp_w = (float) (h_sig(rlog[ord[k]]) / wsum * rscale);
    CHECK(fabsf(rws[k] - exp_w) < 1e-5f);
  }
  // Check Row 1 tie-break: must pick 300..309 in order!
  for (uint32_t k = 0; k < K; k++) CHECK(rids[1 * K + k] == (int32_t) (300 + k));
  // Check Row 2 NaN safety: all valid & distinct
  for (uint32_t k = 0; k < K; k++) {
    CHECK(rids[2 * K + k] >= 0 && rids[2 * K + k] < (int32_t) E);
    for (uint32_t j = 0; j < k; j++) CHECK(rids[2 * K + j] != rids[2 * K + k]);
  }
  d_free(drlog); d_free(drbias); d_free(drw); d_free(drid);

  // 4. embed_overwrite & concat2
  std::vector<float> emb(6 * 16, 1.0f), rows_in(2 * 16, 7.0f), ca(3 * 16, 2.0f), cb(3 * 16, 5.0f);
  float *demb = d_up(emb), *drows = d_up(rows_in), *dca = d_up(ca), *dcb = d_up(cb), *dcc = d_alloc<float>(3 * 32);
  CHECK(m5_embed_overwrite(demb, 2, drows, 2, 16, nullptr));
  CHECK(m5_concat2(dca, dcb, 3, 16, dcc, nullptr, nullptr));
  HIP_CHECK(hipDeviceSynchronize());
  auto eg = d_dn(demb, 6 * 16), cg = d_dn(dcc, 3 * 32);
  for (uint32_t t = 0; t < 6; t++)
    for (uint32_t d = 0; d < 16; d++) CHECK(eg[t * 16 + d] == ((t == 2 || t == 3) ? 7.0f : 1.0f));
  for (uint32_t t = 0; t < 3; t++)
    for (uint32_t d = 0; d < 32; d++) CHECK(cg[t * 32 + d] == (d < 16 ? 2.0f : 5.0f));
  d_free(demb); d_free(drows); d_free(dca); d_free(dcb); d_free(dcc);
  printf("PASS activations_ln_router\n");
}

// Pure CPU FP32 reference for GDP (conv_silu + Householder-P recurrence + gated RMSNorm)
static void cpu_gdp_ref(const std::vector<float>& qkv_in, const std::vector<float>& conv_w,
                        const std::vector<float>& decay_raw, const std::vector<float>& beta_raw,
                        const std::vector<float>& a_log, const std::vector<float>& dt_bias,
                        const std::vector<float>& z_in, const std::vector<float>& o_w, uint32_t len, uint32_t H,
                        uint32_t K, uint32_t V, uint32_t P, uint32_t k_conv, std::vector<float>& out_final) {
  const uint32_t d_conv = H * K + H * P * K + H * P * V;
  std::vector<float> conv_st(d_conv * (k_conv - 1), 0.0f);
  std::vector<float> qkv(len * d_conv);
  for (uint32_t t = 0; t < len; t++) {
    for (uint32_t c = 0; c < d_conv; c++) {
      float acc = 0.0f;
      for (uint32_t j = 0; j < k_conv - 1; j++) acc += conv_st[c * (k_conv - 1) + j] * conv_w[c * k_conv + j];
      float cur = qkv_in[t * d_conv + c];
      acc += cur * conv_w[c * k_conv + (k_conv - 1)];
      qkv[t * d_conv + c] = h_silu(acc);
      for (uint32_t j = 0; j + 1 < k_conv - 1; j++) conv_st[c * (k_conv - 1) + j] = conv_st[c * (k_conv - 1) + j + 1];
      conv_st[c * (k_conv - 1) + (k_conv - 2)] = cur;
    }
  }
  std::vector<double> S(H * V * K, 0.0);
  std::vector<float> raw_o(len * H * V);
  const uint32_t k_off = H * K, v_off = H * K + H * P * K;
  for (uint32_t t = 0; t < len; t++) {
    const float* row = &qkv[t * d_conv];
    for (uint32_t h = 0; h < H; h++) {
      double qn = 0.0;
      for (uint32_t i = 0; i < K; i++) qn += (double) row[h * K + i] * row[h * K + i];
      double qinv = 1.0 / sqrt(qn + 1e-6) / sqrt((double) K);
      double dec = exp(-exp((double) a_log[h]) * h_softplus(decay_raw[t * H + h] + dt_bias[h]));
      for (uint32_t i = 0; i < V * K; i++) S[(h * V * K) + i] *= dec;
      for (uint32_t p = 0; p < P; p++) {
        double kn = 0.0;
        for (uint32_t i = 0; i < K; i++) {
          double kv = row[k_off + (h * P + p) * K + i];
          kn += kv * kv;
        }
        double kinv = 1.0 / sqrt(kn + 1e-6);
        double beta = h_sig(beta_raw[t * (H * P) + h * P + p]);
        for (uint32_t v = 0; v < V; v++) {
          double proj = 0.0;
          for (uint32_t i = 0; i < K; i++)
            proj += S[(h * V + v) * K + i] * (row[k_off + (h * P + p) * K + i] * kinv);
          double delta = (row[v_off + (h * P + p) * V + v] - proj) * beta;
          for (uint32_t i = 0; i < K; i++)
            S[(h * V + v) * K + i] += delta * (row[k_off + (h * P + p) * K + i] * kinv);
        }
      }
      for (uint32_t v = 0; v < V; v++) {
        double o = 0.0;
        for (uint32_t i = 0; i < K; i++) o += S[(h * V + v) * K + i] * (row[h * K + i] * qinv);
        raw_o[(t * H + h) * V + v] = (float) o;
      }
    }
  }
  out_final.resize(len * H * V);
  for (uint32_t t = 0; t < len; t++) {
    for (uint32_t h = 0; h < H; h++) {
      double ss = 0.0;
      for (uint32_t d = 0; d < V; d++) {
        double g = raw_o[(t * H + h) * V + d] * h_silu(z_in[(t * H + h) * V + d]);
        ss += g * g;
      }
      double inv = 1.0 / sqrt(ss / V + 1e-5);
      for (uint32_t d = 0; d < V; d++) {
        double g = raw_o[(t * H + h) * V + d] * h_silu(z_in[(t * H + h) * V + d]);
        out_final[(t * H + h) * V + d] = (float) (g * inv * o_w[h * V + d]);
      }
    }
  }
}

static void test_gdp() {
  const uint32_t H = 4, K = 128, V = 64, P = 3, k_conv = 4, n_slots = 9;
  const uint32_t d_conv = H * K + H * P * K + H * P * V;
  const uint32_t len = 13;  // > n_slots to exercise ring wrap-around & rollback!

  std::vector<float> qkv_in(len * d_conv), conv_w(d_conv * k_conv), decay_raw(len * H), beta_raw(len * H * P),
      a_log(H), dt_bias(H), z_in(len * H * V), o_w(H * V);
  for (auto& v : qkv_in) v = frand(-1.0f, 1.0f);
  for (auto& v : conv_w) v = frand(-0.5f, 0.5f);
  for (auto& v : decay_raw) v = frand(-2.0f, 2.0f);
  for (auto& v : beta_raw) v = frand(-2.0f, 2.0f);
  for (auto& v : a_log) v = frand(-2.0f, 0.5f);
  for (auto& v : dt_bias) v = frand(-1.0f, 1.0f);
  for (auto& v : z_in) v = frand(-2.0f, 2.0f);
  for (auto& v : o_w) v = frand(0.5f, 1.5f);

  std::vector<float> ref_out;
  cpu_gdp_ref(qkv_in, conv_w, decay_raw, beta_raw, a_log, dt_bias, z_in, o_w, len, H, K, V, P, k_conv, ref_out);

  float *dqkv_in = d_up(qkv_in), *dconv_w = d_up(conv_w), *ddec = d_up(decay_raw), *dbeta = d_up(beta_raw),
        *dalog = d_up(a_log), *ddtb = d_up(dt_bias), *dz = d_up(z_in), *dow = d_up(o_w);
  float *dqkv_out = d_alloc<float>(len * d_conv), *do_raw = d_alloc<float>(len * H * V),
        *do_fin = d_alloc<float>(len * H * V);
  float *dconv_st = d_alloc<float>(n_slots * d_conv * (k_conv - 1)),
        *dssm_st = d_alloc<float>(n_slots * H * V * K);

  // 1. Full prefill of len=13 tokens
  uint32_t *doff = d_up(std::vector<uint32_t>{0}), *dlen = d_up(std::vector<uint32_t>{len});
  int32_t* dpos0 = d_up(std::vector<int32_t>{-1});
  float** dconv_ptrs = d_up(std::vector<float*>{dconv_st});
  float** dssm_ptrs = d_up(std::vector<float*>{dssm_st});
  M5GdpBatch b = {1, doff, dlen, dpos0, n_slots, dconv_ptrs, dssm_ptrs};

  CHECK(m5_gdp_conv_silu(&b, dqkv_in, dconv_w, d_conv, k_conv, dqkv_out, nullptr));
  CHECK(m5_gdp_recur(&b, dqkv_out, ddec, dbeta, dalog, ddtb, H, K, V, P, do_raw, nullptr));
  CHECK(m5_gdp_o_gate_norm(do_raw, dz, dow, 1e-5f, len, H, V, do_fin, nullptr, nullptr));
  HIP_CHECK(hipDeviceSynchronize());
  auto prefill_out = d_dn(do_fin, len * H * V);
  float err = max_abs(prefill_out, ref_out);
  CHECK(err < 2e-5f);

  // 2. Token-by-token decode (13 single-token calls) -> MUST be 0-ULP bit-exact with prefill!
  float *dconv_st2 = d_alloc<float>(n_slots * d_conv * (k_conv - 1)),
        *dssm_st2 = d_alloc<float>(n_slots * H * V * K);
  float *dqkv_out2 = d_alloc<float>(len * d_conv), *do_raw2 = d_alloc<float>(len * H * V),
        *do_fin2 = d_alloc<float>(len * H * V);
  float** dconv_ptrs2 = d_up(std::vector<float*>{dconv_st2});
  float** dssm_ptrs2 = d_up(std::vector<float*>{dssm_st2});
  for (uint32_t t = 0; t < len; t++) {
    uint32_t one = 1, off = t;
    int32_t p0 = (int32_t) t - 1;
    HIP_CHECK(hipMemcpy(doff, &off, 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dlen, &one, 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dpos0, &p0, 4, hipMemcpyHostToDevice));
    M5GdpBatch bt = {1, doff, dlen, dpos0, n_slots, dconv_ptrs2, dssm_ptrs2};
    CHECK(m5_gdp_conv_silu(&bt, dqkv_in, dconv_w, d_conv, k_conv, dqkv_out2, nullptr));
    CHECK(m5_gdp_recur(&bt, dqkv_out2, ddec, dbeta, dalog, ddtb, H, K, V, P, do_raw2, nullptr));
  }
  CHECK(m5_gdp_o_gate_norm(do_raw2, dz, dow, 1e-5f, len, H, V, do_fin2, nullptr, nullptr));
  HIP_CHECK(hipDeviceSynchronize());
  auto decode_out = d_dn(do_fin2, len * H * V);
  check_bit_exact(prefill_out, decode_out, "gdp prefill == decode");

  // 3. Ring-buffer rollback: from pos 12, roll back 5 tokens to pos 7 and replay tokens 8..12!
  uint32_t off_rb = 8, len_rb = 5;
  int32_t p0_rb = 7;
  HIP_CHECK(hipMemcpy(doff, &off_rb, 4, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dlen, &len_rb, 4, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dpos0, &p0_rb, 4, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemset(do_raw, 0, len * H * V * sizeof(float)));
  CHECK(m5_gdp_conv_silu(&b, dqkv_in, dconv_w, d_conv, k_conv, dqkv_out, nullptr));
  CHECK(m5_gdp_recur(&b, dqkv_out, ddec, dbeta, dalog, ddtb, H, K, V, P, do_raw, nullptr));
  CHECK(m5_gdp_o_gate_norm(do_raw, dz, dow, 1e-5f, len, H, V, do_fin, nullptr, nullptr));
  HIP_CHECK(hipDeviceSynchronize());
  auto rb_out = d_dn(do_fin, len * H * V);
  std::vector<float> tail_ref(prefill_out.begin() + 8 * H * V, prefill_out.end());
  std::vector<float> tail_rb(rb_out.begin() + 8 * H * V, rb_out.end());
  check_bit_exact(tail_ref, tail_rb, "gdp rollback + replay");

  // 4. Multi-sequence batching invariance (2 sequences with different lengths in one batch)
  std::vector<float> qkv_b2(2 * len * d_conv), dec_b2(2 * len * H), beta_b2(2 * len * H * P);
  memcpy(qkv_b2.data(), qkv_in.data(), len * d_conv * sizeof(float));
  memcpy(qkv_b2.data() + len * d_conv, qkv_in.data(), len * d_conv * sizeof(float));
  memcpy(dec_b2.data(), decay_raw.data(), len * H * sizeof(float));
  memcpy(dec_b2.data() + len * H, decay_raw.data(), len * H * sizeof(float));
  memcpy(beta_b2.data(), beta_raw.data(), len * H * P * sizeof(float));
  memcpy(beta_b2.data() + len * H * P, beta_raw.data(), len * H * P * sizeof(float));
  float *dq2 = d_up(qkv_b2), *dd2 = d_up(dec_b2), *db2 = d_up(beta_b2);
  float *dqo2 = d_alloc<float>(2 * len * d_conv), *dor2 = d_alloc<float>(2 * len * H * V);
  uint32_t *doff2 = d_up(std::vector<uint32_t>{0, len}), *dlen2 = d_up(std::vector<uint32_t>{len, len});
  int32_t* dpos2 = d_up(std::vector<int32_t>{-1, -1});
  float** dcp2 = d_up(std::vector<float*>{dconv_st, dconv_st2});
  float** dsp2 = d_up(std::vector<float*>{dssm_st, dssm_st2});
  M5GdpBatch b2 = {2, doff2, dlen2, dpos2, n_slots, dcp2, dsp2};
  CHECK(m5_gdp_conv_silu(&b2, dq2, dconv_w, d_conv, k_conv, dqo2, nullptr));
  CHECK(m5_gdp_recur(&b2, dqo2, dd2, db2, dalog, ddtb, H, K, V, P, dor2, nullptr));
  HIP_CHECK(hipDeviceSynchronize());
  auto raw_solo = d_dn(do_raw2, len * H * V);
  auto raw_batch = d_dn(dor2, 2 * len * H * V);
  check_bit_exact(raw_solo, std::vector<float>(raw_batch.begin(), raw_batch.begin() + len * H * V), "gdp batch seq0");
  check_bit_exact(raw_solo, std::vector<float>(raw_batch.begin() + len * H * V, raw_batch.end()), "gdp batch seq1");

  d_free(dqkv_in); d_free(dconv_w); d_free(ddec); d_free(dbeta); d_free(dalog); d_free(ddtb);
  d_free(dz); d_free(dow); d_free(dqkv_out); d_free(do_raw); d_free(do_fin);
  d_free(dconv_st); d_free(dssm_st); d_free(doff); d_free(dlen); d_free(dpos0);
  d_free(dconv_ptrs); d_free(dssm_ptrs); d_free(dconv_st2); d_free(dssm_st2);
  d_free(dqkv_out2); d_free(do_raw2); d_free(do_fin2); d_free(dconv_ptrs2); d_free(dssm_ptrs2);
  d_free(dq2); d_free(dd2); d_free(db2); d_free(dqo2); d_free(dor2);
  d_free(doff2); d_free(dlen2); d_free(dpos2); d_free(dcp2); d_free(dsp2);
  printf("PASS gdp (max_abs=%.2e, 0-ULP prefill==decode==rollback==batch)\n", err);
}

int main() {
  int count = 0;
  if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) return 77;
  test_wide_residual();
  test_activations_ln_router();
  test_gdp();
  printf("ALL m5_ops & m5_gdp GPU TESTS PASSED\n");
  return 0;
}
