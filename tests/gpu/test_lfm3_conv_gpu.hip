// lfm3_shortconv (osmos/gpu/lfm3_ops.h): LFM3's short convolution between its projections - C * conv(B * x), 7 taps,
// no activation, transposed weights [taps][dim], flat circular row ring [slots][dim] (slots >= taps - 1) - against a
// double-precision reference with a state before the step, at osmos1.7b's width (2,048); a step split in two the same
// bits and the same states; rollback retreats cur cleanly; refusals.
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
#include "osmos/gpu/lfm3_ops.h"
}

#define CHECK(c)                                                                  \
  do {                                                                            \
    if (!(c)) {                                                                   \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #c); \
      std::exit(1);                                                               \
    }                                                                             \
  } while (0)

constexpr uint32_t D = 2048, K = 7, H = K - 1, N = 37, kBack = 4, kRing = H + kBack;

static uint32_t rng = 2048;
static float uniform() {
  rng = rng * 1664525u + 1013904223u;
  return (float) (rng >> 8) / 16777216.0f - 0.5f;
}

template <class T>
static T* up(const std::vector<T>& v) {
  T* d = nullptr;
  CHECK(hipMalloc((void**) &d, v.size() * sizeof(T)) == hipSuccess);
  CHECK(hipMemcpy(d, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice) == hipSuccess);
  return d;
}

static std::vector<float> down(const float* d, size_t n) {
  std::vector<float> v(n);
  CHECK(hipDeviceSynchronize() == hipSuccess && hipMemcpy(v.data(), d, n * 4, hipMemcpyDeviceToHost) == hipSuccess);
  return v;
}

int main() {
  std::printf("[test_lfm3_conv_gpu] start\n");
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || !ndev) return std::printf("[test_lfm3_conv_gpu] skipped: no GPU\n"), 77;
  std::vector<float> bcx((size_t) N * 3 * D), w((size_t) K * D), hist((size_t) H * D);
  for (auto& v : bcx) v = 4.0f * uniform();
  for (auto& v : w) v = uniform();
  for (auto& v : hist) v = 2.0f * uniform();
  // the reference: u' = the state then B * x, out = C * the conv (w stored transposed [K][D])
  std::vector<double> u((size_t) (H + N) * D);
  for (uint32_t i = 0; i < H * D; i++) u[i] = hist[i];
  for (uint32_t t = 0; t < N; t++)
    for (uint32_t c = 0; c < D; c++)
      u[(size_t) (H + t) * D + c] = (double) bcx[(size_t) t * 3 * D + c] * bcx[(size_t) t * 3 * D + 2 * D + c];
  std::vector<double> ref((size_t) N * D);
  for (uint32_t t = 0; t < N; t++)
    for (uint32_t c = 0; c < D; c++) {
      double s = 0;
      for (uint32_t k = 0; k < K; k++) s += (double) w[(size_t) k * D + c] * u[(size_t) (t + k) * D + c];
      ref[(size_t) t * D + c] = (double) bcx[(size_t) t * 3 * D + D + c] * s;
    }
  // flat circular ring: start with cur = H, initial history at rows 0 .. H - 1
  const uint32_t cur0 = H;
  std::vector<float> ring((size_t) kRing * D, 0.0f);
  std::memcpy(ring.data(), hist.data(), hist.size() * 4);
  float *dbcx = up(bcx), *dw = up(w), *dring = up(ring), *out = up(std::vector<float>((size_t) N * D));
  CHECK(lfm3_shortconv(dbcx, N, D, K, dw, dring, kRing, cur0, out, nullptr));
  const std::vector<float> got = down(out, (size_t) N * D), states = down(dring, ring.size());
  double worst = 0, top = 0;
  for (size_t i = 0; i < got.size(); i++)
    worst = std::fmax(worst, std::fabs(got[i] - ref[i])), top = std::fmax(top, std::fabs(ref[i]));
  std::printf("  %u tokens of %u, %u taps: max error %.2e of %.3f (%.1e)\n", N, D, K, worst, top, worst / top);
  CHECK(worst <= 1e-6 * top);
  // flat circular ring: last kRing tokens of u stored at (cur0 + t) % kRing; supports rollback up to kBack tokens
  for (uint32_t t = N - kRing; t < N; t++) {
    const uint32_t row = (cur0 + t) % kRing;
    for (uint32_t c = 0; c < D; c += 97) {
      const float want = (float) u[(size_t) (H + t) * D + c];
      CHECK(std::fabs(states[(size_t) row * D + c] - want) <= 1e-6f * std::fabs(want));
    }
  }
  std::printf("  the flat circular ring: last %u rows of u stored cleanly (supports rollback up to %u)\n", kRing, kBack);
  // the step in two (19 then 18) + rollback of 4 tokens and replay - bit for bit identical
  float *dring2 = up(ring), *out2 = up(std::vector<float>((size_t) N * D));
  const uint32_t a = 19, cur_a = (cur0 + a) % kRing, cur_end = (cur0 + N) % kRing;
  CHECK(lfm3_shortconv(dbcx, a, D, K, dw, dring2, kRing, cur0, out2, nullptr));
  CHECK(lfm3_shortconv(dbcx + (size_t) a * 3 * D, N - a, D, K, dw, dring2, kRing, cur_a, out2 + (size_t) a * D,
                       nullptr));
  const std::vector<float> got2 = down(out2, (size_t) N * D), states2 = down(dring2, ring.size());
  CHECK(std::memcmp(got.data(), got2.data(), got.size() * 4) == 0);
  for (uint32_t k = 0; k < H; k++) {
    const uint32_t row = (cur_end + kRing - H + k) % kRing;
    CHECK(std::memcmp(states.data() + (size_t) row * D, states2.data() + (size_t) row * D, (size_t) D * 4) == 0);
  }
  // rollback kBack tokens (cur_rb) and replay those kBack tokens -> exact same bits
  const uint32_t cur_rb = (cur_end + kRing - kBack) % kRing;
  float* out_rb = up(std::vector<float>((size_t) kBack * D));
  CHECK(lfm3_shortconv(dbcx + (size_t) (N - kBack) * 3 * D, kBack, D, K, dw, dring2, kRing, cur_rb, out_rb, nullptr));
  const std::vector<float> got_rb = down(out_rb, (size_t) kBack * D);
  CHECK(std::memcmp(got.data() + (size_t) (N - kBack) * D, got_rb.data(), got_rb.size() * 4) == 0);
  std::printf("  split (%u + %u) & rollback (%u tokens): exact bit-for-bit parity\n", a, N - a, kBack);
  CHECK(!lfm3_shortconv(dbcx, N, D, LFM3_CONV_TAPS_MAX + 1, dw, dring, kRing, cur0, out, nullptr));
  CHECK(!lfm3_shortconv(dbcx, N, D, K, dw, dring, H - 1, 0, out, nullptr));  // slots < taps - 1
  CHECK(!lfm3_shortconv(dbcx, N, D, K, dw, dring, kRing, kRing, out, nullptr));
  CHECK(!lfm3_shortconv(dbcx, 0, D, K, dw, dring, kRing, cur0, out, nullptr));
  std::printf("  refusals: taps past max, slots < taps - 1, cur >= slots, no tokens\n");
  for (float* p : {dbcx, dw, dring, out, dring2, out2, out_rb}) CHECK(hipFree(p) == hipSuccess);
  std::printf("[test_lfm3_conv_gpu] ok\n");
  return 0;
}
