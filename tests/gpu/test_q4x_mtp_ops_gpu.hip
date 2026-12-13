// the MTP head's own ops (osmos/gpu/q4x_ops.h): q4x_top against the host's argmax and softmax in double - the
// greatest the lowest among equals, its probability within F32's rounding of a sum of 248,320 terms; q4x_join the
// bytes it lays out. needs a gfx1151; skipped (77) without one.
#include <cmath>
#include <random>

#include "q4x_ref.h"

extern "C" {
#include "osmos/gpu/mm.h"
#include "osmos/gpu/q4x_ops.h"
}

constexpr uint32_t kVocab = 248320, kTok = 3, kHc = 4, kDim = 2560;
constexpr double kTopRel = 1e-5;  // a probability's relative error: F32 sums of exp over the vocabulary

static void top_case(const std::vector<float>& l, const char* what) {
  float* d;
  int32_t *id, *idf;
  float *p, *pf;
  void* sc;
  CHECK(hipMalloc(&d, l.size() * 4) == hipSuccess && hipMalloc(&id, 4) == hipSuccess && hipMalloc(&p, 4) == hipSuccess &&
        hipMalloc(&idf, 4) == hipSuccess && hipMalloc(&pf, 4) == hipSuccess &&
        hipMalloc(&sc, q4x_top_scratch(1)) == hipSuccess);
  CHECK(hipMemcpy(d, l.data(), l.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(q4x_top(d, (uint32_t) l.size(), 1, 0, id, p, nullptr));
  CHECK(q4x_top_fast(d, (uint32_t) l.size(), 1, 0, idf, pf, sc, nullptr));
  int32_t* id2;  // the pick alone (no probability): the same id
  CHECK(hipMalloc(&id2, 4) == hipSuccess && q4x_top(d, (uint32_t) l.size(), 1, 0, id2, nullptr, nullptr));
  CHECK(host_of(reinterpret_cast<float*>(id2), 1)[0] == host_of(reinterpret_cast<float*>(id), 1)[0]);
  int32_t got, gotf;
  float gp, gpf;
  CHECK(hipMemcpy(&got, id, 4, hipMemcpyDeviceToHost) == hipSuccess && hipMemcpy(&gp, p, 4, hipMemcpyDeviceToHost) == hipSuccess &&
        hipMemcpy(&gotf, idf, 4, hipMemcpyDeviceToHost) == hipSuccess && hipMemcpy(&gpf, pf, 4, hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(got == gotf && std::memcmp(&gp, &gpf, 4) == 0);  // 0-ULP parity between q4x_top and q4x_top_fast
  size_t best = 0;
  for (size_t i = 1; i < l.size(); i++) best = l[i] > l[best] ? i : best;
  double sum = 0;
  for (float v : l) sum += std::exp((double) v - l[best]);
  const double want = 1.0 / sum;
  std::printf("  %-34s id %d (want %zu)  p %.7f (want %.7f, rel %.1e)\n", what, got, best, gp, want,
              std::fabs(gp - want) / want);
  CHECK(got == (int32_t) best && std::fabs(gp - want) <= kTopRel * want);
  CHECK(hipFree(d) == hipSuccess && hipFree(id) == hipSuccess && hipFree(id2) == hipSuccess && hipFree(p) == hipSuccess &&
        hipFree(idf) == hipSuccess && hipFree(pf) == hipSuccess && hipFree(sc) == hipSuccess);
}

int main() {
  std::printf("[test_q4x_mtp_ops_gpu] start\n");
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || !ndev) {
    std::printf("[test_q4x_mtp_ops_gpu] skipped: no GPU\n");
    return 77;
  }
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.0f, 3.0f);
  std::vector<float> l(kVocab);
  for (float& v : l) v = nd(rng);
  top_case(l, "random logits");
  l[123456] = 40.0f;
  top_case(l, "one far ahead (p near 1)");
  l[77] = 40.0f;  // a tie: the lower id
  top_case(l, "a tie: the lowest id");
  l[kVocab - 1] = 41.0f;
  top_case(l, "the last row's last");
  CHECK(!q4x_top(nullptr, kVocab, 1, 0, nullptr, nullptr, nullptr) && !q4x_top(l.data(), 0, 1, 0, nullptr, nullptr, nullptr));

  std::vector<float> e((size_t) kTok * kDim), h((size_t) kTok * kHc * kDim);
  for (float& v : e) v = nd(rng);
  for (float& v : h) v = nd(rng);
  float *de, *dh, *dout;
  CHECK(hipMalloc(&de, e.size() * 4) == hipSuccess && hipMalloc(&dh, h.size() * 4) == hipSuccess &&
        hipMalloc(&dout, h.size() * 8) == hipSuccess);
  CHECK(hipMemcpy(de, e.data(), e.size() * 4, hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(dh, h.data(), h.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
  CHECK(q4x_join(de, dh, kTok, kHc, kDim, dout, nullptr));
  const std::vector<float> out = host_of(dout, h.size() * 2);
  for (uint32_t t = 0; t < kTok; t++)
    for (uint32_t s = 0; s < kHc; s++) {
      const float* o = &out[((size_t) t * kHc + s) * 2 * kDim];
      CHECK(!std::memcmp(o, &e[(size_t) t * kDim], kDim * 4) &&
            !std::memcmp(o + kDim, &h[((size_t) t * kHc + s) * kDim], kDim * 4));
    }
  std::printf("  q4x_join: each stream [e ; h], the bytes\n");

  // fused q4x_mtp_head_in vs q4x_hc_norm + q4x_hc_norm + q4x_join + mm_x16 (0-ULP, with and without h_idx)
  std::vector<float> ew(kDim), hw((size_t) kHc * kDim);
  for (float& v : ew) v = 0.5f + 0.1f * nd(rng);
  for (float& v : hw) v = 0.5f + 0.1f * nd(rng);
  const uint32_t rows = kTok * kHc, rows16 = (rows + MM_TILE - 1) / MM_TILE * MM_TILE;
  const size_t x16_bytes = (size_t) rows16 * (2 * kDim) * 2;
  float *dew, *dhw, *den, *dhn, *dref, *dfused;
  void *dx16_ref, *dx16_fused;
  int32_t *dovf_ref, *dovf_fused, *dhidx;
  CHECK(hipMalloc(&dew, ew.size() * 4) == hipSuccess && hipMalloc(&dhw, hw.size() * 4) == hipSuccess &&
        hipMalloc(&den, e.size() * 4) == hipSuccess && hipMalloc(&dhn, h.size() * 4) == hipSuccess &&
        hipMalloc(&dref, h.size() * 8) == hipSuccess && hipMalloc(&dfused, h.size() * 8) == hipSuccess &&
        hipMalloc(&dx16_ref, x16_bytes) == hipSuccess && hipMalloc(&dx16_fused, x16_bytes) == hipSuccess &&
        hipMalloc(&dovf_ref, 4) == hipSuccess && hipMalloc(&dovf_fused, 4) == hipSuccess &&
        hipMalloc(&dhidx, 2 * 4) == hipSuccess);
  CHECK(hipMemcpy(dew, ew.data(), ew.size() * 4, hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(dhw, hw.data(), hw.size() * 4, hipMemcpyHostToDevice) == hipSuccess &&
        hipMemset(dx16_ref, 0, x16_bytes) == hipSuccess && hipMemset(dx16_fused, 0, x16_bytes) == hipSuccess &&
        hipMemset(dovf_ref, 0, 4) == hipSuccess && hipMemset(dovf_fused, 0, 4) == hipSuccess);
  constexpr float kEps = 1e-6f;
  CHECK(q4x_hc_norm(de, dew, kTok, 1, kDim, kEps, den, nullptr, nullptr) &&
        q4x_hc_norm(dh, dhw, kTok, kHc, kDim, kEps, dhn, nullptr, nullptr) &&
        q4x_join(den, dhn, kTok, kHc, kDim, dref, nullptr) &&
        mm_x16(dref, 2 * kDim, rows, 2 * kDim, dx16_ref, dovf_ref, nullptr));
  const Q4xX16 sd = {dx16_fused, dovf_fused, 2 * kDim, 0};
  CHECK(q4x_mtp_head_in(de, dew, dh, dhw, nullptr, kTok, kHc, kDim, kEps, dfused, &sd, nullptr));
  const std::vector<float> href = host_of(dref, h.size() * 2), hfused = host_of(dfused, h.size() * 2);
  CHECK(std::memcmp(href.data(), hfused.data(), href.size() * 4) == 0);
  std::vector<uint8_t> x16r(x16_bytes), x16f(x16_bytes);
  CHECK(hipMemcpy(x16r.data(), dx16_ref, x16_bytes, hipMemcpyDeviceToHost) == hipSuccess &&
        hipMemcpy(x16f.data(), dx16_fused, x16_bytes, hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(std::memcmp(x16r.data(), x16f.data(), x16_bytes) == 0);

  // non-identity h_idx gather (rows 2 and 0), side-only (join == nullptr)
  const int32_t hidx[2] = {2, 0};
  CHECK(hipMemcpy(dhidx, hidx, sizeof hidx, hipMemcpyHostToDevice) == hipSuccess &&
        hipMemset(dx16_ref, 0, x16_bytes) == hipSuccess && hipMemset(dx16_fused, 0, x16_bytes) == hipSuccess);
  std::vector<float> hsub((size_t) 2 * kHc * kDim);
  std::memcpy(&hsub[0], &h[(size_t) 2 * kHc * kDim], (size_t) kHc * kDim * 4);
  std::memcpy(&hsub[(size_t) kHc * kDim], &h[0], (size_t) kHc * kDim * 4);
  CHECK(hipMemcpy(dhn, hsub.data(), hsub.size() * 4, hipMemcpyHostToDevice) == hipSuccess &&
        q4x_hc_norm(de, dew, 2, 1, kDim, kEps, den, nullptr, nullptr) &&
        q4x_hc_norm(dhn, dhw, 2, kHc, kDim, kEps, dout, nullptr, nullptr) &&
        q4x_join(den, dout, 2, kHc, kDim, dref, nullptr) &&
        mm_x16(dref, 2 * kDim, 2 * kHc, 2 * kDim, dx16_ref, dovf_ref, nullptr));
  CHECK(q4x_mtp_head_in(de, dew, dh, dhw, dhidx, 2, kHc, kDim, kEps, nullptr, &sd, nullptr));
  const size_t sub_bytes = (size_t) ((2 * kHc + MM_TILE - 1) / MM_TILE * MM_TILE) * (2 * kDim) * 2;
  CHECK(hipMemcpy(x16r.data(), dx16_ref, sub_bytes, hipMemcpyDeviceToHost) == hipSuccess &&
        hipMemcpy(x16f.data(), dx16_fused, sub_bytes, hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(std::memcmp(x16r.data(), x16f.data(), sub_bytes) == 0);
  const Q4xX16 bad_sd = {dx16_fused, dovf_fused, kDim, 0};  // wrong cols (!= 2 * dim)
  CHECK(!q4x_mtp_head_in(de, dew, dh, dhw, nullptr, kTok, kHc, kDim, kEps, nullptr, nullptr, nullptr) &&
        !q4x_mtp_head_in(de, dew, dh, dhw, nullptr, kTok, kHc, kDim, kEps, nullptr, &bad_sd, nullptr) &&
        !q4x_mtp_head_in(de, dew, dh, dhw, nullptr, kTok, 9, kDim, kEps, dfused, nullptr, nullptr));
  CHECK(hipFree(dew) == hipSuccess && hipFree(dhw) == hipSuccess && hipFree(den) == hipSuccess &&
        hipFree(dhn) == hipSuccess && hipFree(dref) == hipSuccess && hipFree(dfused) == hipSuccess &&
        hipFree(dx16_ref) == hipSuccess && hipFree(dx16_fused) == hipSuccess && hipFree(dovf_ref) == hipSuccess &&
        hipFree(dovf_fused) == hipSuccess && hipFree(dhidx) == hipSuccess && hipFree(de) == hipSuccess &&
        hipFree(dh) == hipSuccess && hipFree(dout) == hipSuccess);
  std::printf("  q4x_mtp_head_in: 0-ULP join + x16 + h_idx gather\n");
  std::printf("[test_q4x_mtp_ops_gpu] ok\n");
  return 0;
}
