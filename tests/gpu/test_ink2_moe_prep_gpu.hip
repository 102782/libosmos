// ink2_moe_prep (kernels/ink2.hip: a decode's or a verify's MoE preparation in one launch) against the three launches
// it replaces - ops_router_scored (sigmoid), q4x_expert_tiles, ink2_moe_scales - on the same inputs: every output
// the same bits (the picks, their weights, mm_group's tables entry by entry, the scales, the layer's counts), at
// 1 .. 32 tokens (to its 256 picks), Mini's 128 experts and 8 picks and a wider 256 x 16; logits with ties (an
// expert repeated), NaNs and huge magnitudes. 77 never: no model read
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

extern "C" {
#include "osmos/gpu/ink2_ops.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q4x_ops.h"
#include "osmos/gpu/q8.h"
#include "osmos/gpu/route.h"
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

template <class T>
static T* dev(size_t n) {
  T* p = nullptr;
  CHECK(hipMalloc((void**) &p, n * sizeof(T) + 64) == hipSuccess && hipMemset(p, 0xA5, n * sizeof(T) + 64) == hipSuccess);
  return p;
}
template <class T>
static std::vector<T> host(const T* d, size_t n) {
  std::vector<T> v(n);
  CHECK(hipMemcpy(v.data(), d, n * sizeof(T), hipMemcpyDeviceToHost) == hipSuccess);
  return v;
}
template <class T>
static bool same(const T* a, const T* b, size_t n) {  // every byte (a NaN's bits too)
  return !std::memcmp(host(a, n).data(), host(b, n).data(), n * sizeof(T));
}

struct Out {  // one run's outputs, its tables' buffers
  int32_t *idx, *cnt, *gidx, *hidx, *where, *off;
  float *w, *sg, *su, *a;
  uint32_t *xg, *yg, *xd, *yd, *picks;
  const void** ptr[Q4X_GROUP_TENSORS];
  Q4xExpertTiles t;
};

static Out make(uint32_t P, uint32_t E, const Q4xExpertBounds& bd, const void* const* tab[Q4X_GROUP_TENSORS]) {
  Out o{};
  o.idx = dev<int32_t>(P), o.w = dev<float>(P), o.cnt = dev<int32_t>(bd.entries), o.gidx = dev<int32_t>(bd.slots);
  o.hidx = dev<int32_t>(bd.slots), o.where = dev<int32_t>(P), o.off = dev<int32_t>(3 * E);
  o.xg = dev<uint32_t>(bd.entries), o.yg = dev<uint32_t>(bd.entries), o.xd = dev<uint32_t>(bd.entries);
  o.yd = dev<uint32_t>(bd.entries), o.sg = dev<float>(bd.slots), o.su = dev<float>(bd.slots), o.a = dev<float>(P);
  o.picks = dev<uint32_t>(E);
  CHECK(hipMemset(o.picks, 0, E * 4) == hipSuccess);
  for (int j = 0; j < Q4X_GROUP_TENSORS; j++) o.ptr[j] = dev<const void*>(bd.entries), o.t.tab[j] = tab[j], o.t.ptr[j] = o.ptr[j];
  o.t.cnt = o.cnt, o.t.gidx = o.gidx, o.t.hidx = o.hidx, o.t.xg = o.xg, o.t.yg = o.yg, o.t.xd = o.xd, o.t.yd = o.yd;
  o.t.where = o.where, o.t.off = o.off;
  return o;
}

static void free_out(const Out& o) {
  for (void* p : {(void*) o.idx, (void*) o.w, (void*) o.cnt, (void*) o.gidx, (void*) o.hidx, (void*) o.where,
                  (void*) o.off, (void*) o.xg, (void*) o.yg, (void*) o.xd, (void*) o.yd, (void*) o.sg, (void*) o.su,
                  (void*) o.a, (void*) o.picks})
    CHECK(hipFree(p) == hipSuccess);
  for (int j = 0; j < Q4X_GROUP_TENSORS; j++) CHECK(hipFree(o.ptr[j]) == hipSuccess);
}

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  int ndev = 0;
  if (hipGetDeviceCount(&ndev) != hipSuccess || !ndev) return std::printf("[test_ink2_moe_prep_gpu] skipped: no GPU\n"), 77;
  std::printf("[test_ink2_moe_prep_gpu] start\n");
  std::mt19937 rng(1017);
  int cases = 0;
  for (const uint32_t E : {128u, 256u})
    for (const uint32_t K : {8u, 16u})
      for (const uint32_t n : {1u, 2u, 3u, 4u, 5u, 8u, 16u, 32u})
        for (int kind = 0; kind < 3; kind++) {  // plain, ties (one logit repeated across experts), NaNs and huge
          const uint32_t P = n * K, C = 2304, F = 1152;
          if (P > INK2_MOE_PREP_PICKS || K > E) continue;
          std::normal_distribution<float> nd(0.0f, 2.0f);
          std::vector<float> lg((size_t) n * E), bias(E), scale(3 * E);
          for (auto& x : lg) x = nd(rng);
          for (auto& x : bias) x = 0.1f * nd(rng);
          for (auto& x : scale) x = 1.0f + 0.01f * nd(rng);
          if (kind == 1)
            for (uint32_t t = 0; t < n; t++)
              for (uint32_t e = 0; e < E; e += 3) lg[(size_t) t * E + e] = lg[(size_t) t * E];
          if (kind == 2)
            for (uint32_t t = 0; t < n; t++) lg[(size_t) t * E + t % E] = NAN, lg[(size_t) t * E + (t + 5) % E] = 1e30f,
                                             lg[(size_t) t * E + (t + 9) % E] = -1e30f;
          float *d_lg = dev<float>(lg.size()), *d_bias = dev<float>(E), *d_scale = dev<float>(3 * E);
          CHECK(hipMemcpy(d_lg, lg.data(), lg.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
          CHECK(hipMemcpy(d_bias, bias.data(), E * 4, hipMemcpyHostToDevice) == hipSuccess);
          CHECK(hipMemcpy(d_scale, scale.data(), 3 * E * 4, hipMemcpyHostToDevice) == hipSuccess);
          const void* const* tab[Q4X_GROUP_TENSORS];  // each tensor's experts' addresses (made up: compared, not read)
          for (int j = 0; j < Q4X_GROUP_TENSORS; j++) {
            std::vector<const void*> h(E);
            for (uint32_t e = 0; e < E; e++) h[e] = (const void*) (uintptr_t) (0x100000 * (j + 1) + 4096 * e);
            const void** d = dev<const void*>(E);
            CHECK(hipMemcpy(d, h.data(), E * sizeof(void*), hipMemcpyHostToDevice) == hipSuccess);
            tab[j] = d;
          }
          Q4xExpertBounds bd;
          q4x_expert_bounds(P, E, &bd);
          Out r = make(P, E, bd, tab), f = make(P, E, bd, tab);
          const float rs = 2.5f;
          CHECK(ops_router_scored(d_lg, d_bias, E, K, rs, OPS_SCORE_SIGMOID, n, r.idx, r.w, nullptr) &&
                q4x_expert_tiles(r.idx, P, K, E, C, F, &r.t, nullptr) &&
                ink2_moe_scales(r.idx, r.w, r.where, d_scale, E, P, r.sg, r.su, r.a, r.picks, nullptr));
          CHECK(ink2_moe_prep(d_lg, d_bias, E, K, rs, n, f.idx, f.w, C, F, &f.t, d_scale, f.sg, f.su, f.a, f.picks,
                              nullptr));
          CHECK(hipDeviceSynchronize() == hipSuccess);
          // every output the chain's - the picks first: the tables only mean the same with them
          const bool ok = same(r.idx, f.idx, P) && same(r.w, f.w, P) && same(r.cnt, f.cnt, bd.entries) &&
                          same(r.gidx, f.gidx, bd.slots) && same(r.hidx, f.hidx, bd.slots) &&
                          same(r.where, f.where, P) && same(r.off, f.off, 3 * E) && same(r.xg, f.xg, bd.entries) &&
                          same(r.yg, f.yg, bd.entries) && same(r.xd, f.xd, bd.entries) &&
                          same(r.yd, f.yd, bd.entries) && same(r.sg, f.sg, bd.slots) && same(r.su, f.su, bd.slots) &&
                          same(r.a, f.a, P) && same(r.picks, f.picks, E) &&
                          same(r.ptr[0], f.ptr[0], bd.entries) && same(r.ptr[1], f.ptr[1], bd.entries) &&
                          same(r.ptr[2], f.ptr[2], bd.entries);
          if (!ok) std::fprintf(stderr, "  E %u K %u n %u kind %d: an output differs\n", E, K, n, kind);
          CHECK(ok);
          free_out(r);
          free_out(f);
          for (int j = 0; j < Q4X_GROUP_TENSORS; j++) CHECK(hipFree((void*) tab[j]) == hipSuccess);
          CHECK(hipFree(d_lg) == hipSuccess && hipFree(d_bias) == hipSuccess && hipFree(d_scale) == hipSuccess);
          cases++;
        }
  // past its picks (P > 256) or experts (E > 256) it refuses even with valid buffers
  {
    const uint32_t E = 128, P = INK2_MOE_PREP_PICKS + 1;
    Q4xExpertBounds bd;
    q4x_expert_bounds(P, E, &bd);
    const void* const* tab[Q4X_GROUP_TENSORS];
    for (int j = 0; j < Q4X_GROUP_TENSORS; j++) tab[j] = dev<const void*>(E);
    Out o = make(P, E, bd, tab);
    float *d_lg = dev<float>((size_t) 33 * E), *d_bias = dev<float>(E), *d_scale = dev<float>(3 * E);
    CHECK(!ink2_moe_prep(d_lg, d_bias, 128, 8, 1.0f, 33, o.idx, o.w, 2304, 1152, &o.t, d_scale, o.sg, o.su, o.a,
                         o.picks, nullptr));
    CHECK(!ink2_moe_prep(d_lg, d_bias, 257, 8, 1.0f, 1, o.idx, o.w, 2304, 1152, &o.t, d_scale, o.sg, o.su, o.a,
                         o.picks, nullptr));
    free_out(o);
    for (int j = 0; j < Q4X_GROUP_TENSORS; j++) CHECK(hipFree((void*) tab[j]) == hipSuccess);
    CHECK(hipFree(d_lg) == hipSuccess && hipFree(d_bias) == hipSuccess && hipFree(d_scale) == hipSuccess);
  }
  // route_tok_scored_ink2 vs 4-launch reference (ops_router_scored + route_tok + ink2_moe_scales + q8_round)
  int rcases = 0;
  for (const uint32_t E : {128u, 256u})
    for (const uint32_t K : {8u, 16u})
      for (const uint32_t n : {1u, 4u, 8u, 16u, 32u, 130u}) {
        const uint32_t P = n * K, C = 2304, chunk = q8_decode_chunk(n);
        if (K > E || (E == 256 && n == 130)) continue;
        std::normal_distribution<float> nd(0.0f, 2.0f);
        std::vector<float> lg((size_t) n * E), bias(E), scale(3 * E), hx((size_t) n * C);
        for (auto& v : lg) v = nd(rng);
        for (auto& v : bias) v = 0.1f * nd(rng);
        for (auto& v : scale) v = 1.0f + 0.01f * nd(rng);
        for (auto& v : hx) v = nd(rng);
        float *d_lg = dev<float>(lg.size()), *d_bias = dev<float>(E), *d_scale = dev<float>(3 * E),
              *d_x = dev<float>(hx.size());
        CHECK(hipMemcpy(d_lg, lg.data(), lg.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(d_bias, bias.data(), E * 4, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(d_scale, scale.data(), 3 * E * 4, hipMemcpyHostToDevice) == hipSuccess);
        CHECK(hipMemcpy(d_x, hx.data(), hx.size() * 4, hipMemcpyHostToDevice) == hipSuccess);
        std::vector<const void*> htab(3 * E);
        for (uint32_t j = 0; j < 3; j++)
          for (uint32_t e = 0; e < E; e++) htab[j * E + e] = (const void*) (uintptr_t) (0x100000 * (j + 1) + 4096 * e);
        const void** d_tab = dev<const void*>(3 * E);
        CHECK(hipMemcpy(d_tab, htab.data(), 3 * E * sizeof(void*), hipMemcpyHostToDevice) == hipSuccess);
        int32_t *r_idx = dev<int32_t>(P), *r_gidx = dev<int32_t>(P), *r_sidx = dev<int32_t>(P), *r_cnt = dev<int32_t>(P),
                *r_xrow = dev<int32_t>(P), *r_fault = dev<int32_t>(1);
        int32_t *f_idx = dev<int32_t>(P), *f_gidx = dev<int32_t>(P), *f_sidx = dev<int32_t>(P), *f_cnt = dev<int32_t>(P),
                *f_xrow = dev<int32_t>(P), *f_fault = dev<int32_t>(1);
        float *r_w = dev<float>(P), *r_sg = dev<float>(P), *r_su = dev<float>(P), *r_a = dev<float>(P),
              *r_wsel = dev<float>(P), *r_xqd = dev<float>((size_t) n * (C / 32));
        float *f_w = dev<float>(P), *f_sg = dev<float>(P), *f_su = dev<float>(P), *f_a = dev<float>(P),
              *f_xqd = dev<float>((size_t) n * (C / 32));
        int8_t *r_xq = dev<int8_t>((size_t) n * C), *f_xq = dev<int8_t>((size_t) n * C);
        uint32_t *r_picks = dev<uint32_t>(E), *f_picks = dev<uint32_t>(E);
        const void **r_wptr = dev<const void*>(3 * (size_t) P), **f_wptr = dev<const void*>(3 * (size_t) P);
        CHECK(hipMemset(r_picks, 0, E * 4) == hipSuccess && hipMemset(f_picks, 0, E * 4) == hipSuccess &&
              hipMemset(r_fault, 0, 4) == hipSuccess && hipMemset(f_fault, 0, 4) == hipSuccess);
        const float rs = 2.5f;
        CHECK(ops_router_scored(d_lg, d_bias, E, K, rs, OPS_SCORE_SIGMOID, n, r_idx, r_w, nullptr) &&
              route_tok(r_idx, r_w, n, K, E, chunk, d_tab, r_gidx, r_sidx, r_wsel, r_cnt, r_xrow, r_wptr, r_fault,
                        nullptr) &&
              ink2_moe_scales(r_idx, r_w, r_sidx, d_scale, E, P, r_sg, r_su, r_a, r_picks, nullptr) &&
              q8_round(d_x, n, C, C, r_xq, r_xqd, nullptr));
        CHECK(route_tok_scored_ink2(d_lg, d_bias, n, K, E, rs, chunk, d_tab, d_scale,
                                    P > ROUTE_MAX_EXPERTS ? f_idx : nullptr, P > ROUTE_MAX_EXPERTS ? f_w : nullptr,
                                    f_gidx, f_sidx, f_sg, f_su, f_a, f_cnt, f_xrow, f_wptr, f_fault, f_picks, d_x, C,
                                    f_xq, f_xqd, nullptr));
        CHECK(hipDeviceSynchronize() == hipSuccess);
        const std::vector<int32_t> hcnt = host(r_cnt, P);
        uint32_t live = 0;
        while (live < P && hcnt[live] > 0) live++;
        CHECK(same(r_fault, f_fault, 1) && host(r_fault, 1)[0] == 0 && same(r_gidx, f_gidx, P) &&
              same(r_sidx, f_sidx, P) && same(r_sg, f_sg, P) && same(r_su, f_su, P) && same(r_a, f_a, P) &&
              same(r_cnt, f_cnt, P) && same(r_xrow, f_xrow, live) && same(r_picks, f_picks, E) &&
              same(r_wptr, f_wptr, live) && same(r_wptr + P, f_wptr + P, live) &&
              same(r_wptr + 2 * (size_t) P, f_wptr + 2 * (size_t) P, live) && same(r_xq, f_xq, (size_t) n * C) &&
              same(r_xqd, f_xqd, (size_t) n * (C / 32)));
        for (void* p : {(void*) d_lg, (void*) d_bias, (void*) d_scale, (void*) d_x, (void*) d_tab, (void*) r_idx,
                        (void*) r_gidx, (void*) r_sidx, (void*) r_cnt, (void*) r_xrow, (void*) r_fault, (void*) f_idx,
                        (void*) f_gidx, (void*) f_sidx, (void*) f_cnt, (void*) f_xrow, (void*) f_fault, (void*) r_w,
                        (void*) r_sg, (void*) r_su, (void*) r_a, (void*) r_wsel, (void*) r_xqd, (void*) f_w,
                        (void*) f_sg, (void*) f_su, (void*) f_a, (void*) f_xqd, (void*) r_xq, (void*) f_xq,
                        (void*) r_picks, (void*) f_picks, (void*) r_wptr, (void*) f_wptr})
          CHECK(hipFree(p) == hipSuccess);
        rcases++;
      }
  std::printf("  %d cases: every output the three launches' bits (picks, weights, tables, scales, counts)\n", cases);
  std::printf("  %d route_tok_scored_ink2 cases: bit-exact vs 4-launch reference\n", rcases);
  std::printf("[test_ink2_moe_prep_gpu] ok\n");
  return 0;
}
