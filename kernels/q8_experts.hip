// q8_experts (include/osmos/gpu/q8.h): a family's routed experts through the int8 lane at a decode - x rounded, gate
// and up and the activation, h rounded, down
#include <cmath>

#include "q8_launch.h"

extern "C" {
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q8.h"
}

extern "C" bool q8_experts_round_fused(uint32_t gate_type, uint32_t up_type, uint32_t d, uint32_t ff, int act) {
  return q8::l16_round_fused(gate_type, up_type, d, ff, act) || q8::l32_round_fused(gate_type, up_type, d, ff, act);
}

static bool q8_experts_check(const Q8Experts* e, bool need_gu, bool need_dn) {
  if (!e || !e->n || e->n > MV_MAX_GROUP || !e->max_cnt || e->max_cnt > Q8_MAX_TOKENS) return false;
  const bool fused = e->gate_type == e->up_type;
  const int act = e->act == Q8_ACT_INK2 ? q8::kActInk2 : q8::kActLane;
  const bool fuse_round = q8_experts_round_fused(e->gate_type, e->up_type, e->d, e->ff, e->act);
  if (need_gu && (!q8_takes(e->gate_type) || !q8_takes(e->up_type) || (!e->h && !fuse_round) ||
                  !e->hq || !e->hqd || !e->h_rows || (e->act != Q8_ACT_LANE && e->act != Q8_ACT_INK2) ||
                  (e->act == Q8_ACT_INK2 && (!e->sg || !e->su || !std::isfinite(e->gcap) || !(e->gcap > 0.0f) ||
                                             !std::isfinite(e->ucap) || !(e->ucap > 0.0f))) ||
                  (!fused && (act != q8::kActLane || !e->ga || !e->up || !e->scale || e->win))))
    return false;
  if (need_dn && (!q8_takes(e->down_type) || !e->hq || !e->hqd || !e->y)) return false;
  return true;
}

template <typename Role>
static bool q8_experts_each(const Q8Experts* e, Role role) {
  if (!e->h_cnt) return role(0u, e->n, e->max_cnt, true);
  bool r = true;
  for (uint32_t a = 0, z; r && a < e->n; a = z) {
    for (z = a + 1; z < e->n && e->h_cnt[z] == e->h_cnt[a];) z++;
    if (e->h_cnt[a] > 0) r = role(a, z - a, (uint32_t) e->h_cnt[a], false);
  }
  return r;
}

extern "C" bool q8_experts_gu(const Q8Experts* e, void* stream) {
  if (!q8_experts_check(e, true, false)) return false;
  const hipStream_t s = (hipStream_t) stream;
  const bool fused = e->gate_type == e->up_type;
  const int act = e->act == Q8_ACT_INK2 ? q8::kActInk2 : q8::kActLane;
  const bool fuse_round = q8_experts_round_fused(e->gate_type, e->up_type, e->d, e->ff, e->act);
  const q8::ActArgs args = {e->scale, e->win, e->lim, e->sg, e->su, e->gcap, e->ucap};
  bool ok = !e->x || q8_round(e->x, e->x_rows, e->d, e->d, e->xq, e->xqd, stream);
  if (fused)
    ok = ok && q8_experts_each(e, [&](uint32_t a, uint32_t n, uint32_t c, bool exact) {
           const q8::GateUp g = {e->wg + a, e->wu + a, e->cnt + a, e->xrow + a, e->xin,
                                 n,         e->ff,     e->d,       e->xq,       e->xqd,
                                 act,       args,      fuse_round ? nullptr : e->h, e->ff,
                                 fuse_round ? e->hq : nullptr,     fuse_round ? e->hqd : nullptr};
           return q8::gate_up(e->gate_type, g, c, exact, e->by_count, exact ? e->max_entries : 0u, s);
         });
  else
    ok = ok &&
         q8_experts_each(e, [&](uint32_t a, uint32_t n, uint32_t c, bool exact) {
           const uint32_t cap = exact ? e->max_entries : 0u;
           return q8::group(e->gate_type, e->wg + a, e->cnt + a, e->xrow + a, e->xin, n, c, e->ff, e->d, e->xq,
                            e->xqd, e->ga, e->ff, exact, e->by_count, cap, s) &&
                  q8::group(e->up_type, e->wu + a, e->cnt + a, e->xrow + a, e->xin, n, c, e->ff, e->d, e->xq,
                            e->xqd, e->up, e->ff, exact, e->by_count, cap, s);
         }) &&
         ops_swiglu_lane(e->ga, e->up, e->ff, e->lim, e->scale, e->h_rows, e->h, stream);
  if (!fuse_round)
    ok = ok && (fused && e->h_cnt
                    ? q8::round_entries(e->h, e->xrow, e->cnt, e->n, e->max_cnt, e->ff, e->ff, e->hq, e->hqd, s)
                    : q8_round(e->h, e->h_rows, e->ff, e->ff, e->hq, e->hqd, stream));
  return ok;
}

extern "C" bool q8_experts_dn(const Q8Experts* e, void* stream) {
  if (!q8_experts_check(e, false, true)) return false;
  const hipStream_t s = (hipStream_t) stream;
  return q8_experts_each(e, [&](uint32_t a, uint32_t n, uint32_t c, bool exact) {
    return q8::group(e->down_type, e->wd + a, e->cnt + a, e->xrow + a, NULL, n, c, e->d, e->ff, e->hq, e->hqd,
                     e->y, e->d, exact, e->by_count, exact ? e->max_entries : 0u, s);
  });
}

extern "C" bool q8_experts(const Q8Experts* e, void* stream) {
  return q8_experts_check(e, true, true) && q8_experts_gu(e, stream) && q8_experts_dn(e, stream);
}

extern "C" bool q8_group_by_count(uint32_t type, const void* const* w, const int32_t* h_cnt, const int32_t* cnt,
                                  const int32_t* xrow, const int32_t* xin, uint32_t n, uint32_t max_cnt,
                                  uint32_t max_entries, bool by_count, uint32_t rows, uint32_t cols, const int8_t* q,
                                  const float* d, float* y, uint32_t ys, void* stream) {
  if (!q8_takes(type) || !w || !cnt || !xrow || !q || !d || !y || !n || n > MV_MAX_GROUP || !max_cnt ||
      max_cnt > Q8_MAX_TOKENS || !rows || !cols || cols % LANE_Q8_VALUES || ys < rows)
    return false;
  const hipStream_t s = (hipStream_t) stream;
  if (!h_cnt)
    return q8::group(type, w, cnt, xrow, xin, n, max_cnt, rows, cols, q, d, y, ys, true, by_count, max_entries, s);
  bool ok = true;
  for (uint32_t a = 0, z; ok && a < n; a = z) {
    for (z = a + 1; z < n && h_cnt[z] == h_cnt[a];) z++;
    if (h_cnt[a] > 0)
      ok = q8::group(type, w + a, cnt + a, xrow + a, xin, z - a, (uint32_t) h_cnt[a], rows, cols, q, d, y, ys, false,
                     false, 0u, s);
  }
  return ok;
}
