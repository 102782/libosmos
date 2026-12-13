// DS4 attention KV compressor & row scatter kernels (ops_compress*, ops_put_rows*)
#include <cmath>
#include <cstdint>

#include <hip/hip_runtime.h>
#include "port.h"

#include "attn_common.h"
#include "launch.h"
#include "paged.h"

extern "C" {
#include "osmos/gpu/kvfmt.h"
#include "osmos/gpu/ops.h"
}

namespace {

using attn_ops::dispatch_run_batch;
using attn_ops::kThreads;
using launches::ok;
using launches::st;
using paged::ctz_u32;
using paged::is_pow2;
using paged::phys_row;

// a token that completes a compressed row (its position + 1 a multiple of ratio): the row from the ratio positions
// ending at it (ring row position % slots of kvc and sc), out[t] = sum over them of kvc * softmax(sc), the softmax a
// value at a time; any other token's out[t] zeros
__device__ inline void compress_tok(const float* kvc, const float* sc, uint32_t slots, const int32_t* pos,
                                    uint32_t ratio, uint32_t dim, uint32_t t, float* out) {
  const uint32_t d = blockIdx.x * kThreads + threadIdx.x;
  if (d >= dim) return;
  const int32_t p = pos[t];
  float* o = out + (uint64_t) t * dim + d;
  if (p < 0 || (uint64_t) p + 1u < ratio || (((uint64_t) p + 1u) % ratio)) {
    *o = 0;
    return;
  }
  auto at = [&](const float* x, uint32_t j) {
    return x[(uint64_t) (((uint64_t) p + 1u - ratio + j) % slots) * dim + d];
  };
  float m = -INFINITY;
  for (uint32_t j = 0; j < ratio; j++) m = fmaxf(m, at(sc, j));
  float e[OPS_MAX_RATIO], s = 0;
  for (uint32_t j = 0; j < ratio; j++) s += (e[j] = expf(at(sc, j) - m));
  float v = 0;
  for (uint32_t j = 0; j < ratio; j++) v += at(kvc, j) * (e[j] / s);
  *o = v;
}

__global__ void compress_kernel(const float* kvc, const float* sc, uint32_t slots, const int32_t* pos, uint32_t ratio,
                                uint32_t dim, uint32_t n_tok, float* out) {
  for (uint32_t t = blockIdx.y; t < n_tok; t += gridDim.y) compress_tok(kvc, sc, slots, pos, ratio, dim, t, out);
}

template <uint32_t N>
struct CompressBatch {
  OpsCompressRun r[N];
};

template <uint32_t N>
__global__ void compress_runs_kernel(CompressBatch<N> b, uint32_t slots, uint32_t ratio, uint32_t dim) {
  const OpsCompressRun& run = b.r[blockIdx.z];
  for (uint32_t t = blockIdx.y; t < run.n_tok; t += gridDim.y)
    compress_tok(run.kvc, run.sc, slots, run.pos, ratio, dim, t, run.out);
}

// token t's row into dst: every 1, at row pos % slots; every r, only a token completing a row of r, at row
// ((pos + 1) / r - 1) % slots (or paged physical row via block_table when block_table != nullptr)
// a row's 4-byte words (F32 values, or a packed row's bytes: kvfmt.h's rows are whole words)
__device__ inline void put_rows_tok(uint32_t* dst, uint32_t slots, const int32_t* block_table, uint32_t page_shift,
                                    const uint32_t* src, const int32_t* pos, uint32_t every, uint32_t dim, uint32_t t) {
  const int32_t p = pos[t];
  if (p < 0) return;
  const uint64_t p1 = (uint64_t) p + 1u;
  if (p1 % every) return;
  const uint64_t logical = p1 / every - 1u;
  const uint64_t row = block_table ? phys_row((uint32_t) logical, block_table, page_shift) : (logical % slots);
  for (uint32_t d = blockIdx.x * kThreads + threadIdx.x; d < dim; d += gridDim.x * kThreads)
    dst[row * dim + d] = src[(uint64_t) t * dim + d];
}

__global__ void put_rows_kernel(uint32_t* dst, uint32_t slots, const int32_t* block_table, uint32_t page_shift,
                                const uint32_t* src, const int32_t* pos, uint32_t every, uint32_t dim, uint32_t n_tok) {
  for (uint32_t t = blockIdx.y; t < n_tok; t += gridDim.y)
    put_rows_tok(dst, slots, block_table, page_shift, src, pos, every, dim, t);
}

struct PutItem {
  OpsPutRun r;
  uint32_t page_shift;
};

template <uint32_t N>
struct PutBatch {
  PutItem r[N];
};

template <uint32_t N>
__global__ void put_rows_runs_kernel(PutBatch<N> b, uint32_t slots, uint32_t every, uint32_t dim) {
  const PutItem& item = b.r[blockIdx.z];
  const OpsPutRun& run = item.r;
  for (uint32_t t = blockIdx.y; t < run.n_tok; t += gridDim.y)
    put_rows_tok((uint32_t*) run.dst, slots, run.block_table, item.page_shift, (const uint32_t*) run.src, run.pos,
                 every, dim, t);
}

}  // namespace

extern "C" bool ops_compress(const float* kvc, const float* sc, uint32_t slots, const int32_t* pos, uint32_t ratio,
                             uint32_t dim, uint32_t n_tok, float* out, void* stream) {
  if (!kvc || !sc || !pos || !out || !ratio || ratio > OPS_MAX_RATIO || slots < ratio || !dim || !n_tok) return false;
  const uint64_t gx = ((uint64_t) dim + kThreads - 1u) / kThreads;
  if (gx > 0xffffffffull) return false;
  compress_kernel<<<dim3((uint32_t) gx, launches::grid_y(n_tok)), kThreads, 0, st(stream)>>>(
      kvc, sc, slots, pos, ratio, dim, n_tok, out);
  return ok();
}

extern "C" bool ops_compress_runs(const OpsCompressRun* runs, uint32_t n_runs, uint32_t slots, uint32_t ratio,
                                  uint32_t dim, void* stream) {
  if (!runs || !n_runs || !ratio || ratio > OPS_MAX_RATIO || slots < ratio || !dim) return false;
  for (uint32_t i = 0; i < n_runs; i++)
    if (!runs[i].kvc || !runs[i].sc || !runs[i].pos || !runs[i].out || !runs[i].n_tok) return false;
  if (n_runs == 1)
    return ops_compress(runs[0].kvc, runs[0].sc, slots, runs[0].pos, ratio, dim, runs[0].n_tok, runs[0].out, stream);
  const hipStream_t ss = st(stream);
  const uint64_t gx = ((uint64_t) dim + kThreads - 1u) / kThreads;
  if (gx > 0xffffffffull) return false;
  for (uint32_t a = 0; a < n_runs; a += OPS_RUNS_MAX) {
    const uint32_t c = n_runs - a < OPS_RUNS_MAX ? n_runs - a : OPS_RUNS_MAX;
    uint32_t max_tok = 0;
    for (uint32_t i = 0; i < c; i++)
      if (runs[a + i].n_tok > max_tok) max_tok = runs[a + i].n_tok;
    const bool r = dispatch_run_batch(c, [&](auto NTag) {
      constexpr uint32_t N = decltype(NTag)::value;
      CompressBatch<N> b{};
      for (uint32_t i = 0; i < c; i++) b.r[i] = runs[a + i];
      compress_runs_kernel<N><<<dim3((uint32_t) gx, launches::grid_y(max_tok), c), kThreads, 0, ss>>>(b, slots, ratio, dim);
      return ok();
    });
    if (!r) return false;
  }
  return true;
}

extern "C" bool ops_put_rows(void* dst, uint32_t slots, const void* src, const int32_t* pos, uint32_t every,
                             uint32_t fmt, uint32_t vals, uint32_t n_tok, void* stream) {
  if (!dst || !src || !pos || !slots || !every || !vals || !n_tok || fmt > KV_FP4_POW2 ||
      vals % kv_block((KvFmt) fmt))
    return false;
  const uint64_t row_bytes = kv_row_bytes((KvFmt) fmt, vals);
  if (row_bytes % 4 || row_bytes / 4 > 0xffffffffull) return false;
  const uint32_t dim = (uint32_t) (row_bytes / 4);
  const uint64_t gx = ((uint64_t) dim + kThreads - 1u) / kThreads;
  if (gx > 0xffffffffull) return false;
  put_rows_kernel<<<dim3((uint32_t) gx, launches::grid_y(n_tok)), kThreads, 0, st(stream)>>>(
      (uint32_t*) dst, slots, nullptr, 0, (const uint32_t*) src, pos, every, dim, n_tok);
  return ok();
}

extern "C" bool ops_put_rows_paged(void* dst, const int32_t* block_table, uint32_t page_rows, const void* src,
                                   const int32_t* pos, uint32_t every, uint32_t fmt, uint32_t vals, uint32_t n_tok,
                                   void* stream) {
  if (!dst || !block_table || !is_pow2(page_rows) || !src || !pos || !every || !vals || !n_tok || fmt > KV_FP4_POW2 ||
      vals % kv_block((KvFmt) fmt))
    return false;
  const uint64_t row_bytes = kv_row_bytes((KvFmt) fmt, vals);
  if (row_bytes % 4 || row_bytes / 4 > 0xffffffffull) return false;
  const uint32_t dim = (uint32_t) (row_bytes / 4);
  const uint64_t gx = ((uint64_t) dim + kThreads - 1u) / kThreads;
  if (gx > 0xffffffffull) return false;
  put_rows_kernel<<<dim3((uint32_t) gx, launches::grid_y(n_tok)), kThreads, 0, st(stream)>>>(
      (uint32_t*) dst, 0, block_table, ctz_u32(page_rows), (const uint32_t*) src, pos, every, dim, n_tok);
  return ok();
}

extern "C" bool ops_put_rows_runs(const OpsPutRun* runs, uint32_t n_runs, uint32_t slots, uint32_t every, uint32_t fmt,
                                  uint32_t vals, void* stream) {
  if (!runs || !n_runs || !every || !vals || fmt > KV_FP4_POW2 || vals % kv_block((KvFmt) fmt)) return false;
  const uint64_t row_bytes = kv_row_bytes((KvFmt) fmt, vals);
  if (row_bytes % 4 || row_bytes / 4 > 0xffffffffull) return false;
  for (uint32_t i = 0; i < n_runs; i++)
    if (!runs[i].dst || !runs[i].src || !runs[i].pos || !runs[i].n_tok ||
        (runs[i].block_table ? (slots || !is_pow2(runs[i].page_rows)) : !slots))
      return false;
  if (n_runs == 1)
    return runs[0].block_table
               ? ops_put_rows_paged(runs[0].dst, runs[0].block_table, runs[0].page_rows, runs[0].src, runs[0].pos,
                                    every, fmt, vals, runs[0].n_tok, stream)
               : ops_put_rows(runs[0].dst, slots, runs[0].src, runs[0].pos, every, fmt, vals, runs[0].n_tok, stream);
  const uint32_t dim = (uint32_t) (row_bytes / 4);
  const uint64_t gx = ((uint64_t) dim + kThreads - 1u) / kThreads;
  if (gx > 0xffffffffull) return false;
  const hipStream_t ss = st(stream);
  for (uint32_t a = 0; a < n_runs; a += OPS_RUNS_MAX) {
    const uint32_t c = n_runs - a < OPS_RUNS_MAX ? n_runs - a : OPS_RUNS_MAX;
    uint32_t max_tok = 0;
    for (uint32_t i = 0; i < c; i++)
      if (runs[a + i].n_tok > max_tok) max_tok = runs[a + i].n_tok;
    const bool r = dispatch_run_batch(c, [&](auto NTag) {
      constexpr uint32_t N = decltype(NTag)::value;
      PutBatch<N> b{};
      for (uint32_t i = 0; i < c; i++)
        b.r[i] = {runs[a + i], runs[a + i].block_table ? ctz_u32(runs[a + i].page_rows) : 0u};
      put_rows_runs_kernel<N><<<dim3((uint32_t) gx, launches::grid_y(max_tok), c), kThreads, 0, ss>>>(b, slots, every, dim);
      return ok();
    });
    if (!r) return false;
  }
  return true;
}
