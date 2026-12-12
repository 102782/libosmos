// Shared constants and batching helpers for DS4 attention KV/indexer/selection kernels
#pragma once
#include <cstdint>
#include <type_traits>

extern "C" {
#include "osmos/gpu/ops.h"
}

namespace attn_ops {

constexpr int kThreads = 256;
constexpr int kWave = 32;
constexpr int kIxHeads = 32;

// a token's visible compressed rows: those whose ratio positions are all at or before its own
__device__ inline uint32_t visible(const int32_t* pos, uint32_t t, uint32_t ratio) {
  const int32_t p = pos[t];
  return p < 0 ? 0u : (uint32_t) (((uint64_t) p + 1u) / ratio);
}

struct IndexItem {
  OpsIndexRun r;
  uint32_t page_shift;
};

template <uint32_t N>
struct IndexBatch {
  IndexItem r[N];
};

template <typename Fn>
inline bool dispatch_run_batch(uint32_t count, Fn&& fn) {
  return count <= 8 ? fn(std::integral_constant<uint32_t, 8>{})
                    : fn(std::integral_constant<uint32_t, OPS_RUNS_MAX>{});
}

// Masked (GATHER) dot4 indexer entry points in attn_score_dot4.hip (head_dim == 128)
bool index_score_rows_dot4_paged(const float* q, const void* keys, const float* w, const int32_t* pos, uint32_t ratio,
                                 const uint32_t* list, const uint32_t* n_list, uint32_t list_stride, uint32_t block,
                                 uint32_t heads, uint32_t n_tok, float* score, uint32_t stride,
                                 const int32_t* block_table, uint32_t page_rows, void* stream);
bool index_score_rows_dot4_runs(const OpsIndexRun* runs, uint32_t n_runs, uint32_t ratio, uint32_t list_stride,
                                uint32_t block, uint32_t heads, uint32_t stride, void* stream);

}  // namespace attn_ops
