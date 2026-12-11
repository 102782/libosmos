// Shared paged-KV address translation helpers (power-of-two page sizes)
#pragma once
#include <cstdint>

namespace paged {

inline bool is_pow2(uint32_t x) { return x && (x & (x - 1u)) == 0; }
inline uint32_t ctz_u32(uint32_t x) { return x ? (uint32_t) __builtin_ctz(x) : 0u; }

__device__ inline uint64_t phys_row(uint32_t idx, const int32_t* bt, uint32_t shift) {
  return bt ? (((uint64_t) (uint32_t) bt[idx >> shift] << shift) + (idx & ((1u << shift) - 1u))) : (uint64_t) idx;
}

}  // namespace paged
