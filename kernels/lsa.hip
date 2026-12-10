// latent sparse attention's read on the GPU (osmos/gpu/lsa_ops.h): src/lsa's lsa_read, list for list. a bucket's
// score its 64 dims in order in double, each product and sum rounded on its own (no fused step: the host's x86 sums
// are unfused) - the host's bits. the top LSA_TOP_P: a radix select over the scores' ordered bits (8 passes of 8, a
// histogram each, its bin chosen on the device: the read never waits for the host), the threshold's ties the
// lowest buckets (one block, in bucket order), the picks sorted
// by score then bucket (a bitonic sort in LDS); their keys gathered in pick order (a block-wide scan), cut at
// LSA_TOP_K; the window and the sinks after
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdlib>

#include "launch.h"
#include "osmos/gpu/lsa_ops.h"
#include "osmos/lsa.h"
#include "osmos/mem/ledger_hip.h"

namespace {

constexpr int kThreads = 1024;
static_assert(LSA_TOP_P == kThreads, "a pick a thread: the sort and the gather one block");
static_assert(LSA_DIM == LSA_BUCKETS, "a scores block spans exactly one LSA block (1 physical page)");

// a double's bits in an order whose ascending is the value's (NaN sinks to 0)
__device__ inline uint64_t ordered(double v) {
  if (isnan(v)) return 0ull;
  const uint64_t u = (uint64_t) __double_as_longlong(v);
  return u >> 63 ? ~u : u | (1ull << 63);
}

__device__ inline uint64_t phys_bucket(uint32_t b, const int32_t* bt) {
  return bt ? (uint64_t) (uint32_t) bt[b / LSA_BUCKETS] * LSA_BUCKETS + (b % LSA_BUCKETS) : (uint64_t) b;
}

// an exclusive scan of v over the block (kThreads = 1024 = 32 waves of 32), 2-barrier wave-prefix scan, total into *total
__device__ uint32_t block_scan(uint32_t v, uint32_t* lds, uint32_t* total) {
  const uint32_t t = threadIdx.x, lane = t & 31u, wave = t >> 5;
  uint32_t s = v;
#pragma unroll
  for (uint32_t o = 1; o < 32; o <<= 1) {
    const uint32_t x = __shfl_up(s, o, 32);
    if (lane >= o) s += x;
  }
  if (lane == 31) lds[wave] = s;
  __syncthreads();
  if (wave == 0) {
    uint32_t ws = lds[lane];
#pragma unroll
    for (uint32_t o = 1; o < 32; o <<= 1) {
      const uint32_t x = __shfl_up(ws, o, 32);
      if (lane >= o) ws += x;
    }
    lds[lane] = ws;
  }
  __syncthreads();
  const uint32_t base = wave ? lds[wave - 1] : 0u;
  *total = lds[31];
  __syncthreads();
  return base + s - v;
}

__device__ inline float bf16_round(float v) {  // to nearest, ties to even (src/lsa's)
  uint32_t u = __float_as_uint(v);
  if ((u & 0x7F800000u) != 0x7F800000u) u += 0x7FFFu + ((u >> 16) & 1u);
  return __uint_as_float(u & 0xFFFF0000u);
}

struct IndexRunDev {
  LsaIndexRun r;
  uint32_t page_shift;
};

template <uint32_t N>
struct IndexBatch {
  IndexRunDev r[N];
};

template <uint32_t N>
__global__ __launch_bounds__(LSA_DIM) void index_runs_kernel(IndexBatch<N> b, uint32_t row_stride, uint32_t kv_heads,
                                                             uint32_t group, uint32_t head_dim, LsaDims dims,
                                                             uint32_t in, const float* __restrict__ W, bool bf16) {
  __shared__ float x[LSA_IN_MAX];
  __shared__ double y[LSA_DIM];
  __shared__ double norm;
  const LsaIndexRun& run = b.r[blockIdx.y].r;
  const uint32_t psh = b.r[blockIdx.y].page_shift;
  const uint32_t t = blockIdx.x, d = threadIdx.x;
  if (t >= run.n) return;
  const uint32_t n0 = dims.hi0 - dims.lo0, free = n0 + (dims.hi1 - dims.lo1);
  const float* row = run.src + (uint64_t) t * row_stride;
  for (uint32_t i = d; i < in; i += LSA_DIM) {
    const uint32_t h = i / free, j = i % free, dim = j < n0 ? dims.lo0 + j : dims.lo1 + (j - n0);
    float v = 0.0f;
    for (uint32_t g = 0; g < group; g++) v += row[(h * group + g) * head_dim + dim];
    x[i] = v;
  }
  __syncthreads();
  double s = 0.0;
  for (uint32_t i = 0; i < in; i++) s = __dadd_rn(s, __dmul_rn((double) x[i], (double) W[(uint64_t) i * LSA_DIM + d]));
  y[d] = s;
  __syncthreads();
  if (d == 0) {
    double n = 0.0;
    for (int k = 0; k < LSA_DIM; k++) n = __dadd_rn(n, __dmul_rn(y[k], y[k]));
    n = sqrt(n);
    norm = n > 1e-12 ? n : 1e-12;
  }
  __syncthreads();
  const float v = (float) (y[d] / norm);
  const uint32_t pos = run.pos0 + t;
  const uint64_t out_row =
      run.block_table
          ? ((uint64_t) (uint32_t) run.block_table[pos >> psh] << psh) + (pos & (run.page_size - 1u))
          : (uint64_t) t;
  run.out[out_row * LSA_DIM + d] = bf16 ? bf16_round(v) : v;
}

template <uint32_t N>
struct ReadBatch {
  LsaReadRun r[N];
};

// exact double-precision bucket scores across m independent LSA reads (blockIdx.y the run)
template <uint32_t N>
__global__ __launch_bounds__(LSA_DIM) void scores_runs_kernel(ReadBatch<N> b, uint64_t* __restrict__ keys,
                                                              uint32_t stride) {
  __shared__ float tile[LSA_DIM][LSA_DIM + 1];
  const LsaReadRun& run = b.r[blockIdx.y];
  uint32_t nb = run.p / LSA_WINDOW * LSA_BUCKETS;
  nb = nb < run.blocks * LSA_BUCKETS ? nb : run.blocks * LSA_BUCKETS;
  const uint32_t t = threadIdx.x, b0 = blockIdx.x * LSA_DIM;
  if (b0 >= nb) return;
  const uint64_t pb0 = run.block_table ? (uint64_t) (uint32_t) run.block_table[blockIdx.x] * LSA_BUCKETS : (uint64_t) b0;
  for (uint32_t i = 0; i < LSA_DIM; i++)
    tile[i][t] = b0 + i < nb ? run.cent[(pb0 + i) * LSA_DIM + t] : 0.0f;
  __syncthreads();
  if (b0 + t >= nb) return;
  double s = 0.0;
  for (int d = 0; d < LSA_DIM; d++) s = __dadd_rn(s, __dmul_rn((double) tile[t][d], (double) run.iq[d]));
  keys[(uint64_t) blockIdx.y * stride + b0 + t] = ordered(s);
}

// per-token exact 64-bit radix select, bitonic sort, and gather across m independent reads (1 block per read):
// gathers surviving candidates into LDS once bin_n <= kCandCap (47.3 KB static LDS <= 48 KB) to eliminate DRAM passes;
// identical picks, tie-breaking (lowest bucket), order, and output list to lsa_read_gpu / host lsa_read
template <uint32_t N>
__global__ __launch_bounds__(kThreads) void select_runs_kernel(ReadBatch<N> b, const uint64_t* __restrict__ keys,
                                                               uint32_t stride) {
  constexpr uint32_t kCandCap = 2816;
  __shared__ uint32_t hist[256], lds[32], sb[kThreads], cb[kCandCap];
  __shared__ uint64_t sk[kThreads], ck[kCandCap];
  __shared__ uint64_t s_prefix;
  __shared__ uint32_t s_want, s_above, s_cand_n, s_bin_n;
  const LsaReadRun& run = b.r[blockIdx.x];
  const uint32_t tid = threadIdx.x, p = run.p;
  const uint32_t win0 = p + 1 > LSA_WINDOW ? p + 1 - LSA_WINDOW : 0;
  uint32_t nb = p / LSA_WINDOW * LSA_BUCKETS;
  nb = nb < run.blocks * LSA_BUCKETS ? nb : run.blocks * LSA_BUCKETS;
  if (nb == 0) {
    sb[tid] = UINT32_MAX;
    __syncthreads();
  } else {
    const uint64_t* key = keys + (uint64_t) blockIdx.x * stride;
    if (nb <= LSA_TOP_P) {
      const uint32_t b_id = tid < nb ? tid : UINT32_MAX;
      sb[tid] = b_id, sk[tid] = b_id != UINT32_MAX ? key[b_id] : 0;
      __syncthreads();
    } else {
      if (tid == 0) s_prefix = 0, s_want = LSA_TOP_P, s_above = 0, s_cand_n = 0, s_bin_n = 0;
      sb[tid] = UINT32_MAX, sk[tid] = 0;
      __syncthreads();
      uint64_t mask = 0;
      bool in_lds = false, done = false;
      for (int shift = 56; shift >= 0; shift -= 8) {
        if (tid < 256) hist[tid] = 0;
        __syncthreads();
        const uint64_t prefix = s_prefix;
        if (!in_lds) {
          for (uint32_t i = tid; i < nb; i += kThreads) {
            const uint64_t k = key[i];
            if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255u], 1u);
          }
        } else {
          const uint32_t cn = s_cand_n;
          for (uint32_t i = tid; i < cn; i += kThreads) {
            const uint64_t k = ck[i];
            if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255u], 1u);
          }
        }
        __syncthreads();
        if (tid == 0) {
          uint32_t above = 0;
          int bin = 255;
          for (; bin > 0 && above + hist[bin] < s_want; bin--) above += hist[bin];
          s_want -= above;
          s_bin_n = hist[bin];
          s_prefix = prefix | ((uint64_t) bin << shift);
        }
        __syncthreads();
        mask |= 255ull << shift;
        if (s_bin_n == s_want) {
          const uint64_t new_prefix = s_prefix;
          if (!in_lds) {
            for (uint32_t i = tid; i < nb; i += kThreads) {
              const uint64_t k = key[i];
              if ((k & mask) >= new_prefix) {
                const uint32_t at = atomicAdd(&s_above, 1u);
                sb[at] = i, sk[at] = k;
              }
            }
          } else {
            const uint32_t cn = s_cand_n;
            for (uint32_t i = tid; i < cn; i += kThreads) {
              const uint64_t k = ck[i];
              if ((k & mask) >= new_prefix) {
                const uint32_t at = atomicAdd(&s_above, 1u);
                sb[at] = cb[i], sk[at] = k;
              }
            }
          }
          __syncthreads();
          done = true;
          break;
        }
        if (!in_lds && shift > 0 && s_bin_n <= kCandCap) {
          const uint64_t new_prefix = s_prefix;
          uint32_t cn = 0;
          for (uint32_t base = 0; base < nb; base += kThreads) {
            const uint32_t b_id = base + tid;
            const uint64_t k = b_id < nb ? key[b_id] : 0;
            const uint64_t km = k & mask;
            const bool gt = b_id < nb && km > new_prefix, eq = b_id < nb && km == new_prefix;
            if (gt) {
              const uint32_t at = atomicAdd(&s_above, 1u);
              sb[at] = b_id, sk[at] = k;
            }
            uint32_t total = 0;
            const uint32_t rank = block_scan(eq ? 1u : 0u, lds, &total);
            if (eq) ck[cn + rank] = k, cb[cn + rank] = b_id;
            cn += total;
          }
          if (tid == 0) s_cand_n = cn;
          __syncthreads();
          in_lds = true;
        }
      }
      if (!done) {
        const uint64_t thr = s_prefix;
        const uint32_t ties = s_want, above_n = LSA_TOP_P - ties;
        uint32_t taken = 0;
        const uint32_t lim = in_lds ? s_cand_n : nb;
        for (uint32_t base = 0; base < lim; base += kThreads) {
          const uint32_t idx = base + tid;
          const uint64_t k = idx < lim ? (in_lds ? ck[idx] : key[idx]) : 0;
          const uint32_t b_id = idx < lim ? (in_lds ? cb[idx] : idx) : UINT32_MAX;
          const bool gt = idx < lim && k > thr, eq = idx < lim && k == thr;
          if (gt) {
            const uint32_t at = atomicAdd(&s_above, 1u);
            sb[at] = b_id, sk[at] = k;
          }
          uint32_t total = 0;
          const uint32_t rank = block_scan(eq ? 1u : 0u, lds, &total);
          if (eq && taken + rank < ties) sb[above_n + taken + rank] = b_id, sk[above_n + taken + rank] = k;
          taken += total;
        }
        __syncthreads();
      }
    }
    for (uint32_t size = 2; size <= kThreads; size <<= 1)
      for (uint32_t j = size >> 1; j > 0; j >>= 1) {
        const uint32_t o = tid ^ j;
        if (o > tid) {
          const bool up = (tid & size) == 0;
          const bool empty_t = sb[tid] == UINT32_MAX, empty_o = sb[o] == UINT32_MAX;
          const bool first = !empty_t && (empty_o || sk[tid] > sk[o] || (sk[tid] == sk[o] && sb[tid] < sb[o]));
          if (first != up) {
            const uint64_t k = sk[tid];
            const uint32_t x = sb[tid];
            sk[tid] = sk[o], sb[tid] = sb[o], sk[o] = k, sb[o] = x;
          }
        }
        __syncthreads();
      }
  }
  const uint32_t pb = sb[tid];
  const uint64_t mb = pb != UINT32_MAX ? phys_bucket(pb, run.block_table) : 0;
  uint32_t mine = 0;
  if (pb != UINT32_MAX)
    for (int k = 0; k < LSA_CAP; k++) {
      const int32_t m = run.members[mb * LSA_CAP + k];
      mine += m >= LSA_SINK && (uint32_t) m < win0;
    }
  uint32_t total = 0;
  uint32_t at = block_scan(mine, lds, &total);
  if (pb != UINT32_MAX)
    for (int k = 0; k < LSA_CAP && at < LSA_TOP_K; k++) {
      const int32_t m = run.members[mb * LSA_CAP + k];
      if (m >= LSA_SINK && (uint32_t) m < win0) run.out[at++] = (uint32_t) m;
    }
  const uint32_t n = total < LSA_TOP_K ? total : LSA_TOP_K;
  const uint32_t win = p + 1 - win0, sinks = LSA_SINK < win0 ? LSA_SINK : win0 < p + 1 ? win0 : p + 1;
  for (uint32_t i = tid; i < win; i += kThreads) run.out[n + i] = win0 + i;
  for (uint32_t i = tid; i < sinks; i += kThreads) run.out[n + win + i] = i;
  if (tid == 0) *run.n = n + win + sinks;
}

template <uint32_t N>
bool launch_index_runs(const LsaIndexRun* runs, uint32_t m, uint32_t row_stride, uint32_t kv_heads, uint32_t group,
                       uint32_t head_dim, const LsaDims& dims, uint32_t in, const float* W, bool bf16, hipStream_t st) {
  IndexBatch<N> b{};
  uint32_t max_n = 0;
  for (uint32_t i = 0; i < m; i++) {
    b.r[i].r = runs[i];
    b.r[i].page_shift = runs[i].block_table ? (uint32_t) __builtin_ctz(runs[i].page_size) : 0u;
    if (runs[i].n > max_n) max_n = runs[i].n;
  }
  index_runs_kernel<N><<<dim3(max_n, m), LSA_DIM, 0, st>>>(b, row_stride, kv_heads, group, head_dim, dims, in, W, bf16);
  return launches::ok();
}

template <uint32_t N>
bool launch_read_runs(const LsaReadRun* runs, uint32_t m, uint64_t* keys, uint32_t stride, hipStream_t st) {
  ReadBatch<N> b{};
  uint32_t max_nb = 0;
  for (uint32_t i = 0; i < m; i++) {
    b.r[i] = runs[i];
    uint32_t nb = b.r[i].p / LSA_WINDOW * LSA_BUCKETS;
    nb = nb < b.r[i].blocks * LSA_BUCKETS ? nb : b.r[i].blocks * LSA_BUCKETS;
    if (nb > max_nb) max_nb = nb;
  }
  if (max_nb) {
    scores_runs_kernel<N><<<dim3((max_nb + LSA_DIM - 1) / LSA_DIM, m), LSA_DIM, 0, st>>>(b, keys, stride);
    if (!launches::ok()) return false;
  }
  select_runs_kernel<N><<<m, kThreads, 0, st>>>(b, keys, stride);
  return launches::ok();
}

}  // namespace

extern "C" bool lsa_index_runs_gpu(const LsaIndexRun* runs, uint32_t n_runs, uint32_t row_stride, uint32_t kv_heads,
                                   uint32_t group, uint32_t head_dim, const LsaDims* dims, const float* W, bool bf16,
                                   void* stream) {
  if (!runs || !n_runs || !W || !group || !dims || dims->lo0 > dims->hi0 || dims->lo1 > dims->hi1 ||
      dims->hi0 > head_dim || dims->hi1 > head_dim || (dims->hi1 > dims->lo1 && dims->lo1 < dims->hi0))
    return false;
  const uint32_t in = kv_heads * ((dims->hi0 - dims->lo0) + (dims->hi1 - dims->lo1));
  if (!in || in > LSA_IN_MAX) return false;
  for (uint32_t r = 0; r < n_runs; r++) {
    if (!runs[r].src || !runs[r].out || !runs[r].n) return false;
    if (runs[r].block_table) {
      if (!runs[r].page_size || (runs[r].page_size & (runs[r].page_size - 1u)) != 0) return false;
    } else if (runs[r].page_size) {
      return false;
    }
  }
  const hipStream_t st = launches::st(stream);
  for (uint32_t r0 = 0; r0 < n_runs; r0 += LSA_RUNS_MAX) {
    const uint32_t m = n_runs - r0 < LSA_RUNS_MAX ? n_runs - r0 : LSA_RUNS_MAX;
    const bool launched =
        m == 1   ? launch_index_runs<1>(runs + r0, m, row_stride, kv_heads, group, head_dim, *dims, in, W, bf16, st)
        : m <= 8 ? launch_index_runs<8>(runs + r0, m, row_stride, kv_heads, group, head_dim, *dims, in, W, bf16, st)
                 : launch_index_runs<LSA_RUNS_MAX>(runs + r0, m, row_stride, kv_heads, group, head_dim, *dims, in, W,
                                                   bf16, st);
    if (!launched) return false;
  }
  return true;
}

extern "C" bool lsa_index_paged_gpu(const float* src, uint32_t n, uint32_t row_stride, uint32_t kv_heads,
                                    uint32_t group, uint32_t head_dim, const LsaDims* dims, const float* W, bool bf16,
                                    float* out, uint32_t pos0, const int32_t* block_table, uint32_t page_size,
                                    void* stream) {
  const LsaIndexRun run = {src, out, n, pos0, block_table, page_size};
  return lsa_index_runs_gpu(&run, 1, row_stride, kv_heads, group, head_dim, dims, W, bf16, stream);
}

extern "C" bool lsa_index_gpu(const float* src, uint32_t n, uint32_t row_stride, uint32_t kv_heads, uint32_t group,
                              uint32_t head_dim, const LsaDims* dims, const float* W, bool bf16, float* out,
                              void* stream) {
  return lsa_index_paged_gpu(src, n, row_stride, kv_heads, group, head_dim, dims, W, bf16, out, 0, nullptr, 0, stream);
}

struct LsaScratch {
  OsmosLedger* ledger;  // borrowed: its buffer counted in it
  uint32_t max;
  uint64_t* key;
};

extern "C" uint64_t* lsa_scratch_keys(LsaScratch* s) { return s ? s->key : nullptr; }

extern "C" LsaScratch* lsa_scratch_create(OsmosLedger* l, uint32_t max_buckets) {
  LsaScratch* s = (LsaScratch*) calloc(1, sizeof *s);
  if (!s) return nullptr;
  s->max = max_buckets, s->ledger = l;
  if (ledger_malloc(l, (void**) &s->key, (max_buckets ? max_buckets : 1) * 8ull) != hipSuccess) {
    lsa_scratch_destroy(s);
    return nullptr;
  }
  return s;
}

extern "C" void lsa_scratch_destroy(LsaScratch* s) {
  if (!s) return;
  if (s->key) (void) ledger_free(s->ledger, s->key);
  free(s);
}

extern "C" bool lsa_read_paged_gpu(const float* iq, uint32_t p, const float* cent, const int32_t* members,
                                   uint32_t blocks, const int32_t* block_table, LsaScratch* s, uint32_t* out,
                                   uint32_t* n, void* stream) {
  if (!s) return false;
  const LsaReadRun run = {iq, cent, members, p, blocks, out, n, block_table};
  return lsa_read_runs_gpu(&run, 1, s->key, 1, s->max, stream);
}

extern "C" bool lsa_read_gpu(const float* iq, uint32_t p, const float* cent, const int32_t* members, uint32_t blocks,
                             LsaScratch* s, uint32_t* out, uint32_t* n, void* stream) {
  return lsa_read_paged_gpu(iq, p, cent, members, blocks, nullptr, s, out, n, stream);
}

extern "C" bool lsa_read_runs_gpu(const LsaReadRun* runs, uint32_t n_runs, uint64_t* keys_scratch, uint32_t cap,
                                  uint32_t max_buckets, void* stream) {
  if (!runs || !n_runs || !keys_scratch || !cap) return false;
  for (uint32_t r = 0; r < n_runs; r++) {
    if (!runs[r].iq || !runs[r].out || !runs[r].n) return false;
    uint64_t nb = (uint64_t) (runs[r].p / LSA_WINDOW) * LSA_BUCKETS;
    const uint64_t bmax = (uint64_t) runs[r].blocks * LSA_BUCKETS;
    if (bmax < nb) nb = bmax;
    if (nb > max_buckets) return false;
    if (nb && (!runs[r].cent || !runs[r].members)) return false;
  }
  const uint32_t step = cap < LSA_RUNS_MAX ? cap : LSA_RUNS_MAX;
  const hipStream_t st = launches::st(stream);
  for (uint32_t r0 = 0; r0 < n_runs; r0 += step) {
    const uint32_t m = n_runs - r0 < step ? n_runs - r0 : step;
    const bool launched = m == 1   ? launch_read_runs<1>(runs + r0, m, keys_scratch, max_buckets, st)
                          : m <= 8 ? launch_read_runs<8>(runs + r0, m, keys_scratch, max_buckets, st)
                                   : launch_read_runs<LSA_RUNS_MAX>(runs + r0, m, keys_scratch, max_buckets, st);
    if (!launched) return false;
  }
  return true;
}

// a prompt's reads in a batch (lsa_read_batch_gpu): the scores of a tile of tokens x buckets (F32, dims in order, a
// product and a sum each rounded: the file's -ffp-contract=off), then a block a token - its top LSA_TOP_P by a radix
// select over the scores' ordered bits (4 passes of 8, histograms in LDS), the ties at the threshold the lowest
// buckets, the picks sorted by (score, then the lower bucket), their keys gathered as gather_kernel's
namespace {

constexpr int kBt = 32, kBb = 64;  // a scores tile: tokens x buckets (256 threads: a thread 2 tokens x 4 buckets)
static_assert(kBb == LSA_BUCKETS, "a batch scores tile spans exactly one LSA block (1 physical page)");

__global__ __launch_bounds__(256) void batch_scores_kernel(const float* __restrict__ iq, uint32_t n, uint32_t p0,
                                                           const float* __restrict__ cent,
                                                           const int32_t* __restrict__ bt, uint32_t blocks,
                                                           uint32_t stride, float* __restrict__ out) {
  __shared__ float qs[kBt][LSA_DIM + 1], cs[kBb][LSA_DIM + 1];
  const uint32_t t0 = blockIdx.y * kBt, b0 = blockIdx.x * kBb, tid = threadIdx.x;
  const uint32_t last = t0 + kBt < n ? t0 + kBt : n;  // the tile's tokens: the visible buckets of its last the most
  uint32_t vis = (p0 + last - 1) / LSA_WINDOW;
  vis = (vis < blocks ? vis : blocks) * LSA_BUCKETS;
  if (b0 >= vis) return;
  const uint64_t pb0 = bt ? (uint64_t) (uint32_t) bt[blockIdx.x] * LSA_BUCKETS : (uint64_t) b0;
  for (uint32_t i = tid; i < kBt * LSA_DIM; i += 256) {
    const uint32_t t = i / LSA_DIM, d = i % LSA_DIM;
    qs[t][d] = t0 + t < n ? iq[(uint64_t) (t0 + t) * LSA_DIM + d] : 0.0f;
  }
  for (uint32_t i = tid; i < kBb * LSA_DIM; i += 256) {
    const uint32_t b = i / LSA_DIM, d = i % LSA_DIM;
    cs[b][d] = b0 + b < vis ? cent[(pb0 + b) * LSA_DIM + d] : 0.0f;
  }
  __syncthreads();
  const uint32_t tx = tid % 16, ty = tid / 16;
  float acc[2][4] = {};
  for (int d = 0; d < LSA_DIM; d++)
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
      for (int j = 0; j < 4; j++) acc[i][j] = acc[i][j] + cs[tx * 4 + j][d] * qs[ty * 2 + i][d];
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const uint32_t t = t0 + ty * 2 + i;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const uint32_t b = b0 + tx * 4 + j;
      if (t < n && b < vis) out[(uint64_t) t * stride + b] = acc[i][j];
    }
  }
}

// a float's bits in an order whose ascending is the value's (NaN sinks to 0)
__device__ inline uint32_t ordered32(float v) {
  if (isnan(v)) return 0u;
  const uint32_t u = __float_as_uint(v);
  return u & 0x80000000u ? ~u : u | 0x80000000u;
}

__global__ __launch_bounds__(kThreads) void batch_select_kernel(const float* __restrict__ sc, uint32_t stride,
                                                                uint32_t n, uint32_t p0, uint32_t blocks,
                                                                const int32_t* __restrict__ members,
                                                                const int32_t* __restrict__ bt,
                                                                uint32_t* __restrict__ lists,
                                                                int32_t* __restrict__ counts) {
  constexpr uint32_t kCandCap32 = 4096;  // 4096 * 8 = 32 KB + ~9.4 KB = 42.1 KB <= 48 KB static LDS
  __shared__ uint32_t hist[256], lds[32], ck[kCandCap32], cb[kCandCap32];
  __shared__ uint64_t key[kThreads];
  __shared__ uint32_t s_prefix, s_want, s_above, s_cand_n, s_bin_n;
  const uint32_t t = blockIdx.x, tid = threadIdx.x, p = p0 + t;
  const float* row = sc + (uint64_t) t * stride;
  const uint32_t win0 = p + 1 > LSA_WINDOW ? p + 1 - LSA_WINDOW : 0;
  uint32_t nb = p / LSA_WINDOW;
  nb = (nb < blocks ? nb : blocks) * LSA_BUCKETS;
  // the threshold: the LSA_TOP_P-th largest key, a byte at a time from the top (gathers into LDS once <= kCandCap32)
  if (tid == 0) s_prefix = 0, s_want = LSA_TOP_P, s_above = 0, s_cand_n = 0, s_bin_n = 0;
  key[tid] = ~0ull;
  __syncthreads();
  const bool all = nb <= LSA_TOP_P;
  if (all) {
    if (tid < nb) {
      const uint32_t k = ordered32(row[tid]);
      key[tid] = ((uint64_t) (~k) << 32) | tid;
    }
    __syncthreads();
  } else {
    uint32_t mask = 0;
    bool in_lds = false, done = false;
    for (int shift = 24; shift >= 0; shift -= 8) {
      if (tid < 256) hist[tid] = 0;
      __syncthreads();
      const uint32_t prefix = s_prefix;
      if (!in_lds) {
        for (uint32_t b = tid; b < nb; b += kThreads) {
          const uint32_t k = ordered32(row[b]);
          if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255], 1u);
        }
      } else {
        const uint32_t cn = s_cand_n;
        for (uint32_t i = tid; i < cn; i += kThreads) {
          const uint32_t k = ck[i];
          if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255], 1u);
        }
      }
      __syncthreads();
      if (tid == 0) {
        uint32_t want = s_want, d = 255;
        for (;; d--) {
          if (hist[d] >= want || d == 0) break;
          want -= hist[d];
        }
        s_prefix = prefix | (d << shift), s_want = want, s_bin_n = hist[d];
      }
      __syncthreads();
      mask |= 255u << shift;
      if (s_bin_n == s_want) {
        const uint32_t new_prefix = s_prefix;
        if (!in_lds) {
          for (uint32_t b = tid; b < nb; b += kThreads) {
            const uint32_t k = ordered32(row[b]);
            if ((k & mask) >= new_prefix) {
              const uint32_t at = atomicAdd(&s_above, 1u);
              key[at] = ((uint64_t) (~k) << 32) | b;
            }
          }
        } else {
          const uint32_t cn = s_cand_n;
          for (uint32_t i = tid; i < cn; i += kThreads) {
            const uint32_t k = ck[i];
            if ((k & mask) >= new_prefix) {
              const uint32_t at = atomicAdd(&s_above, 1u);
              key[at] = ((uint64_t) (~k) << 32) | cb[i];
            }
          }
        }
        __syncthreads();
        done = true;
        break;
      }
      if (!in_lds && shift > 0 && s_bin_n <= kCandCap32) {
        const uint32_t new_prefix = s_prefix;
        uint32_t cn = 0;
        for (uint32_t base = 0; base < nb; base += kThreads) {
          const uint32_t b = base + tid;
          const uint32_t k = b < nb ? ordered32(row[b]) : 0;
          const uint32_t km = k & mask;
          const bool gt = b < nb && km > new_prefix, eq = b < nb && km == new_prefix;
          if (gt) {
            const uint32_t at = atomicAdd(&s_above, 1u);
            key[at] = ((uint64_t) (~k) << 32) | b;
          }
          uint32_t total = 0;
          const uint32_t r = block_scan(eq ? 1u : 0u, lds, &total);
          if (eq) ck[cn + r] = k, cb[cn + r] = b;
          cn += total;
        }
        if (tid == 0) s_cand_n = cn;
        __syncthreads();
        in_lds = true;
      }
    }
    if (!done) {
      const uint32_t thr = s_prefix, ties = s_want, above_n = LSA_TOP_P - ties;
      uint32_t taken = 0;
      const uint32_t lim = in_lds ? s_cand_n : nb;
      for (uint32_t base = 0; base < lim; base += kThreads) {
        const uint32_t idx = base + tid;
        const uint32_t k = idx < lim ? (in_lds ? ck[idx] : ordered32(row[idx])) : 0;
        const uint32_t b = idx < lim ? (in_lds ? cb[idx] : idx) : 0;
        const bool gt = idx < lim && k > thr, eq = idx < lim && k == thr;
        if (gt) {
          const uint32_t at = atomicAdd(&s_above, 1u);
          key[at] = ((uint64_t) (~k) << 32) | b;  // ascending: score descending, then the lower bucket
        }
        uint32_t total = 0;
        const uint32_t r = block_scan(eq ? 1u : 0u, lds, &total);
        if (eq && taken + r < ties) key[above_n + taken + r] = ((uint64_t) (~k) << 32) | b;
        taken += total;
      }
      __syncthreads();
    }
  }
  // sort ascending (bitonic, kThreads in LDS; the empties ~0 last)
  for (uint32_t size = 2; size <= kThreads; size <<= 1)
    for (uint32_t j = size >> 1; j > 0; j >>= 1) {
      const uint32_t o = tid ^ j;
      if (o > tid) {
        const bool up = (tid & size) == 0;
        if ((key[tid] > key[o]) == up) {
          const uint64_t x = key[tid];
          key[tid] = key[o], key[o] = x;
        }
      }
      __syncthreads();
    }
  // gather: a pick's keys (from LSA_SINK on, before the window) at its place in pick order, the first LSA_TOP_K
  const uint32_t pb = key[tid] == ~0ull ? UINT32_MAX : (uint32_t) key[tid];
  const uint64_t mb = pb != UINT32_MAX ? phys_bucket(pb, bt) : 0;
  uint32_t* out = lists + (uint64_t) t * LSA_READ_MAX;
  uint32_t mine = 0;
  if (pb != UINT32_MAX)
    for (int k = 0; k < LSA_CAP; k++) {
      const int32_t m = members[mb * LSA_CAP + k];
      mine += m >= LSA_SINK && (uint32_t) m < win0;
    }
  uint32_t total;
  uint32_t at = block_scan(mine, lds, &total);
  if (pb != UINT32_MAX)
    for (int k = 0; k < LSA_CAP && at < LSA_TOP_K; k++) {
      const int32_t m = members[mb * LSA_CAP + k];
      if (m >= LSA_SINK && (uint32_t) m < win0) out[at++] = (uint32_t) m;
    }
  const uint32_t nk = total < LSA_TOP_K ? total : LSA_TOP_K;
  const uint32_t win = p + 1 - win0, sinks = LSA_SINK < win0 ? LSA_SINK : win0 < p + 1 ? win0 : p + 1;
  for (uint32_t i = tid; i < win; i += kThreads) out[nk + i] = win0 + i;
  for (uint32_t i = tid; i < sinks; i += kThreads) out[nk + win + i] = i;
  if (tid == 0) counts[t] = (int32_t) (nk + win + sinks);
}

}  // namespace

extern "C" uint64_t lsa_batch_scratch(uint32_t n_sub, uint32_t max_buckets) {
  return (uint64_t) n_sub * (max_buckets ? max_buckets : 1);
}

extern "C" bool lsa_read_batch_paged_gpu(const float* iq, uint32_t n, uint32_t p0, const float* cent,
                                         const int32_t* members, uint32_t blocks, const int32_t* block_table,
                                         float* scratch, uint32_t n_sub, uint32_t max_buckets, uint32_t* lists,
                                         int32_t* counts, void* stream) {
  const uint32_t max_m = n < n_sub ? n : n_sub;
  if (!iq || !n || !scratch || !n_sub || !lists || !counts || (blocks && (!cent || !members)) ||
      (uint64_t) blocks * LSA_BUCKETS > max_buckets || (uint64_t) p0 + n - 1 > UINT32_MAX ||
      (max_m + kBt - 1) / kBt > launches::kMaxGridY)
    return false;
  const hipStream_t st = (hipStream_t) stream;
  const uint32_t stride = max_buckets ? max_buckets : 1;
  for (uint32_t t0 = 0; t0 < n; t0 += n_sub) {
    const uint32_t m = n - t0 < n_sub ? n - t0 : n_sub, p = p0 + t0;
    uint32_t vis = (p + m - 1) / LSA_WINDOW;
    vis = (vis < blocks ? vis : blocks) * LSA_BUCKETS;
    if (vis) {
      batch_scores_kernel<<<dim3((vis + kBb - 1) / kBb, (m + kBt - 1) / kBt), 256, 0, st>>>(
          iq + (uint64_t) t0 * LSA_DIM, m, p, cent, block_table, blocks, stride, scratch);
      if (!launches::ok()) return false;
    }
    batch_select_kernel<<<m, kThreads, 0, st>>>(scratch, stride, m, p, blocks, members, block_table,
                                                lists + (uint64_t) t0 * LSA_READ_MAX, counts + t0);
    if (!launches::ok()) return false;
  }
  return true;
}

extern "C" bool lsa_read_batch_gpu(const float* iq, uint32_t n, uint32_t p0, const float* cent, const int32_t* members,
                                   uint32_t blocks, float* scratch, uint32_t n_sub, uint32_t max_buckets,
                                   uint32_t* lists, int32_t* counts, void* stream) {
  return lsa_read_batch_paged_gpu(iq, n, p0, cent, members, blocks, nullptr, scratch, n_sub, max_buckets, lists, counts,
                                  stream);
}
