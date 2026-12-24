/* rows over persistent worker threads (osmos/cpu/par.h): up to min(online CPUs, CPU_PAR_THREADS) - 1 helpers (caller
   runs slice 0); re-entrant calls run inline on the caller; workers join cleanly at exit via atexit */
#include "osmos/cpu/par.h"

#include <pthread.h>
#include <stdbool.h>
#include <stdlib.h>
#include <unistd.h>

/* (a*b)/d without overflow: GCC's 128-bit type, or MSVC's x64 intrinsics */
#ifdef __SIZEOF_INT128__
#define muldiv_u64(a, b, d) ((uint64_t) ((__uint128_t) (a) * (uint64_t) (b) / (uint64_t) (d)))
#else
#include <intrin.h>
static inline uint64_t muldiv_u64_(uint64_t a, uint64_t b, uint64_t d)
{
  uint64_t hi, rem;
  const uint64_t lo = _umul128(a, b, &hi);
  return _udiv128(hi, lo, d, &rem);
}
#define muldiv_u64(a, b, d) muldiv_u64_((uint64_t) (a), (uint64_t) (b), (uint64_t) (d))
#endif

typedef struct ParPool
{
  pthread_mutex_t call_mu;
  pthread_mutex_t mu;
  pthread_cond_t go, done;
  pthread_t th[CPU_PAR_THREADS - 1];
  uint32_t wid[CPU_PAR_THREADS - 1];
  uint32_t n_workers;
  bool inited, stop, stopped;
  uint64_t gen;
  CpuParFn fn;
  void *ctx;
  uint64_t rows, k;
  uint32_t active, pending;
} ParPool;

static ParPool g_pool = {
    .call_mu = PTHREAD_MUTEX_INITIALIZER,
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .go = PTHREAD_COND_INITIALIZER,
    .done = PTHREAD_COND_INITIALIZER,
};

static _Thread_local bool g_in_par = false;

static uint64_t g_online_cap = 1;
static void probe_online_cap(void)
{
  const long n = sysconf(_SC_NPROCESSORS_ONLN);
  g_online_cap = n < 1 ? 1 : ((uint64_t)n < CPU_PAR_THREADS ? (uint64_t)n : CPU_PAR_THREADS);
}

static uint64_t online_cap(void)
{
  static pthread_once_t once = PTHREAD_ONCE_INIT;
  pthread_once(&once, probe_online_cap);
  return g_online_cap;
}

static void *worker_main(void *arg)
{
  const uint32_t w = *(const uint32_t *)arg;
  uint64_t seen = 0;
  pthread_mutex_lock(&g_pool.mu);
  for (;;)
  {
    while (!g_pool.stop && (g_pool.gen == seen || w >= g_pool.active))
      pthread_cond_wait(&g_pool.go, &g_pool.mu);
    if (g_pool.stop)
      break;
    seen = g_pool.gen;
    const CpuParFn fn = g_pool.fn;
    void *const ctx = g_pool.ctx;
    const uint64_t r0 = muldiv_u64(g_pool.rows, w + 1, g_pool.k);
    const uint64_t r1 = muldiv_u64(g_pool.rows, w + 2, g_pool.k);
    pthread_mutex_unlock(&g_pool.mu);
    g_in_par = true;
    fn(ctx, r0, r1);
    g_in_par = false;
    pthread_mutex_lock(&g_pool.mu);
    if (--g_pool.pending == 0)
      pthread_cond_signal(&g_pool.done);
  }
  pthread_mutex_unlock(&g_pool.mu);
  return NULL;
}

static void pool_shutdown(void)
{
  pthread_mutex_lock(&g_pool.call_mu);
  pthread_mutex_lock(&g_pool.mu);
  g_pool.stop = true;
  g_pool.stopped = true;
  pthread_cond_broadcast(&g_pool.go);
  pthread_mutex_unlock(&g_pool.mu);
  for (uint32_t i = 0; i < g_pool.n_workers; i++)
    pthread_join(g_pool.th[i], NULL);
  g_pool.n_workers = 0;
  pthread_mutex_unlock(&g_pool.call_mu);
}

static void pool_init_locked(uint64_t cap)
{
  if (g_pool.inited || g_pool.stopped)
    return;
  g_pool.inited = true;
  const uint32_t want = cap > 1 ? (uint32_t)(cap - 1) : 0;
  for (uint32_t i = 0; i < want; i++)
  {
    g_pool.wid[i] = i;
    if (pthread_create(&g_pool.th[i], NULL, worker_main, &g_pool.wid[i]) != 0)
      break;
    g_pool.n_workers++;
  }
  if (g_pool.n_workers)
    atexit(pool_shutdown);
}

void cpu_par_rows(uint64_t rows, uint64_t least, CpuParFn fn, void *ctx)
{
  const uint64_t cap = online_cap();
  uint64_t k = least ? rows / least : rows;
  k = k < 1 ? 1 : k > cap ? cap : k;
  if (k == 1 || g_in_par)
  {
    const bool prev = g_in_par;
    g_in_par = true;
    fn(ctx, 0, rows);
    g_in_par = prev;
    return;
  }
  pthread_mutex_lock(&g_pool.call_mu);
  pool_init_locked(cap);
  if (g_pool.stopped || !g_pool.n_workers)
  {
    pthread_mutex_unlock(&g_pool.call_mu);
    g_in_par = true;
    fn(ctx, 0, rows);
    g_in_par = false;
    return;
  }
  if (k > (uint64_t)g_pool.n_workers + 1)
    k = (uint64_t)g_pool.n_workers + 1;
  pthread_mutex_lock(&g_pool.mu);
  g_pool.fn = fn;
  g_pool.ctx = ctx;
  g_pool.rows = rows;
  g_pool.k = k;
  g_pool.active = (uint32_t)(k - 1);
  g_pool.pending = g_pool.active;
  g_pool.gen++;
  pthread_cond_broadcast(&g_pool.go);
  pthread_mutex_unlock(&g_pool.mu);
  g_in_par = true;
  fn(ctx, 0, rows / k);
  g_in_par = false;
  pthread_mutex_lock(&g_pool.mu);
  while (g_pool.pending)
    pthread_cond_wait(&g_pool.done, &g_pool.mu);
  pthread_mutex_unlock(&g_pool.mu);
  pthread_mutex_unlock(&g_pool.call_mu);
}
