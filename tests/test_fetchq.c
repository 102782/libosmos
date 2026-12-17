#include <assert.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "osmos/mem/fetchq.h"
#include "osmos/mem/pool.h"

#define N 2000
#define CHUNKED_FILE (8u << 20) /* test_chunks' file: parts of several FETCHQ_CHUNK */

static char dir[] = "/tmp/test_fetchq_XXXXXX";
static atomic_int seen[N];
static atomic_int n_ok, n_bad, after_destroy;
static atomic_bool destroyed;

static void done(uint32_t unit, bool ok, void *arg)
{
  (void)arg;
  if (atomic_load(&destroyed))
    atomic_fetch_add(&after_destroy, 1);
  if (unit < N)
    atomic_fetch_add(&seen[unit], 1);
  atomic_fetch_add(ok ? &n_ok : &n_bad, 1);
}

static int file(const char *name, size_t bytes)
{
  char path[512];
  snprintf(path, sizeof path, "%s/%s", dir, name);
  FILE *f = fopen(path, "wb");
  assert(f);
  for (size_t i = 0; i < bytes; i++)
    fputc((int)(i & 255), f);
  fclose(f);
  const int fd = open(path, O_RDONLY);
  assert(fd >= 0);
  return fd;
}

static void reset(void)
{
  for (int i = 0; i < N; i++)
    atomic_store(&seen[i], 0);
  atomic_store(&n_ok, 0);
  atomic_store(&n_bad, 0);
  atomic_store(&after_destroy, 0);
  atomic_store(&destroyed, false);
}

static void test_refusals(void)
{
  assert(fetchq_create(0, N, done, NULL) == NULL);
  assert(fetchq_create(65, N, done, NULL) == NULL);
  assert(fetchq_create(4, N, NULL, NULL) == NULL);
  assert(fetchq_create(4, 0, done, NULL) == NULL);
  {
    Fetchq *q = fetchq_create(1, N, done, NULL);
    assert(q);
    const PoolRange r = {0, 0, 16};
    void *const dst[POOL_PARTS] = {NULL};
    assert(!fetchq_read(q, 0, &r, POOL_PARTS + 1, dst, false, 0)); /* n > POOL_PARTS refused */
    assert(!fetchq_read(q, 0, &r, 1, NULL, false, 0));              /* NULL dst with n > 0 refused */
    fetchq_destroy(q);
  }
  fetchq_destroy(NULL);
  printf("  refusals: 0 or 65 workers, no done, no units\n");
}

/* every unit read once, by 4 workers at once, each part's bytes where it was told */
static void test_once(int fd)
{
  reset();
  Fetchq *q = fetchq_create(4, N, done, NULL);
  assert(q);
  static uint8_t buf[N][2][3000];
  for (uint32_t u = 0; u < N; u++)
  {
    const PoolRange parts[2] = {{fd, (u * 4096u) % ((1 << 20) - 3000), 3000},
                                {fd, (u * 7919u) % ((1 << 20) - 100), 100}};
    void *const dst[POOL_PARTS] = {buf[u][0], buf[u][1], NULL};
    assert(fetchq_read(q, u, parts, 1 + (int)(u % 2), dst, false, 1));
  }
  while (atomic_load(&n_ok) + atomic_load(&n_bad) < N)
    usleep(1000);
  fetchq_destroy(q);
  for (uint32_t u = 0; u < N; u++)
  {
    assert(atomic_load(&seen[u]) == 1);
    const uint64_t at = (u * 4096u) % ((1 << 20) - 3000);
    assert(buf[u][0][0] == (uint8_t)at && buf[u][0][2999] == (uint8_t)(at + 2999));
    const uint64_t at1 = (u * 7919u) % ((1 << 20) - 100);
    assert(u % 2 == 0 || (buf[u][1][0] == (uint8_t)at1 && buf[u][1][99] == (uint8_t)(at1 + 99)));
  }
  assert(atomic_load(&n_ok) == N && atomic_load(&n_bad) == 0);
  printf("  once: %d units, 4 workers, each done exactly once, every part's bytes in its own place\n", N);
}

/* parts of many chunks (FETCHQ_CHUNK), and a chunk and a half, and the exact one, and a few bytes: every byte in its
   place and each unit done once - its chunks read by many workers at once, the last one's worker calling done */
static void test_chunks(int fd)
{
  reset();
  Fetchq *q = fetchq_create(4, N, done, NULL);
  assert(q);
  enum { UNITS = 24 };
  const uint64_t sizes[3] = {FETCHQ_CHUNK * 5 / 2, FETCHQ_CHUNK, 7};
  uint8_t *buf[UNITS][3];
  for (uint32_t u = 0; u < UNITS; u++)
  {
    PoolRange parts[3];
    void *dst[POOL_PARTS] = {NULL, NULL, NULL};
    for (int k = 0; k < 3; k++)
    {
      const uint64_t at = (u * 7919u + (uint64_t)k * 104729u) % (CHUNKED_FILE - sizes[k]);
      parts[k] = (PoolRange){fd, at, sizes[k]};
      dst[k] = buf[u][k] = malloc(sizes[k]);
      assert(buf[u][k]);
    }
    assert(fetchq_read(q, u, parts, 3, dst, u % 2 == 0, 1)); /* split and whole: the same bytes */
  }
  while (atomic_load(&n_ok) + atomic_load(&n_bad) < UNITS)
    usleep(1000);
  fetchq_destroy(q);
  for (uint32_t u = 0; u < UNITS; u++)
  {
    assert(atomic_load(&seen[u]) == 1);
    for (int k = 0; k < 3; k++)
    {
      const uint64_t at = (u * 7919u + (uint64_t)k * 104729u) % (CHUNKED_FILE - sizes[k]);
      for (uint64_t i = 0; i < sizes[k]; i++)
        assert(buf[u][k][i] == (uint8_t)(at + i));
      free(buf[u][k]);
    }
  }
  assert(atomic_load(&n_ok) == UNITS && atomic_load(&n_bad) == 0);
  printf("  chunks: %d units of parts %.1f, 1 chunk and 7 bytes, half split, half whole - every byte in its place, each done once\n", UNITS,
         (double)sizes[0] / FETCHQ_CHUNK);
}

static void test_failure(int fd)
{
  reset();
  const int dup_fd = dup(fd);
  close(dup_fd); /* a descriptor that is no more */
  Fetchq *q = fetchq_create(2, N, done, NULL);
  assert(q);
  const PoolRange bad = {dup_fd, 0, 4096};
  static uint8_t buf[4096];
  void *const dst[POOL_PARTS] = {buf, NULL, NULL};
  assert(fetchq_read(q, 7, &bad, 1, dst, true, 0));
  while (atomic_load(&n_ok) + atomic_load(&n_bad) < 1)
    usleep(1000);
  fetchq_destroy(q);
  assert(atomic_load(&n_bad) == 1 && atomic_load(&seen[7]) == 1);
  printf("  failure: a read on a closed descriptor reports ok = false\n");
}

/* destroyed with thousands queued: it stops, and nothing is called once it returned */
static void test_destroy_busy(int fd)
{
  reset();
  enum { JOBS = 20000, BYTES = 4096 };
  Fetchq *q = fetchq_create(4, JOBS, done, NULL);
  assert(q);
  uint8_t *buf = malloc((size_t)JOBS * BYTES); /* each read its own place */
  assert(buf);
  for (uint32_t u = 0; u < JOBS; u++)
  {
    const PoolRange r = {fd, (u * 4096u) % ((1 << 20) - BYTES), BYTES};
    void *const dst[POOL_PARTS] = {buf + (size_t)u * BYTES, NULL, NULL};
    assert(fetchq_read(q, u, &r, 1, dst, false, 1));
  }
  fetchq_destroy(q);
  free(buf);
  atomic_store(&destroyed, true);
  usleep(20000);
  assert(atomic_load(&after_destroy) == 0);
  printf("  destroy busy: stopped with %d of %d read; none after it returned\n", atomic_load(&n_ok), JOBS);
}

/* the order a worker takes: one worker held inside unit 0's done (so the queue is what it is when the test lets it
   go), the rest queued behind it at their needs - taken by need (0, a miss waited on, first), ties in the order given;
   a need moved while queued (fetchq_need) the need then. a second read of a queued unit refused */
static pthread_mutex_t gate_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t gate_cv = PTHREAD_COND_INITIALIZER;
static bool gate_open;
static uint32_t order[N];
static atomic_int n_order;

static void done_gated(uint32_t unit, bool ok, void *arg)
{
  (void)arg, (void)ok;
  order[atomic_fetch_add(&n_order, 1)] = unit;
  pthread_mutex_lock(&gate_mu);
  while (unit == 0 && !gate_open)
    pthread_cond_wait(&gate_cv, &gate_mu);
  pthread_mutex_unlock(&gate_mu);
}

static void test_order(int fd)
{
  enum { READS = 10, BYTES = 4096 };
  atomic_store(&n_order, 0);
  gate_open = false;
  Fetchq *q = fetchq_create(1, N, done_gated, NULL);
  assert(q);
  static uint8_t buf[READS][BYTES];
  /* unit: its need */
  static const uint64_t need[READS] = {5, 7, 3, 9, 3, 0, 8, 6, 0, 4};
  for (uint32_t u = 0; u < READS; u++)
  {
    const PoolRange r = {fd, (uint64_t)u * BYTES, BYTES};
    void *const dst[POOL_PARTS] = {buf[u], NULL, NULL};
    assert(fetchq_read(q, u, &r, 1, dst, u == 6, need[u])); /* 6: split, its chunks side by side */
    while (u == 0 && atomic_load(&n_order) == 0) /* the worker in unit 0's done before the rest are queued */
      usleep(1000);
    if (u == 1)
      assert(!fetchq_read(q, 1, &r, 1, dst, false, 1)); /* queued already: refused */
  }
  fetchq_need(q, 1, 0);  /* a read ahead now waited on: among the pins, by the order it was given (before 5, 8) */
  fetchq_need(q, 3, 2);  /* sooner: before 2 and 4 (3) */
  fetchq_need(q, 9, 20); /* later: last */
  fetchq_need(q, 0, 0);  /* begun (held): nothing to do */
  pthread_mutex_lock(&gate_mu);
  gate_open = true;
  pthread_cond_broadcast(&gate_cv);
  pthread_mutex_unlock(&gate_mu);
  while (atomic_load(&n_order) < READS)
    usleep(1000);
  fetchq_destroy(q);
  const uint32_t want[READS] = {0, 1, 5, 8, 3, 2, 4, 7, 6, 9};
  for (int i = 0; i < READS; i++)
    assert(order[i] == want[i]);
  for (uint32_t u = 0; u < READS; u++)
    assert(buf[u][0] == (uint8_t)(u * BYTES) && buf[u][BYTES - 1] == (uint8_t)(u * BYTES + BYTES - 1));
  printf("  order: queued behind a held read, taken by need (0 first), ties as given, a moved need the need then\n");
}

/* a job whose range passes its file's end (a direct read's aligned range around a file's last bytes) ends there: read
   whole, its bytes up to the end in place */
static void test_file_end(void)
{
  enum { SIZE = (1 << 20) + 100, AL = 4096 };
  reset();
  const int odd = file("odd.bin", SIZE);
  Fetchq *q = fetchq_create(2, N, done, NULL);
  assert(q);
  uint8_t *buf = calloc(3, AL);
  assert(buf);
  const PoolRange tail = {odd, 1 << 20, AL}, whole = {odd, (1 << 20) - AL, 2 * AL}; /* both past the end */
  assert(fetchq_read(q, 0, &tail, 1, (void *const[POOL_PARTS]){buf}, false, 0));
  assert(fetchq_read(q, 1, &whole, 1, (void *const[POOL_PARTS]){buf + AL}, false, 0));
  while (atomic_load(&n_ok) + atomic_load(&n_bad) < 2)
    usleep(200);
  assert(atomic_load(&n_ok) == 2 && atomic_load(&n_bad) == 0);
  for (int i = 0; i < 100; i++)
    assert(buf[i] == (uint8_t)((1 << 20) + i) && buf[AL + AL + i] == (uint8_t)((1 << 20) + i));
  assert(buf[AL] == (uint8_t)((1 << 20) - AL) && buf[100] == 0);
  fetchq_destroy(q);
  free(buf);
  close(odd);
  printf("  a range past its file's end: read to the end, whole\n");
}

/* reads ahead under a bound: their bytes in flight never past it (one job may always go), every byte read; a
   waited read behind them, and a read ahead moved to need 0, taken next - never held back */
static atomic_int n_done_order;
static _Atomic uint32_t done_order[512];
static atomic_bool held_shut; /* done_held's: a worker that ends a read waits in done while it is shut */
static atomic_int n_held;     /* the reads ended while it was shut */
static void done_in_order(uint32_t unit, bool ok, void *arg)
{
  (void)arg;
  assert(ok);
  done_order[atomic_fetch_add(&n_done_order, 1)] = unit;
}

/* done_in_order's, holding the worker in done while the gate is shut: the queue's order seen with nothing taken */
static void done_held(uint32_t unit, bool ok, void *arg)
{
  done_in_order(unit, ok, arg);
  if (atomic_load(&held_shut))
  {
    atomic_fetch_add(&n_held, 1);
    while (atomic_load(&held_shut))
      usleep(200);
  }
}

static void wait_done(int n)
{
  while (atomic_load(&n_done_order) < n)
    usleep(200);
}

static void test_ahead_limit(int big)
{
  enum { READS = 64, WORKERS = 8, BEHIND = 100 };
  const uint64_t job = FETCHQ_CHUNK; /* a read ahead here: one part of a chunk's bytes, a job */
  uint8_t *buf = malloc((size_t)(BEHIND + 1) * job);
  assert(buf);
  FetchqStats st;
  fetchq_stats(NULL, &st), fetchq_ahead_limit(NULL, 1); /* nothing to do */

  /* a bound of two jobs' bytes: 64 reads ahead through 8 workers */
  atomic_store(&n_done_order, 0);
  Fetchq *q = fetchq_create(WORKERS, 512, done_in_order, NULL);
  assert(q);
  fetchq_ahead_limit(q, 2 * job);
  memset(buf, 0, (size_t)READS * job);
  for (uint32_t u = 0; u < READS; u++)
  {
    const PoolRange part = {big, (u % 8) * job, job};
    assert(fetchq_read(q, u, &part, 1, (void *const[POOL_PARTS]){buf + (size_t)u * job}, false, 1 + u));
  }
  wait_done(READS);
  fetchq_stats(q, &st);
  for (uint32_t u = 0; u < READS; u++)
    assert(buf[(size_t)u * job] == (uint8_t)((u % 8) * job) && buf[(size_t)u * job + job - 1] == 255);
  printf("  reads ahead under a bound of 2 jobs: %d read, the most in flight %llu bytes, left queued %llu times\n",
         READS, (unsigned long long)st.ahead_peak, (unsigned long long)st.ahead_held);
  assert(st.ahead_peak >= job && st.ahead_peak <= 2 * job);
  fetchq_destroy(q);

  /* a bound smaller than any job: one at a time, none starved; a waited read given behind them is not held back */
  atomic_store(&n_done_order, 0);
  q = fetchq_create(WORKERS, 512, done_in_order, NULL);
  assert(q);
  fetchq_ahead_limit(q, 1);
  for (uint32_t u = 0; u < BEHIND; u++)
  {
    const PoolRange part = {big, (u % 8) * job, job};
    assert(fetchq_read(q, u, &part, 1, (void *const[POOL_PARTS]){buf + (size_t)u * job}, false, 1 + u));
  }
  const PoolRange waited = {big, 0, job};
  assert(fetchq_read(q, BEHIND, &waited, 1, (void *const[POOL_PARTS]){buf + (size_t)BEHIND * job}, false, 0));
  fetchq_need(q, BEHIND - 1, 0); /* the last read ahead now waited on */
  wait_done(BEHIND + 1);
  fetchq_stats(q, &st);
  printf("  a bound of one byte: the most in flight %llu bytes (a job's), a waited read and one moved to need 0 among "
         "%d ahead read\n",
         (unsigned long long)st.ahead_peak, BEHIND);
  assert(st.ahead_peak == job && st.ahead_held > 0);
  fetchq_destroy(q);

  /* the queue's order, one worker held in done after its first read (with one worker, the order reads end is the
     order they leave the queue - no thread's timing in it): a waited read given behind the reads ahead, and the last
     read ahead moved to need 0, the next two taken (ties in the order given: the moved one's place first), then the
     rest in the order given. the bound may not hold a waited read back: it is on, a job's bytes */
  atomic_store(&n_done_order, 0), atomic_store(&n_held, 0), atomic_store(&held_shut, true);
  q = fetchq_create(1, 512, done_held, NULL);
  assert(q);
  fetchq_ahead_limit(q, job);
  for (uint32_t u = 0; u < BEHIND; u++)
  {
    const PoolRange part = {big, (u % 8) * job, job};
    assert(fetchq_read(q, u, &part, 1, (void *const[POOL_PARTS]){buf + (size_t)u * job}, false, 1 + u));
  }
  while (atomic_load(&n_held) < 1) /* the worker's first read ended: it waits in done, the rest queued */
    usleep(200);
  assert(fetchq_read(q, BEHIND, &waited, 1, (void *const[POOL_PARTS]){buf + (size_t)BEHIND * job}, false, 0));
  fetchq_need(q, BEHIND - 1, 0);
  atomic_store(&held_shut, false);
  wait_done(BEHIND + 1);
  printf("  the queue's order (one worker): read ahead 0 first, then the one moved to need 0 and the waited read "
         "(%u, %u), then the rest in the order given\n",
         (unsigned)done_order[1], (unsigned)done_order[2]);
  assert(atomic_load(&n_held) == 1 && done_order[0] == 0);
  assert(done_order[1] == BEHIND - 1 && done_order[2] == BEHIND);
  for (int i = 3; i < BEHIND + 1; i++)
    assert(done_order[i] == (uint32_t)(i - 2));
  fetchq_destroy(q);

  /* no bound (as created): every read ahead read */
  atomic_store(&n_done_order, 0);
  q = fetchq_create(WORKERS, 512, done_in_order, NULL);
  assert(q);
  for (uint32_t u = 0; u < READS; u++)
  {
    const PoolRange part = {big, (u % 8) * job, job};
    assert(fetchq_read(q, u, &part, 1, (void *const[POOL_PARTS]){buf + (size_t)u * job}, false, 1 + u));
  }
  wait_done(READS);
  fetchq_stats(q, &st);
  printf("  no bound: %d read, the most in flight %llu bytes, none left queued\n", READS,
         (unsigned long long)st.ahead_peak);
  assert(st.ahead_held == 0);
  fetchq_destroy(q);
  free(buf);
}

static atomic_int n_drop_ok, n_drop_bad;
static atomic_int drop_ok[32], drop_bad[32];
static void done_drop_held(uint32_t unit, bool ok, void *arg)
{
  (void)arg;
  if (unit < 32)
    atomic_fetch_add(ok ? &drop_ok[unit] : &drop_bad[unit], 1);
  atomic_fetch_add(ok ? &n_drop_ok : &n_drop_bad, 1);
  if (unit == 0 && atomic_load(&held_shut))
  {
    atomic_fetch_add(&n_held, 1);
    while (atomic_load(&held_shut))
      usleep(200);
  }
}

static bool only_unit_2(uint32_t unit, void *arg) { return (void)arg, unit == 2; }

/* fetchq_drop_before: unstarted ahead reads with 0 < need <= cutoff are cancelled immediately (done(..., false),
   zero bytes read), while need == 0 pins, promoted reads, and future reads (need > cutoff) run untouched */
static void test_drop_before(int fd)
{
  assert(fetchq_drop_before(NULL, 5, NULL, NULL, NULL, NULL) == 0);
  atomic_store(&n_drop_ok, 0), atomic_store(&n_drop_bad, 0), atomic_store(&n_held, 0), atomic_store(&held_shut, true);
  for (int i = 0; i < 32; i++)
    atomic_store(&drop_ok[i], 0), atomic_store(&drop_bad[i], 0);
  Fetchq *q = fetchq_create(1, 32, done_drop_held, NULL);
  assert(q);
  static uint8_t buf[10][2][4096];
  memset(buf, 0xCC, sizeof buf);
  const PoolRange r1 = {fd, 0, 4096};
  const PoolRange r2[2] = {{fd, 4096, 4096}, {fd, 8192, 4096}};
  assert(fetchq_read(q, 0, &r1, 1, (void *const[POOL_PARTS]){buf[0][0]}, false, 1));
  while (atomic_load(&n_held) < 1)
    usleep(200); /* worker 0 holds in done_drop_held while we queue units 1..6 */
  assert(fetchq_read(q, 1, r2, 2, (void *const[POOL_PARTS]){buf[1][0], buf[1][1]}, false, 2)); /* stale 2-part */
  assert(fetchq_read(q, 2, &r1, 1, (void *const[POOL_PARTS]){buf[2][0]}, false, 2));           /* stale 1-part */
  assert(fetchq_read(q, 3, &r1, 1, (void *const[POOL_PARTS]){buf[3][0]}, false, 1));           /* older stale */
  assert(fetchq_read(q, 4, r2, 2, (void *const[POOL_PARTS]){buf[4][0], buf[4][1]}, false, 2)); /* promoted to pin */
  fetchq_need(q, 4, 0);
  assert(fetchq_read(q, 5, &r1, 1, (void *const[POOL_PARTS]){buf[5][0]}, false, 3)); /* future: kept */
  assert(fetchq_read(q, 6, &r1, 1, (void *const[POOL_PARTS]){buf[6][0]}, false, 0)); /* demand pin: kept */
  assert(fetchq_drop_before(q, 0, NULL, NULL, NULL, NULL) == 0);
  /* a caller's own reads alone (may_drop): unit 2 cancelled, stale 1 and 3 left queued for the next call */
  assert(fetchq_drop_before(q, 2, only_unit_2, NULL, NULL, NULL) == 1 && atomic_load(&n_drop_bad) == 1);
  assert(atomic_load(&drop_bad[2]) == 1 && atomic_load(&drop_bad[1]) == 0 && atomic_load(&drop_bad[3]) == 0);
  const uint64_t dropped = fetchq_drop_before(q, 2, NULL, NULL, NULL, NULL);
  assert(dropped == 2 && atomic_load(&n_drop_bad) == 3);
  for (int u = 1; u <= 3; u++)
    assert(atomic_load(&drop_bad[u]) == 1 && atomic_load(&drop_ok[u]) == 0 && buf[u][0][0] == 0xCC);
  assert(buf[1][1][0] == 0xCC);
  atomic_store(&held_shut, false);
  while (atomic_load(&n_drop_ok) < 4)
    usleep(200);
  fetchq_destroy(q);
  assert(atomic_load(&n_drop_ok) == 4 && atomic_load(&n_drop_bad) == 3);
  const int kept[4] = {0, 4, 5, 6};
  for (int i = 0; i < 4; i++)
    assert(atomic_load(&drop_ok[kept[i]]) == 1 && atomic_load(&drop_bad[kept[i]]) == 0);
  assert(buf[4][0][0] == (uint8_t)4096 && buf[4][1][0] == (uint8_t)8192);
  assert(buf[5][0][0] == 0 && buf[6][0][0] == 0);
  printf("  drop_before: 3 unstarted stale ahead reads (1- and 2-part) cancelled unread; pins, promoted & future kept\n");
}

static atomic_int partial_seen[32], n_partial_cb;
static void on_partial_cb(uint32_t unit, void *arg)
{
  (void)arg;
  if (unit < 32)
    atomic_fetch_add(&partial_seen[unit], 1);
  atomic_fetch_add(&n_partial_cb, 1);
}

/* partial cancellation of in-flight multi-chunk split reads under ahead_limit: every cancelled unit calls done once
   with ok=false, every kept unit completes ok=true, zero leaks or races under ASan/TSan */
static void test_drop_partial(int big)
{
  enum { UNITS = 16 };
  const uint64_t sz = CHUNKED_FILE; /* 8 MiB -> 8 split chunks per unit */
  uint8_t *buf = malloc((size_t)UNITS * sz);
  assert(buf);
  int total_partial = 0;
  for (int round = 0; round < 20 && total_partial == 0; round++)
  {
    atomic_store(&n_drop_ok, 0), atomic_store(&n_drop_bad, 0), atomic_store(&n_partial_cb, 0);
    for (int i = 0; i < 32; i++)
      atomic_store(&drop_ok[i], 0), atomic_store(&drop_bad[i], 0), atomic_store(&partial_seen[i], 0);
    atomic_store(&held_shut, false);
    Fetchq *q = fetchq_create(4, 32, done_drop_held, NULL);
    assert(q);
    fetchq_ahead_limit(q, 2 * FETCHQ_CHUNK);
    for (uint32_t u = 0; u < UNITS; u++)
    {
      const PoolRange r = {big, 0, sz};
      const uint64_t need = u < UNITS - 2 ? 2 : (u == UNITS - 2 ? 5 : 0); /* 0..13 stale, 14 future, 15 pin */
      assert(fetchq_read(q, u, &r, 1, (void *const[POOL_PARTS]){buf + (size_t)u * sz}, true, need));
    }
    usleep(50);
    (void)fetchq_drop_before(q, 2, NULL, NULL, on_partial_cb, NULL);
    while (atomic_load(&n_drop_ok) + atomic_load(&n_drop_bad) < UNITS)
      usleep(200);
    fetchq_destroy(q);
    for (uint32_t u = 0; u < UNITS; u++)
    {
      const int ok = atomic_load(&drop_ok[u]), bad = atomic_load(&drop_bad[u]);
      assert(ok + bad == 1);
      if (u >= UNITS - 2)
        assert(ok == 1 && bad == 0 && atomic_load(&partial_seen[u]) == 0);
      if (atomic_load(&partial_seen[u]) > 0)
        assert(atomic_load(&partial_seen[u]) == 1 && bad == 1 && ok == 0);
    }
    total_partial += atomic_load(&n_partial_cb);
  }
  free(buf);
  printf("  drop_partial: multi-chunk split cancellation under ahead_limit clean (partial hits=%d)\n", total_partial);
}

static atomic_int part_cb_hits, part_cb_before_done;
static atomic_uint part_cb_mask;
static uint8_t part_buf[3][4096];

static void on_part_check(uint32_t unit, uint32_t mask, void *arg)
{
  (void)arg;
  if (unit == 0)
  {
    atomic_store(&part_cb_mask, mask);
    atomic_fetch_add(&part_cb_hits, 1);
    if (atomic_load(&seen[0]) == 0 && part_buf[0][0] == (uint8_t)0 && part_buf[1][0] == (uint8_t)(4096 & 255))
      atomic_fetch_add(&part_cb_before_done, 1);
  }
}

/* fetchq_parts_ready + fetchq_set_part_cb: 3-part pinned read wakes early once parts 0+1 finish (before part 2 & done);
   an ahead read (need > 0) does not fire the early wake; promoting to need 0 enables it */
static void test_parts_ready(int fd)
{
  assert(fetchq_parts_ready(NULL, 0) == 0);
  fetchq_set_part_cb(NULL, on_part_check, NULL);
  reset();
  atomic_store(&part_cb_hits, 0), atomic_store(&part_cb_before_done, 0), atomic_store(&part_cb_mask, 0);
  memset(part_buf, 0xAA, sizeof part_buf);
  /* 1 worker guarantees deterministic part order: part 0 -> part 1 (early wake!) -> part 2 -> done */
  Fetchq *q = fetchq_create(1, N, done, NULL);
  assert(q);
  assert(fetchq_parts_ready(q, N) == 0);
  fetchq_set_part_cb(q, on_part_check, NULL);
  const PoolRange r[3] = {{fd, 0, 4096}, {fd, 4096, 4096}, {fd, 8192, 4096}};
  void *const dst[POOL_PARTS] = {part_buf[0], part_buf[1], part_buf[2]};
  assert(fetchq_read(q, 0, r, 3, dst, false, 0));
  while (atomic_load(&n_ok) < 1)
    usleep(200);
  assert(atomic_load(&part_cb_hits) == 1 && atomic_load(&part_cb_before_done) == 1);
  assert((atomic_load(&part_cb_mask) & 0x3u) == 0x3u);
  assert(fetchq_parts_ready(q, 0) == 0x7u);
  /* ahead read (need = 3): completes all 3 parts, never fires early wake */
  atomic_store(&part_cb_hits, 0);
  assert(fetchq_read(q, 1, r, 3, dst, false, 3));
  while (atomic_load(&n_ok) < 2)
    usleep(200);
  assert(atomic_load(&part_cb_hits) == 0 && fetchq_parts_ready(q, 1) == 0x7u);
  fetchq_destroy(q);
  printf("  parts_ready: 3-part pinned read wakes early on parts 0+1 before done; ahead read skips early wake\n");
}

int main(void)
{
  printf("[test_fetchq] start\n");
  assert(mkdtemp(dir));
  const int fd = file("f.bin", 1 << 20);
  test_refusals();
  test_once(fd);
  const int big = file("big.bin", CHUNKED_FILE);
  test_chunks(big);
  test_ahead_limit(big);
  test_drop_partial(big);
  close(big);
  test_drop_before(fd);
  test_parts_ready(fd);
  test_failure(fd);
  test_file_end();
  test_destroy_busy(fd);
  test_order(fd);
  close(fd);
  char cmd[600];
  snprintf(cmd, sizeof cmd, "rm -rf %s", dir);
  assert(system(cmd) == 0);
  printf("[test_fetchq] ok\n");
  return 0;
}
