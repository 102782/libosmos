#include <assert.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "osmos/mem/rowread.h"

#define FILE_BYTES (4u << 20)

static char dir[] = "/tmp/test_rowread_XXXXXX";

static uint8_t byte_at(uint64_t i) { return (uint8_t)((i * 31 + 7) & 255); }
static uint8_t byte_at_b(uint64_t i) { return (uint8_t)((i * 17 + 193) & 255); }

static int file_with(const char *name, uint8_t (*fn)(uint64_t), uint64_t bytes)
{
  char path[512];
  snprintf(path, sizeof path, "%s/%s", dir, name);
  FILE *f = fopen(path, "wb");
  assert(f);
  for (uint64_t i = 0; i < bytes; i++)
    fputc(fn(i), f);
  fclose(f);
  const int fd = open(path, O_RDONLY);
  assert(fd >= 0);
  return fd;
}

static int file(const char *name) { return file_with(name, byte_at, FILE_BYTES); }

static void test_refusals(int fd)
{
  assert(!rowread_create(0) && !rowread_create(ROWREAD_MAX_THREADS + 1));
  rowread_destroy(NULL);
  assert(!rowread(NULL, fd, NULL, 0, 144, NULL));
  Rowread *r = rowread_create(4);
  assert(r && rowread(r, fd, NULL, 0, 144, NULL)); /* no rows: nothing to do */
  rowread_destroy(r);
  printf("  refusals: 0 or too many workers, no reader; no rows nothing to do\n");
}

/* random rows, every one's bytes in its place, for 1 worker and many, call after call (the workers reused) */
static void test_rows(int fd)
{
  enum { N = 20000, BYTES = 144, CALLS = 50 };
  static uint64_t off[N];
  static uint8_t dst[N * BYTES];
  uint64_t s = 0x9e3779b97f4a7c15ull;
  for (int threads = 1; threads <= 64; threads *= 8)
  {
    Rowread *r = rowread_create(threads);
    assert(r);
    for (int call = 0; call < CALLS; call++)
    {
      const uint32_t n = 1 + (uint32_t)((s ^= s << 13, s ^= s >> 7, s ^= s << 17) % N);
      for (uint32_t i = 0; i < n; i++)
        off[i] = (s ^= s << 13, s ^= s >> 7, s ^= s << 17) % (FILE_BYTES - BYTES);
      memset(dst, 0, (size_t)n * BYTES);
      assert(rowread(r, fd, off, n, BYTES, dst));
      for (uint32_t i = 0; i < n; i++)
        for (uint32_t b = 0; b < BYTES; b += 13)
          assert(dst[(uint64_t)i * BYTES + b] == byte_at(off[i] + b));
    }
    rowread_destroy(r);
  }
  printf("  rows: %d calls of up to %d random rows, 1, 8 and 64 workers, every row's bytes in its place\n", 3 * CALLS,
         N);
}

/* many calls of a row or two, 64 workers: the caller reads each itself before most workers wake, so a worker often
   wakes for a batch already done - and must be out of it before the next call's fields are written (a race
   ThreadSanitizer sees, `make tsan`, if they are not) */
static void test_tiny(int fd)
{
  enum { CALLS = 20000, BYTES = 144 };
  Rowread *r = rowread_create(ROWREAD_MAX_THREADS);
  assert(r);
  uint64_t off[2];
  uint8_t dst[2][2 * BYTES];
  for (uint32_t call = 0; call < CALLS; call++)
  {
    const uint32_t n = 1 + call % 2;
    uint8_t *d = dst[call % 2];
    for (uint32_t i = 0; i < n; i++)
      off[i] = ((uint64_t)call * 4099 + i * 977) % (FILE_BYTES - BYTES);
    assert(rowread(r, fd, off, n, BYTES, d));
    for (uint32_t i = 0; i < n; i++)
      assert(d[i * BYTES] == byte_at(off[i]) && d[i * BYTES + BYTES - 1] == byte_at(off[i] + BYTES - 1));
  }
  rowread_destroy(r);
  printf("  tiny: %d calls of a row or two, %d workers, each row in its place\n", CALLS, ROWREAD_MAX_THREADS);
}

/* a row past the file's end comes short: false, the others still read */
static void test_short(int fd)
{
  Rowread *r = rowread_create(8);
  assert(r);
  uint64_t off[64];
  uint8_t dst[64 * 100];
  for (int i = 0; i < 64; i++)
    off[i] = (uint64_t)i * 1000;
  off[17] = FILE_BYTES - 10; /* 10 bytes of 100 */
  assert(!rowread(r, fd, off, 64, 100, dst));
  assert(dst[63 * 100] == byte_at(63000) && dst[0] == byte_at(0));
  off[17] = 17000;
  assert(rowread(r, fd, off, 64, 100, dst)); /* the next call is clean */
  const int dup_fd = dup(fd);
  close(dup_fd);
  assert(!rowread(r, dup_fd, off, 64, 100, dst)); /* a descriptor that is no more */
  rowread_destroy(r);
  printf("  short: a row past the file's end, or a closed file, fails the call; the next is clean\n");
}

/* rowread_start, then the caller's own work, then rowread_wait: every row in its place; a second start while one is
   pending refused, a wait with none pending true; a failed row through the wait; destroyed with a batch pending:
   the batch finished first (its rows written while dst lives) */
static void test_async(int fd)
{
  enum { N = 5000, BYTES = 144 };
  static uint64_t off[N];
  static uint8_t dst[N * BYTES];
  Rowread *r = rowread_create(16);
  assert(r && rowread_wait(r)); /* none pending */
  for (int round = 0; round < 20; round++)
  {
    for (uint32_t i = 0; i < N; i++)
      off[i] = ((uint64_t)(round + 1) * 7919 * i + 13 * round) % (FILE_BYTES - BYTES);
    memset(dst, 0, sizeof dst);
    assert(rowread_start(r, fd, off, N, BYTES, dst));
    assert(!rowread_start(r, fd, off, N, BYTES, dst)); /* one at a time */
    volatile uint64_t spin = 0; /* the caller's own work meanwhile */
    for (int i = 0; i < 100000; i++)
      spin += (uint64_t)i;
    (void)spin;
    assert(rowread_wait(r));
    for (uint32_t i = 0; i < N; i++)
      assert(dst[(uint64_t)i * BYTES] == byte_at(off[i]) && dst[(uint64_t)i * BYTES + BYTES - 1] ==
                                                                   byte_at(off[i] + BYTES - 1));
  }
  off[3] = FILE_BYTES - 10;
  assert(rowread_start(r, fd, off, N, BYTES, dst) && !rowread_wait(r)); /* a short row: the wait says so */
  assert(rowread_wait(r));                                              /* and then none pending */
  rowread_destroy(r);
  /* destroyed at once after a start, before its workers may have woken: every row still read */
  enum { QUICK = 2000, QN = 64 };
  for (int k = 0; k < QUICK; k++)
  {
    Rowread *q = rowread_create(8);
    assert(q);
    for (uint32_t i = 0; i < QN; i++)
      off[i] = ((uint64_t)k * 131 + i * 4093) % (FILE_BYTES - BYTES);
    memset(dst, 0, (size_t)QN * BYTES);
    assert(rowread_start(q, fd, off, QN, BYTES, dst));
    rowread_destroy(q);
    for (uint32_t i = 0; i < QN; i++)
      assert(dst[(uint64_t)i * BYTES + BYTES - 1] == byte_at(off[i] + BYTES - 1));
  }
  printf("  async: start, work, wait - every row in place; one batch at a time; a short row through the wait; "
         "destroyed at once after a start (2,000 times), every row read\n");
}

/* a worker's share: a small batch spread over every reader (decode's 48 rows among 65: one each, not 3 workers' 16),
   a long one at most ROWREAD_TAKE, never 0 */
static void test_take(void)
{
  assert(rowread_take(48, 65) == 1 && rowread_take(1, 65) == 1 && rowread_take(0, 65) == 1);
  assert(rowread_take(130, 65) == 2 && rowread_take(131, 65) == 3);
  assert(rowread_take(98304, 65) == ROWREAD_TAKE && rowread_take(65 * ROWREAD_TAKE, 65) == ROWREAD_TAKE);
  assert(rowread_take(48, 1) == ROWREAD_TAKE && rowread_take(5, 1) == 5 && rowread_take(48, 0) == 1);
  printf("  take: 48 rows among 65 readers one each; 130 two; a long batch %d; one reader all, up to %d\n",
         ROWREAD_TAKE, ROWREAD_TAKE);
}

static void test_cache_refusals(void)
{
  assert(!rowread_create_cached(0, 264, 1ull << 20));
  assert(!rowread_create_cached(ROWREAD_MAX_THREADS + 1, 264, 1ull << 20));
  assert(!rowread_create_cached(4, 0, 1ull << 20)); /* cache requested with 0 row_bytes */
  assert(!rowread_create_cached(4, 264, 128));      /* too small for even 1 set */
  assert(rowread_cache_bytes(NULL) == 0);
  RowreadStats st = {99, 99, 99};
  rowread_stats(NULL, &st);
  assert(st.hits == 0 && st.misses == 0 && st.coalesced == 0);
  Rowread *unc = rowread_create(4);
  assert(unc && rowread_cache_bytes(unc) == 0);
  rowread_stats(unc, &st);
  assert(st.hits == 0 && st.misses == 0 && st.coalesced == 0);
  rowread_destroy(unc);
  Rowread *c = rowread_create_cached(4, 264, 2ull << 20);
  assert(c && rowread_cache_bytes(c) > 0 && rowread_cache_bytes(c) <= (2ull << 20));
  rowread_destroy(c);
  printf("  cache refusals: invalid threads/row_bytes/tiny budget rejected; alloc_bytes bounded\n");
}

static void test_cache_hits_and_eviction(int fd)
{
  enum { BYTES = 264, K = 512, EVICT_N = 8000 };
  static uint64_t off[EVICT_N];
  static uint8_t dst[EVICT_N * BYTES];
  /* 2 MiB cache holds > 7000 rows: K = 512 rows fit easily with 0 evictions */
  Rowread *r = rowread_create_cached(8, BYTES, 2ull << 20);
  assert(r);
  for (uint32_t i = 0; i < K; i++)
    off[i] = (uint64_t)i * 4099 % (FILE_BYTES - BYTES);
  memset(dst, 0, (size_t)K * BYTES);
  assert(rowread(r, fd, off, K, BYTES, dst));
  for (uint32_t i = 0; i < K; i++)
    for (uint32_t b = 0; b < BYTES; b += 11)
      assert(dst[(uint64_t)i * BYTES + b] == byte_at(off[i] + b));
  RowreadStats s1;
  rowread_stats(r, &s1);
  assert(s1.misses == K && s1.hits == 0 && s1.coalesced == 0);

  /* Warm pass over exact same K offsets: 100% cache hits, 0 new misses */
  memset(dst, 0, (size_t)K * BYTES);
  assert(rowread(r, fd, off, K, BYTES, dst));
  for (uint32_t i = 0; i < K; i++)
    for (uint32_t b = 0; b < BYTES; b += 11)
      assert(dst[(uint64_t)i * BYTES + b] == byte_at(off[i] + b));
  RowreadStats s2;
  rowread_stats(r, &s2);
  assert(s2.misses == K && s2.hits == K && s2.coalesced == 0);
  rowread_destroy(r);

  /* Bounded-memory eviction: small 256 KiB cache (~900 slots) streamed with 8000 unique offsets */
  Rowread *small = rowread_create_cached(16, BYTES, 256ull << 10);
  assert(small && rowread_cache_bytes(small) <= (256ull << 10));
  for (uint32_t i = 0; i < EVICT_N; i++)
    off[i] = (uint64_t)i * 499 % (FILE_BYTES - BYTES);
  memset(dst, 0, sizeof dst);
  assert(rowread(small, fd, off, EVICT_N, BYTES, dst));
  for (uint32_t i = 0; i < EVICT_N; i++)
    assert(dst[(uint64_t)i * BYTES] == byte_at(off[i]) &&
           dst[(uint64_t)i * BYTES + BYTES - 1] == byte_at(off[i] + BYTES - 1));
  rowread_destroy(small);
  printf("  cache hits & eviction: 512/512 warm hits, 8000-row overflow byte-exact within 256 KiB\n");
}

/* 4096 rows requesting only 16 distinct offsets across 64 workers: single-flight dedup must issue only 16 misses */
static void test_cache_dedup(int fd)
{
  enum { BYTES = 256, N = 4096, UNIQ = 16 };
  static uint64_t off[N];
  static uint8_t dst[N * BYTES];
  Rowread *r = rowread_create_cached(64, BYTES, 4ull << 20);
  assert(r);
  for (uint32_t i = 0; i < N; i++)
    off[i] = ((uint64_t)(i % UNIQ) * 65537 + 123) % (FILE_BYTES - BYTES);
  memset(dst, 0, sizeof dst);
  assert(rowread(r, fd, off, N, BYTES, dst));
  for (uint32_t i = 0; i < N; i++)
    for (uint32_t b = 0; b < BYTES; b += 17)
      assert(dst[(uint64_t)i * BYTES + b] == byte_at(off[i] + b));
  RowreadStats st;
  rowread_stats(r, &st);
  assert(st.misses == UNIQ && st.hits + st.coalesced == N - UNIQ);
  rowread_destroy(r);
  printf("  cache dedup: %d rows / %d unique across 64 workers -> %llu misses, %llu hits, %llu coalesced\n", N, UNIQ,
         (unsigned long long)st.misses, (unsigned long long)st.hits, (unsigned long long)st.coalesced);
}

/* closed fd fails closed even on warm cache; different file / modified file never serves stale bytes; mismatched
   bytes bypasses cleanly; short/EOF read never pollutes cache */
static void test_cache_safety(int fd)
{
  enum { BYTES = 144, N = 64 };
  uint64_t off[N];
  uint8_t dst[N * BYTES];
  for (uint32_t i = 0; i < N; i++)
    off[i] = (uint64_t)i * 1009;
  Rowread *r = rowread_create_cached(8, BYTES, 1ull << 20);
  assert(r && rowread(r, fd, off, N, BYTES, dst));
  for (uint32_t i = 0; i < N; i++)
    assert(dst[i * BYTES] == byte_at(off[i]));

  /* 1. Closed fd MUST fail even though all N offsets are warm in cache */
  const int dup_fd = dup(fd);
  assert(dup_fd >= 0);
  close(dup_fd);
  assert(!rowread(r, dup_fd, off, N, BYTES, dst));

  /* 2. Different file at exact same offsets MUST return fd2's bytes */
  const int fd2 = file_with("f2.bin", byte_at_b, FILE_BYTES);
  memset(dst, 0, sizeof dst);
  assert(rowread(r, fd2, off, N, BYTES, dst));
  for (uint32_t i = 0; i < N; i++)
    assert(dst[i * BYTES] == byte_at_b(off[i]) && dst[i * BYTES + BYTES - 1] == byte_at_b(off[i] + BYTES - 1));
  close(fd2);

  /* 3. Modified file (size change) at same inode/fd MUST invalidate cache */
  char mpath[512];
  snprintf(mpath, sizeof mpath, "%s/mut.bin", dir);
  {
    FILE *mf = fopen(mpath, "wb");
    assert(mf);
    for (uint64_t i = 0; i < 128000; i++)
      fputc(byte_at(i), mf);
    fclose(mf);
  }
  const int mfd = open(mpath, O_RDONLY);
  assert(mfd >= 0 && rowread(r, mfd, off, N, BYTES, dst));
  for (uint32_t i = 0; i < N; i++)
    assert(dst[i * BYTES] == byte_at(off[i]));
  {
    FILE *mf = fopen(mpath, "r+b"); /* overwrite in place (same inode) and grow size */
    assert(mf);
    for (uint64_t i = 0; i < 131072; i++)
      fputc(byte_at_b(i), mf);
    fclose(mf);
  }
  memset(dst, 0, sizeof dst);
  assert(rowread(r, mfd, off, N, BYTES, dst));
  for (uint32_t i = 0; i < N; i++)
    assert(dst[i * BYTES] == byte_at_b(off[i]));
  close(mfd);

  /* 4. Mismatched row bytes bypasses cache cleanly without corrupting subsequent cached reads */
  uint8_t dst100[N * 100];
  memset(dst100, 0, sizeof dst100);
  assert(rowread(r, fd, off, N, 100, dst100));
  for (uint32_t i = 0; i < N; i++)
    assert(dst100[i * 100] == byte_at(off[i]) && dst100[i * 100 + 99] == byte_at(off[i] + 99));
  assert(rowread(r, fd, off, N, BYTES, dst));
  for (uint32_t i = 0; i < N; i++)
    assert(dst[i * BYTES + BYTES - 1] == byte_at(off[i] + BYTES - 1));

  /* 5. Short/EOF read fails and NEVER caches partial bytes */
  off[7] = FILE_BYTES - 10;
  assert(!rowread(r, fd, off, N, BYTES, dst));
  assert(!rowread(r, fd, off, N, BYTES, dst)); /* still fails on retry */
  off[7] = 7 * 1009;
  assert(rowread(r, fd, off, N, BYTES, dst));
  rowread_destroy(r);
  printf("  cache safety: closed fd, file switch, file mutation, bytes mismatch, EOF non-caching all verified\n");
}

/* 64-worker concurrent Zipf + duplicate + async stress under ASan/TSan */
static void test_cache_stress(int fd)
{
  enum { BYTES = 264, N = 2048, ROUNDS = 80 };
  static uint64_t off[N];
  static uint8_t dst[N * BYTES];
  Rowread *r = rowread_create_cached(64, BYTES, 256ull << 10);
  assert(r);
  uint64_t s = 0x517cc1b727220a95ull;
  for (int rd = 0; rd < ROUNDS; rd++)
  {
    const uint32_t n = 16 + (uint32_t)((s ^= s << 13, s ^= s >> 7, s ^= s << 17) % (N - 16));
    for (uint32_t i = 0; i < n; i++)
    {
      const uint64_t u = (s ^= s << 13, s ^= s >> 7, s ^= s << 17);
      /* 70% hot Zipf-like working set of 64 rows, 30% cold across file */
      off[i] = (u % 10 < 7) ? ((u % 64) * 5113) % (FILE_BYTES - BYTES) : (u % (FILE_BYTES - BYTES));
    }
    memset(dst, 0, (size_t)n * BYTES);
    assert(rowread_start(r, fd, off, n, BYTES, dst));
    assert(rowread_wait(r));
    for (uint32_t i = 0; i < n; i++)
      assert(dst[(uint64_t)i * BYTES] == byte_at(off[i]) &&
             dst[(uint64_t)i * BYTES + BYTES - 1] == byte_at(off[i] + BYTES - 1));
  }
  rowread_destroy(r);
  printf("  cache stress: %d rounds x up to %d rows (70%% hot / 30%% cold), 64 workers, byte-exact\n", ROUNDS, N);
}

int main(void)
{
  printf("[test_rowread] start\n");
  assert(mkdtemp(dir));
  const int fd = file("f.bin");
  test_take();
  test_refusals(fd);
  test_rows(fd);
  test_tiny(fd);
  test_short(fd);
  test_async(fd);
  test_cache_refusals();
  test_cache_hits_and_eviction(fd);
  test_cache_dedup(fd);
  test_cache_safety(fd);
  test_cache_stress(fd);
  close(fd);
  char cmd[600];
  snprintf(cmd, sizeof cmd, "rm -rf %s", dir);
  assert(system(cmd) == 0);
  printf("[test_rowread] ok\n");
  return 0;
}
