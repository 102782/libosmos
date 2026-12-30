#ifndef ROWREAD_H
#define ROWREAD_H

#include <stdbool.h>
#include <stdint.h>

#ifndef O_PREAD
#define O_PREAD 0 /* device compiles of this header (rowread.c is the host implementation) */
#endif

#define ROWREAD_MAX_THREADS 256
#define ROWREAD_TAKE 16 /* rows a worker takes at a time at most: few trips to the shared counter, a batch's ends even */
/* 128 MiB: empirically derived marginal-gain knee (~30% DS4 / ~52% Qwen4 hit rate, ~1.9 GiB OS page-cache eq.) */
#define ROWREAD_CACHE_DEFAULT (128ull << 20)

typedef struct Rowread Rowread;

typedef struct RowreadStats
{
  uint64_t hits;      /* rows served directly from cache */
  uint64_t misses;    /* unique cache misses fetched via pread */
  uint64_t coalesced; /* simultaneous intra-batch duplicates coalesced onto an in-flight read */
} RowreadStats;

Rowread *rowread_create(int threads);
Rowread *rowread_create_cached(int threads, uint32_t row_bytes, uint64_t cache_bytes);
uint64_t rowread_cache_bytes(const Rowread *r);
void rowread_stats(const Rowread *r, RowreadStats *out);
void rowread_destroy(Rowread *r);

bool rowread(Rowread *r, int fd, const uint64_t *offset, uint32_t n, uint32_t bytes, uint8_t *dst);
bool rowread_start(Rowread *r, int fd, const uint64_t *offset, uint32_t n, uint32_t bytes, uint8_t *dst);
bool rowread_wait(Rowread *r);
uint32_t rowread_take(uint32_t n, int threads);

#endif

/*
Rowread
  many small reads at once (Engram's rows: small, at random places in a file the page cache mostly does not hold,
  each the SSD's latency alone). the workers live for the reader's life; a call hands them its rows and waits for all
  of them.

rowread_create / rowread_create_cached
  `threads` workers (1 to ROWREAD_MAX_THREADS), started now. NULL when one cannot start (those started are stopped).
  rowread_create_cached also owns a bounded 4-way set-associative hot-row cache with single-flight intra-batch dedup
  of at most `cache_bytes` bytes for rows of `row_bytes` bytes (cache_bytes 0: uncached; refuses cache_bytes > 0 with
  row_bytes 0 or too small for one set). Verified per batch via fstat(fd): closed/invalid fds fail closed, file
  identity or mtime/size changes invalidate in O(1), and mismatched `bytes` bypasses cleanly.

rowread_cache_bytes / rowread_stats
  rowread_cache_bytes returns the exact bytes owned by the hot-row cache (0 when uncached or NULL).
  rowread_stats sums cache hits, unique misses, and single-flight coalesced reads across all stripes.

rowread_destroy
  stops and joins the workers. NULL is nothing to do.

rowread
  reads row i (`bytes` at `offset[i]` of `fd`) into dst + i * bytes, for every i < n, the workers taking rows as they
  go; returns once all are read. false if any read failed or came short (the rest still read). one caller at a time
  (the forward's thread): rowread_start then rowread_wait.

rowread_start
  the same batch handed to the workers, and back at once: offset and dst must stay till rowread_wait. false, nothing
  begun, for no reader or a batch still pending (one at a time). no rows: nothing pending.

rowread_take
  the rows a worker takes at a time for a batch of n among `threads` readers: n spread over all of them (a small
  batch's every read in flight at once), at most ROWREAD_TAKE, at least 1.

rowread_wait
  the pending batch done (the caller reads its rows too, rather than only wait); false if any of its reads failed or
  came short. none pending: true. rowread_destroy waits for a pending batch before it stops the workers.
*/
