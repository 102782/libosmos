#pragma once
/* the kept conversations' insides (osmos/serve/slots.h): slots.c the store lifecycle, counters and trims;
   slots_fs.c safe dirfd/openat file I/O, locking and indexing; slots_put.c put, find, stream and flush */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "osmos/model/fnv.h"
#include "osmos/serve/slots.h"

#define FNV_SEED2 0x9e3779b97f4a7c15ull
#define SLOTS_NAME_CAP 48 /* "slot-" + 32 hex digits (128-bit hash) + NUL */
#define SLOTS_META_MAX_TOKENS (1u << 26)
#define SLOTS_STALE_NS (3600ull * 1000000000ull)       /* 1 hour */
#define SLOTS_FUTURE_SKEW_NS (300ull * 1000000000ull)  /* 5 min NTP skew tolerance */

typedef struct Entry
{
  int32_t *tokens;
  uint32_t n;
  uint8_t *state; /* RAM's (NULL: in the folder) */
  uint64_t bytes;
  uint64_t used;            /* when last used (ns, the wall clock: kept in the .meta across runs) */
  char name[SLOTS_NAME_CAP]; /* the folder's files' stem (slot-<hash>), its tokens' hash */
} Entry;

struct Slots
{
  SlotsOptions o;
  char *dir;
  int dirfd;
  int lockfd;
  Entry *e;
  uint32_t n, cap;
  uint32_t n_ram;
  uint64_t ram_bytes, dir_bytes;
  uint64_t evictions;
  uint64_t last_stamp;
  uint64_t tmp_seq;
  int64_t pin; /* entry protected from LRU eviction during conv swap (-1: none) */
};

typedef struct Meta /* a .meta's fixed part; then the tokens (int32 x n), then the FNV-1a of everything before it */
{
  uint64_t magic, identity, bytes, used;
  uint32_t n, pad;
} Meta;

/* slots.c */
bool slots_fail(char *err, const char *why);
uint64_t slots_now_ns(void);
uint64_t slots_stamp(Slots *s);
void slots_name_of(const Slots *s, const int32_t *tokens, uint32_t n, char out[SLOTS_NAME_CAP]);
void slots_drop(Slots *s, uint32_t i);
bool slots_grow(Slots *s);
int64_t slots_lru(const Slots *s, bool dir, int64_t keep);
bool slots_evict_ram_one(Slots *s);
bool slots_to_dir(Slots *s, uint32_t i);
void slots_trim_dir(Slots *s, int64_t keep);
bool slots_trim_ram(Slots *s);

/* slots_fs.c */
bool slots_dir_open(Slots *s, char *err);
void slots_dir_close(Slots *s);
void slots_dir_sync(const Slots *s);
void slots_unlink_entry(const Slots *s, const char *name);
FILE *slots_open_tmp(Slots *s, const char *target, char *tmp, size_t cap);
bool slots_commit_tmp(const Slots *s, FILE *f, const char *tmp, const char *target, bool ok);
bool slots_write_bin(Slots *s, const char *name, const void *buf, uint64_t bytes);
bool slots_write_meta(Slots *s, const Entry *e);
FILE *slots_open_bin_read(const Slots *s, const char *name);
bool slots_index_dir(Slots *s, char *err);
