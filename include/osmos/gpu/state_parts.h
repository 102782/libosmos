#ifndef OSMOS_GPU_STATE_PARTS_H
#define OSMOS_GPU_STATE_PARTS_H

/* a sequence's saved state as a family lays it (osmos/model/state_io.h's pieces): its header, then its parts - device
   ranges, in the family's order - then a 64-bit FNV-1a of every byte before it. a family keeps its header and its
   parts' list; the moving and the sum are here (q4x's, q35's) */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "osmos/model/fnv.h"
#include "osmos/model/state_io.h"

#define STATE_PARTS_HASH_MIX1 0x9e3779b97f4a7c15ull
#define STATE_PARTS_HASH_MIX2 0xbf58476d1ce4e5b9ull
#define STATE_PARTS_HASH_MIX3 0x94d049bb133111ebull
#define STATE_PARTS_HASH_BLOCK 32u

/* Streaming 4-way 64-bit FNV-1a checksum (~30+ GB/s vs ~0.5 GB/s byte-wise FNV); chunk-boundary invariant. */
typedef struct StatePartsHash
{
  uint64_t h[4];
  uint8_t tail[STATE_PARTS_HASH_BLOCK];
  uint32_t tail_n;
} StatePartsHash;

static inline void state_parts_hash_init(StatePartsHash *s)
{
  s->h[0] = FNV_SEED;
  s->h[1] = FNV_SEED ^ STATE_PARTS_HASH_MIX1;
  s->h[2] = FNV_SEED ^ STATE_PARTS_HASH_MIX2;
  s->h[3] = FNV_SEED ^ STATE_PARTS_HASH_MIX3;
  s->tail_n = 0;
}

static inline void state_parts_hash_block(StatePartsHash *s, const uint8_t *p)
{
  uint64_t w0, w1, w2, w3;
  memcpy(&w0, p, sizeof w0);
  memcpy(&w1, p + 8, sizeof w1);
  memcpy(&w2, p + 16, sizeof w2);
  memcpy(&w3, p + 24, sizeof w3);
  s->h[0] = (s->h[0] ^ w0) * FNV_PRIME;
  s->h[1] = (s->h[1] ^ w1) * FNV_PRIME;
  s->h[2] = (s->h[2] ^ w2) * FNV_PRIME;
  s->h[3] = (s->h[3] ^ w3) * FNV_PRIME;
}

static inline void state_parts_hash_update(StatePartsHash *s, const void *buf, uint64_t n)
{
  const uint8_t *b = (const uint8_t *)buf;
  if (s->tail_n > 0)
  {
    const uint32_t need = STATE_PARTS_HASH_BLOCK - s->tail_n;
    const uint32_t take = n < need ? (uint32_t)n : need;
    memcpy(s->tail + s->tail_n, b, take);
    s->tail_n += take, b += take, n -= take;
    if (s->tail_n == STATE_PARTS_HASH_BLOCK)
      state_parts_hash_block(s, s->tail), s->tail_n = 0;
  }
  while (n >= STATE_PARTS_HASH_BLOCK)
    state_parts_hash_block(s, b), b += STATE_PARTS_HASH_BLOCK, n -= STATE_PARTS_HASH_BLOCK;
  if (n > 0)
    memcpy(s->tail, b, (size_t)n), s->tail_n = (uint32_t)n;
}

static inline uint64_t state_parts_hash_final(const StatePartsHash *s)
{
  const uint64_t h = ((s->h[0] ^ (s->h[1] * STATE_PARTS_HASH_MIX1)) ^ (s->h[2] * STATE_PARTS_HASH_MIX2)) ^
                     (s->h[3] * STATE_PARTS_HASH_MIX3);
  return fnv(s->tail, s->tail_n, h);
}

static inline uint64_t state_parts_hash(const void *buf, uint64_t n)
{
  StatePartsHash s;
  state_parts_hash_init(&s);
  state_parts_hash_update(&s, buf, n);
  return state_parts_hash_final(&s);
}

typedef struct StatePart
{
  void *dev;
  uint64_t bytes;
  /* optional paged mode (pages != NULL): dev is a physical pool slab [total_pages][page_bytes];
     bytes are streamed sequentially across logical pages 0 .. ceil(bytes / page_bytes) - 1 via pages[pg] */
  const int32_t *pages;
  uint64_t page_bytes;
} StatePart;

static inline StatePart state_part(void *dev, uint64_t bytes)
{
  return (StatePart){.dev = dev, .bytes = bytes, .pages = NULL, .page_bytes = 0};
}

static inline StatePart state_part_paged(void *dev, uint64_t bytes, const int32_t *pages, uint64_t page_bytes)
{
  return (StatePart){.dev = dev, .bytes = bytes, .pages = pages, .page_bytes = page_bytes};
}

/* the string's bytes: the header, the parts, the sum */
uint64_t state_parts_bytes(uint64_t head_bytes, const StatePart *p, int n);
/* the header, the parts (each through a STATE_CHUNK host bounce), the sum, to the sink: NULL, or which step failed.
   drains stream first so pending writes to the parts are visible */
const char *state_parts_save(const void *head, uint64_t head_bytes, const StatePart *p, int n, StateSink sink,
                             void *ctx, void *stream);
/* the parts and the sum from the source, after the caller read and checked its header (head: those bytes, the sum's
   start): NULL, or which step failed - a source or copy, or the sum not the bytes' (the parts then part written: the
   caller empties the sequence). drains stream first so the state is not still being read */
const char *state_parts_load(const void *head, uint64_t head_bytes, const StatePart *p, int n, StateSource src,
                             void *ctx, void *stream);
/* a mark: the parts copied whole into (out) or from (in) a host buffer, in order (a part of no bytes skipped) - NULL,
   or the failed copy. its header and any sum the caller's */
const char *state_parts_to_host(const StatePart *p, int n, uint8_t *out);
const char *state_parts_from_host(const StatePart *p, int n, const uint8_t *in);
/* whole-mark save/load into/from a host buffer: drains stream, copies header + parts + trailing 64-bit FNV-1a sum
   (save), or verifies trailing sum + drains stream + copies parts into device (load). NULL, or which step failed */
const char *state_parts_mark_save(const void *head, uint64_t head_bytes, const StatePart *p, int n, void *out,
                                  uint64_t bytes, void *stream);
const char *state_parts_mark_load(const void *head, uint64_t head_bytes, const StatePart *p, int n, const void *in,
                                  uint64_t bytes, void *stream);

/* a loaded header's checks, every family's - each a rule and its words one place. each NULL, or why: the format and
   model (magic, version, identity); a position within the context; a history's tokens within the vocabulary (the first
   n of t). run before anything is sized from the header */
const char *state_head_check(uint64_t magic, uint64_t want_magic, uint32_t version, uint32_t want_version,
                             uint64_t identity, uint64_t want_identity);
const char *state_pos_check(int64_t pos, uint32_t max_ctx);
const char *state_tokens_check(const int32_t *t, int64_t n, uint32_t vocab);

#endif
