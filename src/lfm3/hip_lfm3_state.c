/* LFM3 sequence state & checksummed lightweight mark serialization (osmos/lfm3/forward.h) */
#include <string.h>

#include "lfm3_impl.h"
#include "osmos/err.h"
#include "osmos/gpu/state_parts.h"
#include "osmos/model/fnv.h"
#include "osmos/run/gpu.h"

#define STATE_MAGIC 0x53334d4cu /* "LM3S" */
#define MARK_MAGIC 0x4b334d4cu  /* "LM3K" */
#define STATE_VERSION 2u
#define MAX_PARTS (6 * LFM3_MAX_LAYERS)

/* Explicit zero-padded headers (no uninitialized stack padding ever hashed or serialized) */
typedef struct Header
{
  uint32_t magic, version;
  uint64_t identity;
  int32_t pos;
  uint32_t closed;
  uint32_t stage;
  uint32_t pad;
} Header;
_Static_assert(sizeof(Header) == 32, "Header has no implicit padding");

typedef struct MarkHeader
{
  uint32_t magic, version;
  uint64_t identity;
  int32_t pos;
  uint32_t closed;
  uint32_t stage;
  uint32_t pad;
} MarkHeader;
_Static_assert(sizeof(MarkHeader) == 32, "MarkHeader has no implicit padding");

/* Emit 1 or 2 StateParts for the h oldest-first ShortConv history rows in the flat circular ring */
static int add_conv_parts(const Lfm3Seq *s, int l, uint32_t cur, StatePart *p, int n)
{
  const Lfm3Geometry *g = &s->f->w->geo;
  const uint32_t h = (uint32_t)g->conv_taps - 1u, ring = lfm3_conv_ring(g);
  const uint64_t row_c = (uint64_t)g->n_embd * F;
  const uint32_t start = (cur + ring - h) % ring;
  if (start + h <= ring)
  {
    p[n++] = state_part((uint8_t *)s->conv[l] + (uint64_t)start * row_c, (uint64_t)h * row_c);
  }
  else
  {
    const uint32_t first = ring - start;
    p[n++] = state_part((uint8_t *)s->conv[l] + (uint64_t)start * row_c, (uint64_t)first * row_c);
    p[n++] = state_part(s->conv[l], (uint64_t)(h - first) * row_c);
  }
  return n;
}

static int parts(const Lfm3Seq *s, int32_t pos, uint32_t cur, uint32_t closed, StatePart *p)
{
  const Lfm3Forward *f = s->f;
  const Lfm3Geometry *g = &f->w->geo;
  const uint64_t row = lfm3_kv_row_bytes(g);
  int n = 0;
  for (int l = 0; l < g->n_layers; l++)
    if (g->kind[l] == LFM3_CONV)
      n = add_conv_parts(s, l, cur, p, n);
    else if (g->kind[l] == LFM3_SLIDING)
    {
      p[n++] = state_part(s->kc[l], (uint64_t)f->ring * row);
      p[n++] = state_part(s->vc[l], (uint64_t)f->ring * row);
    }
    else
    {
      p[n++] = state_part_paged(f->kc_pool[l], (uint64_t)pos * row, s->kv.h_pages, KV_PAGE_TOKENS * row);
      p[n++] = state_part_paged(f->vc_pool[l], (uint64_t)pos * row, s->kv.h_pages, KV_PAGE_TOKENS * row);
      if (f->lsa)
        p[n++] = state_part_paged(f->ik_pool[l], (uint64_t)pos * LSA_DIM * F, s->kv.h_pages,
                                  (uint64_t)LSA_WINDOW * LSA_DIM * F),
        p[n++] = state_part_paged(f->cent_pool[l], (uint64_t)closed * LSA_BUCKETS * LSA_DIM * F, s->kv.h_pages,
                                  (uint64_t)LSA_BUCKETS * LSA_DIM * F),
        p[n++] = state_part_paged(f->mem_pool[l], (uint64_t)closed * LSA_BUCKETS * LSA_CAP * 4, s->kv.h_pages,
                                  (uint64_t)LSA_BUCKETS * LSA_CAP * 4);
    }
  return n;
}

uint64_t lfm3_seq_state_bytes(const Lfm3Seq *s)
{
  if (!s)
    return 0;
  StatePart p[MAX_PARTS];
  return state_parts_bytes(sizeof(Header), p, parts(s, s->pos, s->cur, s->closed, p));
}

bool lfm3_seq_save_to(const Lfm3Seq *s, StateSink sink, void *ctx, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!s || !sink)
    return osmos_fail(err, "no sequence or sink");
  lfm3_join_closer(s->f);
  if (s->broken)
    return osmos_fail(err, "a sequence after a failed step (its state part written): load it, or make another");
  Header h;
  memset(&h, 0, sizeof h);
  h.magic = STATE_MAGIC, h.version = STATE_VERSION, h.identity = lfm3_identity(s->f);
  h.pos = s->pos, h.closed = s->closed, h.stage = s->stage;
  StatePart p[MAX_PARTS];
  const char *why = state_parts_save(&h, sizeof h, p, parts(s, s->pos, s->cur, s->closed, p), sink, ctx,
                                     (void *)s->f->st);
  if (!why)
    s->f->st_busy = false;
  return !why || osmos_fail(err, "%s", why);
}

static bool refuse(Lfm3Seq *s, char *err, const char *why)
{
  (void)lfm3_seq_reset(s, NULL);
  return osmos_fail(err, "%s", why);
}

bool lfm3_seq_load_from(Lfm3Seq *s, uint64_t bytes, StateSource src, void *ctx, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!s || !src)
    return osmos_fail(err, "no sequence or source");
  s->f->kv_full = false;
  if (!lfm3_drain_st(s->f))
  {
    s->broken = true;
    return osmos_fail(err, "a GPU call failed (before the state's load)");
  }
  lfm3_join_closer(s->f);
  Header h;
  if (bytes < sizeof h + sizeof(uint64_t) || !src(ctx, &h, sizeof h))
    return refuse(s, err, "a state shorter than its header, or its source failed");
  const char *bad = state_head_check(h.magic, STATE_MAGIC, h.version, STATE_VERSION, h.identity, lfm3_identity(s->f));
  if ((bad = bad ? bad : state_pos_check(h.pos, s->f->max_ctx)))
    return refuse(s, err, bad);
  if (h.pad != 0 || h.closed > (uint32_t)h.pos / LSA_WINDOW || (!s->f->lsa && h.closed) || h.stage >= s->f->stages ||
      (!s->f->yarn_static_ctx && h.stage > 0 && (uint32_t)h.pos <= s->f->stage[h.stage].from) ||
      (!s->f->yarn_static_ctx && h.stage + 1 < s->f->stages && (uint32_t)h.pos > s->f->stage[h.stage + 1].from))
    return refuse(s, err, "a state whose closed blocks or stage are invalid for its position");
  const uint32_t load_cur = (uint32_t)s->f->w->geo.conv_taps - 1u;
  StatePart p[MAX_PARTS];
  const int n = parts(s, h.pos, load_cur, h.closed, p);
  if (bytes != state_parts_bytes(sizeof h, p, n))
    return refuse(s, err, "a state not its position's size");
  kv_pool_trim(s->f->kv_pool, &s->kv, (uint64_t)h.pos);
  if (!kv_pool_reserve_one_gpu(s->f->kv_pool, &s->kv, (uint64_t)h.pos, s->f->st, &s->f->kv_full, err))
    return (void)lfm3_seq_reset(s, NULL), false;
  const int m = parts(s, h.pos, load_cur, h.closed, p); /* refresh page pointers after reservation */
  const char *why = state_parts_load(&h, sizeof h, p, m, src, ctx, (void *)s->f->st);
  if (why)
    return refuse(s, err, why);
  s->f->st_busy = false;
  s->pos = h.pos, s->back = 0, s->prompt_end = 0, s->cur = load_cur, s->closed = h.closed, s->broken = false;
  s->stage = h.stage, s->step_n = 0;
  df_cursor_reset(&s->df, s->pos, ++s->f->df_gen);
  return true;
}

static int mark_parts(const Lfm3Seq *s, uint32_t cur, StatePart *p)
{
  const Lfm3Forward *f = s->f;
  const Lfm3Geometry *g = &f->w->geo;
  const uint64_t row = lfm3_kv_row_bytes(g);
  int n = 0;
  for (int l = 0; l < g->n_layers; l++)
    if (g->kind[l] == LFM3_CONV)
      n = add_conv_parts(s, l, cur, p, n);
    else if (g->kind[l] == LFM3_SLIDING)
    {
      p[n++] = state_part(s->kc[l], (uint64_t)f->ring * row);
      p[n++] = state_part(s->vc[l], (uint64_t)f->ring * row);
    }
  return n;
}

uint64_t lfm3_seq_mark_bytes(const Lfm3Seq *s)
{
  if (!s)
    return 0;
  StatePart p[MAX_PARTS];
  /* state_parts_bytes includes trailing uint64_t FNV64 integrity checksum */
  return state_parts_bytes(sizeof(MarkHeader), p, mark_parts(s, s->cur, p));
}

/* Fast 4-way 64-bit FNV checksum for large in-memory marks (~30+ GB/s vs ~0.5 GB/s byte-wise FNV) */
static uint64_t mark_checksum(const void *p, size_t n)
{
  const uint8_t *b = p;
  uint64_t h0 = FNV_SEED, h1 = FNV_SEED ^ 0x9e3779b97f4a7c15ull;
  uint64_t h2 = FNV_SEED ^ 0xbf58476d1ce4e5b9ull, h3 = FNV_SEED ^ 0x94d049bb133111ebull;
  size_t i = 0;
  for (; i + 32 <= n; i += 32)
  {
    uint64_t w0, w1, w2, w3;
    memcpy(&w0, b + i, 8);
    memcpy(&w1, b + i + 8, 8);
    memcpy(&w2, b + i + 16, 8);
    memcpy(&w3, b + i + 24, 8);
    h0 = (h0 ^ w0) * FNV_PRIME;
    h1 = (h1 ^ w1) * FNV_PRIME;
    h2 = (h2 ^ w2) * FNV_PRIME;
    h3 = (h3 ^ w3) * FNV_PRIME;
  }
  const uint64_t h =
      ((h0 ^ (h1 * 0x9e3779b97f4a7c15ull)) ^ (h2 * 0xbf58476d1ce4e5b9ull)) ^ (h3 * 0x94d049bb133111ebull);
  return fnv(b + i, n - i, h);
}

bool lfm3_seq_mark_save(const Lfm3Seq *s, void *out, uint64_t bytes, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!s || !out || bytes != lfm3_seq_mark_bytes(s))
    return osmos_fail(err, "no sequence, or a mark's room not its size");
  lfm3_join_closer(s->f);
  if (s->broken)
    return osmos_fail(err, "a sequence after a failed step (its state part written): no mark of it");
  if (!gpu_stream_drain((void *)s->f->st))
    return osmos_fail(err, "a GPU call failed (before the mark's save)");
  s->f->st_busy = false;
  MarkHeader h;
  memset(&h, 0, sizeof h);
  h.magic = MARK_MAGIC, h.version = STATE_VERSION, h.identity = lfm3_identity(s->f);
  h.pos = s->pos, h.closed = s->closed, h.stage = s->stage;
  memcpy(out, &h, sizeof h);
  StatePart p[MAX_PARTS];
  const char *why = state_parts_to_host(p, mark_parts(s, s->cur, p), (uint8_t *)out + sizeof h);
  if (why)
    return osmos_fail(err, "%s", why);
  const uint64_t sum = mark_checksum(out, (size_t)(bytes - sizeof(uint64_t)));
  memcpy((uint8_t *)out + bytes - sizeof(uint64_t), &sum, sizeof sum);
  return true;
}

bool lfm3_seq_mark_load(Lfm3Seq *s, const void *in, uint64_t bytes, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!s || !in || bytes != lfm3_seq_mark_bytes(s))
    return osmos_fail(err, "no sequence, or a mark not its size");
  uint64_t got_sum = 0;
  memcpy(&got_sum, (const uint8_t *)in + bytes - sizeof(uint64_t), sizeof got_sum);
  const uint64_t want_sum = mark_checksum(in, (size_t)(bytes - sizeof(uint64_t)));
  if (got_sum != want_sum)
    return osmos_fail(err, "a damaged mark (checksum mismatch)");
  lfm3_join_closer(s->f);
  MarkHeader h;
  memcpy(&h, in, sizeof h);
  const char *bad = state_head_check(h.magic, MARK_MAGIC, h.version, STATE_VERSION, h.identity, lfm3_identity(s->f));
  if ((bad = bad ? bad : state_pos_check(h.pos, (uint32_t)s->pos)))
    return osmos_fail(err, "%s", bad);
  if (h.pad != 0 || h.closed > s->closed || h.closed > (uint32_t)h.pos / LSA_WINDOW || (!s->f->lsa && h.closed))
    return osmos_fail(err, "a mark whose closed blocks are past this sequence's");
  if (h.stage != s->stage)
    return osmos_fail(err, "a mark before a YaRN stage crossing (earlier cached keys were turned since)");
  if (s->broken)
    return osmos_fail(err, "a sequence after a failed step: its rows below the mark not known (load a state)");
  if (!gpu_stream_drain((void *)s->f->st))
    return osmos_fail(err, "a GPU call failed (before the mark's load)");
  s->f->st_busy = false;
  const uint32_t load_cur = (uint32_t)s->f->w->geo.conv_taps - 1u;
  StatePart p[MAX_PARTS];
  if (state_parts_from_host(p, mark_parts(s, load_cur, p), (const uint8_t *)in + sizeof h))
  {
    (void)lfm3_seq_reset(s, NULL);
    return osmos_fail(err, "a GPU copy failed (the mark's load): the sequence emptied");
  }
  kv_pool_trim(s->f->kv_pool, &s->kv, (uint64_t)h.pos);
  s->pos = h.pos, s->back = 0, s->prompt_end = 0, s->cur = load_cur, s->closed = h.closed, s->broken = false;
  s->stage = h.stage, s->step_n = 0;
  df_cursor_reset(&s->df, h.pos, ++s->f->df_gen);
  return true;
}
