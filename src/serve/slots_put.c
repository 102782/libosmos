/* a kept conversation put, found, streamed and flushed (osmos/serve/slots.h, slots_impl.h) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "slots_impl.h"

static bool same(const Entry *e, const int32_t *t, uint32_t n)
{
  return e->n == n && !memcmp(e->tokens, t, (uint64_t)n * sizeof *t);
}

/* drop any existing entry with identical tokens OR identical filename; unlink_disk false when the new files already
   atomically replaced the same filename on disk */
static void drop_existing(Slots *s, const int32_t *tokens, uint32_t n, const char *name, bool unlink_disk)
{
  for (uint32_t i = 0; i < s->n;)
    if (same(&s->e[i], tokens, n) || !strcmp(s->e[i].name, name))
    {
      if (!s->e[i].state && (unlink_disk || strcmp(s->e[i].name, name) != 0))
        slots_unlink_entry(s, s->e[i].name);
      slots_drop(s, i);
    }
    else
      i++;
}

bool slots_keeps(const Slots *s, uint32_t n) { return s && n > 0 && n >= s->o.min_tokens; }

bool slots_put(Slots *s, const int32_t *tokens, uint32_t n, void *state, uint64_t bytes, bool *kept,
               char err[OSMOS_ERR])
{
  if (kept)
    *kept = false;
  if (!s || !tokens || !n || !state || !bytes)
    return free(state), slots_fail(err, "no store, tokens or state");
  const bool past_ram = bytes > s->o.ram_bytes; /* RAM could not hold it alone: the folder's, or not kept */
  if (n < s->o.min_tokens || (past_ram && !s->dir))
    return free(state), true;
  char name[SLOTS_NAME_CAP];
  slots_name_of(s, tokens, n, name);
  Entry e = {malloc((uint64_t)n * sizeof *tokens), n, state, bytes, slots_stamp(s), {0}};
  if (!e.tokens || !slots_grow(s))
    return free(e.tokens), free(state), slots_fail(err, "out of memory");
  memcpy(e.tokens, tokens, (uint64_t)n * sizeof *tokens);
  memcpy(e.name, name, sizeof e.name);
  if (past_ram) /* straight to the folder atomically BEFORE dropping any prior entry */
  {
    const bool bin = slots_write_bin(s, e.name, state, bytes);
    free(state);
    if (!bin) /* (the tmp file's: any prior .bin of this name untouched) */
      return free(e.tokens), slots_fail(err, "a conversation could not be written to the folder");
    if (!slots_write_meta(s, &e))
    {
      /* .bin already renamed over any prior entry of the same name: neither left (put_stream's rule), no orphan .bin
         uncounted in dir_bytes until the next start's sweep */
      slots_unlink_entry(s, e.name);
      drop_existing(s, tokens, n, name, false);
      return free(e.tokens), slots_fail(err, "a conversation's .meta could not be written");
    }
    drop_existing(s, tokens, n, name, false);
    e.state = NULL;
    s->e[s->n++] = e;
    s->dir_bytes += bytes;
    slots_trim_dir(s, (int64_t)(s->n - 1));
    if (kept)
      *kept = true;
    return true;
  }
  drop_existing(s, tokens, n, name, true);
  s->e[s->n++] = e;
  s->n_ram++, s->ram_bytes += bytes;
  if (!slots_trim_ram(s))
  {
    for (uint32_t i = 0; i < s->n; i++)
      if (s->e[i].state && !strcmp(s->e[i].name, e.name))
      {
        slots_drop(s, i);
        break;
      }
    return slots_fail(err, "a conversation could not be written to the folder");
  }
  for (uint32_t i = 0; kept && i < s->n; i++)
    if (!strcmp(s->e[i].name, e.name))
      *kept = true;
  return true;
}

int64_t slots_find(const Slots *s, const int32_t *prompt, uint32_t n, uint32_t beyond, uint32_t *len)
{
  int64_t best = -1;
  for (uint32_t i = 0; s && prompt && i < s->n; i++)
  {
    const Entry *e = &s->e[i];
    if (e->n > n || e->n <= beyond || (best >= 0 && e->n <= s->e[best].n))
      continue;
    /* O(1) endpoint reject before scanning long prefixes */
    if (e->tokens[e->n - 1] != prompt[e->n - 1] || e->tokens[0] != prompt[0])
      continue;
    if (!memcmp(e->tokens, prompt, (uint64_t)e->n * sizeof *prompt))
      best = i;
  }
  if (best >= 0 && len)
    *len = s->e[best].n;
  return best;
}

typedef struct FilePieces
{
  FILE *f;
  uint64_t done;
} FilePieces;

static bool file_sink(void *ctx, const void *bytes, uint64_t n)
{
  FilePieces *p = ctx;
  if (fwrite(bytes, 1, n, p->f) != n)
    return false;
  p->done += n;
  return true;
}

static bool file_source(void *ctx, void *bytes, uint64_t n)
{
  FilePieces *p = ctx;
  if (fread(bytes, 1, n, p->f) != n)
    return false;
  p->done += n;
  return true;
}

typedef struct MemPieces
{
  const uint8_t *p;
  uint64_t at, n;
} MemPieces;

static bool mem_source(void *ctx, void *bytes, uint64_t n)
{
  MemPieces *m = ctx;
  if (n > m->n - m->at)
    return false;
  memcpy(bytes, m->p + m->at, n), m->at += n;
  return true;
}

bool slots_put_stream(Slots *s, const int32_t *tokens, uint32_t n, uint64_t bytes, SlotsSave save, void *ctx,
                      bool *kept, char err[OSMOS_ERR])
{
  if (kept)
    *kept = false;
  if (!s || !tokens || !n || !save || !bytes)
    return slots_fail(err, "no store, tokens or save");
  if (n < s->o.min_tokens || !s->dir)
    return true;
  char name[SLOTS_NAME_CAP];
  slots_name_of(s, tokens, n, name);
  Entry e = {malloc((uint64_t)n * sizeof *tokens), n, NULL, bytes, slots_stamp(s), {0}};
  if (!e.tokens || !slots_grow(s))
    return free(e.tokens), slots_fail(err, "out of memory");
  memcpy(e.tokens, tokens, (uint64_t)n * sizeof *tokens);
  memcpy(e.name, name, sizeof e.name);
  char bin_fn[SLOTS_NAME_CAP + 16], tmp_fn[SLOTS_NAME_CAP + 64];
  snprintf(bin_fn, sizeof bin_fn, "%s.bin", e.name);
  FilePieces fp = {slots_open_tmp(s, bin_fn, tmp_fn, sizeof tmp_fn), 0};
  const bool wrote = fp.f && save(ctx, file_sink, &fp) && fp.done == bytes;
  if (!slots_commit_tmp(s, fp.f, tmp_fn, bin_fn, wrote))
    return free(e.tokens), slots_fail(err, "a conversation's state could not be written to the folder");
  if (!slots_write_meta(s, &e))
  {
    /* .bin was already renamed over any prior entry of the same name: clean both */
    slots_unlink_entry(s, e.name);
    drop_existing(s, tokens, n, name, false);
    return free(e.tokens), slots_fail(err, "a conversation's .meta could not be written");
  }
  drop_existing(s, tokens, n, name, false);
  s->e[s->n++] = e;
  s->dir_bytes += bytes;
  slots_trim_dir(s, (int64_t)(s->n - 1));
  if (kept)
    *kept = true;
  return true;
}

bool slots_take_stream(Slots *s, int64_t id, SlotsLoad load, void *ctx, char err[OSMOS_ERR])
{
  if (!s || id < 0 || (uint64_t)id >= s->n || !load)
    return slots_fail(err, "no such conversation, or no load");
  Entry *e = &s->e[id];
  bool ok;
  if (e->state)
  {
    MemPieces m = {e->state, 0, e->bytes};
    ok = load(ctx, e->bytes, mem_source, &m) && m.at == e->bytes;
  }
  else
  {
    FilePieces fp = {slots_open_bin_read(s, e->name), 0};
    ok = fp.f && load(ctx, e->bytes, file_source, &fp) && fp.done == e->bytes;
    if (fp.f)
      fclose(fp.f);
    slots_unlink_entry(s, e->name);
  }
  slots_drop(s, (uint32_t)id);
  return ok || slots_fail(err, "a kept conversation's state could not be taken back");
}

bool slots_flush(Slots *s, char err[OSMOS_ERR])
{
  if (!s || !s->dir)
    return slots_fail(err, "no folder");
  bool ok = true;
  for (uint32_t i = 0; i < s->n;)
  {
    if (!s->e[i].state)
    {
      i++;
      continue;
    }
    if (!slots_to_dir(s, i))
    {
      slots_drop(s, i);
      s->evictions++;
      ok = false;
      continue; /* flush remaining RAM entries & still enforce folder cap below */
    }
    i++;
  }
  int64_t last = -1;
  uint64_t newest = 0;
  for (uint32_t i = 0; i < s->n; i++)
    if (!s->e[i].state && (last < 0 || s->e[i].used >= newest))
      newest = s->e[i].used, last = (int64_t)i;
  slots_trim_dir(s, last);
  slots_dir_sync(s);
  return ok || slots_fail(err, "a conversation could not be written to the folder");
}

bool slots_room(Slots *s, uint64_t bytes, char err[OSMOS_ERR])
{
  if (!s || bytes > s->o.ram_bytes)
    return slots_fail(err, "a state larger than RAM's room for kept conversations");
  while (s->n_ram >= s->o.cap || s->ram_bytes > s->o.ram_bytes - bytes)
  {
    if (slots_lru(s, false, -1) < 0)
      return slots_fail(err, "a pinned conversation holds RAM");
    if (!slots_evict_ram_one(s))
      return slots_fail(err, "a conversation could not be written to the folder");
  }
  return true;
}
