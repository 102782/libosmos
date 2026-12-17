#include <assert.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "osmos/mem/experts.h"
#include "osmos/mem/membrane.h"

/* the membrane on real files and real readers (membrane.h; DESIGN.md, "0.6.2: the membrane a module of its own"): its
   memory malloc's, a promotion's copy memcpy - what the forward gives it from the GPU */

enum { L = 4, E = 8, PARTS = 3, UNIT = 4096 };
static const uint64_t part_bytes[PARTS] = {1024, 2048, 1024}; /* a gate, an up, a down: UNIT together */

static char dir[] = "/tmp/test_membrane_XXXXXX";
static int copies;

static uint8_t byte_at(uint64_t off) { return (uint8_t)((off * 2654435761u) >> 13); }

static void *fake_alloc(uint64_t bytes, void *ctx) { return (void)ctx, aligned_alloc(POOL_ALIGN, bytes); }
static void fake_free(void *dev, void *ctx) { (void)ctx, free(dev); }

static bool copy_fails;

static bool fake_copy(void *dst, const void *src, uint64_t bytes, void *ctx)
{
  if (copy_fails)
    return false;
  memcpy(dst, src, bytes);
  ++*(int *)ctx;
  return true;
}

static int file(void)
{
  char path[512];
  snprintf(path, sizeof path, "%s/experts.bin", dir);
  FILE *f = fopen(path, "wb");
  assert(f);
  for (uint64_t i = 0; i < (uint64_t)L * E * UNIT; i++)
    fputc(byte_at(i), f);
  fclose(f);
  const int fd = open(path, O_RDONLY);
  assert(fd >= 0);
  return fd;
}

static uint64_t part_offset(uint32_t unit, int k)
{
  uint64_t at = (uint64_t)unit * UNIT;
  for (int j = 0; j < k; j++)
    at += part_bytes[j];
  return at;
}

static PoolUnit units[L * E];

static void make_units(int fd)
{
  for (uint32_t u = 0; u < L * E; u++)
  {
    units[u].n_parts = PARTS;
    for (int k = 0; k < PARTS; k++)
      units[u].part[k] = (PoolRange){fd, part_offset(u, k), part_bytes[k]};
  }
}

static uint64_t ahead_limit; /* the readers' bound on reads ahead (main runs every test without one, then under one) */

static MembraneOptions options(uint32_t room_units, uint32_t stream_units, const uint32_t *warm, size_t n_warm)
{
  const uint64_t ub = pool_unit_bytes(&units[0], 0);
  return (MembraneOptions){units, L, E, room_units * ub, stream_units * ub, {fake_alloc, fake_free, NULL},
                           {fake_alloc, fake_free, NULL}, 0, 4, warm, n_warm, fake_copy, &copies, ahead_limit, NULL};
}

static Membrane *make(uint32_t room_units, uint32_t stream_units, const uint32_t *warm, size_t n_warm)
{
  char err[OSMOS_ERR] = "";
  const MembraneOptions o = options(room_units, stream_units, warm, n_warm);
  Membrane *m = membrane_create(&o, err);
  if (!m)
    printf("  membrane_create: %s\n", err);
  assert(m);
  return m;
}

static void check_dev(uint32_t unit, const void *dev[POOL_PARTS])
{
  for (int k = 0; k < PARTS; k++)
  {
    const uint8_t *b = dev[k];
    for (uint64_t j = 0; j < part_bytes[k]; j++)
      assert(b[j] == byte_at(part_offset(unit, k) + j)); /* the file's bytes, each part its own */
  }
}

/* a unit held and waited for: its bytes the file's */
static void take(Membrane *m, uint32_t unit)
{
  char err[OSMOS_ERR] = "";
  const void *dev[POOL_PARTS];
  assert(membrane_hold(m, unit, err));
  assert(membrane_wait(m, unit, dev, err));
  check_dev(unit, dev);
}

static void visit(Membrane *m, uint32_t layer, bool passing)
{
  char err[OSMOS_ERR] = "";
  assert(membrane_visit(m, layer, passing, err));
}

static bool ready(const Membrane *m, uint32_t unit)
{
  const void *dev[POOL_PARTS];
  if (!membrane_ready(m, unit, dev))
    return false;
  check_dev(unit, dev);
  return true;
}

static uint64_t waits(const Membrane *m)
{
  MembraneStats s;
  membrane_stats(m, &s);
  return s.waits[0] + s.waits[1];
}

static void test_refusals(void)
{
  char err[OSMOS_ERR] = "";
  MembraneOptions o = options(8, 8, NULL, 0);
  assert(!membrane_create(NULL, err) && err[0]);
  o.units = NULL;
  assert(!membrane_create(&o, err));
  o = options(8, 8, NULL, 0), o.n_layers = 0;
  assert(!membrane_create(&o, err));
  o = options(8, 8, NULL, 0), o.per_layer = 0;
  assert(!membrane_create(&o, err));
  o = options(8, 8, NULL, 0), o.copy = NULL;
  assert(!membrane_create(&o, err));
  o = options(8, 8, NULL, 0), o.room = 1; /* under a unit: the pool's refusal */
  assert(!membrane_create(&o, err));
  const uint32_t past[] = {L * E};
  o = options(8, 8, past, 1);
  assert(!membrane_create(&o, err));
  membrane_destroy(NULL);
  Membrane *m = make(8, 8, NULL, 0);
  assert(!membrane_visit(m, L, false, err) && err[0]); /* a layer past the model's */
  membrane_destroy(m);
  printf("  refusals: no options, units, layers or copy; a room under a unit; a warm unit or a layer out of range\n");
}

/* a decode's experts: read once, in memory a round on with no wait; the same layer visited again keeps its holds */
static void test_decode_keeps(void)
{
  Membrane *m = make(8, 8, NULL, 0);
  for (uint32_t l = 0; l < 2; l++)
  {
    visit(m, l, false);
    for (uint32_t e = 0; e < 4; e++)
      take(m, l * E + e);
    visit(m, l, false); /* a sub-batch: the holds stay */
    for (uint32_t e = 0; e < 4; e++)
      assert(ready(m, l * E + e));
  }
  visit(m, 2, false), visit(m, 3, false);
  const uint64_t before = waits(m);
  for (uint32_t l = 0; l < 2; l++)
  {
    visit(m, l, false);
    for (uint32_t e = 0; e < 4; e++)
      assert(ready(m, l * E + e)), take(m, l * E + e);
  }
  assert(waits(m) == before);
  membrane_end(m);
  membrane_destroy(m);
  printf("  a decode's units: their bytes the file's, in memory a round on, no read waited for\n");
}

/* a prompt's step passes through: its misses in the stream, the membrane's units all still there */
static void test_prompt_passes(void)
{
  Membrane *m = make(8, 8, NULL, 0);
  visit(m, 0, false);
  for (uint32_t e = 0; e < E; e++)
    take(m, e); /* the membrane's room, full */
  for (uint32_t l = 1; l < L; l++) /* a prompt's steps: most of every other layer, and layer 0's own again */
  {
    visit(m, l, true);
    for (uint32_t e = 0; e < 6; e++)
      take(m, l * E + e);
  }
  visit(m, 0, true);
  for (uint32_t e = 0; e < E; e++)
    take(m, e);
  membrane_end(m);
  for (uint32_t e = 0; e < E; e++)
    assert(ready(m, e));
  membrane_destroy(m);
  printf("  a prompt's steps: read into the stream, the membrane's units untouched\n");
}

/* a decode's pick the stream holds is copied into the membrane: later prompts flush the stream, not it */
static void test_promotion(void)
{
  copies = 0;
  Membrane *m = make(8, 4, NULL, 0);
  visit(m, 0, true);
  take(m, 1);
  visit(m, 1, false);
  assert(copies == 0);
  visit(m, 0, false);
  take(m, 1);
  assert(copies == PARTS); /* its parts, once */
  for (uint32_t l = 2; l < L; l++) /* two prompt steps, the stream's room each */
  {
    visit(m, l, true);
    for (uint32_t e = 0; e < 4; e++)
      take(m, l * E + e);
  }
  membrane_end(m);
  assert(ready(m, 1) && copies == PARTS);
  visit(m, 0, false);
  take(m, 1); /* in the membrane now: no second copy */
  assert(copies == PARTS);
  membrane_end(m);
  membrane_destroy(m);
  printf("  promotion: a decode's unit copied out of the stream once, kept when prompts flush it\n");
}

/* a promotion whose copy fails leaves a unit pinned with bytes never written: every call refused until the step's
   end, which drops it - the next pick promotes it again from the stream's copy, or reads it from its file */
static void test_copy_fails(void)
{
  char err[OSMOS_ERR] = "";
  const void *dev[POOL_PARTS];
  Membrane *m = make(8, 4, NULL, 0);
  visit(m, 0, true);
  take(m, 1);
  visit(m, 1, false);
  visit(m, 0, false);
  copy_fails = true;
  assert(!membrane_hold(m, 1, err) && err[0]);
  err[0] = '\0';
  assert(!membrane_hold(m, 1, err) && err[0]); /* not "held already": its bytes are not there */
  assert(!membrane_ready(m, 1, dev) && !membrane_wait(m, 1, dev, err) && !membrane_in_memory(m, 1));
  assert(!membrane_visit(m, 1, false, err) && !membrane_begin(m, 2) && !membrane_warm(m, err));
  membrane_end(m);
  visit(m, 0, false);
  assert(!membrane_hold(m, 1, err)); /* the copy still failing: refused again, dropped again */
  membrane_end(m);
  copy_fails = false;
  copies = 0;
  visit(m, 0, false);
  take(m, 1); /* the stream's copy promoted: the file's bytes */
  assert(copies == PARTS);
  for (uint32_t l = 2; l < L; l++) /* the stream flushed: the membrane's copy the one read */
  {
    visit(m, l, true);
    for (uint32_t e = 0; e < 4; e++)
      take(m, l * E + e);
  }
  membrane_end(m);
  assert(ready(m, 1));
  membrane_destroy(m);
  printf("  a promotion's copy failed: refused until the step's end, the unit dropped, sound when next picked\n");
}

/* the guess: a unit's read begun a visit ahead and scored a hit if still reading; an unguessed pick a miss */
static void test_guess(void)
{
  Membrane *m = make(8, 8, NULL, 0);
  visit(m, 0, false);
  membrane_guess(m, E + 2);
  visit(m, 1, false);
  membrane_score(m, E + 2); /* guessed: in memory by now (not streamed), or still reading (streamed, a hit) */
  membrane_score(m, E + 3); /* not guessed: streamed, no hit */
  MembraneStats s;
  membrane_stats(m, &s);
  assert(s.guess_read == 1 && s.streamed - s.guessed == 1 && s.guessed <= 1);
  take(m, E + 2), take(m, E + 3);
  membrane_guess(m, 2 * E + 2); /* a guess of one already wanted: no second read */
  membrane_guess(m, 2 * E + 2);
  membrane_stats(m, &s);
  assert(s.guess_read == 2);
  membrane_end(m);
  membrane_destroy(m);
  printf("  the guess: its read begun a visit ahead, once; scored against the picks\n");
}

/* the warm start: in memory with no hold, the first named the last to go */
static void test_warm(void)
{
  const uint32_t warm[] = {E + 5, 2 * E + 1, 3 * E + 2};
  char err[OSMOS_ERR] = "";
  Membrane *m = make(3, 4, warm, 3);
  assert(membrane_warm(m, err));
  for (int i = 0; i < 3; i++)
    assert(ready(m, warm[i]));
  visit(m, 0, false);
  take(m, 0);
  assert(!ready(m, warm[2]) && ready(m, warm[1]) && ready(m, warm[0]));
  take(m, 1);
  assert(!ready(m, warm[1]) && ready(m, warm[0]));
  membrane_end(m);
  membrane_destroy(m);
  printf("  the warm start: read in before the first visit, the first named the last to go\n");
}

/* speculative guesses use m->stream and never evict warm units from m->pool */
static void test_guess_isolation(void)
{
  const uint32_t warm[] = {E + 5, 2 * E + 1, 3 * E + 2};
  char err[OSMOS_ERR] = "";
  Membrane *m = make(3, 2, warm, 3);
  assert(membrane_warm(m, err));
  for (uint32_t u = 0; u < 6; u++)
  {
    visit(m, u % L, false);
    membrane_guess(m, ((u + 1) % L) * E + u % 5); /* wrong guesses into stream */
  }
  for (int i = 0; i < 3; i++)
    assert(ready(m, warm[i])); /* zero evictions from m->pool */
  /* a right guess lands in stream and serves cleanly on next visit */
  visit(m, 0, false);
  membrane_guess(m, E + 0);
  visit(m, 1, false);
  take(m, E + 0);
  membrane_end(m);
  membrane_destroy(m);
  printf("  guess isolation: wrong speculative guesses use the stream and never evict warm pool units\n");
}

/* a warm start whose read fails (its file cut short after create): refused, and the units it did read held no longer
   - the room whole for the next request's visits (0.7.1: the pins it took stayed, every later step refused) */
static void test_warm_failed(void)
{
  char path[512], err[OSMOS_ERR] = "";
  snprintf(path, sizeof path, "%s/short.bin", dir);
  FILE *f = fopen(path, "wb");
  assert(f);
  for (uint64_t i = 0; i < 2 * UNIT; i++)
    fputc(byte_at(i), f);
  fclose(f);
  const int fd = open(path, O_RDWR);
  assert(fd >= 0);
  const uint32_t warm[] = {E + 5, 2 * E + 1, 3 * E + 2};
  const PoolUnit kept = units[warm[2]];
  for (int k = 0; k < PARTS; k++)
    units[warm[2]].part[k] = (PoolRange){fd, part_offset(0, k), part_bytes[k]};
  Membrane *m = make(3, 4, warm, 3);
  assert(ftruncate(fd, 1) == 0); /* the read of warm[2] fails */
  assert(!membrane_warm(m, err) && strstr(err, "read"));
  units[warm[2]] = kept;
  visit(m, 0, false); /* the whole room held by one visit: none of it still the warm start's */
  take(m, 0), take(m, 1), take(m, 2);
  membrane_end(m);
  membrane_destroy(m);
  close(fd);
  printf("  a warm start's failed read: refused, the room whole again for the next visit\n");
}

/* a membrane with room for every unit, all of them warm: whole - every unit's pointers there, the same ones after
   visits that hold them; a room one unit short, or the warm start not yet read: not whole */
static void test_whole(void)
{
  enum { N = L * E };
  uint32_t all[N];
  for (uint32_t u = 0; u < N; u++)
    all[u] = u;
  char err[OSMOS_ERR] = "";
  Membrane *m = make(N, 2, all, N);
  assert(!membrane_whole(m)); /* nothing read yet */
  assert(membrane_warm(m, err) && membrane_whole(m));
  const void *before[N][POOL_PARTS], *after[POOL_PARTS];
  for (uint32_t u = 0; u < N; u++)
    assert(membrane_ready(m, u, before[u]));
  for (uint32_t l = 0; l < L; l++) /* a round of visits holding every unit: nothing read, nothing moved */
  {
    visit(m, l, l & 1);
    for (uint32_t e = 0; e < E; e++)
      take(m, l * E + e);
  }
  membrane_end(m);
  MembraneStats st;
  membrane_stats(m, &st);
  assert(membrane_whole(m) && st.streamed == 0 && st.waits[0] == 0);
  for (uint32_t u = 0; u < N; u++)
    assert(membrane_ready(m, u, after) && !memcmp(after, before[u], sizeof after));
  membrane_destroy(m);
  m = make(N - 1, 2, all, N - 1); /* a unit short: its room not every unit's */
  assert(membrane_warm(m, err) && !membrane_whole(m));
  membrane_destroy(m);
  assert(!membrane_whole(NULL));
  printf("  whole: room for every unit and all warm - their pointers the same after a round of visits; a unit short, "
         "or not yet read: not whole\n");
}

/* a pruned build's units (live): the dead never read, never counted - asked for, refused with why; whole with every
   live unit in memory, the room the live units' alone */
static void test_dead(void)
{
  enum { N = L * E };
  bool live[N];
  uint32_t warm[N], n_live = 0, dead = N;
  for (uint32_t u = 0; u < N; u++)
    if ((live[u] = u % E < E - 3)) /* each layer's last 3 dead */
      warm[n_live++] = u;
    else if (dead == N)
      dead = u;
  char err[OSMOS_ERR] = "";
  MembraneOptions o = options(n_live, 2, warm, n_live);
  o.live = live;
  Membrane *m = membrane_create(&o, err);
  assert(m && !membrane_whole(m));
  assert(membrane_warm(m, err) && membrane_whole(m)); /* the room the live units' alone: whole */
  const void *dev[POOL_PARTS];
  visit(m, 0, false);
  membrane_score(m, dead), membrane_guess(m, dead + E), membrane_ahead(m, dead); /* passed by: nothing read */
  err[0] = 0;
  assert(!membrane_hold(m, dead, err) && strstr(err, "pruned"));
  err[0] = 0;
  assert(!membrane_wait(m, dead, dev, err) && strstr(err, "pruned"));
  assert(!membrane_begin(m, dead) && !membrane_ready(m, dead, dev) && !membrane_in_memory(m, dead));
  assert(membrane_pruned(m, dead) && !membrane_pruned(m, warm[0]) && !membrane_pruned(m, N));
  const void **tab = experts_ready_tab(m, L, E, PARTS);
  assert(tab);
  for (uint32_t u = 0; u < N; u++)
  {
    const void *want[POOL_PARTS] = {NULL, NULL, NULL};
    assert(live[u] ? membrane_ready(m, u, want) : !membrane_ready(m, u, want));
    for (uint32_t p = 0; p < PARTS; p++)
      assert(tab[((u / E) * PARTS + p) * E + u % E] == want[p]);
  }
  free(tab);
  assert(!experts_ready_tab(m, L + 1, E, PARTS)); /* out of range still refused */
  take(m, warm[0]); /* a live one as before */
  membrane_end(m);
  MembraneStats st;
  membrane_stats(m, &st);
  assert(st.streamed == 0 && st.guess_read == 0 && membrane_whole(m));
  membrane_destroy(m);
  warm[0] = dead; /* a dead unit warm: refused */
  err[0] = 0;
  assert(!membrane_create(&o, err) && err[0]);
  printf("  a pruned build: its dead units never read, asked for - refused with why; whole with the live units'\n");
}

/* more held in a visit than the room: refused with why, and the next visit sound */
static void test_full(void)
{
  char err[OSMOS_ERR] = "";
  Membrane *m = make(2, 2, NULL, 0);
  visit(m, 0, false);
  take(m, 0), take(m, 1);
  assert(!membrane_hold(m, 2, err) && err[0]);
  const void *dev[POOL_PARTS];
  assert(!membrane_ready(m, 2, dev));
  assert(ready(m, 0) && ready(m, 1)); /* the held ones stand */
  visit(m, 1, false);
  take(m, E), take(m, E + 1);
  membrane_end(m);
  membrane_destroy(m);
  printf("  a visit past the room: the hold refused with why, nothing else moved\n");
}

/* a walk of visits - decodes and prompts, guesses and reads ahead - every held unit's bytes the file's */
static void test_walk(void)
{
  Membrane *m = make(6, 8, NULL, 0);
  uint32_t seed = 12345;
#define RND(n) ((seed = seed * 1664525u + 1013904223u) >> 8) % (n)
  for (int v = 0; v < 400; v++)
  {
    const uint32_t l = (uint32_t)v % L, next = (l + 1) % L;
    const bool passing = RND(4) == 0;
    visit(m, l, passing);
    const uint32_t n = passing ? 6 : 3, first = RND(E);
    for (uint32_t i = 0; i < n; i++)
      membrane_score(m, l * E + (first + i) % E);
    for (uint32_t i = 0; i < n; i++)
      take(m, l * E + (first + i) % E);
    if (!passing)
    {
      char derr[OSMOS_ERR] = "";
      assert(membrane_drop_stale(m, derr));
      assert(membrane_commit(m, derr));
    }
    if (!passing && RND(2))
      membrane_guess(m, next * E + RND(E));
    if (passing)
      for (uint32_t i = 0; i < 2; i++)
        membrane_ahead(m, next * E + RND(E));
  }
#undef RND
  membrane_end(m);
  MembraneStats s;
  membrane_stats(m, &s);
  assert(s.guessed <= s.streamed);
  membrane_destroy(m);
  printf("  a walk of 400 visits: every held unit's bytes the file's\n");
}

/* decode drift (0.9.2): every layer warm at 6 of its 8, a stream of a whole layer (DeepSeek's stream_budget floor,
   Inkling's). layer 0's routing concentrated on 2 units, the others' misses evicting layer 0's stale residents; then a
   prompt step on layer 0 holds all 8 - the stream holds its cold ones, however many drift left. the load's rule
   alone (twice the 2 cold a layer: 4) refused it */
static void test_drift(void)
{
  uint32_t warm[L * 6];
  size_t nw = 0;
  for (uint32_t l = 0; l < L; l++)
    for (uint32_t e = 0; e < 6; e++)
      warm[nw++] = l * E + e;
  Membrane *m = make(L * 6, E, warm, nw);
  char err[OSMOS_ERR] = "";
  assert(membrane_warm(m, err));
  for (uint32_t r = 0; r < 12; r++)
    for (uint32_t l = 0; l < L; l++)
    {
      visit(m, l, false);
      if (l == 0)
        take(m, 0), take(m, 1);
      else
        take(m, l * E + 6), take(m, l * E + 7), take(m, l * E + r % 6);
    }
  int resident = 0;
  for (uint32_t e = 0; e < E; e++)
    resident += ready(m, e);
  assert(resident < 4); /* drifted: more cold than the load's 2 */
  visit(m, 0, true);
  for (uint32_t e = 0; e < E; e++)
    take(m, e);
  membrane_end(m);
  membrane_destroy(m);
  printf("  decode drift: layer 0 down to %d of %d resident, a prompt step holds all of it in a whole layer's stream\n",
         resident, E);
}

/* promotion hitting POOL_FULL: unit already pinned in stream must not be double-pinned or break subsequent holds */
static void test_promote_full(void)
{
  copies = 0;
  Membrane *m = make(1, 2, NULL, 0);
  visit(m, 0, true);
  take(m, 1); /* unit 1 pinned in stream */
  visit(m, 0, false);
  take(m, 0); /* fills pool (room = 1) and holds unit 0 */
  take(m, 1); /* promote(1) pins in stream, pool_place returns POOL_FULL; must use stream copy cleanly */
  assert(copies == 0);
  membrane_end(m);
  visit(m, 1, false);
  take(m, 1); /* pool now has room: promotes cleanly */
  assert(copies == PARTS);
  membrane_end(m);
  membrane_destroy(m);
  printf("  promotion on full pool: falls back to stream hold cleanly without double-pinning\n");
}

/* membrane_drop_stale: cancels unstarted wrong guesses for the current visit cleanly without breaking later holds */
static void test_drop_stale(void)
{
  char err[OSMOS_ERR] = "";
  assert(!membrane_drop_stale(NULL, err) && err[0]);
  assert(!membrane_commit(NULL, err) && err[0]);
  Membrane *m = make(2, 6, NULL, 0);
  visit(m, 0, false);
  take(m, 0);
  for (uint32_t e = 0; e < 6; e++)
    membrane_guess(m, E + e);
  visit(m, 1, false);
  take(m, E + 0); /* hit guess promoted to need 0; E+1..E+5 missed */
  assert(membrane_drop_stale(m, err));
  assert(membrane_commit(m, err));
  for (uint32_t e = 1; e < 6; e++)
    assert(!membrane_in_memory(m, E + e)); /* every unneeded guess ends POOL_COLD even if finished */
  /* any dropped guess can still be cleanly held and verified later */
  visit(m, 2, false);
  take(m, 2 * E);
  visit(m, 1, false);
  take(m, E + 4), take(m, E + 5);
  membrane_end(m);
  /* a guessed unit hit during decode (whether pinned early or still reading when held) is promoted into pool */
  visit(m, 0, false);
  membrane_guess(m, E + 1);
  visit(m, 1, false);
  take(m, E + 1);
  assert(membrane_commit(m, err));
  membrane_end(m);
  /* flush stream with passing visits on layer 2; E+1 must still be warm in pool */
  visit(m, 2, true);
  take(m, 2 * E + 0), take(m, 2 * E + 1);
  membrane_end(m);
  assert(ready(m, E + 1));
  assert(!membrane_in_stream(NULL, 0) && !membrane_in_stream(m, E + 1) && !membrane_in_stream(m, L * E));
  /* copy failure during membrane_commit refuses further calls and rolls back cleanly on membrane_end */
  visit(m, 0, false);
  membrane_guess(m, E + 2);
  visit(m, 1, false);
  take(m, E + 2);
  copy_fails = true;
  assert(!membrane_commit(m, err) && err[0]);
  assert(!membrane_commit(m, err) && !membrane_drop_stale(m, err) && !membrane_hold(m, E + 3, err));
  membrane_end(m);
  copy_fails = false;
  visit(m, 1, false);
  take(m, E + 2);
  assert(membrane_commit(m, err));
  membrane_end(m);
  membrane_destroy(m);
  printf("  drop_stale + commit: unneeded guesses cold, hits promoted in hold order, copy-fail rollback sound\n");
}

/* deterministic cache state: slow (1 reader, bounded, zero sleep -> unstarted/partial cancels and in-flight hits)
   vs fast (8 readers, unbounded, guesses settle before next visit -> all guesses finished) must produce bit-identical
   cache residency across all 32 units after every decode visit (both m->pool and m->stream) and identical guess stats */
static void run_det_trace(int readers, uint64_t bound, bool settle_guesses, bool res[32][L * E], bool pool_end[L * E],
                          MembraneStats *out_s)
{
  char err[OSMOS_ERR] = "";
  uint32_t warm[4] = {0, E + 0, 2 * E + 0, 3 * E + 0};
  MembraneOptions o = options(6, 6, warm, 4);
  o.readers = readers, o.ahead_limit = bound;
  Membrane *m = membrane_create(&o, err);
  assert(m && membrane_warm(m, err));
  uint32_t seed = 98765u;
#define DRND(n) ((seed = seed * 1664525u + 1013904223u) >> 8) % (n)
  for (uint32_t v = 0; v < 32; v++)
  {
    const uint32_t l = v % L, next = (l + 1) % L;
    const uint32_t picks[3] = {l * E + DRND(E), l * E + DRND(E), l * E + DRND(E)};
    const uint32_t g[4] = {next * E + DRND(E), next * E + DRND(E), next * E + DRND(E), next * E + DRND(E)};
    visit(m, l, false);
    for (int i = 0; i < 3; i++)
      membrane_score(m, picks[i]);
    for (int i = 0; i < 3; i++)
      assert(membrane_hold(m, picks[i], err));
    assert(membrane_drop_stale(m, err));
    for (int i = 0; i < 3; i++)
    {
      const void *d[POOL_PARTS];
      assert(membrane_wait(m, picks[i], d, err));
      check_dev(picks[i], d);
    }
    assert(membrane_commit(m, err));
    for (uint32_t u = 0; u < L * E; u++)
      res[v][u] = membrane_in_memory(m, u);
    for (int i = 0; i < 4; i++)
      membrane_guess(m, g[i]);
    if (settle_guesses)
      usleep(4000); /* let all guesses finish POOL_PINNED before next visit */
  }
#undef DRND
  membrane_end(m);
  membrane_stats(m, out_s);
  /* flush m->stream with a final passing visit over layer 0 to isolate and snapshot m->pool residency too */
  visit(m, 0, true);
  for (uint32_t e = 0; e < 6; e++)
    take(m, e);
  membrane_end(m);
  for (uint32_t u = 0; u < L * E; u++)
    pool_end[u] = ready(m, u);
  membrane_destroy(m);
}

static void test_guess_deterministic(void)
{
  bool ra[32][L * E], rb[32][L * E], pa[L * E], pb[L * E];
  MembraneStats sa, sb;
  run_det_trace(1, 1, false, ra, pa, &sa);
  run_det_trace(8, 0, true, rb, pb, &sb);
  for (uint32_t v = 0; v < 32; v++)
    for (uint32_t u = 0; u < L * E; u++)
      assert(ra[v][u] == rb[v][u]);
  for (uint32_t u = 0; u < L * E; u++)
    assert(pa[u] == pb[u]);
  assert(sa.streamed == sb.streamed && sa.guessed == sb.guessed && sa.guess_read == sb.guess_read);
  /* prompt read-ahead (membrane_ahead during passing visits) is untouched by membrane_visit */
  char err[OSMOS_ERR] = "";
  Membrane *mp = make(2, 6, NULL, 0);
  visit(mp, 0, true);
  take(mp, 0);
  membrane_ahead(mp, E + 1);
  membrane_ahead(mp, E + 2);
  visit(mp, 1, true);
  take(mp, E + 1);
  visit(mp, 2, true); /* must not cancel E + 2 queued by prompt membrane_ahead */
  take(mp, 2 * E);
  usleep(4000);
  visit(mp, 3, true); /* pumps E + 2 completion */
  assert(membrane_in_memory(mp, E + 2));
  membrane_end(mp);
  membrane_destroy(mp);
  (void)err;
  printf("  guess deterministic: slow (1r bounded, immediate) == fast (8r settled) across 32 visits (streamed=%llu guessed=%llu)\n",
         (unsigned long long)sa.streamed, (unsigned long long)sa.guessed);
}

/* a prompt's read ahead left unheld when decode begins is the prompt's: the decode guesses' cleanup cancels their reads
   alone (membrane_drop_stale's reads_drop_before scoped to guess_u), so it is read whatever the SSD's pace - else a
   read still queued is cancelled and one already read kept, the stream's contents timing's */
static void test_ahead_not_guess(void)
{
  char err[OSMOS_ERR] = "";
  for (int round = 0; round < 20; round++)
  {
    MembraneOptions o = options(4, 2 * E, NULL, 0);
    o.readers = 1;
    Membrane *m = membrane_create(&o, err);
    assert(m);
    visit(m, 0, true);
    take(m, 0);
    for (uint32_t e = 1; e < E; e++)
      membrane_ahead(m, E + e); /* layer 1's reads ahead, none of them held below */
    visit(m, 1, false);         /* decode at once: some of them likely queued still */
    assert(membrane_hold(m, E + 0, err));
    membrane_guess(m, 2 * E + 1);
    assert(membrane_drop_stale(m, err));
    const void *d[POOL_PARTS];
    assert(membrane_wait(m, E + 0, d, err));
    assert(membrane_commit(m, err));
    membrane_end(m);
    for (uint32_t e = 1; e < E; e++) /* each read through: in memory once its end is pumped */
    {
      for (int t = 0; t < 2000 && !membrane_in_memory(m, E + e); t++)
      {
        usleep(500);
        visit(m, 2 + (uint32_t)(t % 2), false);
        membrane_end(m);
      }
      assert(membrane_in_memory(m, E + e));
    }
    membrane_destroy(m);
  }
  printf("  a prompt's unheld reads ahead read through at decode's guess cleanup (20 rounds, 1 reader)\n");
}

/* early guess issue (membrane_guess right after membrane_drop_stale, BEFORE membrane_wait & membrane_commit):
   slow (1 reader, bounded, immediate) vs fast (8 readers, unbounded, settled) must produce bit-identical cache
   residency across both roomy (stream_units=10) and tight (stream_units=6, exercising stale-drain retry) pools */
static void run_early_det_trace(int readers, uint64_t bound, bool settle_guesses, uint32_t stream_units,
                                bool res[32][L * E], bool pool_end[L * E], MembraneStats *out_s)
{
  char err[OSMOS_ERR] = "";
  uint32_t warm[4] = {0, E + 0, 2 * E + 0, 3 * E + 0};
  MembraneOptions o = options(6, stream_units, warm, 4);
  o.readers = readers, o.ahead_limit = bound;
  Membrane *m = membrane_create(&o, err);
  assert(m && membrane_warm(m, err));
  uint32_t seed = 24680u;
#define ERND(n) ((seed = seed * 1664525u + 1013904223u) >> 8) % (n)
  for (uint32_t v = 0; v < 32; v++)
  {
    const uint32_t l = v % L, next = (l + 1) % L;
    const uint32_t picks[3] = {l * E + ERND(E), l * E + ERND(E), l * E + ERND(E)};
    const uint32_t g[4] = {next * E + ERND(E), next * E + ERND(E), next * E + ERND(E), next * E + ERND(E)};
    visit(m, l, false);
    for (int i = 0; i < 3; i++)
      membrane_score(m, picks[i]);
    for (int i = 0; i < 3; i++)
      assert(membrane_hold(m, picks[i], err));
    assert(membrane_drop_stale(m, err));
    for (int i = 0; i < 4; i++)
      membrane_guess(m, g[i]); /* issued EARLY, while layer l reads are still in flight */
    for (int i = 0; i < 3; i++)
    {
      const void *d[POOL_PARTS];
      assert(membrane_wait(m, picks[i], d, err));
      check_dev(picks[i], d);
    }
    assert(membrane_commit(m, err));
    if (settle_guesses)
      usleep(4000);
    for (uint32_t u = 0; u < L * E; u++)
      res[v][u] = membrane_in_memory(m, u);
  }
#undef ERND
  membrane_end(m);
  membrane_stats(m, out_s);
  visit(m, 0, true);
  for (uint32_t e = 0; e < 6; e++)
    take(m, e);
  membrane_end(m);
  for (uint32_t u = 0; u < L * E; u++)
    pool_end[u] = ready(m, u);
  membrane_destroy(m);
}

static void test_early_guess_deterministic(void)
{
  const uint32_t rooms[2] = {10, 6};
  for (int r = 0; r < 2; r++)
  {
    bool ra[32][L * E], rb[32][L * E], pa[L * E], pb[L * E];
    MembraneStats sa, sb;
    run_early_det_trace(1, 1, false, rooms[r], ra, pa, &sa);
    run_early_det_trace(8, 0, true, rooms[r], rb, pb, &sb);
    /* note: res[v][u] is snapshotted after early guesses for v+1 were queued (so stream may hold settled guesses in
       fast mode); check m->pool residency (pa == pb) and exact stats (streamed, guessed, guess_read) across all 32
       visits, plus post-commit residency of all units NOT belonging to the newly guessed next layer */
    for (uint32_t v = 0; v < 32; v++)
    {
      const uint32_t next = (v % L + 1) % L;
      for (uint32_t u = 0; u < L * E; u++)
        if (u / E != next)
          assert(ra[v][u] == rb[v][u]);
    }
    for (uint32_t u = 0; u < L * E; u++)
      assert(pa[u] == pb[u]);
    assert(sa.streamed == sb.streamed && sa.guessed == sb.guessed && sa.guess_read == sb.guess_read);
  }
  printf("  early guess deterministic: slow (1r bounded) == fast (8r settled) on roomy & tight stream pools\n");
}

/* membrane_parts_ready + membrane_reading + membrane_pump_wait: parts 0+1 pointers verified before/at completion */
static void test_parts_ready(void)
{
  char err[OSMOS_ERR] = "";
  const void *dev[POOL_PARTS];
  assert(!membrane_reading(NULL, 0) && !membrane_parts_ready(NULL, 0, 0x3u, dev));
  assert(!membrane_pump_wait(NULL, 0, err) && err[0]);
  MembraneOptions o = options(6, 6, NULL, 0);
  o.readers = 1;
  Membrane *m = membrane_create(&o, err);
  assert(m);
  visit(m, 0, false);
  for (uint32_t e = 0; e < 4; e++)
    assert(membrane_hold(m, e, err));
  bool saw_partial = false;
  for (uint32_t rem = 4; rem > 0;)
  {
    rem = 0;
    for (uint32_t e = 0; e < 4; e++)
    {
      if (membrane_ready(m, e, dev))
        check_dev(e, dev);
      else
      {
        rem++;
        if (membrane_parts_ready(m, e, 0x3u, dev))
        {
          saw_partial = true;
          for (int k = 0; k < 2; k++)
          {
            const uint8_t *b = dev[k];
            for (uint64_t j = 0; j < part_bytes[k]; j++)
              assert(b[j] == byte_at(part_offset(e, k) + j));
          }
        }
      }
    }
    if (rem)
      assert(membrane_pump_wait(m, 0, err));
  }
  for (uint32_t e = 0; e < 4; e++)
  {
    assert(membrane_ready(m, e, dev) && !membrane_reading(m, e));
    assert(membrane_parts_ready(m, e, 0x3u, dev) && membrane_parts_ready(m, e, 0x7u, dev));
    check_dev(e, dev);
  }
  membrane_end(m);
  membrane_destroy(m);
  printf("  parts_ready + pump_wait: 4 units pumped to ready, parts 0+1 verified (early_hits=%d)\n", saw_partial);
}

/* a held unit whose read fails, then a wait for any read: nothing is reading, so nothing will ever wake it - refused
   with the cause, never blocked (0.31.2: the lane's wave loop blocked on its pump before its failed-read check) */
static void test_pump_wait_failed(void)
{
  char path[512], err[OSMOS_ERR] = "";
  snprintf(path, sizeof path, "%s/short_wait.bin", dir);
  FILE *f = fopen(path, "wb");
  assert(f);
  for (uint64_t i = 0; i < UNIT; i++)
    fputc(byte_at(i), f);
  fclose(f);
  const int fd = open(path, O_RDWR);
  assert(fd >= 0);
  const uint32_t bad = 2;
  const PoolUnit kept = units[bad];
  for (int k = 0; k < PARTS; k++)
    units[bad].part[k] = (PoolRange){fd, part_offset(0, k), part_bytes[k]};
  MembraneOptions o = options(6, 6, NULL, 0);
  o.readers = 1;
  Membrane *m = membrane_create(&o, err);
  assert(m);
  assert(ftruncate(fd, 1) == 0); /* the unit's read fails (cut short after create, as a warm start's) */
  visit(m, 0, false);
  assert(membrane_hold(m, bad, err));
  const void *dev[POOL_PARTS];
  alarm(10); /* a hang is this test's failure */
  while (membrane_reading(m, bad))
    assert(membrane_pump_wait(m, bad, err));
  assert(!membrane_ready(m, bad, dev) && !membrane_reading(m, bad));
  err[0] = 0;
  assert(!membrane_pump_wait(m, bad, err) && err[0]);
  alarm(0);
  units[bad] = kept;
  membrane_end(m);
  membrane_destroy(m);
  close(fd);
  printf("  a held unit's failed read, then a wait with nothing reading: refused (%s), never blocked\n", err);
}

/* membrane_begin on a decode guess in m->stream must not strand the unit in m->stream across membrane_commit */
static void test_begin_guess_no_strand(void)
{
  char err[OSMOS_ERR] = "";
  Membrane *m = make(12, 4, NULL, 0);
  visit(m, 0, false);
  const uint32_t g = 1 * E + 2; /* layer 1 unit 2: cold, guessed during layer 0 */
  membrane_guess(m, g);
  assert(membrane_commit(m, err));
  visit(m, 1, false);
  /* settle the guess into m->stream, then acquire via membrane_begin (CPU lane path) */
  while (membrane_reading(m, g))
    assert(membrane_pump_wait(m, g, err));
  assert(membrane_begin(m, g));
  membrane_settle(m);
  assert(membrane_commit(m, err));
  assert(membrane_in_pool(m, g)); /* promoted to m->pool, not stranded in m->stream */
  membrane_end(m);
  membrane_destroy(m);
  printf("  membrane_begin on a decode guess promotes to m->pool on commit (never stranded in m->stream)\n");
}

/* the same, begun while the guess's read is still in flight (ds4's CPU lane: begin, drop_stale, settle, commit): the
   promotion decided at begin, not by when the SSD lands it - promoted either way, as when the read had landed */
static void test_begin_guess_in_flight(void)
{
  char err[OSMOS_ERR] = "";
  Membrane *m = make(12, 4, NULL, 0);
  visit(m, 0, false);
  const uint32_t g = 1 * E + 2;
  membrane_guess(m, g);
  assert(membrane_commit(m, err));
  visit(m, 1, false);
  const bool in_flight = membrane_reading(m, g); /* nothing pumped since the guess: its end not yet seen */
  assert(membrane_begin(m, g));
  assert(membrane_drop_stale(m, err));
  membrane_settle(m);
  assert(membrane_commit(m, err));
  assert(membrane_in_pool(m, g));
  membrane_end(m);
  membrane_destroy(m);
  printf("  membrane_begin on a guess still reading (%s) promotes on commit, as one already read\n",
         in_flight ? "in flight" : "landed");
}

/* eviction-order determinism for membrane_begin on an in-flight guess: holding [g0, r1] where g0 < r1 is an in-flight
   guess (CPU lane via membrane_begin) and r1 is resident in m->pool (GPU lane via membrane_hold) must produce the exact
   same m->pool release order and eviction victim as when g0 had already landed (both via membrane_hold) */
static void test_begin_guess_order_deterministic(void)
{
  char err[OSMOS_ERR] = "";
  const uint32_t warm[2] = {1 * E + 1, 2 * E + 1};
  bool kept[2][L * E];
  bool saw_in_flight = false;
  for (int mode = 0; mode < 2; mode++) /* 0: settled (hold + hold), 1: in-flight (begin + hold) */
  {
    MembraneOptions o = options(2, 4, warm, 2);
    o.readers = mode == 0 ? 4 : 1;
    o.ahead_limit = mode == 0 ? 0 : 1;
    Membrane *m = membrane_create(&o, err);
    assert(m && membrane_warm(m, err));
    visit(m, 0, false);
    membrane_guess(m, 1 * E + 0);
    assert(membrane_commit(m, err));
    if (mode == 0)
      usleep(4000);
    visit(m, 1, false);
    if (mode == 0)
    {
      while (membrane_reading(m, 1 * E + 0))
        assert(membrane_pump_wait(m, 1 * E + 0, err));
      assert(membrane_hold(m, 1 * E + 0, err));
    }
    else
    {
      saw_in_flight = membrane_reading(m, 1 * E + 0);
      assert(membrane_begin(m, 1 * E + 0));
    }
    assert(membrane_hold(m, 1 * E + 1, err)); /* resident in m->pool, ascending id after 1*E+0 */
    assert(membrane_drop_stale(m, err));
    membrane_settle(m);
    assert(membrane_commit(m, err));
    assert(membrane_in_pool(m, 1 * E + 0) && membrane_in_pool(m, 1 * E + 1));
    /* next visit: both 1*E+0 and 1*E+1 released with identical next; one cold pick must evict 1*E+0 in both modes */
    visit(m, 2, false);
    take(m, 2 * E + 0);
    assert(!membrane_in_pool(m, 1 * E + 0) && membrane_in_pool(m, 1 * E + 1) && membrane_in_pool(m, 2 * E + 0));
    for (uint32_t u = 0; u < L * E; u++)
      kept[mode][u] = membrane_in_pool(m, u);
    membrane_end(m);
    membrane_destroy(m);
  }
  for (uint32_t u = 0; u < L * E; u++)
    assert(kept[0][u] == kept[1][u]);
  printf("  membrane_begin guess eviction rank matches membrane_hold (in_flight=%d)\n", saw_in_flight);
}

/* 32-visit mixed CPU/GPU guess-split trace: fast (8r settled -> every guess hit via membrane_hold) vs slow (1r bounded
   -> in-flight guess hits via membrane_begin, matching ds4's fwd_cpu_takes split) must produce identical m->pool
   residency on every single visit */
static void run_begin_guess_trace(int readers, uint64_t bound, bool settle, bool pool_at[32][L * E], int *n_begin)
{
  char err[OSMOS_ERR] = "";
  uint32_t warm[4] = {0, E + 0, 2 * E + 0, 3 * E + 0};
  MembraneOptions o = options(6, 6, warm, 4);
  o.readers = readers, o.ahead_limit = bound;
  Membrane *m = membrane_create(&o, err);
  assert(m && membrane_warm(m, err));
  int nb = 0;
  uint32_t seed = 13579u;
#define BRND(n) ((seed = seed * 1664525u + 1013904223u) >> 8) % (n)
  for (uint32_t v = 0; v < 32; v++)
  {
    const uint32_t l = v % L, next = (l + 1) % L;
    uint32_t picks[3] = {l * E + BRND(E), l * E + BRND(E), l * E + BRND(E)};
    for (int i = 0; i < 3; i++) /* ascending expert id order (matches moe_route) */
      for (int j = i + 1; j < 3; j++)
        if (picks[j] < picks[i])
        {
          const uint32_t t = picks[i];
          picks[i] = picks[j], picks[j] = t;
        }
    const uint32_t g[4] = {next * E + BRND(E), next * E + BRND(E), next * E + BRND(E), next * E + BRND(E)};
    visit(m, l, false);
    bool on_cpu[3] = {false, false, false};
    for (int i = 0; i < 3; i++)
    {
      if (membrane_in_stream(m, picks[i]))
      {
        on_cpu[i] = true, nb++;
        assert(membrane_begin(m, picks[i]));
      }
      else
        assert(membrane_hold(m, picks[i], err));
    }
    assert(membrane_drop_stale(m, err));
    for (int i = 0; i < 3; i++)
      if (!on_cpu[i])
      {
        const void *d[POOL_PARTS];
        assert(membrane_wait(m, picks[i], d, err));
        check_dev(picks[i], d);
      }
    membrane_settle(m);
    assert(membrane_commit(m, err));
    for (uint32_t u = 0; u < L * E; u++)
      pool_at[v][u] = membrane_in_pool(m, u);
    for (int i = 0; i < 4; i++)
      membrane_guess(m, g[i]);
    if (settle)
      usleep(4000);
  }
#undef BRND
  membrane_end(m);
  membrane_destroy(m);
  if (n_begin)
    *n_begin = nb;
}

static void test_begin_guess_trace_deterministic(void)
{
  bool pa[32][L * E], pb[32][L * E];
  int na = 0, nb = 0;
  run_begin_guess_trace(8, 0, true, pa, &na);
  run_begin_guess_trace(1, 1, false, pb, &nb);
  assert(nb > 0); /* slow run genuinely exercised in-flight membrane_begin guess hits */
  for (uint32_t v = 0; v < 32; v++)
    for (uint32_t u = 0; u < L * E; u++)
      assert(pa[v][u] == pb[v][u]);
  printf("  membrane_begin mixed CPU/GPU guess split: bit-identical m->pool across all 32 visits (begin_hits: fast=%d slow=%d)\n",
         na, nb);
}

/* a decode guess begun while reading, then a copy failure on another unit before commit: membrane_end still drains the
   in-flight guess and drops its m->stream copy cleanly (no stray guess left in m->stream) */
static void test_begin_guess_end_after_copy_fail(void)
{
  char err[OSMOS_ERR] = "";
  MembraneOptions o = options(6, 4, NULL, 0);
  o.readers = 1, o.ahead_limit = 1;
  Membrane *m = membrane_create(&o, err);
  assert(m);
  visit(m, 0, true);
  take(m, 1 * E + 1); /* non-guess unit pinned in m->stream so hold() hits synchronous promote() */
  visit(m, 0, false);
  membrane_guess(m, 1 * E + 0);
  assert(membrane_commit(m, err));
  visit(m, 1, false);
  assert(membrane_begin(m, 1 * E + 0));
  copy_fails = true;
  assert(!membrane_hold(m, 1 * E + 1, err) && err[0]); /* sets m->n_failed while 1*E+0 may still be reading */
  membrane_end(m);
  copy_fails = false;
  assert(!membrane_in_memory(m, 1 * E + 0) && !membrane_reading(m, 1 * E + 0));
  visit(m, 2, false); /* pumps any straggler; 1*E+0 must remain cold (never stranded in m->stream) */
  assert(!membrane_in_memory(m, 1 * E + 0));
  membrane_end(m);
  membrane_destroy(m);
  printf("  membrane_begin guess + copy failure before commit: membrane_end drains & drops stream copy cleanly\n");
}

/* a prompt read-ahead (membrane_ahead) still reading when decode holds it promotes to m->pool at commit, matching one
   that had already landed before membrane_hold */
static void test_ahead_reading_promotes(void)
{
  char err[OSMOS_ERR] = "";
  MembraneOptions o = options(6, 4, NULL, 0);
  o.readers = 1;
  Membrane *m = membrane_create(&o, err);
  assert(m);
  visit(m, 0, true);
  membrane_ahead(m, 1 * E + 3);
  visit(m, 1, false);
  const bool in_flight = membrane_reading(m, 1 * E + 3);
  take(m, 1 * E + 3);
  assert(membrane_commit(m, err));
  assert(membrane_in_pool(m, 1 * E + 3));
  membrane_end(m);
  membrane_destroy(m);
  printf("  prompt read-ahead held while reading (%s) promotes to m->pool on commit\n",
         in_flight ? "in flight" : "landed");
}

/* a decode guess begun while reading whose file read fails: promote_pending terminates cleanly without hanging, skips
   promotion, and end_holds releases its hold cleanly */
static void test_begin_guess_failed_read(void)
{
  char path[512], err[OSMOS_ERR] = "";
  snprintf(path, sizeof path, "%s/short_guess.bin", dir);
  FILE *f = fopen(path, "wb");
  assert(f);
  for (uint64_t i = 0; i < UNIT; i++)
    fputc(byte_at(i), f);
  fclose(f);
  const int fd = open(path, O_RDWR);
  assert(fd >= 0);
  const uint32_t bad = 1 * E + 2;
  const PoolUnit kept = units[bad];
  for (int k = 0; k < PARTS; k++)
    units[bad].part[k] = (PoolRange){fd, part_offset(0, k), part_bytes[k]};
  MembraneOptions o = options(6, 4, NULL, 0);
  o.readers = 1;
  Membrane *m = membrane_create(&o, err);
  assert(m);
  assert(ftruncate(fd, 1) == 0);
  alarm(10);
  visit(m, 0, false);
  membrane_guess(m, bad);
  assert(membrane_commit(m, err));
  visit(m, 1, false);
  assert(membrane_begin(m, bad));
  assert(membrane_drop_stale(m, err));
  membrane_settle(m);
  assert(membrane_commit(m, err));
  assert(!membrane_in_pool(m, bad) && !membrane_in_memory(m, bad));
  membrane_end(m);
  alarm(0);
  units[bad] = kept;
  membrane_destroy(m);
  close(fd);
  printf("  membrane_begin on a failed guess read: commit terminates cleanly, hold released, no hang\n");
}

static void test_resident_frac(void)
{
  assert(membrane_resident_frac(NULL) == 0.0f);
  /* 32 total units: room=8 -> 0.25, room=16 -> 0.50, room=32 -> 1.0 */
  Membrane *q = make(L * E / 4, 2, NULL, 0);
  const float fq = membrane_resident_frac(q);
  assert(fq > 0.24f && fq < 0.26f);
  membrane_destroy(q);

  Membrane *h = make(L * E / 2, 2, NULL, 0);
  const float fh = membrane_resident_frac(h);
  assert(fh > 0.49f && fh < 0.51f);
  membrane_destroy(h);

  Membrane *w = make(L * E, 2, NULL, 0);
  assert(membrane_resident_frac(w) == 1.0f);
  membrane_destroy(w);

  /* pruned subset: only half of units live -> room=L*E/2 covers 100% of live bytes -> 1.0 */
  bool live[L * E];
  for (uint32_t u = 0; u < L * E; u++)
    live[u] = (u % 2 == 0);
  MembraneOptions o = options(L * E / 2, 2, NULL, 0);
  o.live = live;
  char err[OSMOS_ERR] = "";
  Membrane *p = membrane_create(&o, err);
  assert(p);
  assert(membrane_resident_frac(p) == 1.0f);
  membrane_destroy(p);
  printf("  resident_frac: NULL=0, quarter=0.25, half=0.50, whole/pruned-fit=1.0\n");
}

int main(void)
{
  printf("[test_membrane] start\n");
  assert(mkdtemp(dir));
  const int fd = file();
  make_units(fd);
  assert(pool_unit_bytes(&units[0], 0) == UNIT);
  for (int bound = 0; bound < 2; bound++) /* reads ahead a job at a time: which units are where, and when, the same */
  {
    ahead_limit = bound ? 1 : 0;
    printf(bound ? " under a bound on reads ahead (a job at a time):\n" : " no bound on reads ahead:\n");
    test_refusals();
    test_decode_keeps();
    test_prompt_passes();
    test_promotion();
    test_promote_full();
    test_copy_fails();
    test_guess();
    test_warm();
    test_guess_isolation();
    test_drop_stale();
    test_guess_deterministic();
    test_early_guess_deterministic();
    test_parts_ready();
    test_pump_wait_failed();
    test_begin_guess_no_strand();
    test_begin_guess_in_flight();
    test_begin_guess_order_deterministic();
    test_begin_guess_trace_deterministic();
    test_begin_guess_failed_read();
    test_begin_guess_end_after_copy_fail();
    test_ahead_reading_promotes();
    test_ahead_not_guess();
    test_resident_frac();
    test_warm_failed();
    test_drift();
    test_whole();
    test_dead();
    test_full();
    test_walk();
  }
  close(fd);
  char cmd[600];
  snprintf(cmd, sizeof cmd, "rm -rf %s", dir);
  assert(system(cmd) == 0);
  printf("[test_membrane] ok\n");
  return 0;
}
