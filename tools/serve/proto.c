/* protocol output, clock, token-id buffer, sampling/EOS helpers, and unified framed/unframed emitters */
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h> /* write() to the protocol fd (the port routes a Winsock one to send()) */

#include "multi.h"
#include "osmos/err.h"

#ifdef _WIN32 /* WIN-6.1: as api's child stdout is a Winsock socket the CRT cannot write (port_win.c);
                 build the protocol text here and send() it through the fd registry. shortcut: 256 KiB
                 fits a max-tokens batch of T lines; anything longer truncates one line, revisit then. */
static char obuf[1 << 18];
static size_t olen;

static void out_append(va_list a, const char *fmt)
{
  if (olen + 1024 > sizeof obuf) /* no single protocol line nears 1 KiB (ERR caps its reason) */
    (void)out_flush();
  const int n = vsnprintf(obuf + olen, sizeof obuf - olen, fmt, a);
  if (n > 0)
    olen += (size_t)n;
}
#endif

double now_ms(void)
{
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

void out(const char *fmt, ...)
{
  va_list a;
  va_start(a, fmt);
#ifdef _WIN32
  out_append(a, fmt);
  va_end(a);
  (void)out_flush(); /* the api waits on these lines; send now, like the fflush it replaced */
#else
  vprintf(fmt, a);
  va_end(a);
  fflush(stdout);
#endif
}

void out_q(const char *fmt, ...)
{
  va_list a;
  va_start(a, fmt);
#ifdef _WIN32
  out_append(a, fmt);
#else
  vprintf(fmt, a);
#endif
  va_end(a);
}

bool out_flush(void)
{
#ifdef _WIN32
  if (!olen)
    return true;
  const ssize_t k = write(osmos_out_fd(), obuf, olen);
  olen = 0;
  return k > 0;
#else
  return fflush(stdout) == 0 && !ferror(stdout);
#endif
}

bool ids_push_n(Ids *a, const int32_t *src, uint32_t k)
{
  if (!k)
    return true;
  if (k > UINT32_MAX - a->n)
    return false;
  const uint32_t need = a->n + k;
  if (need > a->cap)
  {
    uint32_t cap = a->cap ? a->cap : 4096;
    while (cap < need)
      cap = cap > UINT32_MAX / 2 ? need : cap * 2;
    int32_t *v = realloc(a->v, (size_t)cap * sizeof *v);
    if (!v)
      return false;
    a->v = v, a->cap = cap;
  }
  memcpy(a->v + a->n, src, (size_t)k * sizeof *src);
  a->n = need;
  return true;
}

bool ids_push(Ids *a, int32_t x) { return ids_push_n(a, &x, 1); }

bool server_spec(const Server *sv, const Gen *g)
{
  return g->spec < 0 ? osmos_block(sv->e) != 0 : g->spec != 0;
}

bool server_eos(const Server *sv, int32_t t)
{
  for (int i = 0; i < sv->n_eos; i++)
    if (sv->eos[i] == t)
      return true;
  return false;
}

/* an end token before the answer has begun (--answer-after) is refused for the row's best other token, at the same
   position key (held->n + n) */
bool server_answer(Server *sv, const OsmosSampling *samp, const Ids *held, const int32_t *extra, uint32_t n,
                   uint32_t row, int32_t *pick, char err[OSMOS_ERR])
{
  if (!sv->answer.blank || !server_eos(sv, *pick) || !answer_unbegun(&sv->answer, held->v, held->n, extra, n))
    return true;
  return osmos_sample_except(sv->e, row, samp, (uint64_t)held->n + n, sv->eos, (uint32_t)sv->n_eos, pick, err);
}

void emit_tok_q(const Multi *m, const Lane *ln, int32_t tok)
{
  if (m->framed)
    out_q("T %lld %d\n", ln->g.rid, tok);
  else
    out_q("T %d\n", tok);
}

void emit_err(const Multi *m, bool has_rid, long long rid, const char *why)
{
  if (m->framed && has_rid)
    out("ERR %lld %s\n", rid, why);
  else
    out("ERR %s\n", why);
}

void emit_done_q(const Multi *m, long long rid, long long produced, uint32_t prompt, double pms, double dms,
                 const char *why, long long acc, long long drafted, uint32_t reused)
{
  if (m->framed)
    out_q("DONE %lld %lld %u %.1f %.1f %s %lld %lld %u 0 0\n", rid, produced, prompt, pms, dms, why, acc, drafted,
          reused);
  else
    out_q("DONE %lld %u %.1f %.1f %s %lld %lld %u 0 0\n", produced, prompt, pms, dms, why, acc, drafted, reused);
}

void emit_pp_q(const Multi *m, const Lane *ln, uint32_t n, double ms)
{
  const double rate = ms > 0.0 ? (ln->c->held.n - ln->reused) / (ms / 1e3) : 0.0;
  const char *via = ln->c->via ? ln->c->via : "none";
  if (m->framed)
    out_q("PP %lld %u %u %.1f %.1f %u %s\n", ln->g.rid, ln->c->held.n, n, ms, rate, ln->reused, via);
  else
    out_q("PP %u %u %.1f %.1f %u %s\n", ln->c->held.n, n, ms, rate, ln->reused, via);
}

void emit_pp(const Multi *m, const Lane *ln, uint32_t n, double ms)
{
  emit_pp_q(m, ln, n, ms);
  (void)out_flush();
}

void emit_img(const Multi *m, bool has_rid, long long rid, const char *hash, const OsmosImage *im)
{
  if (m->framed && has_rid)
    out("IMG %lld %s %u %u %u\n", rid, hash, im->t, im->h, im->w);
  else
    out("IMG %s %u %u %u\n", hash, im->t, im->h, im->w);
}
