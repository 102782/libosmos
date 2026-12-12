/* prompt piece reading, image span substitution with reusable scratch buffers, and mark-stop splits (serve.h) */
#include <stdlib.h>
#include <string.h>

#include "osmos/err.h"
#include "serve.h"

static bool piece_has_images(const Gen *g, uint32_t at, uint32_t k)
{
  for (uint32_t i = 0; i < g->n_img; i++)
  {
    const GenImage *m = &g->img[i];
    const uint32_t a = m->at > at ? m->at : at;
    const uint32_t e = m->at + m->im.rows < at + k ? m->at + m->im.rows : at + k;
    if (a < e)
      return true;
  }
  return false;
}

static bool read_piece(Conv *c, const Server *sv, const Gen *g, uint32_t k, uint32_t n, bool seed)
{
  if (!k)
    return true;
  if (k > c->read_seqs_cap)
  {
    OsmosSeq **nseq = realloc(c->read_seqs, (size_t)k * sizeof *nseq);
    if (!nseq)
      return osmos_fail(c->err, "out of memory"), false;
    c->read_seqs = nseq, c->read_seqs_cap = k;
  }
  for (uint32_t i = 0; i < k; i++)
    c->read_seqs[i] = c->s;
  const int32_t *p = g->ids;
  const uint32_t at = c->held.n;
  bool ok;
  if (g->n_img && piece_has_images(g, at, k))
  {
    if (k > c->read_toks_cap)
    {
      int32_t *nt = realloc(c->read_toks, (size_t)k * sizeof *nt);
      if (!nt)
        return osmos_fail(c->err, "out of memory"), false;
      c->read_toks = nt, c->read_toks_cap = k;
    }
    if (g->n_img > c->read_spans_cap)
    {
      OsmosSpan *ns = realloc(c->read_spans, (size_t)g->n_img * sizeof *ns);
      if (!ns)
        return osmos_fail(c->err, "out of memory"), false;
      c->read_spans = ns, c->read_spans_cap = g->n_img;
    }
    memcpy(c->read_toks, p + at, (size_t)k * sizeof *c->read_toks);
    uint32_t ns = 0;
    for (uint32_t i = 0; i < g->n_img; i++)
    {
      const GenImage *m = &g->img[i];
      const uint32_t a = m->at > at ? m->at : at;
      const uint32_t e = m->at + m->im.rows < at + k ? m->at + m->im.rows : at + k;
      if (a >= e)
        continue;
      for (uint32_t t = a; t < e; t++)
        c->read_toks[t - at] = m->pad;
      c->read_spans[ns++] = (OsmosSpan){a - at, e - a, a - m->at, &m->im};
    }
    ok = osmos_read_spans(sv->e, c->read_seqs, c->read_toks, k, c->read_spans, ns, c->err);
  }
  else
    ok = osmos_read(sv->e, c->read_seqs, p + at, k, c->err);
  if (ok && !ids_push_n(&c->held, p + at, k))
    return osmos_fail(c->err, "out of memory"), false;
  if (!ok)
    return false;
  c->prompt_len = c->held.n;
  const uint32_t back = sv->window ? sv->window + 1 : 0;
  const uint32_t lo = n > back && n - back > at ? n - back : at;
  return !seed || lo >= at + k || oseq_seed(c->s, (int32_t)lo, (int32_t)(at + k), c->err);
}

uint32_t conv_prompt_end(const Conv *c, uint32_t n, uint32_t mark)
{
  return mark > c->held.n && mark < n - 1 ? mark : n;
}

bool conv_read(Conv *c, const Server *sv, const Gen *g, uint32_t k, uint32_t n, uint32_t mark, bool seed,
               uint32_t *row)
{
  if (!k)
    return osmos_fail(c->err, "empty prompt read"), false;
  if (mark && mark < n - 1 && mark == c->prompt.n && mark != c->user.n)
  {
    const Point t = c->user;
    c->user = c->prompt, c->prompt = t, c->prompt.n = 0;
  }
  if (n > 1 && c->held.n == n - 1 && c->prompt.n != n - 1)
    conv_take_point(c, &c->prompt, "prompt's");
  const uint32_t end = c->held.n + k, stops[2] = {mark < n - 1 ? mark : 0, n - 1};
  uint32_t len = 0, at_end = conv_prompt_end(c, n, mark);
  for (int i = 0; i < 2; i++)
    if (stops[i] > c->held.n && stops[i] <= end)
    {
      len = stops[i] - c->held.n;
      if (!read_piece(c, sv, g, len, at_end, seed))
        return false;
      conv_take_point(c, i ? &c->prompt : &c->user, i ? "prompt's" : "last user turn's");
      if (!i && !oseq_prompt(c->s, n))
        return osmos_fail(c->err, "the prompt's end not past its mark"), false;
      at_end = n;
    }
  if (c->held.n < end)
  {
    len = end - c->held.n;
    if (!read_piece(c, sv, g, len, at_end, seed))
      return false;
  }
  *row = len - 1;
  return true;
}
