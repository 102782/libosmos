/* streamed answer state machine (answer.h): O(T) incremental marker scanning (scanned cursor), wrote_any flush
   tracking for accurate keep-alive timers, and UTF-8 / marker holdback */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "answer.h"
#include "osmos/text/chat_qwen.h"

bool answer_take(Answer *s, const Tokenizer *t, int32_t id)
{
  char piece[TOKENIZER_PIECE_MAX];
  const int k = tokenizer_piece(t, id, true, piece);
  if (k <= 0)
    return true;
  const size_t was = s->shape.n;
  json_put(&s->text, piece, (size_t)k), json_put(&s->shape, piece, (size_t)k);
  if (s->text.oom || s->shape.oom)
    return false;
  if (tokenizer_special(t, id))
    s->run = s->shape.n;
  else
  {
    const size_t from = was > s->run + TOKENIZER_PIECE_MAX - 1 ? was - (TOKENIZER_PIECE_MAX - 1) : s->run;
    tokenizer_defuse(t, s->shape.p + from, s->shape.n - from);
  }
  return true;
}

static bool ensure_chunk_head(Answer *s)
{
  if (s->chunk_head.n)
    return !s->chunk_head.oom;
  json_puts(&s->chunk_head, "data: {\"id\": \"");
  json_puts(&s->chunk_head, s->id);
  json_puts(&s->chunk_head, "\", \"object\": \"chat.completion.chunk\"");
  char t[64];
  snprintf(t, sizeof t, ", \"created\": %lld, \"model\": ", s->created);
  json_puts(&s->chunk_head, t);
  json_dump_string(&s->chunk_head, s->model, strlen(s->model));
  json_puts(&s->chunk_head, ", \"choices\": [{\"index\": 0, \"delta\": ");
  return !s->chunk_head.oom;
}

void answer_free(Answer *s)
{
  free(s->text.p), free(s->shape.p), free(s->chunk_head.p), free(s->scratch.p);
  s->text.p = s->shape.p = s->chunk_head.p = s->scratch.p = NULL;
}

bool answer_chunk(Answer *s, const char *delta, const char *finish, const char *extra)
{
  if (s->gone || !s->stream)
    return !s->gone;
  if (!ensure_chunk_head(s))
    return s->gone = s->oom = true, false;
  s->scratch.n = 0;
  s->scratch.oom = false;
  json_put(&s->scratch, s->chunk_head.p, s->chunk_head.n);
  json_puts(&s->scratch, delta);
  json_puts(&s->scratch, ", \"finish_reason\": ");
  if (finish)
    json_dump_string(&s->scratch, finish, strlen(finish));
  else
    json_puts(&s->scratch, "null");
  json_puts(&s->scratch, "}]"), json_puts(&s->scratch, extra), json_puts(&s->scratch, "}\n\n");
  if (s->scratch.oom)
    s->gone = s->oom = true;
  else if (http_stream_raw(s->fd, s->scratch.p, s->scratch.n))
    s->wrote_any = true;
  else
    s->gone = true;
  return !s->gone;
}

static void delta(Answer *s, const char *p, size_t n)
{
  if (!n)
    return;
  s->begun = true;
  if (s->gone || !s->stream)
    return;
  if (!ensure_chunk_head(s))
  {
    s->gone = s->oom = true;
    return;
  }
  s->scratch.n = 0;
  s->scratch.oom = false;
  json_put(&s->scratch, s->chunk_head.p, s->chunk_head.n);
  json_puts(&s->scratch, s->phase == PHASE_REASONING ? "{\"reasoning_content\": " : "{\"content\": ");
  json_dump_string(&s->scratch, p, n);
  json_puts(&s->scratch, "}, \"finish_reason\": null}]}\n\n");
  if (s->scratch.oom)
    s->gone = s->oom = true;
  else if (http_stream_raw(s->fd, s->scratch.p, s->scratch.n))
    s->wrote_any = true;
  else
    s->gone = true;
}

static size_t held_suffix(const char *p, size_t n, const char *const *marks, const size_t *mlen, int nm)
{
  size_t keep = 0;
  for (int m = 0; m < nm; m++)
    for (size_t k = mlen[m] ? mlen[m] - 1 : 0; k; k--)
      if (k <= n && !memcmp(p + n - k, marks[m], k))
      {
        keep = k > keep ? k : keep;
        break;
      }
  size_t j = n;
  while (j && n - j < 3 && ((unsigned char)p[j - 1] & 0xC0) == 0x80)
    j--;
  if (j)
  {
    const unsigned char lead = (unsigned char)p[j - 1];
    const size_t need = lead >= 0xF0 ? 4 : lead >= 0xE0 ? 3 : lead >= 0xC0 ? 2 : 1;
    if (n - (j - 1) < need && n - (j - 1) > keep)
      keep = n - (j - 1);
  }
  return keep;
}

static bool all_ascii_ws(const char *p, size_t n)
{
  for (size_t i = 0; i < n; i++)
  {
    const char c = p[i];
    if (c != ' ' && c != '\t' && c != '\r' && c != '\n')
      return false;
  }
  return true;
}

void answer_advance(Answer *s)
{
  if (!s->shape.p || !s->text.p || s->sent >= s->text.n)
    return;
  while (s->phase != PHASE_DONE)
  {
    if (s->sent >= s->text.n)
      return;
    if (s->d->header && s->boundary)
    {
      DialectField field;
      const long h = s->d->header(s->shape.p + s->sent, s->text.n - s->sent, &field);
      if (h < 0)
        return;
      if (field == DIALECT_DONE)
      {
        s->cut = s->phase, s->phase = PHASE_DONE;
        return;
      }
      const Phase next = field == DIALECT_REASONING ? PHASE_REASONING : PHASE_CONTENT;
      s->begun = s->begun && next == s->phase, s->phase = next, s->sent += (size_t)h, s->scanned = s->sent,
      s->boundary = false;
      continue;
    }
    if (s->d->trims && !s->begun)
    {
      s->sent += qchat_space_lead(s->shape.p + s->sent, s->text.n - s->sent);
      if (s->scanned < s->sent)
        s->scanned = s->sent;
    }
    const char *p = s->shape.p + s->sent, *said = s->text.p + s->sent;
    const size_t n = s->text.n - s->sent;
    if (!n)
      return;
    const char *own = s->phase == PHASE_REASONING ? s->d->think_end : s->d->block_end ? s->d->block_end : s->d->calls_open;
    const char *marks[2 + DIALECT_REFUSED_MAX] = {own, s->d->eos};
    size_t mlen[2 + DIALECT_REFUSED_MAX] = {strlen(own), strlen(s->d->eos)};
    int nm = 2;
    size_t max_mlen = mlen[0] > mlen[1] ? mlen[0] : mlen[1];
    for (int k = 0; s->d->refused[k]; k++)
      if (strcmp(s->d->refused[k], marks[0]) && strcmp(s->d->refused[k], marks[1]))
      {
        marks[nm] = s->d->refused[k], mlen[nm] = strlen(marks[nm]);
        if (mlen[nm] > max_mlen)
          max_mlen = mlen[nm];
        nm++;
      }
    /* only search the newly arrived tail plus (max_mlen - 1) overlap so held runs stay O(T), not O(T^2) */
    const size_t prev_scanned = s->scanned > s->sent ? s->scanned : s->sent;
    const size_t scan_off =
        prev_scanned > s->sent + max_mlen - 1 ? prev_scanned - (max_mlen - 1) - s->sent : 0;
    const char *at = NULL;
    int which = 0;
    for (int m = 0; m < nm; m++)
    {
      const char *q = memmem(p + scan_off, n - scan_off, marks[m], mlen[m]);
      if (q && (!at || q < at))
        at = q, which = m;
    }
    if (!at)
    {
      const size_t keep = held_suffix(p, n, marks, mlen, nm);
      size_t out = n - keep;
      if (s->d->trims && out > 0)
      {
        /* fast O(delta) check when previous held buffer was already all trailing whitespace and new bytes are too
           (held_ws: a marker's held prefix - a trailing '<' - is not whitespace, and goes out with what follows) */
        const size_t prev_rel = prev_scanned - s->sent;
        if (prev_rel > 0 && s->held_ws && prev_rel <= out && all_ascii_ws(p + prev_rel, out - prev_rel))
          out = 0;
        else
          out -= qchat_space_trail(p, out);
      }
      delta(s, said, out);
      s->sent += out;
      s->scanned = s->text.n;
      s->held_ws = all_ascii_ws(p + n - keep, keep); /* (the rest held is trailing whitespace) */
      return;
    }
    size_t e = (size_t)(at - p);
    if (which >= 2)
      e -= held_suffix(p, e, marks, mlen, nm);
    if (s->d->trims)
      e -= qchat_space_trail(p, e);
    delta(s, said, e);
    if (which == 0 && s->d->header)
      s->sent += (size_t)(at - p) + strlen(own), s->scanned = s->sent, s->boundary = true;
    else if (which == 0 && s->phase == PHASE_REASONING)
      s->phase = PHASE_CONTENT, s->begun = false, s->sent += (size_t)(at - p) + strlen(s->d->think_end),
      s->scanned = s->sent;
    else
      s->cut = s->phase, s->phase = PHASE_DONE, s->sent += e, s->scanned = s->sent;
  }
}

void answer_flush(Answer *s)
{
  if (!s->shape.p || !s->text.p || s->sent >= s->text.n)
    return;
  size_t n = s->text.n - s->sent;
  const size_t eos = strlen(s->d->eos);
  if (n >= eos && !memcmp(s->shape.p + s->text.n - eos, s->d->eos, eos))
    n -= eos;
  if (s->phase == PHASE_DONE)
    s->phase = s->cut;
  if (s->d->header)
  {
    const size_t end_n = strlen(s->d->block_end), limit = s->sent + n;
    while (s->sent < limit)
    {
      if (s->boundary)
      {
        DialectField field;
        const long h = s->d->header(s->shape.p + s->sent, limit - s->sent, &field);
        if (h <= 0 || (field != DIALECT_REASONING && field != DIALECT_CONTENT))
          break;
        s->phase = field == DIALECT_REASONING ? PHASE_REASONING : PHASE_CONTENT;
        s->sent += (size_t)h, s->boundary = false;
      }
      const char *e = memmem(s->shape.p + s->sent, limit - s->sent, s->d->block_end, end_n);
      const size_t r = e ? (size_t)(e - (s->shape.p + s->sent)) : limit - s->sent;
      delta(s, s->text.p + s->sent, r);
      s->sent += r + (e ? end_n : 0);
      if (e)
        s->boundary = true;
    }
    return;
  }
  if (s->phase == PHASE_REASONING)
  {
    const char *end = memmem(s->shape.p + s->sent, n, s->d->think_end, strlen(s->d->think_end));
    const size_t r = end ? (size_t)(end - (s->shape.p + s->sent)) : n;
    const size_t trail = end && s->d->trims ? qchat_space_trail(s->shape.p + s->sent, r) : 0;
    delta(s, s->text.p + s->sent, r - trail);
    s->phase = PHASE_CONTENT, s->sent += r, n -= r;
    const size_t skip = end ? strlen(s->d->think_end) : 0;
    s->sent += skip, n -= skip;
    if (end && s->d->trims)
    {
      const size_t lead = qchat_space_lead(s->shape.p + s->sent, n);
      s->sent += lead, n -= lead;
    }
  }
  delta(s, s->text.p + s->sent, n);
  s->sent += n;
}
