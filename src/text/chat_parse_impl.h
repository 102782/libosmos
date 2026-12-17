/* shared completion-parser helpers across chat_*_parse.c and chat_parse.c */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <string.h>

#include "osmos/text/json.h"

typedef struct Span
{
  const char *p;
  size_t n;
} Span;

static inline bool cspan_starts(Span s, const char *lit)
{
  const size_t k = strlen(lit);
  return s.n >= k && !memcmp(s.p, lit, k);
}

static inline Span cspan_past(Span s, size_t n) { return (Span){s.p + n, s.n - n}; }

/* map a span within `shape` onto the corresponding slice of `text` without cross-allocation pointer subtraction UB */
static inline Span cspan_on(Span s, const char *shape, const char *text)
{
  return s.n ? (Span){text + (size_t)(s.p - shape), s.n} : (Span){"", 0};
}

static inline bool cspan_take(Span *s, const char *lit)
{
  const size_t k = strlen(lit);
  if (s->n < k || memcmp(s->p, lit, k))
    return false;
  s->p += k, s->n -= k;
  return true;
}

static inline bool cspan_upto(Span *s, const char *stop, Span *before)
{
  const size_t k = strlen(stop);
  const char *at = memmem(s->p, s->n, stop, k);
  if (!at)
    return false;
  *before = (Span){s->p, (size_t)(at - s->p)};
  const size_t past = (size_t)(at - s->p) + k;
  s->p += past, s->n -= past;
  return true;
}

/* true iff none of the NULL-terminated refused special tokens appear in s */
static inline bool cspan_clean(Span s, const char *const *refused)
{
  for (size_t i = 0; refused[i]; i++)
    if (memmem(s.p, s.n, refused[i], strlen(refused[i])))
      return false;
  return true;
}

/* emit {"type": "function", "function": {"name": ..., "arguments": ...}} into calls */
static inline void chat_emit_call(JsonBuf *calls, const char *name, size_t name_n, const char *args, size_t args_n)
{
  json_puts(calls, "{\"type\": \"function\", \"function\": {\"name\": ");
  json_dump_string(calls, name, name_n);
  json_puts(calls, ", \"arguments\": ");
  json_dump_string(calls, args ? args : "", args_n);
  json_puts(calls, "}}");
}

/* emit {"role": "assistant", "content": ..., "reasoning_content": ..., "tool_calls": ...} into out */
static inline void chat_emit_assistant(JsonBuf *out, const char *content, size_t content_n, const char *reasoning,
                                       size_t reasoning_n, const char *calls_json, size_t calls_n)
{
  json_puts(out, "{\"role\": \"assistant\", \"content\": ");
  json_dump_string(out, content ? content : "", content_n);
  json_puts(out, ", \"reasoning_content\": ");
  json_dump_string(out, reasoning ? reasoning : "", reasoning_n);
  json_puts(out, ", \"tool_calls\": ");
  if (calls_json)
    json_put(out, calls_json, calls_n);
  else
    json_puts(out, "[]");
  json_puts(out, "}");
}
