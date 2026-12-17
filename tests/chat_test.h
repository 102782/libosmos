/* shared JSONL fixture helpers for tests/test_chat*.c */
#pragma once

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/text/json.h"

static inline char *chat_slurp_line(FILE *f, size_t *n)
{
  size_t cap = 1 << 16, len = 0;
  char *b = malloc(cap);
  int c = EOF;
  while (b && (c = fgetc(f)) != EOF && c != '\n')
  {
    if (len + 1 == cap)
    {
      char *g = realloc(b, cap *= 2);
      if (!g)
        return free(b), NULL;
      b = g;
    }
    b[len++] = (char)c;
  }
  if (!b || (c == EOF && !len))
    return free(b), NULL;
  *n = len;
  return b;
}

static inline void chat_expect(const char *what, int i, const char *got, size_t gn, const char *want, size_t wn)
{
  if (gn == wn && memcmp(got, want, wn) == 0)
    return;
  size_t k = 0;
  while (k < gn && k < wn && got[k] == want[k])
    k++;
  printf("  %s %d: differs at byte %zu of %zu (ours %zu)\n   ours: ...%.*s\n   want: ...%.*s\n", what, i, k, wn, gn,
         (int)(gn - k < 200 ? gn - k : 200), got + k, (int)(wn - k < 200 ? wn - k : 200), want + k);
  exit(1);
}

static inline const Json *chat_or_null(const Json *v) { return v && v->type != JSON_NULL ? v : NULL; }
