/* shared chat-template helpers and limits across all 7 dialects in src/text/ */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <string.h>

#include "osmos/text/json.h"

/* memory budget for parsing nested JSON inside tool-call arguments (matches osmos-api's API_TREE_MAX) */
#define CHAT_ARGS_BUDGET (34u << 20)

/* length-safe exact JSON string match (prevents embedded NUL truncation via strcmp) */
static inline bool is_jstr(const Json *v, const char *lit)
{
  const size_t n = strlen(lit);
  return v && v->type == JSON_STRING && v->len == n && memcmp(v->s, lit, n) == 0;
}

/* non-empty role string without control chars (< 0x20, including NUL/CR/LF) or '<' / '>' */
static inline bool chat_role_ok(const Json *v)
{
  if (!v || v->type != JSON_STRING || !v->len)
    return false;
  for (size_t i = 0; i < v->len; i++)
  {
    const unsigned char c = (unsigned char)v->s[i];
    if (c < 0x20u || c == '<' || c == '>')
      return false;
  }
  return true;
}

/* non-empty Inkling-2 header/call name without control chars or '<' / '>' (blocks special-token injection) */
static inline bool chat_ink2_name_ok(const char *p, size_t n)
{
  if (!p || !n)
    return false;
  for (size_t i = 0; i < n; i++)
  {
    const unsigned char c = (unsigned char)p[i];
    if (c < 0x20u || c == '<' || c == '>')
      return false;
  }
  return true;
}
